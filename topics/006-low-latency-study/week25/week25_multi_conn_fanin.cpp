// Week 25. 멀티 커넥션 팬인에서 epoll 드레인은 다시 벌어지는가 — W24 과제 3의 답
// W23/W24는 연결 1개에서 열린 루프를 쟀다: 50k msg/s에서는 C1/C2/C3가
// 완전히 동등했고, 그 이유는 "메시지 간격(20us)이 수신 반응보다 길어
// epoll_wait마다 메시지가 1개뿐"이기 때문이었다. 이번 주는 연결 수를
// 1/4/8개로 늘린다. 한 epoll이 여러 연결의 이벤트를 모아 오면,
// C1(이벤트당 recv 1회)과 C2(EAGAIN까지 드레인)의 차이가 다시 벌어지는가?
// 그리고 벌어진다면 몇 개 연결부터인가?
//
// 조건: TCP 루프백, 64B 메시지 총 5만 개(연결 수와 무관하게 총량 고정),
// TCP_NODELAY, 소켓 버퍼 4MiB 요청, 송신 스레드 CPU 0 / 수신 스레드 CPU 1
// 고정, 각 셀 3회 반복 중앙값, 전체 프로그램 2회 실행.
// 송신은 연결들을 라운드로빈으로 돌며 합산 속도를 맞춘다(송신 스레드 1개).
// 페이싱은 W24의 교훈대로 슬립 하이브리드(데드라인 - 간격/4까지 자고
// 나머지 스핀) — 스핀 페이싱은 수신 CPU를 오염시킨다(W24 §3).
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week25_multi_conn_fanin.cpp -o week25_multi_conn_fanin
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <ctime>
#include <thread>
#include <vector>

static const int NMSG = 50000;       // 메시지 총수 (64B x 50000 = 3.2 MiB)
static const int MSGSZ = 64;
static const uint64_t EXPECT_SUM = (uint64_t)NMSG * (NMSG - 1) / 2;

static void die(const char* what) { perror(what); exit(1); }

static void pin(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}
static int64_t now_ns() {
    timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static int64_t thread_cpu_ns() {
    timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static double median3(double a, double b, double c) {
    double v[3] = {a, b, c}; std::sort(v, v + 3); return v[1];
}
static int64_t pct(std::vector<int64_t>& v, double p) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    size_t i = (size_t)(p * (double)(v.size() - 1));
    return v[i];
}

struct ConnSet { std::vector<int> cli, srv; };
static ConnSet make_conns(int n) {
    int l = socket(AF_INET, SOCK_STREAM, 0);
    if (l < 0) die("socket");
    int one = 1;
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{}; a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = 0;
    if (bind(l, (sockaddr*)&a, sizeof(a))) die("bind");
    socklen_t al = sizeof(a);
    getsockname(l, (sockaddr*)&a, &al);
    if (listen(l, 64)) die("listen");
    ConnSet cs;
    int snd = 4 * 1024 * 1024, rcv = 4 * 1024 * 1024;
    for (int i = 0; i < n; i++) {
        int c = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(c, SOL_SOCKET, SO_SNDBUF, &snd, sizeof(snd));
        setsockopt(c, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (connect(c, (sockaddr*)&a, sizeof(a))) die("connect");
        int s = accept(l, nullptr, nullptr);
        if (s < 0) die("accept");
        setsockopt(s, SOL_SOCKET, SO_SNDBUF, &snd, sizeof(snd));
        setsockopt(s, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        cs.cli.push_back(c); cs.srv.push_back(s);
    }
    close(l);
    return cs;
}

// 메시지: [0..4) 전역 seq, [8..16) 송신 시각(MONOTONIC ns), 나머지는 패턴.
// TCP는 연결별 스트림이라 연결마다 carry 버퍼가 따로 필요하다.
struct RxStats {
    uint64_t sum = 0; int count = 0;
    long wait_calls = 0, recv_calls = 0, events = 0, eagain_calls = 0;
    long recv_64b = 0;
    size_t max_recv = 0;
    std::vector<int64_t> lat;
    int64_t cpu_ns = 0;
    int64_t wall_ns = 0;
    struct Carry { char buf[MSGSZ]; int len = 0; };
    std::vector<Carry> carries;
    void feed(int idx, const char* p, size_t n, int64_t rx_ts) {
        Carry& c = carries[idx];
        while (n > 0) {
            int need = MSGSZ - c.len;
            size_t take = std::min<size_t>(n, (size_t)need);
            memcpy(c.buf + c.len, p, take);
            c.len += (int)take; p += take; n -= take;
            if (c.len == MSGSZ) {
                uint32_t seq; memcpy(&seq, c.buf, 4);
                int64_t tx; memcpy(&tx, c.buf + 8, 8);
                sum += seq; count++;
                lat.push_back(rx_ts - tx);
                c.len = 0;
            }
        }
    }
    bool ok() const { return count == NMSG && sum == EXPECT_SUM; }
};

// 송신: 합산 속도로 라운드로빈. seq는 전역(연결 무관)이라 수신 체크섬이
// 연결 분배와 무관하게 검증된다.
static void sender_fn(const std::vector<int>& fds, int64_t interval_ns,
                      int64_t t0, int64_t* done_ns, int64_t* sender_cpu_ns) {
    pin(0);
    int64_t cpu0 = thread_cpu_ns();
    int n = (int)fds.size();
    char buf[MSGSZ];
    for (int i = 0; i < NMSG; i++) {
        if (interval_ns > 0) {
            int64_t deadline = t0 + (int64_t)i * interval_ns;
            int64_t sleep_until = deadline - interval_ns / 4;  // W24: 간격/4
            if (now_ns() < sleep_until) {
                timespec ts;
                ts.tv_sec = sleep_until / 1000000000LL;
                ts.tv_nsec = sleep_until % 1000000000LL;
                clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
            }
            while (now_ns() < deadline) { /* 스핀으로 마무리 */ }
        }
        uint32_t seq = (uint32_t)i;
        memcpy(buf, &seq, 4);
        int64_t tx = now_ns();
        memcpy(buf + 8, &tx, 8);
        for (int j = 16; j < MSGSZ; j++) buf[j] = (char)((seq + j) & 0xff);
        int fd = fds[i % n];
        size_t off = 0;
        while (off < MSGSZ) {
            ssize_t r = send(fd, buf + off, MSGSZ - off, 0);
            if (r <= 0) { printf("  [sender] send fail i=%d r=%zd errno=%d\n", i, r, errno); exit(1); }
            off += (size_t)r;
        }
    }
    *done_ns = now_ns();
    *sender_cpu_ns = thread_cpu_ns() - cpu0;
}

// mode 0 = LT, 이벤트당 recv 1회 / 1 = LT, EAGAIN까지 / 2 = ET, EAGAIN까지
// recv 버퍼 64KiB. epoll maxevents=32라 8개 연결의 이벤트를 한 번에 받는다.
static void receiver_fn(const std::vector<int>& fds, int mode, int64_t t0, RxStats* st) {
    pin(1);
    int n = (int)fds.size();
    st->carries.assign(n, RxStats::Carry{});
    int efd = epoll_create1(0);
    if (efd < 0) die("epoll_create1");
    for (int i = 0; i < n; i++) {
        struct epoll_event ev{};
        ev.events = EPOLLIN | ((mode == 2) ? EPOLLET : 0);
        ev.data.u32 = (uint32_t)i;  // 연결 인덱스
        if (epoll_ctl(efd, EPOLL_CTL_ADD, fds[i], &ev)) die("epoll_ctl");
        if (mode != 0) {
            int fl = fcntl(fds[i], F_GETFL, 0);
            fcntl(fds[i], F_SETFL, fl | O_NONBLOCK);
        }
    }
    std::vector<char> buf(65536);
    int64_t cpu0 = thread_cpu_ns();
    struct epoll_event rev[32];
    auto do_recv = [&](int idx, bool& done) {
        ssize_t r = recv(fds[idx], buf.data(), buf.size(), 0);
        if (r > 0) {
            int64_t rx = now_ns();
            st->recv_calls++;
            if (r == MSGSZ) st->recv_64b++;
            st->max_recv = std::max(st->max_recv, (size_t)r);
            st->feed(idx, buf.data(), (size_t)r, rx);
            if (st->count >= NMSG) done = true;
            return 1;
        }
        if (r == 0) { printf("  [receiver] EOF idx=%d\n", idx); exit(1); }
        if (errno == EAGAIN || errno == EWOULDBLOCK) { st->eagain_calls++; return 0; }
        if (errno == EINTR) return 1;  // 재시도 의미로 1 반환하되 카운트 안 함
        printf("  [receiver] r=%zd errno=%d\n", r, errno); exit(1);
    };
    while (st->count < NMSG) {
        int nev = epoll_wait(efd, rev, 32, 10000);
        if (nev < 0) { if (errno == EINTR) continue; die("epoll_wait"); }
        if (nev == 0) { printf("  [receiver] timeout count=%d\n", st->count); exit(1); }
        st->wait_calls++;
        st->events += nev;
        for (int e = 0; e < nev; e++) {
            int idx = (int)rev[e].data.u32;
            if (mode == 0) {
                bool done = false;
                do_recv(idx, done);
                if (done) break;
            } else {
                for (;;) {
                    bool done = false;
                    int got = do_recv(idx, done);
                    if (done) break;
                    if (got == 0) break;  // EAGAIN
                }
                if (st->count >= NMSG) break;
            }
        }
    }
    st->cpu_ns = thread_cpu_ns() - cpu0;
    st->wall_ns = now_ns() - t0;
    close(efd);
    if (!st->ok()) { printf("  [receiver mode=%d] CHECKSUM FAIL count=%d sum=%llu\n", mode, st->count, (unsigned long long)st->sum); exit(1); }
}

struct Result {
    double makespan_ns, busy_ns, sender_busy_ns, lat_mean, lat_p50, lat_p99, lat_max;
    long waits, recvs, recv64, events, eagains; size_t max_recv; double achieved_mps;
};

static Result run_once(int nconns, int mode, int64_t interval_ns) {
    ConnSet cs = make_conns(nconns);
    int64_t t0 = now_ns();
    RxStats st;
    int64_t sender_done = 0, sender_cpu = 0;
    std::thread rx(receiver_fn, cs.srv, mode, t0, &st);
    while (now_ns() - t0 < 2000000) { /* 2ms 대기: t0 기준은 유지 */ }
    t0 = now_ns();
    std::thread tx(sender_fn, cs.cli, interval_ns, t0, &sender_done, &sender_cpu);
    tx.join();
    rx.join();
    for (int fd : cs.cli) close(fd);
    for (int fd : cs.srv) close(fd);
    Result r{};
    r.makespan_ns = (double)st.wall_ns - 2000000.0;
    r.busy_ns = (double)st.cpu_ns / NMSG;
    r.sender_busy_ns = (double)sender_cpu / NMSG;
    r.waits = st.wait_calls; r.recvs = st.recv_calls; r.recv64 = st.recv_64b;
    r.events = st.events; r.eagains = st.eagain_calls; r.max_recv = st.max_recv;
    double send_s = (double)(sender_done - t0) / 1e9;
    r.achieved_mps = NMSG / send_s;
    int64_t s = 0; for (auto v : st.lat) s += v;
    r.lat_mean = (double)s / (double)st.lat.size();
    r.lat_p50 = (double)pct(st.lat, 0.50);
    r.lat_p99 = (double)pct(st.lat, 0.99);
    r.lat_max = (double)pct(st.lat, 1.0);
    return r;
}

int main() {
    printf("Week 25 multi-conn fan-in: NMSG=%d, 64B, TCP loopback, TCP_NODELAY\n", NMSG);
    printf("sender cpu0 / receiver cpu1 pinned; sleep-hybrid pacing (W24); 3 reps median per cell\n");
    struct Rate { const char* lbl; int64_t interval; };
    const Rate rates[] = {{"100k msg/s aggregate", 10000}, {"50k msg/s aggregate", 20000}};
    const int nconns_list[] = {1, 4, 8};
    const char* modes[] = {"C1 LT 1recv/event", "C2 LT drain-EAGAIN", "C3 ET drain-EAGAIN"};
    for (auto rt : rates) {
        printf("\n########## rate: %s ##########\n", rt.lbl);
        for (int nc : nconns_list) {
            printf("\n== connections: %d (per-conn %.0f msg/s) ==\n", nc,
                   1e9 / (double)rt.interval / nc);
            for (int m = 0; m < 3; m++) {
                Result rs[3];
                for (int i = 0; i < 3; i++) rs[i] = run_once(nc, m, rt.interval);
                double mk = median3(rs[0].makespan_ns, rs[1].makespan_ns, rs[2].makespan_ns);
                double bs = median3(rs[0].busy_ns, rs[1].busy_ns, rs[2].busy_ns);
                double sbs = median3(rs[0].sender_busy_ns, rs[1].sender_busy_ns, rs[2].sender_busy_ns);
                double p50 = median3(rs[0].lat_p50, rs[1].lat_p50, rs[2].lat_p50);
                double p99 = median3(rs[0].lat_p99, rs[1].lat_p99, rs[2].lat_p99);
                double mx = median3(rs[0].lat_max, rs[1].lat_max, rs[2].lat_max);
                double mn = median3(rs[0].lat_mean, rs[1].lat_mean, rs[2].lat_mean);
                long waits = (long)median3((double)rs[0].waits, (double)rs[1].waits, (double)rs[2].waits);
                long recvs = (long)median3((double)rs[0].recvs, (double)rs[1].recvs, (double)rs[2].recvs);
                long evts = (long)median3((double)rs[0].events, (double)rs[1].events, (double)rs[2].events);
                long eag = (long)median3((double)rs[0].eagains, (double)rs[1].eagains, (double)rs[2].eagains);
                printf("%s\n", modes[m]);
                printf("  makespan %.1f ns/msg (%.1f ms total) | rx busy %.1f ns/msg | tx busy %.1f ns/msg\n",
                       mk / NMSG, mk / 1e6, bs, sbs);
                printf("  latency mean %.0f p50 %.0f p99 %.0f max %.0f ns\n", mn, p50, p99, mx);
                printf("  epoll_wait %ld %ld %ld (median %ld) | events %ld | recv %ld | EAGAIN probes %ld | 64B-only recv %ld %ld %ld | max recv %zu B\n",
                       rs[0].waits, rs[1].waits, rs[2].waits, waits,
                       evts, recvs, eag,
                       rs[0].recv64, rs[1].recv64, rs[2].recv64,
                       rs[0].max_recv);
                printf("  achieved send rate %.0f %.0f %.0f msg/s\n",
                       rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps);
            }
        }
    }
    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
