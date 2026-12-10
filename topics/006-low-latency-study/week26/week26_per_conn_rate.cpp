// Week 26. 연결당 속도를 고정하면 epoll 드레인은 다시 벌어지는가 — W25 과제 1의 답
// W25는 합산 속도를 고정했기 때문에 연결이 늘어날수록 연결당 간격이 길어졌다
// (50k 합산, 연결 8개면 연결당 160us). 그래서 "연결 수"의 효과와 "연결당
// 간격"의 효과가 섞여 있었다. 이번 주는 연결당 속도를 50k msg/s(간격 20us)로
// 고정하고 연결 수를 1/4/8개로 늘린다. 합산 속도는 50k/200k/400k msg/s가 된다.
// W25 §2의 송신 상한(약 140k msg/s, 송신 스레드 1개) 때문에 송신 스레드를
// 연결마다 나눈다(연결당 스레드 1개, CPU 0/2/3 라운드로빈 고정, 수신은 CPU 1).
// 질문: 연결당 간격이 20us로 고정되면, 한 epoll_wait이 여러 연결의 이벤트를
// 모아 오고 C1(이벤트당 recv 1회)과 C2(EAGAIN까지 드레인)의 차이가 다시
// 벌어지는가? 그리고 합산 400k msg/s에서 수신 스레드 1개의 한계는 어디인가?
//
// 조건: TCP 루프백, 64B 메시지 연결당 5만 개(총 5만/20만/40만 개),
// TCP_NODELAY, 소켓 버퍼 4MiB 요청, 송신 스레드 CPU 0/2/3 / 수신 스레드
// CPU 1 고정, 각 셀 3회 반복 중앙값, 전체 프로그램 2회 실행. 페이싱은
// W24의 슬립 하이브리드(데드라인 - 간격/4까지 자고 나머지 스핀).
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week26_per_conn_rate.cpp -o week26_per_conn_rate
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

static const int NMSG_PER_CONN = 50000;  // 연결당 메시지 수 (64B x 5만 = 3.2 MiB)
static const int MSGSZ = 64;
static const int64_t INTERVAL_NS = 20000;  // 연결당 50k msg/s 고정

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

// 메시지: [0..4) 전역 seq(연결 c는 c*NMSG_PER_CONN+i), [8..16) 송신 시각, 나머지 패턴.
struct RxStats {
    int total = 0;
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
    bool ok() const {
        uint64_t expect = (uint64_t)total * (uint64_t)(total - 1) / 2;
        return count == total && sum == expect;
    }
};

// 송신 스레드 1개 = 연결 1개. 연결당 50k msg/s로 독립 페이싱한다.
// seq는 연결별 범위(c*NMSG_PER_CONN+i)라 수신 체크섬이 분배와 무관하게 검증된다.
static void sender_fn(int fd, int conn_idx, int64_t t0,
                      int64_t* done_ns, int64_t* sender_cpu_ns) {
    static const int sender_cpus[] = {0, 2, 3};  // 수신 CPU 1은 비워 둔다
    pin(sender_cpus[conn_idx % 3]);
    int64_t cpu0 = thread_cpu_ns();
    char buf[MSGSZ];
    for (int i = 0; i < NMSG_PER_CONN; i++) {
        int64_t deadline = t0 + (int64_t)i * INTERVAL_NS;
        int64_t sleep_until = deadline - INTERVAL_NS / 4;  // W24: 간격/4
        if (now_ns() < sleep_until) {
            timespec ts;
            ts.tv_sec = sleep_until / 1000000000LL;
            ts.tv_nsec = sleep_until % 1000000000LL;
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        }
        while (now_ns() < deadline) { /* 스핀으로 마무리 */ }
        uint32_t seq = (uint32_t)(conn_idx * NMSG_PER_CONN + i);
        memcpy(buf, &seq, 4);
        int64_t tx = now_ns();
        memcpy(buf + 8, &tx, 8);
        for (int j = 16; j < MSGSZ; j++) buf[j] = (char)((seq + j) & 0xff);
        size_t off = 0;
        while (off < MSGSZ) {
            ssize_t r = send(fd, buf + off, MSGSZ - off, 0);
            if (r <= 0) { printf("  [sender c=%d] send fail i=%d r=%zd errno=%d\n", conn_idx, i, r, errno); exit(1); }
            off += (size_t)r;
        }
    }
    *done_ns = now_ns();
    *sender_cpu_ns = thread_cpu_ns() - cpu0;
}

// mode 0 = LT, 이벤트당 recv 1회 / 1 = LT, EAGAIN까지 / 2 = ET, EAGAIN까지
static void receiver_fn(const std::vector<int>& fds, int mode, int64_t t0, RxStats* st) {
    pin(1);
    int n = (int)fds.size();
    st->carries.assign(n, RxStats::Carry{});
    int efd = epoll_create1(0);
    if (efd < 0) die("epoll_create1");
    for (int i = 0; i < n; i++) {
        struct epoll_event ev{};
        ev.events = EPOLLIN | ((mode == 2) ? EPOLLET : 0);
        ev.data.u32 = (uint32_t)i;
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
            if (st->count >= st->total) done = true;
            return 1;
        }
        if (r == 0) { printf("  [receiver] EOF idx=%d\n", idx); exit(1); }
        if (errno == EAGAIN || errno == EWOULDBLOCK) { st->eagain_calls++; return 0; }
        if (errno == EINTR) return 1;
        printf("  [receiver] r=%zd errno=%d\n", r, errno); exit(1);
    };
    while (st->count < st->total) {
        int nev = epoll_wait(efd, rev, 32, 10000);
        if (nev < 0) { if (errno == EINTR) continue; die("epoll_wait"); }
        if (nev == 0) { printf("  [receiver] timeout count=%d/%d\n", st->count, st->total); exit(1); }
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
                if (st->count >= st->total) break;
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
    long waits, recvs, recv64, events, eagains; size_t max_recv;
    double achieved_mps, achieved_rx_mps;
    int64_t sender_done_max_ns;
};

static Result run_once(int nconns, int mode) {
    int total = nconns * NMSG_PER_CONN;
    ConnSet cs = make_conns(nconns);
    int64_t t0 = now_ns();
    RxStats st;
    st.total = total;
    st.lat.reserve((size_t)total);
    std::thread rx(receiver_fn, cs.srv, mode, t0, &st);
    while (now_ns() - t0 < 2000000) { /* 2ms 대기: t0 기준은 유지 */ }
    t0 = now_ns();
    std::vector<int64_t> done_ns(nconns, 0), sender_cpu(nconns, 0);
    std::vector<std::thread> txs;
    for (int c = 0; c < nconns; c++)
        txs.emplace_back(sender_fn, cs.cli[c], c, t0, &done_ns[c], &sender_cpu[c]);
    for (auto& t : txs) t.join();
    rx.join();
    for (int fd : cs.cli) close(fd);
    for (int fd : cs.srv) close(fd);
    Result r{};
    r.makespan_ns = (double)st.wall_ns - 2000000.0;
    r.busy_ns = (double)st.cpu_ns / total;
    int64_t tx_cpu_sum = 0, done_max = 0;
    for (int c = 0; c < nconns; c++) { tx_cpu_sum += sender_cpu[c]; done_max = std::max(done_max, done_ns[c]); }
    r.sender_busy_ns = (double)tx_cpu_sum / total;
    r.sender_done_max_ns = done_max - t0;
    r.waits = st.wait_calls; r.recvs = st.recv_calls; r.recv64 = st.recv_64b;
    r.events = st.events; r.eagains = st.eagain_calls; r.max_recv = st.max_recv;
    r.achieved_mps = total / ((double)(done_max - t0) / 1e9);       // 송신 완료 기준
    r.achieved_rx_mps = total / (r.makespan_ns / 1e9);              // 수신 완료 기준
    int64_t s = 0; for (auto v : st.lat) s += v;
    r.lat_mean = (double)s / (double)st.lat.size();
    r.lat_p50 = (double)pct(st.lat, 0.50);
    r.lat_p99 = (double)pct(st.lat, 0.99);
    r.lat_max = (double)pct(st.lat, 1.0);
    return r;
}

int main() {
    printf("Week 26 per-conn rate fixed: 50k msg/s per conn, 64B, TCP loopback, TCP_NODELAY\n");
    printf("sender 1 thread/conn (cpu 0/2/3 round-robin) / receiver cpu1; sleep-hybrid pacing (W24); 3 reps median per cell\n");
    const int nconns_list[] = {1, 4, 8};
    const char* modes[] = {"C1 LT 1recv/event", "C2 LT drain-EAGAIN", "C3 ET drain-EAGAIN"};
    for (int nc : nconns_list) {
        int total = nc * NMSG_PER_CONN;
        printf("\n########## connections: %d (per-conn 50k msg/s, aggregate target %.0f msg/s, total %d msgs) ##########\n",
               nc, nc * 50000.0, total);
        for (int m = 0; m < 3; m++) {
            Result rs[3];
            for (int i = 0; i < 3; i++) rs[i] = run_once(nc, m);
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
            double ach = median3(rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps);
            double achrx = median3(rs[0].achieved_rx_mps, rs[1].achieved_rx_mps, rs[2].achieved_rx_mps);
            printf("%s\n", modes[m]);
            printf("  makespan %.1f ns/msg (%.1f ms total) | rx busy %.1f ns/msg | tx busy %.1f ns/msg\n",
                   mk / total, mk / 1e6, bs, sbs);
            printf("  latency mean %.0f p50 %.0f p99 %.0f max %.0f ns\n", mn, p50, p99, mx);
            printf("  epoll_wait %ld %ld %ld (median %ld) | events %ld | recv %ld | EAGAIN probes %ld | 64B-only recv %ld %ld %ld | max recv %zu B\n",
                   rs[0].waits, rs[1].waits, rs[2].waits, waits,
                   evts, recvs, eag,
                   rs[0].recv64, rs[1].recv64, rs[2].recv64,
                   rs[0].max_recv);
            printf("  achieved send rate %.0f %.0f %.0f msg/s (median %.0f) | achieved rx rate %.0f msg/s\n",
                   rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps, ach, achrx);
        }
    }
    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
