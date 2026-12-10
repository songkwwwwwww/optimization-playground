// Week 28. 수신 busy-polling으로 p50 하한 재기 — W27 과제 1의 답
// W27 §9 과제 1: "슬랙 1ns + C32 + 수신 busy-polling으로 p50 하한을 재라.
// p50이 배치 대기 310us + 기상 ~2us + 네트워크 수 us에 수렴하는지 재라.
// S1s의 CPU 2배 교훈을 되풀이하지 않도록, 수신 CPU 증가분도 함께 재고
// '지연 1us를 사는 데 CPU 몇 ns가 드는지'를 표로 정리하라."
//
// 조건: W27과 동일 — TCP 루프백, 64B 메시지, 연결당 50k msg/s, 송신 스레드
// 연결마다 1개 CPU 0/2/3 / 수신 CPU 1 고정, 슬립 하이브리드 페이싱.
// 지연은 메시지의 예정 시각(deadline)부터 잰다. 각 셀 3회 반복 중앙값,
// 전체 프로그램 2회 실행.
//
// 송신 변형: C32(32개 합치기 2048B 1회 send), C32s(C32 + 타이머 슬랙 1ns),
//           S1s(send 1건 + 타이머 슬랙 1ns).
// 수신 변형:
//   R_EPOLL: epoll LT, 이벤트당 recv 1회 (W27 C1, 베이스라인)
//   R_BUSY : R_EPOLL + 수신 소켓에 SO_BUSY_POLL=50us
//   R_SPIN : epoll 없이 논블로킹 recv만 빙빙 도는 순수 스핀 수신
// 프로브(week28_probe_busypoll, 3회 실행): SO_BUSY_POLL setsockopt OK
// (값 round-trip 확인). 단, 5ms 간격에서는 busy=50과 0이 p50 46.2/46.5us로
// 동등 — 수신단이 자는 사이에 패킷이 오면 busy-poll 창(50us)은 이미 지나
// 있으므로 효과가 없다. busy-poll은 도착 간격이 창보다 짧을 때만 산다.
// 그래서 본실험은 20us 간격(50k msg/s)에서 잰다. C32는 배치 간격 640us라
// 창 50us를 못 덮으므로, 결정적 대조군은 간격 20us인 S1s + R_BUSY(F2)다.
// F2에서 p50도 CPU도 안 움직이면 루프백 busy-poll 자체가 무의미한 것이다.
//
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week28_busypoll_floor.cpp -o week28_busypoll_floor
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/prctl.h>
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
static const int BUSY_POLL_US = 50;        // SO_BUSY_POLL 값 (us)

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

// 송신: kind 0 = S1 (send 1건/호출), kind 1 = C32 (32개 합치기 2048B 1회 send).
// slack=1이면 송신 스레드에 PR_SET_TIMERSLACK 1ns (W27 §6).
static void sender_fn(int fd, int conn_idx, int64_t t0, int kind, int slack,
                      int64_t* done_ns, int64_t* sender_cpu_ns,
                      long* send_calls) {
    static const int sender_cpus[] = {0, 2, 3};  // 수신 CPU 1은 비워 둔다
    pin(sender_cpus[conn_idx % 3]);
    if (slack) {
        if (prctl(PR_SET_TIMERSLACK, 1) != 0) { perror("prctl TIMERSLACK"); exit(1); }
    }
    const int K = (kind == 1) ? 32 : 1;
    int64_t cpu0 = thread_cpu_ns();
    std::vector<char> batch((size_t)K * MSGSZ);
    long n_send = 0;
    int i = 0;
    while (i < NMSG_PER_CONN) {
        int k = std::min(K, NMSG_PER_CONN - i);
        // 배치의 마지막 메시지의 데드라인까지 페이싱 (W24 슬립 하이브리드,
        // sleep-ahead는 메시지 간격/4 = 5us로 고정)
        int64_t deadline = t0 + (int64_t)(i + k - 1) * INTERVAL_NS;
        int64_t sleep_until = deadline - INTERVAL_NS / 4;
        if (now_ns() < sleep_until) {
            timespec ts;
            ts.tv_sec = sleep_until / 1000000000LL;
            ts.tv_nsec = sleep_until % 1000000000LL;
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        }
        while (now_ns() < deadline) { /* 스핀으로 마무리 */ }
        // 배치 채우기: tx 스탬프는 각 메시지의 예정 시각 (배치 대기 포함 측정)
        for (int j = 0; j < k; j++) {
            uint32_t seq = (uint32_t)(conn_idx * NMSG_PER_CONN + i + j);
            int64_t tx = t0 + (int64_t)(i + j) * INTERVAL_NS;
            char* p = batch.data() + (size_t)j * MSGSZ;
            memcpy(p, &seq, 4);
            memcpy(p + 8, &tx, 8);
            for (int b = 16; b < MSGSZ; b++) p[b] = (char)((seq + b) & 0xff);
        }
        size_t total_bytes = (size_t)k * MSGSZ, off = 0;
        while (off < total_bytes) {
            ssize_t r = send(fd, batch.data() + off, total_bytes - off, 0);
            if (r <= 0) { printf("  [sender c=%d] send fail i=%d r=%zd errno=%d\n", conn_idx, i, r, errno); exit(1); }
            off += (size_t)r;
            n_send++;
        }
        i += k;
    }
    *done_ns = now_ns();
    *sender_cpu_ns = thread_cpu_ns() - cpu0;
    *send_calls = n_send;
}

// 수신 모드: 0 = R_EPOLL (LT, 이벤트당 recv 1회, W27 C1)
//            1 = R_BUSY  (R_EPOLL + SO_BUSY_POLL=50us)
//            2 = R_SPIN  (epoll 없이 논블로킹 recv 스핀)
static void receiver_fn(const std::vector<int>& fds, int64_t t0, int rx_mode, RxStats* st) {
    pin(1);
    int n = (int)fds.size();
    st->carries.assign(n, RxStats::Carry{});
    std::vector<char> buf(65536);
    int64_t cpu0 = thread_cpu_ns();
    if (rx_mode == 2) {
        for (int fd : fds) {
            int fl = fcntl(fd, F_GETFL, 0);
            fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
        while (st->count < st->total) {
            for (int idx = 0; idx < n && st->count < st->total; idx++) {
                ssize_t r = recv(fds[idx], buf.data(), buf.size(), 0);
                if (r > 0) {
                    int64_t rx = now_ns();
                    st->recv_calls++;
                    if (r == MSGSZ) st->recv_64b++;
                    st->max_recv = std::max(st->max_recv, (size_t)r);
                    st->feed(idx, buf.data(), (size_t)r, rx);
                } else if (r == 0) {
                    printf("  [receiver] EOF idx=%d\n", idx); exit(1);
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) { st->eagain_calls++; continue; }
                    if (errno == EINTR) continue;
                    printf("  [receiver] r=%zd errno=%d\n", r, errno); exit(1);
                }
            }
        }
    } else {
        if (rx_mode == 1) {
            for (int fd : fds) {
                int v = BUSY_POLL_US;
                if (setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &v, sizeof(v)) != 0) {
                    printf("  [receiver] SO_BUSY_POLL fail errno=%d\n", errno); exit(1);
                }
            }
        }
        int efd = epoll_create1(0);
        if (efd < 0) die("epoll_create1");
        for (int i = 0; i < n; i++) {
            struct epoll_event ev{};
            ev.events = EPOLLIN;
            ev.data.u32 = (uint32_t)i;
            if (epoll_ctl(efd, EPOLL_CTL_ADD, fds[i], &ev)) die("epoll_ctl");
        }
        struct epoll_event rev[32];
        while (st->count < st->total) {
            int nev = epoll_wait(efd, rev, 32, 10000);
            if (nev < 0) { if (errno == EINTR) continue; die("epoll_wait"); }
            if (nev == 0) { printf("  [receiver] timeout count=%d/%d\n", st->count, st->total); exit(1); }
            st->wait_calls++;
            st->events += nev;
            for (int e = 0; e < nev; e++) {
                int idx = (int)rev[e].data.u32;
                ssize_t r = recv(fds[idx], buf.data(), buf.size(), 0);
                if (r > 0) {
                    int64_t rx = now_ns();
                    st->recv_calls++;
                    if (r == MSGSZ) st->recv_64b++;
                    st->max_recv = std::max(st->max_recv, (size_t)r);
                    st->feed(idx, buf.data(), (size_t)r, rx);
                    if (st->count >= st->total) break;
                } else if (r == 0) {
                    printf("  [receiver] EOF idx=%d\n", idx); exit(1);
                } else {
                    if (errno == EINTR) continue;
                    printf("  [receiver] r=%zd errno=%d\n", r, errno); exit(1);
                }
            }
        }
        close(efd);
    }
    st->cpu_ns = thread_cpu_ns() - cpu0;
    st->wall_ns = now_ns() - t0;
    if (!st->ok()) { printf("  [receiver] CHECKSUM FAIL count=%d sum=%llu\n", st->count, (unsigned long long)st->sum); exit(1); }
}

struct Result {
    double makespan_ns, busy_ns, sender_busy_ns, lat_mean, lat_p50, lat_p99, lat_max;
    long waits, recvs, recv64, events, eagain;
    size_t max_recv;
    double achieved_mps, achieved_rx_mps;
    int64_t sender_done_max_ns;
    long send_calls;
};

static Result run_once(int nconns, int tx_kind, int tx_slack, int rx_mode) {
    int total = nconns * NMSG_PER_CONN;
    ConnSet cs = make_conns(nconns);
    int64_t t0 = now_ns();
    RxStats st;
    st.total = total;
    st.lat.reserve((size_t)total);
    std::thread rx(receiver_fn, cs.srv, t0, rx_mode, &st);
    while (now_ns() - t0 < 2000000) { /* 2ms 대기: t0 기준은 유지 */ }
    t0 = now_ns();
    std::vector<int64_t> done_ns(nconns, 0), sender_cpu(nconns, 0);
    std::vector<long> sc(nconns, 0);
    std::vector<std::thread> txs;
    for (int c = 0; c < nconns; c++)
        txs.emplace_back(sender_fn, cs.cli[c], c, t0, tx_kind, tx_slack, &done_ns[c], &sender_cpu[c], &sc[c]);
    for (auto& t : txs) t.join();
    rx.join();
    for (int fd : cs.cli) close(fd);
    for (int fd : cs.srv) close(fd);
    Result r{};
    r.makespan_ns = (double)st.wall_ns - 2000000.0;
    r.busy_ns = (double)st.cpu_ns / total;
    int64_t tx_cpu_sum = 0, done_max = 0;
    long ssum = 0;
    for (int c = 0; c < nconns; c++) { tx_cpu_sum += sender_cpu[c]; done_max = std::max(done_max, done_ns[c]); ssum += sc[c]; }
    r.sender_busy_ns = (double)tx_cpu_sum / total;
    r.sender_done_max_ns = done_max - t0;
    r.send_calls = ssum;
    r.waits = st.wait_calls; r.recvs = st.recv_calls; r.recv64 = st.recv_64b;
    r.events = st.events; r.eagain = st.eagain_calls; r.max_recv = st.max_recv;
    r.achieved_mps = total / ((double)(done_max - t0) / 1e9);       // 송신 완료 기준
    r.achieved_rx_mps = total / (r.makespan_ns / 1e9);              // 수신 완료 기준
    int64_t s = 0; for (auto v : st.lat) s += v;
    r.lat_mean = (double)s / (double)st.lat.size();
    r.lat_p50 = (double)pct(st.lat, 0.50);
    r.lat_p99 = (double)pct(st.lat, 0.99);
    r.lat_max = (double)pct(st.lat, 1.0);
    return r;
}

struct Cell { const char* name; int nconns; int tx_kind; int tx_slack; int rx_mode; };

static void run_cell(const Cell& c) {
    Result rs[3];
    for (int i = 0; i < 3; i++) rs[i] = run_once(c.nconns, c.tx_kind, c.tx_slack, c.rx_mode);
    int total = c.nconns * NMSG_PER_CONN;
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
    long eag = (long)median3((double)rs[0].eagain, (double)rs[1].eagain, (double)rs[2].eagain);
    double ach = median3(rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps);
    double achrx = median3(rs[0].achieved_rx_mps, rs[1].achieved_rx_mps, rs[2].achieved_rx_mps);
    long sc = (long)median3((double)rs[0].send_calls, (double)rs[1].send_calls, (double)rs[2].send_calls);
    printf("%s\n", c.name);
    printf("  makespan %.1f ns/msg (%.1f ms total) | rx busy %.1f ns/msg | tx busy %.1f ns/msg\n",
           mk / total, mk / 1e6, bs, sbs);
    printf("  tx busy per rep %.0f %.0f %.0f ns/msg | rx busy per rep %.0f %.0f %.0f ns/msg\n",
           rs[0].sender_busy_ns, rs[1].sender_busy_ns, rs[2].sender_busy_ns,
           rs[0].busy_ns, rs[1].busy_ns, rs[2].busy_ns);
    printf("  latency mean %.0f p50 %.0f %.0f %.0f (median %.0f) p99 %.0f max %.0f ns\n",
           mn, rs[0].lat_p50, rs[1].lat_p50, rs[2].lat_p50, p50, p99, mx);
    printf("  epoll_wait %ld %ld %ld (median %ld) | events %ld | recv %ld | 64B-only recv %ld %ld %ld | max recv %ld B | EAGAIN %ld\n",
           rs[0].waits, rs[1].waits, rs[2].waits, waits,
           evts, recvs,
           rs[0].recv64, rs[1].recv64, rs[2].recv64,
           rs[0].max_recv, eag);
    printf("  send() calls %ld (median)\n", sc);
    printf("  achieved send rate %.0f %.0f %.0f msg/s (median %.0f) | achieved rx rate %.0f msg/s\n",
           rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps, ach, achrx);
}

int main() {
    printf("Week 28 busy-poll receive floor: 50k msg/s per conn, 64B, TCP loopback, TCP_NODELAY\n");
    printf("sender 1 thread/conn (cpu 0/2/3) / receiver cpu1; sleep-hybrid pacing (5us sleep-ahead); 3 reps median per cell\n");
    printf("latency measured from message SCHEDULED time (deadline), so batching wait is included\n");
    printf("\n########## Part A: conn 1, p50 floor (target 50k msg/s, total 50000 msgs) ##########\n");
    run_cell({"A  C32 + R_EPOLL (W27 C32 baseline)", 1, 1, 0, 0});
    run_cell({"A2 C32 + R_SPIN  (receiver spin only)", 1, 1, 0, 2});
    run_cell({"B  C32s + R_EPOLL (slack 1ns, epoll)", 1, 1, 1, 0});
    run_cell({"C  C32s + R_BUSY  (slack 1ns, SO_BUSY_POLL 50us)", 1, 1, 1, 1});
    run_cell({"D  C32s + R_SPIN  (slack 1ns, spin recv)", 1, 1, 1, 2});
    run_cell({"F  S1s + R_EPOLL (no batch, slack 1ns, epoll)", 1, 0, 1, 0});
    run_cell({"F2 S1s + R_BUSY  (no batch, slack 1ns, SO_BUSY_POLL 50us)", 1, 0, 1, 1});
    run_cell({"E  S1s + R_SPIN  (no batch, slack 1ns, spin recv) = absolute floor", 1, 0, 1, 2});
    printf("\n########## Part B: ceiling check, C32s sender (target 200k / 400k msg/s) ##########\n");
    run_cell({"G4 C32s + R_EPOLL, conn 4", 4, 1, 1, 0});
    run_cell({"H4 C32s + R_SPIN,  conn 4", 4, 1, 1, 2});
    run_cell({"G8 C32s + R_EPOLL, conn 8", 8, 1, 1, 0});
    run_cell({"H8 C32s + R_SPIN,  conn 8", 8, 1, 1, 2});
    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
