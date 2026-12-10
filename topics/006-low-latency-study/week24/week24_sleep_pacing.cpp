// Week 24. 슬립 페이싱으로 송신 스핀을 없애고 W23 §4를 다시 잰다
// W23의 열린 가설: 50k msg/s에서 건당 수신 CPU 8.5μs는
// (a) 송신 스레드의 스핀 페이싱과 수신 스레드의 CPU 경합 탓인가,
// (b) 웨이크업 + 콜드 캐시 탓인가. 송신을 clock_nanosleep 기반
// 하이브리드 페이싱(데드라인 직전 간격/4만큼만 남기고 잔 뒤 스핀 마무리)으로 바꾸고
// 같은 조건에서 다시 잰다. 송신 스레드 CPU도 함께 잰다.
// TCP 루프백, 64B 메시지 5만 개, TCP_NODELAY, 소켓 버퍼 4MiB 요청.
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week24_sleep_pacing.cpp -o week24_sleep_pacing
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

static const int N = 50000;          // 메시지 수 (64B x 50000 = 3.2 MiB)
static const int MSGSZ = 64;
static const uint64_t EXPECT_SUM = (uint64_t)N * (N - 1) / 2;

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

struct Pair { int cli, srv; };
static Pair make_pair() {
    int l = socket(AF_INET, SOCK_STREAM, 0);
    if (l < 0) die("socket");
    int one = 1;
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{}; a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = 0;
    if (bind(l, (sockaddr*)&a, sizeof(a))) die("bind");
    socklen_t al = sizeof(a);
    getsockname(l, (sockaddr*)&a, &al);
    if (listen(l, 4)) die("listen");
    int c = socket(AF_INET, SOCK_STREAM, 0);
    int snd = 4 * 1024 * 1024, rcv = 4 * 1024 * 1024;
    setsockopt(c, SOL_SOCKET, SO_SNDBUF, &snd, sizeof(snd));
    setsockopt(c, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    if (connect(c, (sockaddr*)&a, sizeof(a))) die("connect");
    int s = accept(l, nullptr, nullptr);
    if (s < 0) die("accept");
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, &snd, sizeof(snd));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    close(l);
    return {c, s};
}

// 메시지: [0..4) seq, [8..16) 송신 시각(MONOTONIC ns), 나머지는 패턴.
// 수신 측은 recv가 반환된 직후의 시각에서 송신 시각을 빼 종단 지연을 잰다.
// (recv 한 번에 여러 메시지가 오면 같은 수신 시각을 공유한다 — 근사치임을 명시.)
struct RxStats {
    uint64_t sum = 0; int count = 0;
    long wait_calls = 0, recv_calls = 0;
    long recv_64b = 0;          // 64B만 받은 recv 횟수 (메시지 1개)
    size_t max_recv = 0;
    std::vector<int64_t> lat;   // 메시지별 종단 지연(ns)
    int64_t cpu_ns = 0;         // 수신 스레드 CPU 시간
    int64_t wall_ns = 0;        // 송신 시작 ~ 수신 완료
    char carry[MSGSZ]; int clen = 0;
    void feed(const char* p, size_t n, int64_t rx_ts) {
        while (n > 0) {
            int need = MSGSZ - clen;
            size_t take = std::min<size_t>(n, (size_t)need);
            memcpy(carry + clen, p, take);
            clen += (int)take; p += take; n -= take;
            if (clen == MSGSZ) {
                uint32_t seq; memcpy(&seq, carry, 4);
                int64_t tx; memcpy(&tx, carry + 8, 8);
                sum += seq; count++;
                lat.push_back(rx_ts - tx);
                clen = 0;
            }
        }
    }
    bool ok() const { return count == N && sum == EXPECT_SUM; }
};

struct Cfg { int mode; int64_t interval_ns; int64_t t0; };

static void sender_fn(int fd, int64_t interval_ns, int64_t t0, int64_t* done_ns,
                     int pacing, int64_t* sender_cpu_ns) {
    pin(0);
    int64_t cpu0 = thread_cpu_ns();
    char buf[MSGSZ];
    for (int i = 0; i < N; i++) {
        if (interval_ns > 0) {
            int64_t deadline = t0 + (int64_t)i * interval_ns;
            if (pacing == 1) {
                // 하이브리드 페이싱: 데드라인 직전 interval/4만큼만 남기고 자고,
                // 나머지는 스핀으로 마무리한다. nanosleep은 절대 시각
                // (TIMER_ABSTIME)으로 깨우므로 드리프트가 누적되지 않는다.
                // 주의: 과제 원안의 "데드라인 50μs 전"은 간격 20μs(50k msg/s)
                // 에서는 성립하지 않는다 — sleep_until이 이미 과거가 되어
                // 자지 않고 스핀과 동일해진다. 그래서 sleep-ahead를
                // 간격의 1/4(50k: 5μs, 100k: 2.5μs)로 잡았다.
                // 50μs sleep-ahead가 가능하려면 간격이 50μs보다 커야 한다
                // (즉 20k msg/s 이하). 이 한계 자체가 결과의 일부다.
                int64_t sleep_until = deadline - interval_ns / 4;
                if (now_ns() < sleep_until) {
                    timespec ts;
                    ts.tv_sec = sleep_until / 1000000000LL;
                    ts.tv_nsec = sleep_until % 1000000000LL;
                    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
                }
            }
            while (now_ns() < deadline) { /* 스핀으로 마무리 */ }
        }
        uint32_t seq = (uint32_t)i;
        memcpy(buf, &seq, 4);
        int64_t tx = now_ns();
        memcpy(buf + 8, &tx, 8);
        for (int j = 16; j < MSGSZ; j++) buf[j] = (char)((seq + j) & 0xff);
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
// W22 drain_epoll과 같은 정의, recv 버퍼 64KiB.
static void receiver_fn(int fd, int mode, int64_t t0, RxStats* st) {
    pin(1);
    int efd = epoll_create1(0);
    if (efd < 0) die("epoll_create1");
    struct epoll_event ev{};
    ev.events = EPOLLIN | ((mode == 2) ? EPOLLET : 0);
    ev.data.fd = fd;
    if (epoll_ctl(efd, EPOLL_CTL_ADD, fd, &ev)) die("epoll_ctl");
    if (mode != 0) {
        int fl = fcntl(fd, F_GETFL, 0);
        fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }
    std::vector<char> buf(65536);
    int64_t cpu0 = thread_cpu_ns();
    struct epoll_event rev[1];
    while (st->count < N) {
        int n = epoll_wait(efd, rev, 1, 10000);
        if (n < 0) { if (errno == EINTR) continue; die("epoll_wait"); }
        if (n == 0) { printf("  [receiver] timeout count=%d\n", st->count); exit(1); }
        st->wait_calls++;
        if (mode == 0) {
            ssize_t r = recv(fd, buf.data(), buf.size(), 0);
            if (r <= 0) { printf("  [receiver LT1] r=%zd errno=%d\n", r, errno); exit(1); }
            int64_t rx = now_ns();
            st->recv_calls++;
            if (r == MSGSZ) st->recv_64b++;
            st->max_recv = std::max(st->max_recv, (size_t)r);
            st->feed(buf.data(), (size_t)r, rx);
        } else {
            for (;;) {
                ssize_t r = recv(fd, buf.data(), buf.size(), 0);
                if (r > 0) {
                    int64_t rx = now_ns();
                    st->recv_calls++;
                    if (r == MSGSZ) st->recv_64b++;
                    st->max_recv = std::max(st->max_recv, (size_t)r);
                    st->feed(buf.data(), (size_t)r, rx);
                    if (st->count >= N) break;
                    continue;
                }
                if (r == 0) { printf("  [receiver drain] EOF\n"); exit(1); }
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                if (errno == EINTR) continue;
                printf("  [receiver drain] r=%zd errno=%d\n", r, errno); exit(1);
            }
        }
    }
    st->cpu_ns = thread_cpu_ns() - cpu0;
    st->wall_ns = now_ns() - t0;
    close(efd);
    if (!st->ok()) { printf("  [receiver mode=%d] CHECKSUM FAIL count=%d\n", mode, st->count); exit(1); }
}

struct Result {
    double makespan_ns, busy_ns, sender_busy_ns, lat_mean, lat_p50, lat_p99, lat_max;
    long waits, recvs, recv64; size_t max_recv; double achieved_mps;
};

static Result run_once(int mode, int64_t interval_ns, const char* rate_lbl, int pacing) {
    Pair p = make_pair();
    int64_t t0 = now_ns();
    RxStats st;
    int64_t sender_done = 0, sender_cpu = 0;
    std::thread rx(receiver_fn, p.srv, mode, t0, &st);
    // 수신 스레드가 epoll에 등록할 시간을 준 뒤 송신 시작
    while (now_ns() - t0 < 2000000) { /* 2ms 대기: t0 기준은 유지 */ }
    t0 = now_ns();  // 송신 시작을 t0로 재정의 (대기 시간 제외)
    std::thread tx(sender_fn, p.cli, interval_ns, t0, &sender_done, pacing, &sender_cpu);
    tx.join();
    rx.join();
    close(p.cli); close(p.srv);
    // 주의: receiver_fn의 wall은 스레드 시작 시 t0(2ms 전)을 기준으로 잡혀 있어
    // makespan은 송신 시작 기준으로 다시 계산한다: sender_done - t0이 송신 시간,
    // 수신 완료는 rx.join() 직후이므로 여기서 잰 값이 정확하다.
    Result r{};
    r.makespan_ns = (double)(now_ns() - t0);  // 근사: join 직후 측정이라 수 µs 과대평가될 수 있음
    // 더 정확한 makespan은 st.wall_ns에서 2ms 대기분을 빼는 것 — 아래에서 보정
    r.makespan_ns = (double)st.wall_ns - 2000000.0;
    r.busy_ns = (double)st.cpu_ns / N;
    r.sender_busy_ns = (double)sender_cpu / N;
    r.waits = st.wait_calls; r.recvs = st.recv_calls; r.recv64 = st.recv_64b;
    r.max_recv = st.max_recv;
    double send_s = (double)(sender_done - t0) / 1e9;
    r.achieved_mps = N / send_s;
    int64_t s = 0; for (auto v : st.lat) s += v;
    r.lat_mean = (double)s / (double)st.lat.size();
    r.lat_p50 = (double)pct(st.lat, 0.50);
    r.lat_p99 = (double)pct(st.lat, 0.99);
    r.lat_max = (double)pct(st.lat, 1.0);
    (void)rate_lbl;
    return r;
}

int main() {
    printf("Week 24 sleep pacing: N=%d, 64B, TCP loopback, TCP_NODELAY\n", N);
    printf("sender cpu0 / receiver cpu1 pinned; 3 reps median per cell\n");
    struct Rate { const char* lbl; int64_t interval; };
    const Rate rates[] = {{"100k msg/s", 10000}, {"50k msg/s", 20000}};
    const char* modes[] = {"C1 LT 1recv/event", "C2 LT drain-EAGAIN", "C3 ET drain-EAGAIN"};
    const char* pacings[] = {"spin pacing (W23)", "sleep hybrid pacing (nanosleep to deadline-interval/4, spin rest)"};
    for (int pc = 0; pc < 2; pc++) {
      printf("\n########## pacing: %s ##########\n", pacings[pc]);
      for (auto rt : rates) {
        printf("\n== rate: %s ==\n", rt.lbl);
        for (int m = 0; m < 3; m++) {
            Result rs[3];
            for (int i = 0; i < 3; i++) rs[i] = run_once(m, rt.interval, rt.lbl, pc);
            double mk = median3(rs[0].makespan_ns, rs[1].makespan_ns, rs[2].makespan_ns);
            double bs = median3(rs[0].busy_ns, rs[1].busy_ns, rs[2].busy_ns);
            double sbs = median3(rs[0].sender_busy_ns, rs[1].sender_busy_ns, rs[2].sender_busy_ns);
            double p50 = median3(rs[0].lat_p50, rs[1].lat_p50, rs[2].lat_p50);
            double p99 = median3(rs[0].lat_p99, rs[1].lat_p99, rs[2].lat_p99);
            double mx = median3(rs[0].lat_max, rs[1].lat_max, rs[2].lat_max);
            double mn = median3(rs[0].lat_mean, rs[1].lat_mean, rs[2].lat_mean);
            printf("%s\n", modes[m]);
            printf("  makespan %.1f ns/msg (%.1f ms total) | rx busy %.1f ns/msg | tx busy %.1f ns/msg\n",
                   mk / N, mk / 1e6, bs, sbs);
            printf("  latency mean %.0f p50 %.0f p99 %.0f max %.0f ns\n", mn, p50, p99, mx);
            printf("  epoll_wait %ld %ld %ld | recv %ld %ld %ld | 64B-only recv %ld %ld %ld | max recv %zu B\n",
                   rs[0].waits, rs[1].waits, rs[2].waits,
                   rs[0].recvs, rs[1].recvs, rs[2].recvs,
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
