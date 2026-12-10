// Week 32. EWMA 적응형 스핀 예산 — W29 과제 2 / W30 과제 2 / W31 과제 1의 답
// "도착 간격의 EWMA를 유지하면서 예산을 max(0, EWMA 간격 − 편도 지연)으로
// 자동 조절하는 수신단을 만들어라. 버스트 패턴에서는 EWMA가 버스트 안
// 간격(15us)과 유휴(65/140us)를 오가며 예산이 따라가는지, p50·p99·CPU가
// 고정 예산 H20보다 나은지 비교하라. 적응이 '예산 선택'을 자동화할 뿐
// 절벽 자체를 없애지는 못한다는 것을 확인하는 것이 목표다."
//
// 설계: 수신단은 성공한 recv() 호출 사이의 간격(관측 간격)에 EWMA를
// 유지한다. 한 번의 recv가 여러 메시지를 반환하면 그 안의 메시지 간
// 간격은 0이라 EWMA를 붕괴시키므로, EWMA 갱신은 recv 호출당 1회만 한다.
// 예산 = clamp(EWMA − 편도 지연 7us, 0, 100us). 편도 지연 7us는
// W28/W31에서 확인한 스핀 p50 하한(~7us)이다. EWMA 초기값 20us.
// 비교군: F(epoll), E(순수 스핀), H5(고정 5us, 절벽 아래),
// H20(고정 20us), A25(EWMA α=0.25), A05(EWMA α=0.05, 느린 적응).
// 패턴: BURST5(5개 @15us + 140us 유휴), BURST10(10개 @15us + 65us 유휴),
// POISSON(평균 20us). 조건: TCP 루프백, 64B, 송신 S1s(연결마다 1스레드,
// CPU 0/2, 타이머 슬랙 1ns), 지연은 예정 시각부터 측정. 각 셀 3회
// 반복 중앙값, 전체 프로그램 2회 실행.
//
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week32_ewma_budget.cpp -o week32_ewma_budget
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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <ctime>
#include <random>
#include <thread>
#include <vector>

static const int NMSG_PER_CONN = 50000;  // 연결당 메시지 수 (64B x 5만 = 3.2 MiB)
static const int MSGSZ = 64;
static const int64_t SLEEP_AHEAD_NS = 5000;  // 슬립 하이브리드 페이싱 sleep-ahead (W29와 동일)
static const int64_t OWD_NS = 7000;          // 편도 지연 추정치 (W28/W31 스핀 p50 하한 ~7us)
static const int64_t BUDGET_MAX_NS = 100000; // 예산 상한 (유휴 간격이 EWMA를 폭주시키는 것 방지)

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

// 적응형 예산 상태: 관측 간격(성공한 recv 호출 사이의 간격)의 EWMA.
// 갱신은 recv 호출당 1회 — 한 recv가 여러 메시지를 반환해도 간격은
// 1개로 센다. 예산 = clamp(EWMA − 편도 지연, 0, 100us).
struct AdaptState {
    double alpha = 0.25;
    int64_t owd_ns = OWD_NS;
    double ewma_ns = 20000.0;  // 초기값: 명목 간격 20us
    int64_t last_rx_ts = -1;
    std::vector<int64_t> budget_samples;  // 메시지 97개마다 표본 (주기 5/10과 위상 고정 방지)
    std::vector<int64_t> exit_budgets;    // 스핀 만료 직전 예산 (버스트 말미 최솟값)
    long zero_budget = 0;
    void on_recv(int64_t rx_ts) {
        if (last_rx_ts >= 0) {
            int64_t gap = rx_ts - last_rx_ts;
            if (gap < 0) gap = 0;
            ewma_ns = alpha * (double)gap + (1.0 - alpha) * ewma_ns;
        }
        last_rx_ts = rx_ts;
    }
    int64_t budget_ns() const {
        double b = ewma_ns - (double)owd_ns;
        if (b < 0) b = 0;
        if (b > (double)BUDGET_MAX_NS) b = (double)BUDGET_MAX_NS;
        return (int64_t)b;
    }
    void sample(long msg_count) {
        if (msg_count % 97 == 0) {  // 97은 버스트 주기 5/10과 서로소 — 위상을 순환시킨다
            int64_t b = budget_ns();
            budget_samples.push_back(b);
            if (b == 0) zero_budget++;
        }
    }
    void sample_exit() { exit_budgets.push_back(budget_ns()); }
};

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

// 도착 패턴: 0 = BURST5 (5개 @15us + 140us 유휴), 1 = BURST10 (10개 @15us + 50us 유휴),
//            2 = POISSON (평균 20us, 고정 시드).
// sched[i] = 메시지 i의 예정 시각 (t0 기준 절대 시각). tx 스탬프와 페이싱
// 데드라인이 모두 이 값을 쓴다 — 지연은 예정 시각부터 잰다(W27~29와 동일).
static std::vector<int64_t> build_sched(int pattern, int64_t t0, uint64_t seed) {
    std::vector<int64_t> sched(NMSG_PER_CONN);
    if (pattern == 0 || pattern == 1) {
        int per = (pattern == 0) ? 5 : 10;
        // 주기 200us 고정: BURST5 유휴 140us(60us 버스트 뒤), BURST10 유휴 65us(135us 버스트 뒤)
        for (int i = 0; i < NMSG_PER_CONN; i++) {
            int burst = i / per, j = i % per;
            sched[i] = t0 + (int64_t)burst * 200000LL + (int64_t)j * 15000LL;
        }
    } else {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        int64_t t = t0;
        for (int i = 0; i < NMSG_PER_CONN; i++) {
            double u = uni(rng);
            if (u <= 0.0) u = 1e-12;
            if (u >= 1.0) u = 1.0 - 1e-12;
            int64_t gap = (int64_t)(-std::log(u) * 20000.0);
            t += gap;
            sched[i] = t;
        }
    }
    return sched;
}

// 메시지: [0..4) 전역 seq(연결 c는 c*NMSG_PER_CONN+i), [8..16) 송신 시각, 나머지 패턴.
struct RxStats {
    int total = 0;
    uint64_t base_seq = 0;  // 이 스레드가 받는 첫 seq (분리 수신단: c*NMSG_PER_CONN)
    uint64_t sum = 0; int count = 0;
    long wait_calls = 0, recv_calls = 0, events = 0, eagain_calls = 0;
    long recv_64b = 0;
    long spin_msgs = 0, epoll_msgs = 0;  // R_HYB/R_ADAPT: 어느 단계에서 받은 메시지인지
    size_t max_recv = 0;
    std::vector<int64_t> lat;
    std::vector<int64_t> lat_c[2];  // 연결별 지연 (seq / NMSG_PER_CONN)
    int64_t cpu_ns = 0;
    int64_t wall_ns = 0;
    std::vector<int64_t> budget_samples;  // R_ADAPT: 메시지 97개마다 예산 표본
    std::vector<int64_t> exit_budgets;    // R_ADAPT: 스핀 만료 직전 예산 표본
    double ewma_final = -1;
    long zero_budget = 0;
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
                lat_c[seq / (uint32_t)NMSG_PER_CONN].push_back(rx_ts - tx);
                c.len = 0;
            }
        }
    }
    bool ok() const {
        uint64_t expect = base_seq * (uint64_t)total + (uint64_t)total * (uint64_t)(total - 1) / 2;
        return count == total && sum == expect;
    }
};

// 송신: S1s (send 1건/호출 + 타이머 슬랙 1ns). sched[i]가 페이싱
// 데드라인이자 tx 스탬프. lag = send() 반환 시각 - 예정 시각을
// 기록해 송신 측 지체가 수신 지연에 섞였는지 판단한다.
static void sender_fn(int fd, int conn_idx, const std::vector<int64_t>& sched,
                      int64_t* done_ns, int64_t* sender_cpu_ns,
                      long* send_calls, std::vector<int64_t>* lags) {
    static const int sender_cpus[] = {0, 2, 3};  // 수신 CPU 1은 비워 둔다
    pin(sender_cpus[conn_idx % 3]);
    if (prctl(PR_SET_TIMERSLACK, 1) != 0) { perror("prctl TIMERSLACK"); exit(1); }
    int64_t cpu0 = thread_cpu_ns();
    char msg[MSGSZ];
    long n_send = 0;
    lags->reserve(NMSG_PER_CONN);
    for (int i = 0; i < NMSG_PER_CONN; i++) {
        int64_t deadline = sched[i];
        int64_t sleep_until = deadline - SLEEP_AHEAD_NS;
        if (now_ns() < sleep_until) {
            timespec ts;
            ts.tv_sec = sleep_until / 1000000000LL;
            ts.tv_nsec = sleep_until % 1000000000LL;
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        }
        while (now_ns() < deadline) { /* 스핀으로 마무리 */ }
        uint32_t seq = (uint32_t)(conn_idx * NMSG_PER_CONN + i);
        int64_t tx = sched[i];
        memcpy(msg, &seq, 4);
        memcpy(msg + 8, &tx, 8);
        for (int b = 16; b < MSGSZ; b++) msg[b] = (char)((seq + b) & 0xff);
        size_t off = 0;
        while (off < MSGSZ) {
            ssize_t r = send(fd, msg + off, MSGSZ - off, 0);
            if (r <= 0) { printf("  [sender c=%d] send fail i=%d r=%zd errno=%d\n", conn_idx, i, r, errno); exit(1); }
            off += (size_t)r;
            n_send++;
        }
        lags->push_back(now_ns() - deadline);
    }
    *done_ns = now_ns();
    *sender_cpu_ns = thread_cpu_ns() - cpu0;
    *send_calls = n_send;
}

// 수신 모드: 0 = R_EPOLL (LT, 이벤트당 recv 1회, W28 F)
//            2 = R_SPIN  (epoll 없이 논블로킹 recv 스핀, W28 E)
//            3 = R_HYB   (마지막 데이터 후 spin_budget_ns 스핀 → epoll_wait 폴백, W29)
//            4 = R_ADAPT (R_HYB + 예산을 EWMA에서 자동 계산, alpha로 조절)
static void receiver_fn(const std::vector<int>& fds, int64_t t0, int rx_mode,
                        int64_t spin_budget_ns, double alpha, RxStats* st, int pin_cpu) {
    pin(pin_cpu);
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
    } else if (rx_mode == 3 || rx_mode == 4) {
        bool adaptive = (rx_mode == 4);
        AdaptState ad;
        ad.alpha = alpha;
        ad.owd_ns = OWD_NS;
        auto budget_now = [&]() -> int64_t {
            return adaptive ? ad.budget_ns() : spin_budget_ns;
        };
        for (int fd : fds) {
            int fl = fcntl(fd, F_GETFL, 0);
            fcntl(fd, F_SETFL, fl | O_NONBLOCK);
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
            // 스핀 단계
            int64_t budget_end = now_ns() + budget_now();
            while (st->count < st->total && now_ns() < budget_end) {
                for (int idx = 0; idx < n && st->count < st->total; idx++) {
                    ssize_t r = recv(fds[idx], buf.data(), buf.size(), 0);
                    if (r > 0) {
                        int64_t rx = now_ns();
                        st->recv_calls++;
                        if (r == MSGSZ) st->recv_64b++;
                        st->max_recv = std::max(st->max_recv, (size_t)r);
                        int before = st->count;
                        st->feed(idx, buf.data(), (size_t)r, rx);
                        st->spin_msgs += st->count - before;
                        if (adaptive) {
                            ad.on_recv(rx);
                            ad.sample(st->count);
                        }
                        budget_end = now_ns() + budget_now();  // 예산 리셋
                    } else if (r == 0) {
                        printf("  [receiver] EOF idx=%d\n", idx); exit(1);
                    } else {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) { st->eagain_calls++; continue; }
                        if (errno == EINTR) continue;
                        printf("  [receiver] r=%zd errno=%d\n", r, errno); exit(1);
                    }
                }
            }
            if (st->count >= st->total) break;
            // 블로킹 단계 (스핀 만료로 떨어질 때의 예산을 기록)
            if (adaptive) ad.sample_exit();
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
                    int before = st->count;
                    st->feed(idx, buf.data(), (size_t)r, rx);
                    st->epoll_msgs += st->count - before;
                    if (adaptive) {
                        ad.on_recv(rx);  // 유휴 간격(버스트 경계) 갱신 — 가장 중요한 표본
                        ad.sample(st->count);
                    }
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
        if (adaptive) {
            st->budget_samples = ad.budget_samples;
            st->exit_budgets = ad.exit_budgets;
            st->ewma_final = ad.ewma_ns;
            st->zero_budget = ad.zero_budget;
        }
    } else {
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
    double lag_p50, lag_p99, lag_max;
    double lat_p50_c0, lat_p50_c1, lag_p50_c0, lag_p50_c1;  // 연결별 p50 (-1이면 없음)
    long waits, recvs, recv64, events, eagain;
    long spin_msgs, epoll_msgs;
    size_t max_recv;
    double achieved_mps, achieved_rx_mps;
    int64_t sender_done_max_ns;
    long send_calls;
    double budget_p10, budget_p50, budget_p90, ewma_final;  // R_ADAPT 전용 (-1이면 없음)
    double exit_p10, exit_p50, exit_p90;                    // R_ADAPT 스핀 만료 시 예산
    long zero_budget;
};

static Result run_once(int nconns, int pattern, int rx_mode,
                       int64_t spin_budget_ns, double alpha, int rep,
                       int64_t offset_ns, bool split) {
    int total = nconns * NMSG_PER_CONN;
    ConnSet cs = make_conns(nconns);
    int64_t t0 = now_ns();
    RxStats st;
    st.total = total;
    st.lat.reserve((size_t)total);
    std::vector<RxStats> split_st;
    std::vector<std::thread> rxs;
    if (split) {
        // 연결마다 수신 스레드 1개: CPU 1 / CPU 3 (송신 CPU 0/2와 겹치지 않음)
        static const int rx_cpus[] = {1, 3};
        split_st.resize(nconns);
        for (int c = 0; c < nconns; c++) {
            split_st[c].total = NMSG_PER_CONN;
            split_st[c].base_seq = (uint64_t)c * (uint64_t)NMSG_PER_CONN;
            split_st[c].lat.reserve((size_t)NMSG_PER_CONN);
            rxs.emplace_back(receiver_fn, std::vector<int>{cs.srv[c]}, t0,
                             rx_mode, spin_budget_ns, alpha, &split_st[c], rx_cpus[c % 2]);
        }
    } else {
        rxs.emplace_back(receiver_fn, cs.srv, t0, rx_mode, spin_budget_ns, alpha, &st, 1);
    }
    while (now_ns() - t0 < 2000000) { /* 2ms 대기: t0 기준은 유지 */ }
    t0 = now_ns();
    // 송신 스케줄: 연결마다 같은 패턴, 포아송은 rep별 시드(모드 간 동일 패턴).
    // 오프셋: 연결 c의 스케줄 전체를 c*offset_ns만큼 뒤로 민다.
    std::vector<std::vector<int64_t>> scheds;
    for (int c = 0; c < nconns; c++)
        scheds.push_back(build_sched(pattern, t0 + (int64_t)c * offset_ns, 0xC0FFEEULL + (uint64_t)rep * 7919ULL + (uint64_t)c));
    std::vector<int64_t> done_ns(nconns, 0), sender_cpu(nconns, 0);
    std::vector<long> sc(nconns, 0);
    std::vector<std::vector<int64_t>> lags(nconns);
    std::vector<std::thread> txs;
    for (int c = 0; c < nconns; c++)
        txs.emplace_back(sender_fn, cs.cli[c], c, std::cref(scheds[c]), &done_ns[c], &sender_cpu[c], &sc[c], &lags[c]);
    for (auto& t : txs) t.join();
    for (auto& t : rxs) t.join();
    if (split) {
        // 분리 수신단 통계를 하나로 합친다 (체크섬은 스레드별로 이미 검증됨).
        st.total = total;
        st.base_seq = 0;
        for (int c = 0; c < nconns; c++) {
            st.sum += split_st[c].sum;
            st.count += split_st[c].count;
            st.lat.insert(st.lat.end(), split_st[c].lat.begin(), split_st[c].lat.end());
            st.lat_c[c].insert(st.lat_c[c].end(), split_st[c].lat_c[c].begin(), split_st[c].lat_c[c].end());
            st.wait_calls += split_st[c].wait_calls;
            st.recv_calls += split_st[c].recv_calls;
            st.events += split_st[c].events;
            st.eagain_calls += split_st[c].eagain_calls;
            st.recv_64b += split_st[c].recv_64b;
            st.spin_msgs += split_st[c].spin_msgs;
            st.epoll_msgs += split_st[c].epoll_msgs;
            st.max_recv = std::max(st.max_recv, split_st[c].max_recv);
            st.cpu_ns += split_st[c].cpu_ns;
            st.wall_ns = std::max(st.wall_ns, split_st[c].wall_ns);
            st.budget_samples.insert(st.budget_samples.end(),
                                     split_st[c].budget_samples.begin(), split_st[c].budget_samples.end());
            st.exit_budgets.insert(st.exit_budgets.end(),
                                   split_st[c].exit_budgets.begin(), split_st[c].exit_budgets.end());
            st.zero_budget += split_st[c].zero_budget;
        }
        if (!st.ok()) { printf("  [receiver] MERGED CHECKSUM FAIL count=%d sum=%llu\n", st.count, (unsigned long long)st.sum); exit(1); }
    }
    for (int fd : cs.cli) close(fd);
    for (int fd : cs.srv) close(fd);
    Result r{};
    r.makespan_ns = (double)st.wall_ns - 2000000.0;
    r.busy_ns = (double)st.cpu_ns / total;
    int64_t tx_cpu_sum = 0, done_max = 0;
    long ssum = 0;
    std::vector<int64_t> all_lags;
    for (int c = 0; c < nconns; c++) {
        tx_cpu_sum += sender_cpu[c];
        done_max = std::max(done_max, done_ns[c]);
        ssum += sc[c];
        all_lags.insert(all_lags.end(), lags[c].begin(), lags[c].end());
    }
    r.sender_busy_ns = (double)tx_cpu_sum / total;
    r.sender_done_max_ns = done_max - t0;
    r.send_calls = ssum;
    r.waits = st.wait_calls; r.recvs = st.recv_calls; r.recv64 = st.recv_64b;
    r.events = st.events; r.eagain = st.eagain_calls; r.max_recv = st.max_recv;
    r.spin_msgs = st.spin_msgs; r.epoll_msgs = st.epoll_msgs;
    r.achieved_mps = total / ((double)(done_max - t0) / 1e9);       // 송신 완료 기준
    r.achieved_rx_mps = total / (r.makespan_ns / 1e9);              // 수신 완료 기준
    int64_t s = 0; for (auto v : st.lat) s += v;
    r.lat_mean = (double)s / (double)st.lat.size();
    r.lat_p50 = (double)pct(st.lat, 0.50);
    r.lat_p99 = (double)pct(st.lat, 0.99);
    r.lat_max = (double)pct(st.lat, 1.0);
    r.lag_p50 = (double)pct(all_lags, 0.50);
    r.lag_p99 = (double)pct(all_lags, 0.99);
    r.lag_max = (double)pct(all_lags, 1.0);
    r.lat_p50_c0 = st.lat_c[0].empty() ? -1 : (double)pct(st.lat_c[0], 0.50);
    r.lat_p50_c1 = st.lat_c[1].empty() ? -1 : (double)pct(st.lat_c[1], 0.50);
    r.lag_p50_c0 = lags.size() > 0 ? (double)pct(lags[0], 0.50) : -1;
    r.lag_p50_c1 = lags.size() > 1 ? (double)pct(lags[1], 0.50) : -1;
    r.budget_p10 = r.budget_p50 = r.budget_p90 = r.ewma_final = -1;
    r.exit_p10 = r.exit_p50 = r.exit_p90 = -1;
    r.zero_budget = 0;
    if (rx_mode == 4) {
        std::vector<int64_t> bs = st.budget_samples;
        r.budget_p10 = (double)pct(bs, 0.10);
        r.budget_p50 = (double)pct(bs, 0.50);
        r.budget_p90 = (double)pct(bs, 0.90);
        std::vector<int64_t> eb = st.exit_budgets;
        r.exit_p10 = (double)pct(eb, 0.10);
        r.exit_p50 = (double)pct(eb, 0.50);
        r.exit_p90 = (double)pct(eb, 0.90);
        r.ewma_final = st.ewma_final;
        r.zero_budget = st.zero_budget;
    }
    return r;
}

struct Cell { const char* name; int nconns; int pattern; int rx_mode; int64_t spin_budget_ns; double alpha; int64_t offset_ns; bool split; };

static void run_cell(const Cell& c) {
    Result rs[3];
    for (int i = 0; i < 3; i++) rs[i] = run_once(c.nconns, c.pattern, c.rx_mode, c.spin_budget_ns, c.alpha, i, c.offset_ns, c.split);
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
    double spin_frac = median3(
        rs[0].spin_msgs / (double)(rs[0].spin_msgs + rs[0].epoll_msgs + 1),
        rs[1].spin_msgs / (double)(rs[1].spin_msgs + rs[1].epoll_msgs + 1),
        rs[2].spin_msgs / (double)(rs[2].spin_msgs + rs[2].epoll_msgs + 1));
    printf("%s\n", c.name);
    printf("  makespan %.1f ns/msg (%.1f ms total) | rx busy %.1f ns/msg | tx busy %.1f ns/msg\n",
           mk / total, mk / 1e6, bs, sbs);
    printf("  tx busy per rep %.0f %.0f %.0f ns/msg | rx busy per rep %.0f %.0f %.0f ns/msg\n",
           rs[0].sender_busy_ns, rs[1].sender_busy_ns, rs[2].sender_busy_ns,
           rs[0].busy_ns, rs[1].busy_ns, rs[2].busy_ns);
    printf("  latency mean %.0f p50 %.0f %.0f %.0f (median %.0f) p99 %.0f %.0f %.0f (median %.0f) max %.0f ns\n",
           mn, rs[0].lat_p50, rs[1].lat_p50, rs[2].lat_p50, p50,
           rs[0].lat_p99, rs[1].lat_p99, rs[2].lat_p99, p99, mx);
    printf("  sender lag p50 %.0f %.0f %.0f ns | p99 %.0f %.0f %.0f ns\n",
           rs[0].lag_p50, rs[1].lag_p50, rs[2].lag_p50,
           rs[0].lag_p99, rs[1].lag_p99, rs[2].lag_p99);
    printf("  per-conn latency p50 c0 %.0f %.0f %.0f | c1 %.0f %.0f %.0f ns | per-conn sender lag p50 c0 %.0f %.0f %.0f | c1 %.0f %.0f %.0f ns\n",
           rs[0].lat_p50_c0, rs[1].lat_p50_c0, rs[2].lat_p50_c0,
           rs[0].lat_p50_c1, rs[1].lat_p50_c1, rs[2].lat_p50_c1,
           rs[0].lag_p50_c0, rs[1].lag_p50_c0, rs[2].lag_p50_c0,
           rs[0].lag_p50_c1, rs[1].lag_p50_c1, rs[2].lag_p50_c1);
    printf("  epoll_wait %ld %ld %ld (median %ld) | events %ld | recv %ld | 64B-only recv %ld %ld %ld | max recv %ld B | EAGAIN %ld\n",
           rs[0].waits, rs[1].waits, rs[2].waits, waits,
           evts, recvs,
           rs[0].recv64, rs[1].recv64, rs[2].recv64,
           rs[0].max_recv, eag);
    if (c.rx_mode == 3 || c.rx_mode == 4)
        printf("  spin-phase msgs %ld %ld %ld | epoll-phase msgs %ld %ld %ld | spin fraction (median) %.3f\n",
               rs[0].spin_msgs, rs[1].spin_msgs, rs[2].spin_msgs,
               rs[0].epoll_msgs, rs[1].epoll_msgs, rs[2].epoll_msgs, spin_frac);
    if (c.rx_mode == 4)
        printf("  budget p10/p50/p90 %.0f/%.0f/%.0f ns (rep p50: %.0f/%.0f/%.0f) | exit-budget p10/p50/p90 %.0f/%.0f/%.0f ns | EWMA final %.0f %.0f %.0f ns | zero-budget samples %ld %ld %ld\n",
               median3(rs[0].budget_p10, rs[1].budget_p10, rs[2].budget_p10),
               median3(rs[0].budget_p50, rs[1].budget_p50, rs[2].budget_p50),
               median3(rs[0].budget_p90, rs[1].budget_p90, rs[2].budget_p90),
               rs[0].budget_p50, rs[1].budget_p50, rs[2].budget_p50,
               median3(rs[0].exit_p10, rs[1].exit_p10, rs[2].exit_p10),
               median3(rs[0].exit_p50, rs[1].exit_p50, rs[2].exit_p50),
               median3(rs[0].exit_p90, rs[1].exit_p90, rs[2].exit_p90),
               rs[0].ewma_final, rs[1].ewma_final, rs[2].ewma_final,
               rs[0].zero_budget, rs[1].zero_budget, rs[2].zero_budget);
    printf("  send() calls %ld (median)\n", sc);
    printf("  achieved send rate %.0f %.0f %.0f msg/s (median %.0f) | achieved rx rate %.0f msg/s\n",
           rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps, ach, achrx);
}

int main() {
    printf("Week 32 EWMA adaptive spin budget: 64B, TCP loopback, TCP_NODELAY\n");
    printf("sender S1s 1 thread/conn (cpu 0/2) / receiver cpu1; sleep-hybrid pacing (5us sleep-ahead); timerslack 1ns; 3 reps median per cell\n");
    printf("latency measured from message SCHEDULED time; sender lag (send-return minus schedule) reported separately\n");
    printf("adaptive budget = clamp(EWMA(recv-call gaps) - 7us one-way, 0, 100us); EWMA init 20us\n");
    printf("\n########## Part A: BURST5 (5x15us + 140us idle), conn 1 ##########\n");
    run_cell({"F    burst5 + R_EPOLL, conn 1", 1, 0, 0, 0, 0.0, 0, false});
    run_cell({"E    burst5 + R_SPIN, conn 1", 1, 0, 2, 0, 0.0, 0, false});
    run_cell({"H5   burst5 + R_HYB 5us, conn 1", 1, 0, 3, 5000, 0.0, 0, false});
    run_cell({"H20  burst5 + R_HYB 20us, conn 1", 1, 0, 3, 20000, 0.0, 0, false});
    run_cell({"A25  burst5 + R_ADAPT alpha=0.25, conn 1", 1, 0, 4, 0, 0.25, 0, false});
    run_cell({"A05  burst5 + R_ADAPT alpha=0.05, conn 1", 1, 0, 4, 0, 0.05, 0, false});
    printf("\n########## Part B: BURST10 (10x15us + 65us idle), conn 1 ##########\n");
    run_cell({"F10  burst10 + R_EPOLL, conn 1", 1, 1, 0, 0, 0.0, 0, false});
    run_cell({"E10  burst10 + R_SPIN, conn 1", 1, 1, 2, 0, 0.0, 0, false});
    run_cell({"H510 burst10 + R_HYB 5us, conn 1", 1, 1, 3, 5000, 0.0, 0, false});
    run_cell({"H2010 burst10 + R_HYB 20us, conn 1", 1, 1, 3, 20000, 0.0, 0, false});
    run_cell({"A2510 burst10 + R_ADAPT alpha=0.25, conn 1", 1, 1, 4, 0, 0.25, 0, false});
    run_cell({"A0510 burst10 + R_ADAPT alpha=0.05, conn 1", 1, 1, 4, 0, 0.05, 0, false});
    printf("\n########## Part C: POISSON (mean 20us), conn 1 ##########\n");
    run_cell({"FP   poisson + R_EPOLL, conn 1", 1, 2, 0, 0, 0.0, 0, false});
    run_cell({"EP   poisson + R_SPIN, conn 1", 1, 2, 2, 0, 0.0, 0, false});
    run_cell({"H5P  poisson + R_HYB 5us, conn 1", 1, 2, 3, 5000, 0.0, 0, false});
    run_cell({"H20P poisson + R_HYB 20us, conn 1", 1, 2, 3, 20000, 0.0, 0, false});
    run_cell({"A25P poisson + R_ADAPT alpha=0.25, conn 1", 1, 2, 4, 0, 0.25, 0, false});
    run_cell({"A05P poisson + R_ADAPT alpha=0.05, conn 1", 1, 2, 4, 0, 0.05, 0, false});
    printf("\n########## Part D: BURST5, conn 2 (W30/W31 continuity check) ##########\n");
    run_cell({"H202   burst5 + R_HYB 20us, conn 2", 2, 0, 3, 20000, 0.0, 0, false});
    run_cell({"A252   burst5 + R_ADAPT alpha=0.25, conn 2", 2, 0, 4, 0, 0.25, 0, false});
    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
