// Week 31. 연결 2개 하이브리드 이득 소멸 분리 실험 — W30 과제 1의 답
// W30 §10 과제 1: "Part C의 H202는 스핀 비중 0.57로 H20과 같은데
// p50 이득이 −2.4/−0.1us에 그쳤다. 가설은 (a) 두 연결의 버스트가
// 동시에 도착해 라운드로빈 폴링이 스핀 창을 쪼갠다, (b) 스케줄을
// 어긋나게(연결 1개는 100us 오프셋) 하면 이득이 돌아온다, (c)
// 수신단을 연결마다 분리하면(스레드 2개) 이득이 돌아온다. (b)부터
// 재라 — 스케줄 오프셋만으로 이득이 돌아오면 (a)가 맞고, 안 돌아오면
// 수신단 구조 문제이다."
//
// 조건: W30과 동일 — TCP 루프백, 64B 메시지, BURST5 패턴(5개 @15us +
// 140us 유휴, 주기 200us, 연결당 25k msg/s), 송신 S1s(연결마다 1스레드
// CPU 0/2, 타이머 슬랙 1ns), 지연은 예정 시각부터 측정. 각 셀 3회
// 반복 중앙값, 전체 프로그램 2회 실행.
// 오프셋: 연결 c의 스케줄 전체를 c*100us만큼 뒤로 민다. 주기 200us의
// 절반이라 연결 0의 버스트(0~60us)와 연결 1의 버스트(100~160us)가
// 겹치지 않고 번갈아 도착한다.
// 분리 수신단: 연결마다 수신 스레드 1개(CPU 1 / CPU 3), 각자 자기
// 연결만 epoll/하이브리드 수신. 송신 스레드는 CPU 0/2를 쓰므로
// 겹치지 않는다. 순수 스핀 분리 셀은 제외한다 — 스핀 스레드 2개가
// 코어 2개를 상시 점유해 쿼터(1.5코어)를 초과하기 때문이다.
//
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week31_conn2_offset.cpp -o week31_conn2_offset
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
    long spin_msgs = 0, epoll_msgs = 0;  // R_HYB: 어느 단계에서 받은 메시지인지
    size_t max_recv = 0;
    std::vector<int64_t> lat;
    std::vector<int64_t> lat_c[2];  // 연결별 지연 (seq / NMSG_PER_CONN)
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
static void receiver_fn(const std::vector<int>& fds, int64_t t0, int rx_mode,
                        int64_t spin_budget_ns, RxStats* st, int pin_cpu) {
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
    } else if (rx_mode == 3) {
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
            int64_t budget_end = now_ns() + spin_budget_ns;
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
                        budget_end = now_ns() + spin_budget_ns;  // 예산 리셋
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
            // 블로킹 단계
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
};

static Result run_once(int nconns, int pattern, int rx_mode,
                       int64_t spin_budget_ns, int rep,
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
                             rx_mode, spin_budget_ns, &split_st[c], rx_cpus[c % 2]);
        }
    } else {
        rxs.emplace_back(receiver_fn, cs.srv, t0, rx_mode, spin_budget_ns, &st, 1);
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
    return r;
}

struct Cell { const char* name; int nconns; int pattern; int rx_mode; int64_t spin_budget_ns; int64_t offset_ns; bool split; };

static void run_cell(const Cell& c) {
    Result rs[3];
    for (int i = 0; i < 3; i++) rs[i] = run_once(c.nconns, c.pattern, c.rx_mode, c.spin_budget_ns, i, c.offset_ns, c.split);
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
    if (c.rx_mode == 3)
        printf("  spin-phase msgs %ld %ld %ld | epoll-phase msgs %ld %ld %ld | spin fraction (median) %.3f\n",
               rs[0].spin_msgs, rs[1].spin_msgs, rs[2].spin_msgs,
               rs[0].epoll_msgs, rs[1].epoll_msgs, rs[2].epoll_msgs, spin_frac);
    printf("  send() calls %ld (median)\n", sc);
    printf("  achieved send rate %.0f %.0f %.0f msg/s (median %.0f) | achieved rx rate %.0f msg/s\n",
           rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps, ach, achrx);
}

int main() {
    printf("Week 31 conn2 offset/split: 64B, TCP loopback, TCP_NODELAY, BURST5 5x15us+140us idle\n");
    printf("sender 1 thread/conn (cpu 0/2) / receiver cpu1 (split: cpu1/cpu3); sleep-hybrid pacing (5us sleep-ahead); timerslack 1ns; 3 reps median per cell\n");
    printf("latency measured from message SCHEDULED time; sender lag (send-return minus schedule) reported separately\n");
    printf("\n########## Part A: BURST5, conn 2, single receiver (W30 Part C reproduction + offset) ##########\n");
    run_cell({"F2      burst5 + R_EPOLL, conn 2, off 0 (W30 repro)", 2, 0, 0, 0, 0, false});
    run_cell({"E2      burst5 + R_SPIN, conn 2, off 0 (W30 repro)", 2, 0, 2, 0, 0, false});
    run_cell({"H202    burst5 + R_HYB 20us, conn 2, off 0 (W30 repro)", 2, 0, 3, 20000, 0, false});
    run_cell({"F2off   burst5 + R_EPOLL, conn 2, off 100us", 2, 0, 0, 0, 100000, false});
    run_cell({"E2off   burst5 + R_SPIN, conn 2, off 100us", 2, 0, 2, 0, 100000, false});
    run_cell({"H202off burst5 + R_HYB 20us, conn 2, off 100us", 2, 0, 3, 20000, 100000, false});
    printf("\n########## Part B: BURST5, conn 2, split receiver (1 thread/conn, cpu1/cpu3) ##########\n");
    run_cell({"F2split burst5 + R_EPOLL, conn 2, split, off 0", 2, 0, 0, 0, 0, true});
    run_cell({"H202split burst5 + R_HYB 20us, conn 2, split, off 0", 2, 0, 3, 20000, 0, true});
    run_cell({"F2split-off burst5 + R_EPOLL, conn 2, split, off 100us", 2, 0, 0, 0, 100000, true});
    run_cell({"H202split-off burst5 + R_HYB 20us, conn 2, split, off 100us", 2, 0, 3, 20000, 100000, true});
    printf("\n########## Part C: BURST5, conn 1 reference (today's 1-conn gain) ##########\n");
    run_cell({"F    burst5 + R_EPOLL, conn 1", 1, 0, 0, 0, 0, false});
    run_cell({"E    burst5 + R_SPIN, conn 1", 1, 0, 2, 0, 0, false});
    run_cell({"H20  burst5 + R_HYB 20us, conn 1", 1, 0, 3, 20000, 0, false});
    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
