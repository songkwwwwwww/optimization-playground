// Week 34. 유휴 간격 제외 분위수 — W33 과제 1의 답
// "스핀 만료로 epoll에 떨어진 뒤 돌아온 첫 간격(버스트 경계)을 윈도우에서
// 제외하고, 버스트 안 간격만으로 p90을 유지하는 수신단을 만들어라.
// BURST5에서 예산이 100us에서 ~8us(15−7)로 떨어지는지, p50·스핀 비중·CPU가
// H20과 어떻게 달라지는지 측정하라. W33의 '같은 지연, 2배 CPU' 문제를
// 직접 고치는 설계다."
//
// 설계: 수신단은 성공한 recv() 호출 사이의 간격(관측 간격)을 유지한다
// (W32/W33과 동일한 정의, recv 호출당 1회 갱신). 스핀 예산이 만료되어
// epoll_wait으로 떨어진 뒤, 그 웨이트가 깨어나서 받은 첫 메시지의 간격은
// 버스트 경계(유휴 간격)다 — 이 간격은 분위수 윈도우에서 제외한다.
// 경계 간격은 따로 모아 p50을 보고, 제외된 간격이 실제로 유휴 간격
// (BURST5 ~140us, BURST10 ~65us)인지 검증한다.
// 예산 = clamp(분위수 − 편도 지연 7us, 0, 100us).
// 비교군: F(epoll), E(순수 스핀), H20(고정 20us), A25(EWMA α=0.25, W32),
// A25x(EWMA + 경계 제외), Q90/Q95(W33, 경계 포함), Q90x/Q95x(경계 제외).
// 수정 가설(런 1 붕괴 확인 후 추가): A25x0/Q90x0은 경계 제외 + 편도 지연
// 차감 제거(예산 = EWMA/분위수 그대로). Part G는 고정 예산 캐치 곡선
// (BURST5, 예산 0/5/10/13/15/17/20/25us) — 잡는 조건이 예산인지
// 예산+편도 지연인지 직접 잰다.
// 패턴: BURST5(5개 @15us + 140us 유휴), BURST10(10개 @15us + 65us 유휴),
// POISSON(평균 20us), SWITCH(전반 BURST5 + 후반 POISSON — 반응 속도 측정).
// 조건: TCP 루프백, 64B, 송신 S1s(연결마다 1스레드, CPU 0/2, 타이머 슬랙
// 1ns), 지연은 예정 시각부터 측정. 각 셀 3회 반복 중앙값, 전체 프로그램
// 2회 실행.
//
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week34_idle_excluded_quantile.cpp -o week34_idle_excluded_quantile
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
static const int64_t BUDGET_MAX_NS = 100000; // 예산 상한 (유휴 간격이 분위수를 폭주시키는 것 방지)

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

// 적응형 예산 상태 (W32와 동일): 관측 간격의 EWMA.
// 예산 = clamp(EWMA − 편도 지연, 0, 100us).
// exclude_boundary가 참이면, 스핀 만료 뒤 epoll 웨이트에서 돌아온 첫
// 메시지와의 간격(버스트 경계 간격)은 EWMA 갱신에서 제외한다. 제외된
// 간격은 excluded_gaps에 따로 모아 검증한다.
struct AdaptState {
    double alpha = 0.25;
    int64_t owd_ns = OWD_NS;
    double ewma_ns = 20000.0;  // 초기값: 명목 간격 20us
    int64_t last_rx_ts = -1;
    bool exclude_boundary = false;
    std::vector<int64_t> excluded_gaps;  // 경계 간격 (검증용)
    std::vector<int64_t> budget_samples;  // 메시지 sample_every개마다 표본
    std::vector<int64_t> budget_sample_idx;
    std::vector<int64_t> exit_budgets;    // 스핀 만료 직전 예산 (버스트 말미 최솟값)
    long zero_budget = 0;
    void on_recv(int64_t rx_ts, bool is_boundary = false) {
        if (last_rx_ts >= 0) {
            int64_t gap = rx_ts - last_rx_ts;
            if (gap < 0) gap = 0;
            if (is_boundary && exclude_boundary) {
                excluded_gaps.push_back(gap);
            } else {
                ewma_ns = alpha * (double)gap + (1.0 - alpha) * ewma_ns;
            }
        }
        last_rx_ts = rx_ts;
    }
    int64_t budget_ns() const {
        double b = ewma_ns - (double)owd_ns;
        if (b < 0) b = 0;
        if (b > (double)BUDGET_MAX_NS) b = (double)BUDGET_MAX_NS;
        return (int64_t)b;
    }
    void sample(long msg_count, int every) {
        if (msg_count % every == 0) {
            int64_t b = budget_ns();
            budget_samples.push_back(b);
            budget_sample_idx.push_back(msg_count);
            if (b == 0) zero_budget++;
        }
    }
    void sample_exit() { exit_budgets.push_back(budget_ns()); }
};

// 분위수 예산 상태: 최근 win개 관측 간격의 링 버퍼. refresh개 간격마다
// 분위수를 다시 계산한다 (nth_element, 또는 sort_each이면 std::sort).
// 링은 분위수용 다중집합이라 nth_element가 순서를 바꿔도 무방하지만,
// FIFO 의미를 깨끗하게 유지하려고 복사본에 nth_element/sort를 적용한다.
// exclude_boundary가 참이면 경계 간격(스핀 만료 뒤 epoll에서 돌아온 첫
// 간격)은 링에 넣지 않고 excluded_gaps에 따로 모은다.
// 예산 = clamp(분위수 − 편도 지연, 0, 100us).
struct QuantState {
    int win = 1000;
    int refresh = 100;
    bool sort_each = false;
    double q = 0.90;
    int64_t owd_ns = OWD_NS;
    bool exclude_boundary = false;
    std::vector<int64_t> excluded_gaps;  // 경계 간격 (검증용)
    std::vector<int64_t> ring;
    std::vector<int64_t> scratch;
    int head = 0, count = 0;
    int64_t last_rx_ts = -1;
    int64_t cached_q = 20000;  // 초기값: 명목 간격 20us
    long updates_since_refresh = 0;
    long refresh_calls = 0;
    std::vector<int64_t> budget_samples;
    std::vector<int64_t> budget_sample_idx;
    std::vector<int64_t> exit_budgets;
    long zero_budget = 0;
    void init(int w, int r, bool s, double qq) {
        win = w; refresh = r; sort_each = s; q = qq;
        ring.assign((size_t)win, 0); scratch.resize((size_t)win);
    }
    void on_recv(int64_t rx_ts, bool is_boundary = false) {
        if (last_rx_ts >= 0) {
            int64_t gap = rx_ts - last_rx_ts;
            if (gap < 0) gap = 0;
            if (is_boundary && exclude_boundary) {
                excluded_gaps.push_back(gap);
                last_rx_ts = rx_ts;
                return;
            }
            ring[(size_t)head] = gap;
            head = (head + 1) % win;
            if (count < win) count++;
            if (++updates_since_refresh >= refresh) {
                updates_since_refresh = 0;
                refresh_calls++;
                if (count >= 10) {
                    std::copy(ring.begin(), ring.begin() + count, scratch.begin());
                    size_t idx = (size_t)(q * (double)(count - 1));
                    if (sort_each) std::sort(scratch.begin(), scratch.begin() + count);
                    else std::nth_element(scratch.begin(), scratch.begin() + (long)idx, scratch.begin() + count);
                    cached_q = scratch[idx];
                }
            }
        }
        last_rx_ts = rx_ts;
    }
    int64_t budget_ns() const {
        double b = (double)cached_q - (double)owd_ns;
        if (b < 0) b = 0;
        if (b > (double)BUDGET_MAX_NS) b = (double)BUDGET_MAX_NS;
        return (int64_t)b;
    }
    void sample(long msg_count, int every) {
        if (msg_count % every == 0) {
            int64_t b = budget_ns();
            budget_samples.push_back(b);
            budget_sample_idx.push_back(msg_count);
            if (b == 0) zero_budget++;
        }
    }
    void sample_exit() { exit_budgets.push_back(budget_ns()); }
};

// 히스토그램 분위수 상태: 1us 빈(0..199us + 200us 초과 오버플로 빈).
// 갱신 O(1), 조회는 누적 스캔 O(201). 4096개 간격마다 모든 빈을 절반으로
// 줄여 오래된 분포를 감쇠시킨다(감쇠가 없으면 전환에 반응하지 않음).
// 예산 = clamp(분위수 빈 하한 − 편도 지연, 0, 100us).
struct HistState {
    static const int NB = 201;  // 빈 0..199 = 0..199us, 빈 200 = 200us 초과
    long bins[NB] = {};
    long total = 0;
    long since_halve = 0;
    double q = 0.90;
    int64_t owd_ns = OWD_NS;
    int64_t last_rx_ts = -1;
    int64_t cached_q = 20000;  // 초기값: 명목 간격 20us
    std::vector<int64_t> budget_samples;
    std::vector<int64_t> budget_sample_idx;
    std::vector<int64_t> exit_budgets;
    long zero_budget = 0;
    void on_recv(int64_t rx_ts) {
        if (last_rx_ts >= 0) {
            int64_t gap = rx_ts - last_rx_ts;
            if (gap < 0) gap = 0;
            int b = (int)(gap / 1000);
            if (b >= NB) b = NB - 1;
            bins[b]++;
            total++;
            if (++since_halve >= 4096) {
                since_halve = 0;
                total = 0;
                for (int i = 0; i < NB; i++) { bins[i] /= 2; total += bins[i]; }
            }
            recompute();
        }
        last_rx_ts = rx_ts;
    }
    void recompute() {
        if (total < 10) return;
        long need = (long)(q * (double)total);
        long acc = 0;
        for (int i = 0; i < NB; i++) {
            acc += bins[i];
            if (acc > need) { cached_q = (int64_t)i * 1000; return; }
        }
        cached_q = (int64_t)(NB - 1) * 1000;
    }
    int64_t budget_ns() const {
        double b = (double)cached_q - (double)owd_ns;
        if (b < 0) b = 0;
        if (b > (double)BUDGET_MAX_NS) b = (double)BUDGET_MAX_NS;
        return (int64_t)b;
    }
    void sample(long msg_count, int every) {
        if (msg_count % every == 0) {
            int64_t b = budget_ns();
            budget_samples.push_back(b);
            budget_sample_idx.push_back(msg_count);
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

// 도착 패턴: 0 = BURST5 (5개 @15us + 140us 유휴), 1 = BURST10 (10개 @15us + 65us 유휴),
//            2 = POISSON (평균 20us, 고정 시드),
//            3 = SWITCH (전반 25,000개 BURST5 + 후반 25,000개 POISSON 평균 20us).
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
    } else if (pattern == 3) {
        int half = NMSG_PER_CONN / 2;
        for (int i = 0; i < half; i++) {
            int burst = i / 5, j = i % 5;
            sched[i] = t0 + (int64_t)burst * 200000LL + (int64_t)j * 15000LL;
        }
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        int64_t t = sched[half - 1];
        for (int i = half; i < NMSG_PER_CONN; i++) {
            double u = uni(rng);
            if (u <= 0.0) u = 1e-12;
            if (u >= 1.0) u = 1.0 - 1e-12;
            int64_t gap = (int64_t)(-std::log(u) * 20000.0);
            t += gap;
            sched[i] = t;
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
    long spin_msgs = 0, epoll_msgs = 0;  // R_HYB/R_ADAPT/R_QUANT/R_HIST: 어느 단계에서 받은 메시지인지
    long spin_msgs_h0 = 0, spin_msgs_h1 = 0;  // 전반/후반 스핀 단계 메시지 (SWITCH용)
    long epoll_msgs_h0 = 0, epoll_msgs_h1 = 0;
    size_t max_recv = 0;
    std::vector<int64_t> lat;
    std::vector<int64_t> lat_c[2];  // 연결별 지연 (seq / NMSG_PER_CONN)
    int64_t cpu_ns = 0;
    int64_t wall_ns = 0;
    std::vector<int64_t> budget_samples;  // 적응/분위수 모드: 메시지 sample_every개마다 예산 표본
    std::vector<int64_t> budget_sample_idx;  // 표본이 찍힌 메시지 번호
    std::vector<int64_t> exit_budgets;    // 스핀 만료 직전 예산 표본
    std::vector<int64_t> excluded_gaps;   // 경계 제외 모드: 제외된 간격 (검증용)
    double ewma_final = -1;
    double q_final = -1;  // R_QUANT/R_HIST: 최종 분위수 추정치
    long zero_budget = 0;
    long refresh_calls = 0;  // R_QUANT: 분위수 재계산 횟수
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
//            4 = R_ADAPT (R_HYB + 예산을 EWMA에서 자동 계산, alpha로 조절, W32)
//            5 = R_QUANT (R_HYB + 예산을 최근 간격의 분위수에서 자동 계산)
//            6 = R_HIST  (R_HYB + 예산을 1us 빈 히스토그램 분위수에서 자동 계산)
//            7 = R_QUANTX (R_QUANT + 경계 간격 제외 — W34)
//            8 = R_ADAPTX (R_ADAPT + 경계 간격 제외 — W34)
//            9 = R_QUANTX0 (R_QUANTX + 편도 지연 차감 제거, 예산 = 분위수 — W34 수정 가설)
//           10 = R_ADAPTX0 (R_ADAPTX + 편도 지연 차감 제거, 예산 = EWMA — W34 수정 가설)
static void receiver_fn(const std::vector<int>& fds, int64_t t0, int rx_mode,
                        int64_t spin_budget_ns, double alpha, RxStats* st, int pin_cpu,
                        int qwin, int qrefresh, bool qsort, double qquant, int sample_every) {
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
    } else if (rx_mode == 3 || rx_mode == 4 || rx_mode == 5 || rx_mode == 6 || rx_mode == 7 || rx_mode == 8 || rx_mode == 9 || rx_mode == 10) {
        bool adaptive = (rx_mode == 4 || rx_mode == 8 || rx_mode == 10);
        bool quant = (rx_mode == 5 || rx_mode == 7 || rx_mode == 9);
        bool hist = (rx_mode == 6);
        // 수정 가설: 스핀은 rx_prev부터 시작하므로 다음 메시지를 잡는 조건은
        // 간격 ≤ 예산이다. 편도 지연은 이미 rx_prev에 들어 있어 차감하면 안
        // 된다. 모드 9/10은 차감을 제거한다 (예산 = 분위수 / EWMA 그대로).
        int64_t owd = (rx_mode == 9 || rx_mode == 10) ? 0 : OWD_NS;
        AdaptState ad;
        ad.alpha = alpha;
        ad.owd_ns = owd;
        ad.exclude_boundary = (rx_mode == 8 || rx_mode == 10);
        QuantState qs;
        qs.init(qwin, qrefresh, qsort, qquant);
        qs.owd_ns = owd;
        qs.exclude_boundary = (rx_mode == 7 || rx_mode == 9);
        HistState hs;
        hs.q = qquant;
        auto budget_now = [&]() -> int64_t {
            if (adaptive) return ad.budget_ns();
            if (quant) return qs.budget_ns();
            if (hist) return hs.budget_ns();
            return spin_budget_ns;
        };
        // is_boundary: 스핀 만료 뒤 epoll_wait에서 깨어나 받은 첫 메시지.
        // 이 간격은 버스트 경계(유휴) 간격이다. 제외 모드에서는 상태 갱신에서
        // 빼고 excluded_gaps에 따로 모은다.
        auto on_recv_all = [&](int64_t rx, bool is_boundary) {
            if (adaptive) { ad.on_recv(rx, is_boundary); ad.sample(st->count, sample_every); }
            if (quant) { qs.on_recv(rx, is_boundary); qs.sample(st->count, sample_every); }
            if (hist) { hs.on_recv(rx); hs.sample(st->count, sample_every); }
        };
        // epoll 웨이트에서 돌아온 뒤 첫 성공 recv까지 참인 플래그.
        // 드레인에서 EAGAIN만 나오면 다음 스핀 단계의 첫 recv까지 이어진다
        // (그 간격도 웨이트를 가로질렀으므로 경계가 맞다).
        bool pending_boundary = false;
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
                        int added = st->count - before;
                        st->spin_msgs += added;
                        if (before < st->total / 2) st->spin_msgs_h0 += added; else st->spin_msgs_h1 += added;
                        on_recv_all(rx, pending_boundary);
                        pending_boundary = false;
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
            if (quant) qs.sample_exit();
            if (hist) hs.sample_exit();
            int nev = epoll_wait(efd, rev, 32, 10000);
            if (nev < 0) { if (errno == EINTR) continue; die("epoll_wait"); }
            if (nev == 0) { printf("  [receiver] timeout count=%d/%d\n", st->count, st->total); exit(1); }
            st->wait_calls++;
            st->events += nev;
            pending_boundary = true;  // 이 웨이트 뒤 첫 성공 recv가 경계 메시지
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
                    int added = st->count - before;
                    st->epoll_msgs += added;
                    if (before < st->total / 2) st->epoll_msgs_h0 += added; else st->epoll_msgs_h1 += added;
                    on_recv_all(rx, pending_boundary);  // 유휴 간격(버스트 경계) 갱신 — 가장 중요한 표본
                    pending_boundary = false;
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
            st->budget_sample_idx = ad.budget_sample_idx;
            st->exit_budgets = ad.exit_budgets;
            st->ewma_final = ad.ewma_ns;
            st->zero_budget = ad.zero_budget;
            st->excluded_gaps = ad.excluded_gaps;
        }
        if (quant) {
            st->budget_samples = qs.budget_samples;
            st->budget_sample_idx = qs.budget_sample_idx;
            st->exit_budgets = qs.exit_budgets;
            st->q_final = (double)qs.cached_q;
            st->zero_budget = qs.zero_budget;
            st->refresh_calls = qs.refresh_calls;
            st->excluded_gaps = qs.excluded_gaps;
        }
        if (hist) {
            st->budget_samples = hs.budget_samples;
            st->budget_sample_idx = hs.budget_sample_idx;
            st->exit_budgets = hs.exit_budgets;
            st->q_final = (double)hs.cached_q;
            st->zero_budget = hs.zero_budget;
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
    double lat_p50_h0, lat_p50_h1;  // SWITCH 전반/후반 p50 (-1이면 없음)
    double spin_frac_h0, spin_frac_h1;  // SWITCH 전반/후반 스핀 비중 (-1이면 없음)
    double budget_win[6];  // SWITCH 예산 p50 (구간: <25k, 25k-25.1k, 25.1k-25.5k, 25.5k-26.5k, 26.5k-30k, 30k-50k)
    long budget_win_n[6];
    long waits, recvs, recv64, events, eagain;
    long spin_msgs, epoll_msgs;
    size_t max_recv;
    double achieved_mps, achieved_rx_mps;
    int64_t sender_done_max_ns;
    long send_calls;
    double budget_p10, budget_p50, budget_p90, ewma_final, q_final;  // 적응/분위수 전용 (-1이면 없음)
    double exit_p10, exit_p50, exit_p90;                    // 스핀 만료 시 예산
    double excluded_p50, excluded_p10, excluded_p90;       // 제외된 경계 간격 분포 (-1이면 없음)
    long excluded_count;
    long zero_budget;
    long refresh_calls;
};

static Result run_once(int nconns, int pattern, int rx_mode,
                       int64_t spin_budget_ns, double alpha, int rep,
                       int64_t offset_ns, bool split,
                       int qwin, int qrefresh, bool qsort, double qquant, int sample_every) {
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
                             rx_mode, spin_budget_ns, alpha, &split_st[c], rx_cpus[c % 2],
                             qwin, qrefresh, qsort, qquant, sample_every);
        }
    } else {
        rxs.emplace_back(receiver_fn, cs.srv, t0, rx_mode, spin_budget_ns, alpha, &st, 1,
                         qwin, qrefresh, qsort, qquant, sample_every);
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
            st.spin_msgs_h0 += split_st[c].spin_msgs_h0;
            st.spin_msgs_h1 += split_st[c].spin_msgs_h1;
            st.epoll_msgs_h0 += split_st[c].epoll_msgs_h0;
            st.epoll_msgs_h1 += split_st[c].epoll_msgs_h1;
            st.max_recv = std::max(st.max_recv, split_st[c].max_recv);
            st.cpu_ns += split_st[c].cpu_ns;
            st.wall_ns = std::max(st.wall_ns, split_st[c].wall_ns);
            st.budget_samples.insert(st.budget_samples.end(),
                                     split_st[c].budget_samples.begin(), split_st[c].budget_samples.end());
            st.budget_sample_idx.insert(st.budget_sample_idx.end(),
                                        split_st[c].budget_sample_idx.begin(), split_st[c].budget_sample_idx.end());
            st.exit_budgets.insert(st.exit_budgets.end(),
                                   split_st[c].exit_budgets.begin(), split_st[c].exit_budgets.end());
            st.excluded_gaps.insert(st.excluded_gaps.end(),
                                    split_st[c].excluded_gaps.begin(), split_st[c].excluded_gaps.end());
            st.zero_budget += split_st[c].zero_budget;
            st.refresh_calls += split_st[c].refresh_calls;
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
    r.lat_p50_h0 = r.lat_p50_h1 = r.spin_frac_h0 = r.spin_frac_h1 = -1;
    for (int w = 0; w < 6; w++) { r.budget_win[w] = -1; r.budget_win_n[w] = 0; }
    if (pattern == 3 && !split) {
        // 주의: pct()는 벡터를 제자리에서 정렬하므로, 이 분할은 반드시
        // 아래 pct(st.lat, ...) 호출보다 먼저 해야 한다. lat는 단일 연결의
        // seq 순서대로 쌓인다 (TCP 순서 보장). (W33 run1/run2 버그 교정:
        // 정렬 뒤에 나누면 h0/h1이 시간적 전반/후반이 아니라 지연 분포의
        // 하위/상위 절반이 된다.)
        std::vector<int64_t> lh0(st.lat.begin(), st.lat.begin() + NMSG_PER_CONN / 2);
        std::vector<int64_t> lh1(st.lat.begin() + NMSG_PER_CONN / 2, st.lat.end());
        r.lat_p50_h0 = (double)pct(lh0, 0.50);
        r.lat_p50_h1 = (double)pct(lh1, 0.50);
        r.spin_frac_h0 = st.spin_msgs_h0 / (double)(st.spin_msgs_h0 + st.epoll_msgs_h0 + 1);
        r.spin_frac_h1 = st.spin_msgs_h1 / (double)(st.spin_msgs_h1 + st.epoll_msgs_h1 + 1);
        static const int64_t edges[7] = {0, 25000, 25100, 25500, 26500, 30000, 50000};
        for (int w = 0; w < 6; w++) {
            std::vector<int64_t> bv;
            for (size_t k = 0; k < st.budget_samples.size(); k++)
                if (st.budget_sample_idx[k] >= edges[w] && st.budget_sample_idx[k] < edges[w + 1])
                    bv.push_back(st.budget_samples[k]);
            r.budget_win_n[w] = (long)bv.size();
            if (!bv.empty()) r.budget_win[w] = (double)pct(bv, 0.50);
        }
    }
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
    r.budget_p10 = r.budget_p50 = r.budget_p90 = r.ewma_final = r.q_final = -1;
    r.exit_p10 = r.exit_p50 = r.exit_p90 = -1;
    r.excluded_p10 = r.excluded_p50 = r.excluded_p90 = -1;
    r.excluded_count = (long)st.excluded_gaps.size();
    r.zero_budget = 0;
    r.refresh_calls = 0;
    if (rx_mode == 4 || rx_mode == 5 || rx_mode == 6 || rx_mode == 7 || rx_mode == 8 || rx_mode == 9 || rx_mode == 10) {
        std::vector<int64_t> bs = st.budget_samples;
        r.budget_p10 = (double)pct(bs, 0.10);
        r.budget_p50 = (double)pct(bs, 0.50);
        r.budget_p90 = (double)pct(bs, 0.90);
        std::vector<int64_t> eb = st.exit_budgets;
        r.exit_p10 = (double)pct(eb, 0.10);
        r.exit_p50 = (double)pct(eb, 0.50);
        r.exit_p90 = (double)pct(eb, 0.90);
        r.ewma_final = st.ewma_final;
        r.q_final = st.q_final;
        r.zero_budget = st.zero_budget;
        r.refresh_calls = st.refresh_calls;
        if (!st.excluded_gaps.empty()) {
            std::vector<int64_t> eg = st.excluded_gaps;
            r.excluded_p10 = (double)pct(eg, 0.10);
            r.excluded_p50 = (double)pct(eg, 0.50);
            r.excluded_p90 = (double)pct(eg, 0.90);
        }
    }
    return r;
}

struct Cell { const char* name; int nconns; int pattern; int rx_mode; int64_t spin_budget_ns; double alpha; int64_t offset_ns; bool split; int qwin; int qrefresh; bool qsort; double qquant; int sample_every; };

static void run_cell(const Cell& c) {
    Result rs[3];
    for (int i = 0; i < 3; i++) rs[i] = run_once(c.nconns, c.pattern, c.rx_mode, c.spin_budget_ns, c.alpha, i, c.offset_ns, c.split, c.qwin, c.qrefresh, c.qsort, c.qquant, c.sample_every);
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
    if (c.rx_mode == 3 || c.rx_mode == 4 || c.rx_mode == 5 || c.rx_mode == 6 || c.rx_mode == 7 || c.rx_mode == 8 || c.rx_mode == 9 || c.rx_mode == 10)
        printf("  spin-phase msgs %ld %ld %ld | epoll-phase msgs %ld %ld %ld | spin fraction (median) %.3f\n",
               rs[0].spin_msgs, rs[1].spin_msgs, rs[2].spin_msgs,
               rs[0].epoll_msgs, rs[1].epoll_msgs, rs[2].epoll_msgs, spin_frac);
    if (c.rx_mode == 4 || c.rx_mode == 5 || c.rx_mode == 6 || c.rx_mode == 7 || c.rx_mode == 8 || c.rx_mode == 9 || c.rx_mode == 10)
        printf("  budget p10/p50/p90 %.0f/%.0f/%.0f ns (rep p50: %.0f/%.0f/%.0f) | exit-budget p10/p50/p90 %.0f/%.0f/%.0f ns | EWMA final %.0f %.0f %.0f ns | q final %.0f %.0f %.0f ns | zero-budget samples %ld %ld %ld | refresh calls %ld %ld %ld\n",
               median3(rs[0].budget_p10, rs[1].budget_p10, rs[2].budget_p10),
               median3(rs[0].budget_p50, rs[1].budget_p50, rs[2].budget_p50),
               median3(rs[0].budget_p90, rs[1].budget_p90, rs[2].budget_p90),
               rs[0].budget_p50, rs[1].budget_p50, rs[2].budget_p50,
               median3(rs[0].exit_p10, rs[1].exit_p10, rs[2].exit_p10),
               median3(rs[0].exit_p50, rs[1].exit_p50, rs[2].exit_p50),
               median3(rs[0].exit_p90, rs[1].exit_p90, rs[2].exit_p90),
               rs[0].ewma_final, rs[1].ewma_final, rs[2].ewma_final,
               rs[0].q_final, rs[1].q_final, rs[2].q_final,
               rs[0].zero_budget, rs[1].zero_budget, rs[2].zero_budget,
               rs[0].refresh_calls, rs[1].refresh_calls, rs[2].refresh_calls);
    if (c.rx_mode == 7 || c.rx_mode == 8 || c.rx_mode == 9 || c.rx_mode == 10)
        printf("  excluded boundary gaps: count %ld %ld %ld | p10/p50/p90 %.0f/%.0f/%.0f ns (median of reps: %.0f/%.0f/%.0f)\n",
               rs[0].excluded_count, rs[1].excluded_count, rs[2].excluded_count,
               median3(rs[0].excluded_p10, rs[1].excluded_p10, rs[2].excluded_p10),
               median3(rs[0].excluded_p50, rs[1].excluded_p50, rs[2].excluded_p50),
               median3(rs[0].excluded_p90, rs[1].excluded_p90, rs[2].excluded_p90),
               rs[0].excluded_p50, rs[1].excluded_p50, rs[2].excluded_p50);
    if (c.pattern == 3)
        printf("  SWITCH halves: latency p50 h0 %.0f %.0f %.0f | h1 %.0f %.0f %.0f ns | spin frac h0 %.3f %.3f %.3f | h1 %.3f %.3f %.3f\n"
               "  budget p50 by window [0,25k) %.0f (n=%ld) | [25k,25.1k) %.0f (n=%ld) | [25.1k,25.5k) %.0f (n=%ld) | [25.5k,26.5k) %.0f (n=%ld) | [26.5k,30k) %.0f (n=%ld) | [30k,50k) %.0f (n=%ld)\n",
               rs[0].lat_p50_h0, rs[1].lat_p50_h0, rs[2].lat_p50_h0,
               rs[0].lat_p50_h1, rs[1].lat_p50_h1, rs[2].lat_p50_h1,
               rs[0].spin_frac_h0, rs[1].spin_frac_h0, rs[2].spin_frac_h0,
               rs[0].spin_frac_h1, rs[1].spin_frac_h1, rs[2].spin_frac_h1,
               rs[0].budget_win[0], rs[0].budget_win_n[0],
               rs[0].budget_win[1], rs[0].budget_win_n[1],
               rs[0].budget_win[2], rs[0].budget_win_n[2],
               rs[0].budget_win[3], rs[0].budget_win_n[3],
               rs[0].budget_win[4], rs[0].budget_win_n[4],
               rs[0].budget_win[5], rs[0].budget_win_n[5]);
    printf("  send() calls %ld (median)\n", sc);
    printf("  achieved send rate %.0f %.0f %.0f msg/s (median %.0f) | achieved rx rate %.0f msg/s\n",
           rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps, ach, achrx);
}

// Part F: 경계 제외의 순수 효과 (네트워크 없이 합성 간격 10만 개).
// BURST5형 간격: 4개 버스트 안 간격(9~17us) + 1개 유휴 간격(140us) 반복.
// 유휴 간격은 경계 플래그와 함께 먹인다. 각 구조 3회 반복 중앙값,
// ns/간격 + 최종 분위수/EWMA + 예산 합(체크섬 — 최적화 방지 겸 예산 수준 비교).
static double micro_one(int variant, const std::vector<int64_t>& gaps,
                        const std::vector<char>& boundary, uint64_t* cksum,
                        double* final_q) {
    int64_t cpu0 = thread_cpu_ns();
    uint64_t sum = 0;
    double fq = -1;
    if (variant == 0) {  // EWMA α=0.25 (경계 포함)
        AdaptState ad; ad.alpha = 0.25;
        int64_t last = 0;
        for (size_t i = 0; i < gaps.size(); i++) {
            int64_t rx = last + gaps[i]; last = rx;
            ad.on_recv(rx, false);
            sum += (uint64_t)ad.budget_ns();
        }
        fq = ad.ewma_ns;
    } else if (variant == 1) {  // EWMA α=0.25 + 경계 제외
        AdaptState ad; ad.alpha = 0.25; ad.exclude_boundary = true;
        int64_t last = 0;
        for (size_t i = 0; i < gaps.size(); i++) {
            int64_t rx = last + gaps[i]; last = rx;
            ad.on_recv(rx, boundary[i] != 0);
            sum += (uint64_t)ad.budget_ns();
        }
        fq = ad.ewma_ns;
    } else if (variant == 2) {  // Quant w1000 r100 q0.90 (경계 포함)
        QuantState qs; qs.init(1000, 100, false, 0.90);
        int64_t last = 0;
        for (size_t i = 0; i < gaps.size(); i++) {
            int64_t rx = last + gaps[i]; last = rx;
            qs.on_recv(rx, false);
            sum += (uint64_t)qs.budget_ns();
        }
        fq = (double)qs.cached_q;
    } else if (variant == 3) {  // QuantX w1000 r100 q0.90 (경계 제외)
        QuantState qs; qs.init(1000, 100, false, 0.90); qs.exclude_boundary = true;
        int64_t last = 0;
        for (size_t i = 0; i < gaps.size(); i++) {
            int64_t rx = last + gaps[i]; last = rx;
            qs.on_recv(rx, boundary[i] != 0);
            sum += (uint64_t)qs.budget_ns();
        }
        fq = (double)qs.cached_q;
    } else {  // QuantX w1000 r100 q0.95 (경계 제외)
        QuantState qs; qs.init(1000, 100, false, 0.95); qs.exclude_boundary = true;
        int64_t last = 0;
        for (size_t i = 0; i < gaps.size(); i++) {
            int64_t rx = last + gaps[i]; last = rx;
            qs.on_recv(rx, boundary[i] != 0);
            sum += (uint64_t)qs.budget_ns();
        }
        fq = (double)qs.cached_q;
    }
    *cksum = sum;
    *final_q = fq;
    return (double)(thread_cpu_ns() - cpu0) / (double)gaps.size();
}

static void microbench() {
    const int N = 100000;
    std::mt19937_64 rng(0xBADC0DEULL);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<int64_t> gaps(N);
    std::vector<char> boundary(N, 0);
    for (int i = 0; i < N; i++) {
        if (i % 5 == 4) { gaps[i] = 140000; boundary[i] = 1; }  // 유휴 간격 (경계)
        else gaps[i] = (int64_t)(9000 + uni(rng) * 8000);       // 버스트 안 간격 9~17us
    }
    static const char* names[5] = {
        "EWMA a=0.25 (boundary included)",
        "EWMA a=0.25 + boundary excluded",
        "Quant w1000 r100 q0.90 (boundary included)",
        "QuantX w1000 r100 q0.90 (boundary excluded)",
        "QuantX w1000 r100 q0.95 (boundary excluded)"};
    for (int v = 0; v < 5; v++) {
        uint64_t ck[3];
        double t[3], fq[3];
        for (int r = 0; r < 3; r++) t[r] = micro_one(v, gaps, boundary, &ck[r], &fq[r]);
        printf("  %-46s %.1f %.1f %.1f ns/gap (median %.1f) | final q/EWMA %.0f %.0f %.0f ns | budget sum %llu %llu %llu\n",
               names[v], t[0], t[1], t[2], median3(t[0], t[1], t[2]),
               fq[0], fq[1], fq[2],
               (unsigned long long)ck[0], (unsigned long long)ck[1], (unsigned long long)ck[2]);
    }
}

int main() {
    printf("Week 34 idle-gap-excluded quantile adaptive spin budget: 64B, TCP loopback, TCP_NODELAY\n");
    printf("sender S1s 1 thread/conn (cpu 0/2) / receiver cpu1; sleep-hybrid pacing (5us sleep-ahead); timerslack 1ns; 3 reps median per cell\n");
    printf("latency measured from message SCHEDULED time; sender lag (send-return minus schedule) reported separately\n");
    printf("budget = clamp(quantile(recent recv-call gaps, boundary gaps EXCLUDED in X variants) - 7us one-way, 0, 100us); EWMA init 20us; quantile init 20us\n");
    printf("X0 variants: no one-way subtraction (budget = quantile/EWMA as-is) — fix hypothesis after run1 collapse\n");
    printf("\n########## Part A: BURST5 (5x15us + 140us idle), conn 1 ##########\n");
    run_cell({"F     burst5 + R_EPOLL, conn 1", 1, 0, 0, 0, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"E     burst5 + R_SPIN, conn 1", 1, 0, 2, 0, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"H20   burst5 + R_HYB 20us, conn 1", 1, 0, 3, 20000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25   burst5 + R_ADAPT alpha=0.25, conn 1", 1, 0, 4, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25x  burst5 + R_ADAPTX alpha=0.25, conn 1", 1, 0, 8, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25x0 burst5 + R_ADAPTX0 alpha=0.25, conn 1", 1, 0, 10, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"Q90   burst5 + R_QUANT w1000 r100 q0.90, conn 1", 1, 0, 5, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q90x  burst5 + R_QUANTX w1000 r100 q0.90, conn 1", 1, 0, 7, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q90x0 burst5 + R_QUANTX0 w1000 r100 q0.90, conn 1", 1, 0, 9, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q95x  burst5 + R_QUANTX w1000 r100 q0.95, conn 1", 1, 0, 7, 0, 0.0, 0, false, 1000, 100, false, 0.95, 97});
    printf("\n########## Part B: BURST10 (10x15us + 65us idle), conn 1 ##########\n");
    run_cell({"F10   burst10 + R_EPOLL, conn 1", 1, 1, 0, 0, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"E10   burst10 + R_SPIN, conn 1", 1, 1, 2, 0, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"H2010 burst10 + R_HYB 20us, conn 1", 1, 1, 3, 20000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A2510 burst10 + R_ADAPT alpha=0.25, conn 1", 1, 1, 4, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25x10 burst10 + R_ADAPTX alpha=0.25, conn 1", 1, 1, 8, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25x010 burst10 + R_ADAPTX0 alpha=0.25, conn 1", 1, 1, 10, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"Q9010 burst10 + R_QUANT w1000 r100 q0.90, conn 1", 1, 1, 5, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q90x10 burst10 + R_QUANTX w1000 r100 q0.90, conn 1", 1, 1, 7, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q90x010 burst10 + R_QUANTX0 w1000 r100 q0.90, conn 1", 1, 1, 9, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q95x10 burst10 + R_QUANTX w1000 r100 q0.95, conn 1", 1, 1, 7, 0, 0.0, 0, false, 1000, 100, false, 0.95, 97});
    printf("\n########## Part C: POISSON (mean 20us), conn 1 ##########\n");
    run_cell({"FP    poisson + R_EPOLL, conn 1", 1, 2, 0, 0, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"EP    poisson + R_SPIN, conn 1", 1, 2, 2, 0, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"H20P  poisson + R_HYB 20us, conn 1", 1, 2, 3, 20000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25P  poisson + R_ADAPT alpha=0.25, conn 1", 1, 2, 4, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25xP poisson + R_ADAPTX alpha=0.25, conn 1", 1, 2, 8, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25x0P poisson + R_ADAPTX0 alpha=0.25, conn 1", 1, 2, 10, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"Q90P  poisson + R_QUANT w1000 r100 q0.90, conn 1", 1, 2, 5, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q90xP poisson + R_QUANTX w1000 r100 q0.90, conn 1", 1, 2, 7, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q90x0P poisson + R_QUANTX0 w1000 r100 q0.90, conn 1", 1, 2, 9, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q95xP poisson + R_QUANTX w1000 r100 q0.95, conn 1", 1, 2, 7, 0, 0.0, 0, false, 1000, 100, false, 0.95, 97});
    printf("\n########## Part D: BURST5, conn 2 (merged-stream check) ##########\n");
    run_cell({"H202   burst5 + R_HYB 20us, conn 2", 2, 0, 3, 20000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A252   burst5 + R_ADAPT alpha=0.25, conn 2", 2, 0, 4, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25x2  burst5 + R_ADAPTX alpha=0.25, conn 2", 2, 0, 8, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"A25x02 burst5 + R_ADAPTX0 alpha=0.25, conn 2", 2, 0, 10, 0, 0.25, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"Q902   burst5 + R_QUANT w1000 r100 q0.90, conn 2", 2, 0, 5, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q90x2  burst5 + R_QUANTX w1000 r100 q0.90, conn 2", 2, 0, 7, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q90x02 burst5 + R_QUANTX0 w1000 r100 q0.90, conn 2", 2, 0, 9, 0, 0.0, 0, false, 1000, 100, false, 0.90, 97});
    run_cell({"Q95x2  burst5 + R_QUANTX w1000 r100 q0.95, conn 2", 2, 0, 7, 0, 0.0, 0, false, 1000, 100, false, 0.95, 97});
    printf("\n########## Part E: SWITCH (BURST5 25k -> POISSON 25k), conn 1, sample/10 ##########\n");
    run_cell({"H20s   switch + R_HYB 20us, conn 1", 1, 3, 3, 20000, 0.0, 0, false, 0, 0, false, 0.90, 10});
    run_cell({"A25s   switch + R_ADAPT alpha=0.25, conn 1", 1, 3, 4, 0, 0.25, 0, false, 0, 0, false, 0.90, 10});
    run_cell({"A25xs  switch + R_ADAPTX alpha=0.25, conn 1", 1, 3, 8, 0, 0.25, 0, false, 0, 0, false, 0.90, 10});
    run_cell({"A25x0s switch + R_ADAPTX0 alpha=0.25, conn 1", 1, 3, 10, 0, 0.25, 0, false, 0, 0, false, 0.90, 10});
    run_cell({"Q90s   switch + R_QUANT w1000 r100 q0.90, conn 1", 1, 3, 5, 0, 0.0, 0, false, 1000, 100, false, 0.90, 10});
    run_cell({"Q90xs  switch + R_QUANTX w1000 r100 q0.90, conn 1", 1, 3, 7, 0, 0.0, 0, false, 1000, 100, false, 0.90, 10});
    run_cell({"Q90x0s switch + R_QUANTX0 w1000 r100 q0.90, conn 1", 1, 3, 9, 0, 0.0, 0, false, 1000, 100, false, 0.90, 10});
    printf("\n########## Part G: catch curve — fixed spin budget, BURST5, conn 1 ##########\n");
    run_cell({"B0   burst5 + R_HYB 0us, conn 1", 1, 0, 3, 0, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"B5   burst5 + R_HYB 5us, conn 1", 1, 0, 3, 5000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"B10  burst5 + R_HYB 10us, conn 1", 1, 0, 3, 10000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"B13  burst5 + R_HYB 13us, conn 1", 1, 0, 3, 13000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"B15  burst5 + R_HYB 15us, conn 1", 1, 0, 3, 15000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"B17  burst5 + R_HYB 17us, conn 1", 1, 0, 3, 17000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"B20  burst5 + R_HYB 20us, conn 1", 1, 0, 3, 20000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    run_cell({"B25  burst5 + R_HYB 25us, conn 1", 1, 0, 3, 25000, 0.0, 0, false, 0, 0, false, 0.90, 97});
    printf("\n########## Part F: microbenchmark — boundary exclusion on synthetic BURST5 gaps (100k) ##########\n");
    microbench();
    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
