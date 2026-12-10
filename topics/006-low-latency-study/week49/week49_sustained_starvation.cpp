// Week 49. 지속적 수신단 기아 주입 — 얼어붙은 상태를 무너뜨리는가? (W48 과제 1의 답)
// W48 결과: 단일 스톨(1/5/20/40ms)은 얼어붙은 상태를 무너뜨리지 못했다.
// 8개 스톨 셀 48rep 전체에서 스톨 주입 창(창 7) 붕괴 0건. 이유는 간격
// 스트림이 recv 단위이기 때문이다 — 40ms 스톨 뒤 1,009건 백로그가 단
// 1번의 recv(64,576B)로 털리면서 간격 항목을 단 1개만 만든다. 링의 p90을
// 움직이려면 간격 항목이 ~500개 바뀌어야 하는데 단일 드레인은 항목을
// 1개밖에 안 바꾼다 (W48 §4, Q2). 남은 가설은 "지속 시간"이다: 수신단이
// 수백 ms 동안 기아 상태에 있으면, 드레인이 수백 번의 recv에 걸쳐
// 진행되면서 링이 작은 간격으로 물든다. 이번 주는 그 가설을 직접 검증한다.
//  Part A (핵심): R75-T100MAX 얼어붙음 + 수신단 CPU 1에 지속 부하 200ms
//      (c0 30,000번에서 시작 — 키퍼 사망(c0 25,000번) 뒤 창 6). 듀티 10/30/50%.
//  Part B: R37.5-T100MAX 얼어붙음 + LOAD30 200ms — 절벽 높이(유휴/3)가
//      R75 ~47us 대 R37.5 ~113us라 교란에 더 강한지 본다 (W48 R37.5 0/12 붕괴).
//  Part C: R75-T100CAP 얼어붙음 + LOAD30 200ms — 상한이 회복력을 바꾸는가?
//      (q가 무너진 뒤 두 모드의 임계값은 둘 다 100us 하하라 동등할 것으로 예측.)
//  Part D (지속 시간): R75-T100MAX LOAD30 100ms / 400ms — 무너짐이 듀티의
//      함수인지 지속 시간의 함수인지 가른다.
// 예측 (실험 전 문서화):
//  P1. LOAD30/200ms는 R75-T100MAX를 무너뜨린다. 부하 200ms 동안 수신단은
//      CPU 1의 70%만 받으므로 합산 ~1.6코어(수신 ~0.93 + 송신 ~0.7)가 쿼터
//      1.5코어를 넘고 백로그가 쌓인다. 부하가 끝나면 드레인이 수백 번의
//      recv에 걸쳐 진행돼 창 7~8에서 예산이 100us → ~17us로 붕괴한다.
//      무너지지 않으면 홍수 가설 자체가 틀린 것이고, 무너지면 "지속 시간"이
//      관건이라는 결론이 확정된다 (W48 과제 1의 판정 기준).
//  P2. 듀티 절벽: LOAD10은 안 무너지고, LOAD30은 경계(rep마다 갈릴 수
//      있음), LOAD50은 3rep 전부 창 7~8에서 무너진다. W44 LOAD30 전 구간
//      부하는 창 3에서 f를 0.23~0.29까지 떨어뜨렸다 — 200ms 창 1개도 같은
//      방향이어야 한다.
//  P3. 지속 시간 절벽: LOAD30/100ms는 안 무너지고(드레인 recv 횟수 부족),
//      LOAD30/400ms는 무너진다. 100ms와 400ms가 같은 방향이면 지속 시간보다
//      듀티가 관건이다.
//  P4. R37.5-T100MAX LOAD30/200ms는 안 무너진다. 절벽 높이 유휴/3이
//      ~113us라 같은 홍수로는 q를 절벽 아래로 못 내린다 (W48 0/12와 일치).
//  P5. R75-T100CAP LOAD30/200ms는 T100MAX와 동등하게 무너지고 회복하지
//      않는다 (W48 P3와 같은 논리). CAP만 무너지면 상한이 회복력을 낮춘다는
//      뜻이고, 둘 다 안 무너지면 P1이 틀린 것이다.
// 조건: TCP 루프백, 64B, 송신 S1s(연결마다 1스레드, CPU 0/2, 타이머 슬랙
// 1ns), 지연은 예정 시각부터 측정. 각 셀 3회 반복 중앙값, 전체 프로그램
// 2회 실행. c0=BURST5 (5 @15us + 유휴), c1=POISSON-TRUNC-SAME-RATE
// (평균 = 속도 역수, 최댓값 = 평균의 2배), 연결당 5만 개.
// 부하 주입: 수신 스레드가 c0 수신 수 30,000번에 닿으면 별도 스레드가
// CPU 1에서 10ms 주기로 듀티%만큼 바쁜 루프를 load_win_dur_ns 동안 돌린다.
// 수신단 스톨(W48의 rx_stall)은 이번 주에 쓰지 않는다 (-1/0).
// 시간대 빈 너비는 c1 수명의 1/5이다 (R75 200ms, R37.5 400ms).
//
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week49_sustained_starvation.cpp -o week49_sustained_starvation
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
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cerrno>
#include <cstdint>
#include <ctime>
#include <random>
#include <thread>
#include <vector>

// W49: 창 단위 수신단 부하 트리거 — 수신 스레드가 c0 수신 수
// load_win_start_at번에 닿으면 true로 세팅한다. run_once 시작 시 false로
// 초기화한다 (셀·rep이 순차 실행되므로 전역 플래그로 충분하다).
static std::atomic<bool> g_load_go{false};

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
    bool exclude_boundary = false;   // W34 호환 플래그 (exclude_mode==1과 동일)
    int exclude_mode = 0;            // 0=제외 없음, 1=경계 전부 제외(W34 X), 2=임계값 3x분위수, 3=임계값 50us 고정, 4=임계값 max(3x분위수, 50us), 5=임계값 100us 고정(W46), 6=임계값 max(3x분위수, 100us)(W46), 7=임계값 min(max(3x분위수,100us),150us)(W47)
    std::vector<int64_t> excluded_gaps;       // 제외된 경계 간격 (검증용)
    std::vector<int64_t> kept_boundary_gaps;  // 경계이나 임계값 아래라 윈도우에 남은 간격 (검증용)
    std::vector<int64_t> gap_log;  // W39: 모든 관측 간격 (음수 = 경계 간격). replay 분해용. 제외 여부와 무관하게 전부 기록한다.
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
    void init(int w, int r, bool s, double qq, int64_t qinit = 20000) {
        win = w; refresh = r; sort_each = s; q = qq;
        cached_q = qinit;  // W36: 냉시동 실험용 초기 분위수 (기본 20us, 냉시동 1us)
        ring.assign((size_t)win, 0); scratch.resize((size_t)win);
    }
    void on_recv(int64_t rx_ts, bool is_boundary = false) {
        if (last_rx_ts >= 0) {
            int64_t gap = rx_ts - last_rx_ts;
            if (gap < 0) gap = 0;
            gap_log.push_back(is_boundary ? -gap : gap);  // W39: replay용 전체 간격 로그
            if (is_boundary && exclude_mode != 0) {
                int64_t thr = 0;
                if (exclude_mode == 1) thr = 0;                                   // 전부 제외 (W34 X)
                else if (exclude_mode == 2) thr = 3 * cached_q;                   // 상대 임계값
                else if (exclude_mode == 3) thr = 50000;                          // 절대 임계값 50us
                else if (exclude_mode == 4) thr = std::max(3 * cached_q, (int64_t)50000);
                else if (exclude_mode == 5) thr = 100000;                          // 절대 임계값 100us (W46)
                else if (exclude_mode == 6) thr = std::max(3 * cached_q, (int64_t)100000);
                else if (exclude_mode == 7) thr = std::min(std::max(3 * cached_q, (int64_t)100000), (int64_t)150000);  // W47: 상대항에 상한 150us
                if (gap > thr) {
                    excluded_gaps.push_back(gap);
                    last_rx_ts = rx_ts;
                    return;
                }
                kept_boundary_gaps.push_back(gap);  // 임계값 아래 경계 간격은 윈도우에 유지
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

// W45: 패턴의 평균 간격(ns). 시간대 빈 너비 = c1 수명/5 = NMSG*mean/5.
// BURST5의 평균 간격은 주기/5 (R75 40us, R60 50us, R50 60us, R37.5 80us).
static int64_t pattern_mean_ns(int pattern) {
    switch (pattern) {
        case 0: return 40000;   // BURST5 주기 200us/5
        case 10: return 50000;  // BURST5 주기 250us/5
        case 12: return 60000;  // BURST5 주기 300us/5
        case 14: return 80000;  // BURST5 주기 400us/5
        case 1: return 20000;   // BURST10 200us/10
        case 6: return 66667;   // BURST3 200us/3
        case 7: return 100000;  // BURST2 200us/2
        case 3: return 20000;   // SWITCH 평균
        case 4: return 13739;   // TRUNC40 평균
        case 5: return 20000;
        case 11: return 25000;
        case 13: return 30000;
        case 15: return 40000;
        default: return 20000;  // POISSON
    }
}

// 도착 패턴: 0 = BURST5 (5개 @15us + 140us 유휴), 1 = BURST10 (10개 @15us + 65us 유휴),
//            6 = BURST3 (3개 @15us + 170us 유휴, 15k msg/s — W42 Part C),
//            7 = BURST2 (2개 @15us + 185us 유휴, 10k msg/s — W42 Part C),
//            2 = POISSON (평균 20us, 고정 시드),
//            3 = SWITCH (전반 25,000개 BURST5 + 후반 25,000개 POISSON 평균 20us),
//            4 = POISSON-TRUNC40 (평균 20us 지수를 40us에서 절단, 기각 샘플링 —
//                평균 간격 ≈ 13.74us, 속도 ≈ 73k msg/s),
//            5 = POISSON-TRUNC40-SAME-RATE (혼합 분포 — 절단 지수를 확률
//                p≈0.7616으로, 정확히 40us 간격을 확률 1-p로 섞는다.
//                p = (40-20)/(40-13.739) ≈ 0.7616 → 평균 간격 20us,
//                최댓값 40us, 속도 50k msg/s. p90은 40us 원자에 걸린다.)
//            W45: 10/12/14 = BURST5 주기 250/300/400us (c0 20k/16.7k/12.5k msg/s),
//            11/13/15 = POISSON-TRUNC-SAME-RATE 평균 25/30/40us
//            (절단 50/60/80us, c1 40k/33.3k/25k msg/s).
// sched[i] = 메시지 i의 예정 시각 (t0 기준 절대 시각). tx 스탬프와 페이싱
// 데드라인이 모두 이 값을 쓴다 — 지연은 예정 시각부터 잰다(W27~29와 동일).
static std::vector<int64_t> build_sched(int pattern, int64_t t0, uint64_t seed) {
    std::vector<int64_t> sched(NMSG_PER_CONN);
    if (pattern == 0 || pattern == 1 || pattern == 6 || pattern == 7 || pattern == 10 || pattern == 12 || pattern == 14) {
        int per = (pattern == 1) ? 10 : (pattern == 6) ? 3 : (pattern == 7) ? 2 : 5;
        // W45: 주기는 패턴별 — 0/1/6/7은 200us 고정, 10/12/14는 250/300/400us
        // (BURST5 유휴 190/240/340us, c0 20k/16.7k/12.5k msg/s).
        int64_t period_ns = 200000LL;
        if (pattern == 10) period_ns = 250000LL;
        else if (pattern == 12) period_ns = 300000LL;
        else if (pattern == 14) period_ns = 400000LL;
        for (int i = 0; i < NMSG_PER_CONN; i++) {
            int burst = i / per, j = i % per;
            sched[i] = t0 + (int64_t)burst * period_ns + (int64_t)j * 15000LL;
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
    } else if (pattern == 4) {
        // POISSON-TRUNC40: 지수(평균 20us)를 40us에서 절단해 다시 뽑는다.
        // 기각 샘플링이라 평균 간격은 20 - 40/(e^2-1) ≈ 13.74us, 속도 ≈ 73k msg/s.
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        int64_t t = t0;
        for (int i = 0; i < NMSG_PER_CONN; i++) {
            int64_t gap;
            do {
                double u = uni(rng);
                if (u <= 0.0) u = 1e-12;
                if (u >= 1.0) u = 1.0 - 1e-12;
                gap = (int64_t)(-std::log(u) * 20000.0);
            } while (gap > 40000);
            t += gap;
            sched[i] = t;
        }
    } else if (pattern == 5 || pattern == 11 || pattern == 13 || pattern == 15) {
        // POISSON-TRUNC-SAME-RATE (W45 일반화): 절단 지수(평균 trunc_mean)를
        // 확률 p로, 정확히 cutoff 간격을 확률 1-p로 섞는다.
        // cutoff = 2*mean, trunc_mean = mean - cutoff/(e^2-1) ≈ 0.687*mean,
        // p = (cutoff-mean)/(cutoff-trunc_mean) ≈ 0.7616 — 스케일 불변.
        // 평균 간격 = mean, 최댓값 = cutoff, p90은 cutoff 원자에 걸린다.
        // 5: mean 20us/cutoff 40us (50k msg/s), 11: 25/50us (40k),
        // 13: 30/60us (33.3k), 15: 40/80us (25k).
        double mean_ns = (pattern == 5) ? 20000.0 : (pattern == 11) ? 25000.0 : (pattern == 13) ? 30000.0 : 40000.0;
        double cutoff_ns = 2.0 * mean_ns;
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double trunc_mean = mean_ns - cutoff_ns / (std::exp(2.0) - 1.0);
        const double p_trunc = (cutoff_ns - mean_ns) / (cutoff_ns - trunc_mean);
        int64_t t = t0;
        for (int i = 0; i < NMSG_PER_CONN; i++) {
            int64_t gap;
            if (uni(rng) < p_trunc) {
                do {
                    double u = uni(rng);
                    if (u <= 0.0) u = 1e-12;
                    if (u >= 1.0) u = 1.0 - 1e-12;
                    gap = (int64_t)(-std::log(u) * mean_ns);
                } while (gap > (int64_t)cutoff_ns);
            } else {
                gap = (int64_t)cutoff_ns;
            }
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
    // W44: 수신단 창별 스냅샷 — c0 수신 수가 5k 경계를 넘을 때 찍는다.
    // 인덱스 0=첫 c0 메시지, 1..10=c0 5k..50k 도달 시점.
    int64_t win_wall_ns[11] = {};
    int64_t win_cpu_ns[11] = {};
    long win_eagain[11] = {};
    long win_recv[11] = {};  // W49: 창 경계에서의 recv_calls 누적 (드레인 recv 횟수 진단)
    int win_recorded = 0;  // 기록된 경계 수 (0..11); quant_pc 모드에서만 채워진다
    std::vector<int64_t> budget_samples;  // 적응/분위수 모드: 메시지 sample_every개마다 예산 표본
    std::vector<int64_t> budget_sample_idx;  // 표본이 찍힌 메시지 번호
    std::vector<int64_t> exit_budgets;    // 스핀 만료 직전 예산 표본
    std::vector<int64_t> excluded_gaps;   // 경계 제외 모드: 제외된 간격 (검증용)
    std::vector<int64_t> kept_boundary_gaps;  // 임계값 아래라 윈도우에 남은 경계 간격
    // W39: 간격 스트림 로그 + 연결별 제외/유지 경계 간격 (replay 분해용).
    std::vector<int64_t> gap_log;  // 전역 분위수 모드: 관측 간격 (음수=경계)
    std::vector<std::vector<int64_t>> gap_log_c;  // 연결별 분위수 모드: 연결별 간격 로그
    std::vector<std::vector<int64_t>> excluded_gaps_c;  // 연결별 제외된 경계 간격
    std::vector<std::vector<int64_t>> kept_boundary_gaps_c;  // 연결별 유지된 경계 간격
    double ewma_final = -1;
    double q_final = -1;  // R_QUANT/R_HIST: 최종 분위수 추정치
    long zero_budget = 0;
    long refresh_calls = 0;  // R_QUANT: 분위수 재계산 횟수
    // W37: 연결별 분위수 모드(R_QUANT_PC/R_QUANTTMAX_PC) 전용 — 연결마다
    // 예산 표본/최종 분위수/스핀·epoll 단계 메시지 수. 전역 모드에서는 비어 있다.
    std::vector<std::vector<int64_t>> budget_samples_c;
    std::vector<std::vector<int64_t>> budget_sample_idx_c;
    std::vector<double> q_final_c;
    std::vector<long> spin_msgs_c, epoll_msgs_c;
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
// W36: stall_at번 메시지에서 stall_ns만큼 멈춘다 (페이싱 대기 뒤, send 직전).
// 그 뒤의 메시지들은 데드라인이 이미 지나 있어 send() 속도(~7us/건)로
// 연달아 나가며 밀린 스케줄을 따라잡는다 — 홍수(flood). 홍수 메시지의
// 지연(rx - 예정 시각)에는 송신 백로그가 그대로 들어간다.
static void sender_fn(int fd, int conn_idx, const std::vector<int64_t>& sched,
                      int64_t* done_ns, int64_t* sender_cpu_ns,
                      long* send_calls, std::vector<int64_t>* lags,
                      int stall_at, int64_t stall_ns) {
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
        if (i == stall_at && stall_ns > 0) {
            printf("  [sender c=%d] STALL injected at msg %d for %lld ns\n", conn_idx, i, (long long)stall_ns);
            fflush(stdout);
            timespec ts;
            ts.tv_sec = stall_ns / 1000000000LL;
            ts.tv_nsec = stall_ns % 1000000000LL;
            nanosleep(&ts, nullptr);
        }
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
//           11 = R_QUANTT3  (R_QUANTX0 + 경계 간격 중 > 3x분위수만 제외 — W35)
//           12 = R_QUANTT50 (R_QUANTX0 + 경계 간격 중 > 50us만 제외 — W35)
//           13 = R_QUANTTMAX (R_QUANTX0 + 경계 간격 중 > max(3x분위수, 50us)만 제외 — W35)
//           14 = R_QUANT_PC (연결마다 QuantState 1개, 제외 없음 — W37)
//           15 = R_QUANTTMAX_PC (연결마다 QuantState 1개, 임계값 max(3x분위수, 50us) — W37)
//           16 = R_QUANTT50_PC (연결마다 QuantState 1개, 임계값 50us 고정 — W38)
//           17 = R_QUANTX_PC (연결마다 QuantState 1개, 경계 간격 전부 제외 — W39, (b) 제거 조작)
//           18 = R_QUANTT50_PC_D1 (연결마다 QuantState 1개, 임계값 50us 고정 + recv 64B 제한 — W39, (a) 축소 조작)
//           19 = R_QUANTFLOOR_PC (R_QUANTT50_PC + 스핀 데드라인 하한 K — W42, 절벽 검증용 기구)
//           20 = R_QUANTFLOOR_SWITCH_PC (모드 19 + c0 메시지 switch_at번에서 K: K_hi -> K_lo — W43, 히스테리시스)
//           21 = R_QUANTT100_PC (연결마다 QuantState 1개, 임계값 100us 고정 — W46)
//           22 = R_QUANTT100MAX_PC (연결마다 QuantState 1개, 임계값 max(3x분위수, 100us) — W46)
//           23 = R_QUANTT100CAP_PC (연결마다 QuantState 1개, 임계값 min(max(3x분위수, 100us), 150us) — W47)
static void receiver_fn(const std::vector<int>& fds, int64_t t0, int rx_mode,
                        int64_t spin_budget_ns, double alpha, RxStats* st, int pin_cpu,
                        int qwin, int qrefresh, bool qsort, double qquant, int sample_every,
                        int64_t q_init_ns, int64_t k_lo_ns, long switch_at,
                        long rx_stall_at, int64_t rx_stall_ns,
                        long load_win_start_at) {  // W48: 수신단 스톨 주입 (c0 수신 수, ns; -1이면 없음); W49: 창 단위 부하 시작 c0 수신 수 (-1이면 없음)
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
    } else if (rx_mode == 3 || rx_mode == 4 || rx_mode == 5 || rx_mode == 6 || rx_mode == 7 || rx_mode == 8 || rx_mode == 9 || rx_mode == 10 || rx_mode == 11 || rx_mode == 12 || rx_mode == 13 || rx_mode == 14 || rx_mode == 15 || rx_mode == 16 || rx_mode == 17 || rx_mode == 18 || rx_mode == 19 || rx_mode == 20 || rx_mode == 21 || rx_mode == 22 || rx_mode == 23) {
        bool adaptive = (rx_mode == 4 || rx_mode == 8 || rx_mode == 10);
        bool quant = (rx_mode == 5 || rx_mode == 7 || rx_mode == 9 || rx_mode == 11 || rx_mode == 12 || rx_mode == 13);
        bool quant_pc = (rx_mode == 14 || rx_mode == 15 || rx_mode == 16 || rx_mode == 17 || rx_mode == 18 || rx_mode == 19 || rx_mode == 20 || rx_mode == 21 || rx_mode == 22 || rx_mode == 23);  // W37/W38/W39: 연결별 분위수
        bool hist = (rx_mode == 6);
        // W39 모드 18 (D1): recv 크기를 64B로 제한한다. 원래 recv는
        // 64KiB 버퍼라 한 번의 호출이 버스트 5개(320B)를 통째로 읽고,
        // 그 5개가 같은 rx 타임스탬프를 공유한다(0-간격). 64B로 제한하면
        // 드레인이 메시지 1개 단위로 쪼개지고, 스핀 단계의 연결별
        // 라운드로빈이 매 메시지마다 교차 연결에 기회를 준다. 경계
        // 판정(pending_b)은 건드리지 않는다 — (b)는 그대로 둔다.
        size_t rsz = (rx_mode == 18) ? (size_t)MSGSZ : buf.size();
        // 수정 가설: 스핀은 rx_prev부터 시작하므로 다음 메시지를 잡는 조건은
        // 간격 ≤ 예산이다. 편도 지연은 이미 rx_prev에 들어 있어 차감하면 안
        // 된다. 모드 9/10은 차감을 제거한다 (예산 = 분위수 / EWMA 그대로).
        int64_t owd = (rx_mode == 9 || rx_mode == 10 || rx_mode == 11 || rx_mode == 12 || rx_mode == 13 || rx_mode == 14 || rx_mode == 15 || rx_mode == 16 || rx_mode == 17 || rx_mode == 18 || rx_mode == 19) ? 0 : OWD_NS;
        AdaptState ad;
        ad.alpha = alpha;
        ad.owd_ns = owd;
        ad.exclude_boundary = (rx_mode == 8 || rx_mode == 10);
        QuantState qs;
        qs.init(qwin, qrefresh, qsort, qquant, q_init_ns);  // W36: 냉시동 초기 분위수
        qs.owd_ns = owd;
        qs.exclude_boundary = (rx_mode == 7 || rx_mode == 9);
        if (rx_mode == 7 || rx_mode == 9) qs.exclude_mode = 1;
        else if (rx_mode == 11) qs.exclude_mode = 2;
        else if (rx_mode == 12) qs.exclude_mode = 3;
        else if (rx_mode == 13) qs.exclude_mode = 4;
        // W37: 연결별 QuantState — 연결마다 자기 간격만 먹는다. 스핀
        // 데드라인은 마지막으로 메시지를 준 연결의 예산으로 정한다.
        std::vector<QuantState> qss;
        std::vector<long> conn_count;
        std::vector<long> spin_c, epoll_c;
        int last_conn = -1;
        if (quant_pc) {
            qss.resize(n);
            conn_count.assign(n, 0);
            spin_c.assign(n, 0);
            epoll_c.assign(n, 0);
            for (int i = 0; i < n; i++) {
                qss[i].init(qwin, qrefresh, qsort, qquant, q_init_ns);
                qss[i].owd_ns = 0;
                qss[i].exclude_mode = (rx_mode == 14) ? 0 : (rx_mode == 15) ? 4 : (rx_mode == 17) ? 1 : (rx_mode == 21) ? 5 : (rx_mode == 22) ? 6 : (rx_mode == 23) ? 7 : 3;  // 16/18/19/20: T50 고정 임계값, 17: 경계 전부 제외, 21: T100, 22: T100MAX, 23: T100CAP
            }
        }
        HistState hs;
        hs.q = qquant;
        auto budget_now = [&]() -> int64_t {
            if (adaptive) return ad.budget_ns();
            if (quant) return qs.budget_ns();
            if (rx_mode == 19) return std::max(qss[last_conn >= 0 ? last_conn : 0].budget_ns(), spin_budget_ns);  // W42: 스핀 플로어 — 분위수 예산은 그대로 두고 스핀 데드라인에만 하한 K를 둔다
            if (rx_mode == 20) {  // W43: 히스테리시스 — c0 수신 수가 switch_at번에 닿으면 K를 K_hi에서 K_lo로 내린다 (conn_count[0]은 이 스레드에서만 갱신되므로 레이스 없음)
                int64_t k = (conn_count.size() > 0 && conn_count[0] < switch_at) ? spin_budget_ns : k_lo_ns;
                return std::max(qss[last_conn >= 0 ? last_conn : 0].budget_ns(), k);
            }
            if (quant_pc) return qss[last_conn >= 0 ? last_conn : 0].budget_ns();
            if (hist) return hs.budget_ns();
            return spin_budget_ns;
        };
        // is_boundary: 스핀 만료 뒤 epoll_wait에서 깨어나 받은 첫 메시지.
        // 이 간격은 버스트 경계(유휴) 간격이다. 제외 모드에서는 상태 갱신에서
        // 빼고 excluded_gaps에 따로 모은다.
        auto on_recv_all = [&](int idx, int64_t rx, bool is_boundary) {
            if (adaptive) { ad.on_recv(rx, is_boundary); ad.sample(st->count, sample_every); }
            if (quant) { qs.on_recv(rx, is_boundary); qs.sample(st->count, sample_every); }
            if (quant_pc) { qss[idx].on_recv(rx, is_boundary); qss[idx].sample(conn_count[idx], sample_every); }
            if (hist) { hs.on_recv(rx); hs.sample(st->count, sample_every); }
        };
        // epoll 웨이트에서 돌아온 뒤 첫 성공 recv까지 참인 플래그.
        // 드레인에서 EAGAIN만 나오면 다음 스핀 단계의 첫 recv까지 이어진다
        // (그 간격도 웨이트를 가로질렀으므로 경계가 맞다).
        // W37: 연결별로 둔다 — 웨이트 뒤 어느 연결이 먼저 깨어날지 모르므로.
        std::vector<char> pending_b(n, 0);
        for (int fd : fds) {
            int fl = fcntl(fd, F_GETFL, 0);
            fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
        // W44: 창별 스냅샷 — c0 수신 수가 5k 경계를 넘을 때 벽시계/CPU/EAGAIN을
        // 기록한다. 한 번의 드레인으로 여러 경계를 넘기면 같은 시각으로 채운다
        // (그 창의 벽시계/CPU 델타는 ~0이 된다 — 드레인 인공물이므로 해석 시 주의).
        int win_last_b = -1;
        auto win_sample = [&]() {
            if (!quant_pc || n < 1) return;
            long c0 = conn_count[0];
            if (c0 <= 0) return;
            int b = (int)(c0 / 5000);  // c0=1..4999 -> 0, 5000..9999 -> 1, ..., 50000 -> 10
            if (b < 0 || b > 10 || b <= win_last_b) return;
            for (int k = win_last_b + 1; k <= b; k++) {
                st->win_wall_ns[k] = now_ns();
                st->win_cpu_ns[k] = thread_cpu_ns();
                st->win_eagain[k] = st->eagain_calls;
                st->win_recv[k] = st->recv_calls;  // W49
            }
            st->win_recorded = b + 1;
            win_last_b = b;
        };
        int efd = epoll_create1(0);
        if (efd < 0) die("epoll_create1");
        for (int i = 0; i < n; i++) {
            struct epoll_event ev{};
            ev.events = EPOLLIN;
            ev.data.u32 = (uint32_t)i;
            if (epoll_ctl(efd, EPOLL_CTL_ADD, fds[i], &ev)) die("epoll_ctl");
        }
        struct epoll_event rev[32];
        bool rx_stall_done = false;  // W48: 수신단 스톨은 1회만 주입한다
        bool load_go_sent = false;  // W49: 창 단위 부하 트리거는 1회만 보낸다
        while (st->count < st->total) {
            // W48: 수신단 스톨 주입 — 얼어붙은 상태에서 수신 스레드 자체가 잔다.
            // 송신단은 계속 보내므로 소켓 버퍼에 백로그가 쌓이고, 깨어난 뒤
            // 드레인 홍수가 링을 0-간격으로 물들인다. 스톨 뒤 첫 간격은 수면을
            // 가로질렀으므로 경계 간격으로 판정한다 (pending_b를 전부 1로 둔다).
            // conn_count[0]은 스핀/epoll 단계에서만 갱신되므로, 검사는 바깥 루프
            // 머리에서 한다 — 주입 시점은 c0 35,000번 도달 뒤 최대 한 버스트
            // (~200us) 늦어질 수 있다.
            // W49: 창 단위 부하 트리거 — c0 수신 수가 load_win_start_at번에
            // 닿으면 부하 스레드에 신호를 보낸다. conn_count[0]은 스핀/epoll
            // 단계에서만 갱신되므로, 검사는 바깥 루프 머리에서 한다 (스톨과 동일).
            if (load_win_start_at >= 0 && !load_go_sent && quant_pc && conn_count[0] >= load_win_start_at) {
                load_go_sent = true;
                g_load_go.store(true, std::memory_order_relaxed);
                printf("  [receiver] LOAD WINDOW triggered at c0 msg %ld (wall %.1f ms after t0)\n",
                       conn_count[0], (double)(now_ns() - t0) / 1e6);
                fflush(stdout);
            }
            if (rx_stall_at >= 0 && !rx_stall_done && quant_pc && conn_count[0] >= rx_stall_at) {
                rx_stall_done = true;
                for (int i = 0; i < n; i++) pending_b[i] = 1;
                printf("  [receiver] RX STALL injected at c0 msg %ld for %lld ns (wall %.1f ms after t0)\n",
                       conn_count[0], (long long)rx_stall_ns, (double)(now_ns() - t0) / 1e6);
                fflush(stdout);
                timespec ts;
                ts.tv_sec = rx_stall_ns / 1000000000LL;
                ts.tv_nsec = rx_stall_ns % 1000000000LL;
                nanosleep(&ts, nullptr);
            }
            // 스핀 단계
            int64_t budget_end = now_ns() + budget_now();
            while (st->count < st->total && now_ns() < budget_end) {
                for (int idx = 0; idx < n && st->count < st->total; idx++) {
                    ssize_t r = recv(fds[idx], buf.data(), rsz, 0);  // W39: 모드 18은 64B로 제한 (드레인 절단)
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
                        if (quant_pc) { conn_count[idx] += added; spin_c[idx] += added; last_conn = idx; }
                        on_recv_all(idx, rx, pending_b[idx]);
                        pending_b[idx] = 0;
                        win_sample();  // W44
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
            if (quant_pc) qss[last_conn >= 0 ? last_conn : 0].sample_exit();
            if (hist) hs.sample_exit();
            int nev = epoll_wait(efd, rev, 32, 10000);
            if (nev < 0) { if (errno == EINTR) continue; die("epoll_wait"); }
            if (nev == 0) { printf("  [receiver] timeout count=%d/%d\n", st->count, st->total); exit(1); }
            st->wait_calls++;
            st->events += nev;
            for (int i = 0; i < n; i++) pending_b[i] = 1;  // 이 웨이트 뒤 각 연결의 첫 성공 recv가 경계 메시지
            for (int e = 0; e < nev; e++) {
                int idx = (int)rev[e].data.u32;
                ssize_t r = recv(fds[idx], buf.data(), rsz, 0);  // W39: 모드 18은 64B로 제한 (드레인 절단)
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
                    if (quant_pc) { conn_count[idx] += added; epoll_c[idx] += added; last_conn = idx; }
                    on_recv_all(idx, rx, pending_b[idx]);  // 유휴 간격(버스트 경계) 갱신 — 가장 중요한 표본
                    pending_b[idx] = 0;
                    win_sample();  // W44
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
            st->kept_boundary_gaps = qs.kept_boundary_gaps;
            st->gap_log = qs.gap_log;  // W39: 전역 모드의 간격 로그 (replay용)
        }
        if (quant_pc) {
            st->budget_samples_c.resize(n);
            st->budget_sample_idx_c.resize(n);
            st->q_final_c.resize(n);
            st->spin_msgs_c = spin_c;
            st->epoll_msgs_c = epoll_c;
            st->gap_log_c.resize(n);  // W39
            st->excluded_gaps_c.resize(n);
            st->kept_boundary_gaps_c.resize(n);
            for (int i = 0; i < n; i++) {
                st->budget_samples_c[i] = qss[i].budget_samples;
                st->budget_sample_idx_c[i] = qss[i].budget_sample_idx;
                st->q_final_c[i] = (double)qss[i].cached_q;
                st->gap_log_c[i] = qss[i].gap_log;  // W39: 연결별 간격 로그
                st->excluded_gaps_c[i] = qss[i].excluded_gaps;
                st->kept_boundary_gaps_c[i] = qss[i].kept_boundary_gaps;
                st->excluded_gaps.insert(st->excluded_gaps.end(), qss[i].excluded_gaps.begin(), qss[i].excluded_gaps.end());
                st->kept_boundary_gaps.insert(st->kept_boundary_gaps.end(), qss[i].kept_boundary_gaps.begin(), qss[i].kept_boundary_gaps.end());
            }
            st->refresh_calls = 0;
            for (int i = 0; i < n; i++) st->refresh_calls += qss[i].refresh_calls;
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

// W39: 간격 스트림 replay. QuantState의 분위수 계산을 기록된 간격
// 스트림(음수=경계 간격) 위에서 세 가지 규칙으로 다시 돌린다.
//  A (variant 0): 온라인과 같은 임계값 규칙 — 경계 간격 중 50us 초과만
//     제외. 온라인 예산 p50을 재현해야 한다 (검증용).
//  B (variant 1): 경계 간격 전부 제외 — (b) 제거 시 예산.
//  C (variant 2): 제외 없음 — 경계 간격 전부 포함.
// A-B = (b) 유지된 경계 간격의 산술적 기여도 (기록된 스트림 고정).
// 단, replay는 스트림을 고정하므로 피드백을 반영하지 못한다: 실제로
// 경계 간격을 제외하면 예산 궤적이 바뀌고, 스핀 동작이 바뀌어 간격
// 자체가 달라진다. replay는 "관측된 간격이 주어졌을 때 경계 간격이
// 분위수에 얼마나 기여했는가"를 재는 것이지, "제외했더라면 예산이
// 얼마였을 것인가"의 인과 추정이 아니다. 후자는 모드 17(X) 조작이 잰다.
struct ReplayRes {
    double a_p50 = -1, b_p50 = -1, c_p50 = -1;
    double nonb_p50 = -1, nonb_p90 = -1;  // 비경계 간격(스핀 단계에서 잡힌 간격) 분포
    long kept_n = 0, excl_n = 0, nonb_n = 0;
    double kept_p50 = -1, excl_p50 = -1;
};
static ReplayRes replay_gaps(const std::vector<int64_t>& log, int win, int refresh, double q, int64_t init_ns, int sample_every, int64_t thr_ns = 50000, int thr_rule = 0) {
    // thr_rule: 0 = 고정 임계값 thr_ns (기존 동작), 7 = W47 동적 임계값
    // min(max(3q,100us),150us) — 온라인과 같은 되먹임으로 분위수 링을
    // 유지하며 경계 간격을 분류한다 (고정 문턱으로는 재현 불가).
    ReplayRes out;
    if (log.empty()) return out;
    std::vector<int64_t> nonb, kept, excl;
    nonb.reserve(log.size());
    if (thr_rule == 7) {
        std::vector<int64_t> ring((size_t)win, 0), scratch((size_t)win);
        int head = 0, count = 0;
        int64_t cached_q = init_ns;
        long upd = 0;
        for (int64_t e : log) {
            bool is_b = e < 0;
            int64_t gap = is_b ? -e : e;
            if (is_b) {
                int64_t thr = std::min(std::max(3 * cached_q, (int64_t)100000), (int64_t)150000);
                if (gap > thr) { excl.push_back(gap); continue; }
                kept.push_back(gap);
            } else nonb.push_back(e);
            ring[(size_t)head] = gap;
            head = (head + 1) % win;
            if (count < win) count++;
            if (++upd >= refresh) {
                upd = 0;
                if (count >= 10) {
                    std::copy(ring.begin(), ring.begin() + count, scratch.begin());
                    size_t idx = (size_t)(q * (double)(count - 1));
                    std::nth_element(scratch.begin(), scratch.begin() + (long)idx, scratch.begin() + count);
                    cached_q = scratch[idx];
                }
            }
        }
    } else {
        for (int64_t e : log) {
            if (e < 0) {
                int64_t g = -e;
                if (g > thr_ns) excl.push_back(g); else kept.push_back(g);
            } else nonb.push_back(e);
        }
    }
    out.nonb_n = (long)nonb.size();
    out.kept_n = (long)kept.size();
    out.excl_n = (long)excl.size();
    if (!nonb.empty()) {
        std::vector<int64_t> v = nonb;
        out.nonb_p50 = (double)pct(v, 0.50);
        out.nonb_p90 = (double)pct(v, 0.90);
    }
    if (!kept.empty()) { std::vector<int64_t> v = kept; out.kept_p50 = (double)pct(v, 0.50); }
    if (!excl.empty()) { std::vector<int64_t> v = excl; out.excl_p50 = (double)pct(v, 0.50); }
    auto run_variant = [&](int variant) -> double {
        std::vector<int64_t> ring((size_t)win, 0), scratch((size_t)win);
        int head = 0, count = 0;
        int64_t cached_q = init_ns;
        long upd = 0;
        std::vector<int64_t> budgets;
        budgets.reserve(log.size() / (size_t)sample_every + 1);
        long msg = 0;
        for (int64_t e : log) {
            bool is_b = e < 0;
            int64_t gap = is_b ? -e : e;
            msg++;
            // 샘플링은 제외 여부와 무관하게 매 25번째 로그 항목(≈매 25번째
            // 메시지)에서 찍는다 — 온라인이 메시지 25개마다 표본을 찍는 것과
            // 같은 규칙이다. 제외된 간격에서 샘플링을 건너뛰면 표본 수와
            // 위상이 어긋나 D1 c0에서 ~430ns 오프셋이 생겼다 (run1).
            bool excluded = false;
            if (is_b) {
                if (variant == 1) excluded = true;               // B: 경계 전부 제외
                else if (variant == 0) {                          // A: 임계값 규칙
                    int64_t thr = (thr_rule == 7)
                        ? std::min(std::max(3 * cached_q, (int64_t)100000), (int64_t)150000)
                        : thr_ns;
                    if (gap > thr) excluded = true;
                }
            }
            if (!excluded) {
                ring[(size_t)head] = gap;
                head = (head + 1) % win;
                if (count < win) count++;
                if (++upd >= refresh) {
                    upd = 0;
                    if (count >= 10) {
                        std::copy(ring.begin(), ring.begin() + count, scratch.begin());
                        size_t idx = (size_t)(q * (double)(count - 1));
                        std::nth_element(scratch.begin(), scratch.begin() + (long)idx, scratch.begin() + count);
                        cached_q = scratch[idx];
                    }
                }
            }
            if (msg % sample_every == 0) {
                int64_t b = cached_q;
                if (b < 0) b = 0;
                if (b > BUDGET_MAX_NS) b = BUDGET_MAX_NS;
                budgets.push_back(b);
            }
        }
        if (budgets.empty()) return -1;
        return (double)pct(budgets, 0.50);
    };
    out.a_p50 = run_variant(0);
    out.b_p50 = run_variant(1);
    out.c_p50 = run_variant(2);
    return out;
}

// W43 Part B: 닫힌 루프 히스테리시스 시뮬레이션.
// c0(BURST5)와 c1(동일속도절단) 스케줄을 시간 순으로 합치고 수신단의
// 깨어 있음/수면을 추적한다. 각 수신 뒤 awake_until = rx + max(그 연결의
// 예산, K). c0 간격은 그 사이에 epoll_wait이 한 번이라도 있었으면 경계,
// 없었으면 비경계다. c0의 QuantState에 그 (간격, 경계) 스트림을 먹여
// 라이브와 같은 되먹임 루프를 돌린다. c1 예산은 라이브 값 40.1~40.3us를
// 고정 40,000ns로 근사한다. 키퍼 c1은 c0 메시지 25,000번에서 끝난다.
// K 스케줄: K0(0), K200(200us), H-early(200->0 @10k), H-mid(200->0 @25k),
// H-late(200->0 @30k).
// 예측: H-early는 K0와 같은 궤적(키퍼 생존 중 100us 유지, 사망 뒤 붕괴),
// H-late는 전환 뒤 ~1-2k 메시지 안에 붕괴, H-mid는 K0와 구분 불가(교란).
// 단순화: 예정 시각을 수신 시각으로 쓴다(기상 지연 ~7us 무시), 드레인
// 삼킴(~13%) 없음, c1 예산 고정. 그래서 라이브 f(키퍼 생존 중 0.83~0.99)
// 대신 시뮬레이션은 f=1.0을 준다 — 궤적의 모양(유지/붕괴 시점)만 검증한다.
static void sim_hysteresis() {
    printf("\n########## Part B: simulation — closed-loop hysteresis (merged schedules + awake/sleep tracking) ##########\n");
    printf("  c0 BURST5 + c1 same-rate trunc (fixed seed); D = max(conn budget, K); c0 gap is boundary iff receiver slept during it\n");
    printf("  c1 budget fixed 40,000 ns (live 40.1-40.3 us); keeper dies at c0 msg 25000; budget sampled every 25 c0 msgs\n");
    printf("  NOTE: sim uses scheduled arrival times (no wakeup latency, no drain-swallow); live f during keeper phase is 0.83-0.99, sim gives 1.0 — only the trajectory shape (hold vs collapse timing) is checked\n");
    std::vector<int64_t> s0 = build_sched(0, 0, 0xC0FFEEULL);
    std::vector<int64_t> s1 = build_sched(5, 0, 0xC0FFEFULL);
    struct Sched { const char* name; int64_t khi; int64_t klo; long sw; long hs; long he; long hv; int64_t hx; };
    const Sched ss[] = {
        {"K0", 0, 0, -1, -1, -1, 0, 0},
        {"K200", 200000, 200000, -1, -1, -1, 0, 0},
        {"H-early", 200000, 0, 10000, -1, -1, 0, 0},
        {"H-mid", 200000, 0, 25000, -1, -1, 0, 0},
        {"H-late", 200000, 0, 30000, -1, -1, 0, 0},
        {"HOLE-EARLY", 0, 0, -1, 10000, 20000, 100, 500000},
        {"HOLE-W4", 0, 0, -1, 40000, 50000, 100, 500000},
    };
    for (const Sched& sc : ss) {
        // W44: 구멍을 넣은 c1 스케줄 복사본 (라이브 run_once와 같은 변환).
        std::vector<int64_t> s1h = s1;
        long hole_n = 0;
        if (sc.hx > 0 && sc.hv > 0 && sc.he > sc.hs) {
            int64_t shift = 0;
            for (int i = 1; i < NMSG_PER_CONN; i++) {
                if (i >= sc.hs && i < sc.he && (i % sc.hv) == 0) { shift += sc.hx; hole_n++; }
                if (shift != 0) s1h[i] += shift;
            }
        }
        QuantState qs;
        qs.init(1000, 100, false, 0.90, 20000);
        qs.owd_ns = 0;
        qs.exclude_mode = 3;
        size_t i0 = 0, i1 = 0;
        int64_t awake_until = 20000;  // 초기 예산 20us 스핀
        (void)hole_n;
        bool pend0 = false, pend1 = false;
        int64_t last0 = -1;
        long c0count = 0;
        std::vector<int64_t> samples;
        std::vector<long> sample_idx;
        long nonb_idle_win[10] = {}, excl_idle_win[10] = {};
        long nonb_idle_keep = 0, excl_idle_keep = 0;
        long nonb_idle_post = 0, excl_idle_post = 0;
        while (i0 < s0.size() || i1 < s1.size()) {
            bool take0;
            int64_t t;
            if (i1 >= s1h.size()) { take0 = true; t = s0[i0]; }
            else if (i0 >= s0.size()) { take0 = false; t = s1h[i1]; }
            else if (s0[i0] <= s1h[i1]) { take0 = true; t = s0[i0]; }
            else { take0 = false; t = s1h[i1]; }
            bool slept = (t > awake_until + 1000);  // W43: 라이브 스핀 루프는 while 조건을 라운드로빈 1회분(~1us) 뒤에 재검사하므로 데드라인 직후 도착도 잡힌다. c1 간격 40us 원자 대 데드라인 40us의 경계에서 이 여유가 f를 결정한다 (슬랙 없으면 K0의 f가 0.08로 떨어져 라이브 0.83과 어긋남 — 교정 전 시뮬레이션에서 확인).
            if (slept) { pend0 = true; pend1 = true; }
            if (take0) {
                if (last0 >= 0) {
                    int64_t gap = t - last0;
                    bool bnd = pend0;
                    qs.on_recv(t, bnd);
                    int w = (int)(c0count / 5000);
                    if (w > 9) w = 9;
                    if (gap > 100000) {
                        if (bnd) excl_idle_win[w]++; else nonb_idle_win[w]++;
                        if (c0count < 25000) { if (bnd) excl_idle_keep++; else nonb_idle_keep++; }
                        else { if (bnd) excl_idle_post++; else nonb_idle_post++; }
                    }
                } else {
                    qs.on_recv(t, false);
                }
                last0 = t;
                c0count++;
                pend0 = false;
                int64_t k = (sc.sw >= 0 && c0count >= sc.sw) ? sc.klo : sc.khi;
                int64_t d = std::max(qs.budget_ns(), k);
                awake_until = t + d;
                if (c0count % 25 == 0) { samples.push_back(qs.budget_ns()); sample_idx.push_back(c0count); }
                i0++;
            } else {
                pend1 = false;
                int64_t k = (sc.sw >= 0 && c0count >= sc.sw) ? sc.klo : sc.khi;
                int64_t d = std::max((int64_t)40000, k);
                awake_until = t + d;
                i1++;
            }
        }
        printf("  %s%s: budget by 5k-msg window:", sc.name, sc.hx > 0 ? " (holes in c1 schedule)" : "");
        for (int w = 0; w < 10; w++) {
            std::vector<int64_t> bv;
            for (size_t j = 0; j < samples.size(); j++)
                if (sample_idx[j] >= w * 5000 && sample_idx[j] < (w + 1) * 5000) bv.push_back(samples[j]);
            double m = bv.empty() ? -1 : (double)pct(bv, 0.50);
            printf(" %.0f", m);
        }
        printf(" ns | f by window:");
        for (int w = 0; w < 10; w++) {
            long nb = nonb_idle_win[w], ex = excl_idle_win[w];
            double f = (nb + ex > 0) ? (double)nb / (double)(nb + ex) : -1;
            printf(" %.2f", f);
        }
        double fk = (nonb_idle_keep + excl_idle_keep > 0) ? (double)nonb_idle_keep / (double)(nonb_idle_keep + excl_idle_keep) : -1;
        double fp = (nonb_idle_post + excl_idle_post > 0) ? (double)nonb_idle_post / (double)(nonb_idle_post + excl_idle_post) : -1;
        printf(" | f keeper-alive %.2f | f post-keeper %.2f | q_final %.0f ns\n", fk, fp, (double)qs.cached_q);
    }
}

// W48 Part D: 홍수 크기 절벽 시뮬레이션 — 결정적 간격 스트림으로
// QuantState를 돌려 0-간격 홍수가 분위수 q를 절벽 아래로 미는 데
// 몇 개가 필요한지 잰다. 간격 스트림: BURST5 정상 패턴
// (15,15,15,15,140/340-경계) 반복. 키퍼 생존 중(c0 < 25,000)에는
// 유휴 간격의 90%가 비경계(f=0.9, W43 실측 대역)라 q가 유휴 수준으로
// 올라가고, 키퍼 사망 뒤에는 유휴 간격이 전부 경계가 된다. 홍수는
// 메시지 35,000번부터 F개의 0-간격(비경계, 드레인)으로, 정상 패턴의
// 그 구간 간격을 대체한다. 스톨 직후 첫 간격(~스톨 길이, 경계, 제외됨)은
// 링에 안 들어가므로 시뮬레이션에서 생략한다 — q에는 영향이 없다.
// 모드 6(T100MAX)과 모드 7(T100CAP), R75(유휴 140us)와 R37.5(유휴 340us).
// 예측: p90이 유휴 아래로 떨어지려면 홍수가 링(1000개)의 유휴 비중을
// 10% 아래로 밀어야 한다 — 이상적 혼합(유휴 20%)에서 F* = 500.
// F < F*면 q가 ~유휴로 회복, F > F*면 q가 ~15us로 붕괴하고 경계 유휴가
// 제외돼 회복하지 않는다. R37.5-T100CAP은 홍수 없이도 창 5에서 무너진다
// (W47 P1 재현 — 상한 150us < 유휴 340us).
static void sim_stall_flood() {
    printf("\n########## Part D: simulation — flood-size cliff (deterministic gap stream through QuantState) ##########\n");
    printf("  gap stream: BURST5 (15,15,15,15,140/340) x N; keeper alive c0<25000 (f=0.9: 9/10 idle gaps non-boundary); after keeper death all idle gaps boundary\n");
    printf("  flood of F zero-gaps (non-boundary, drain) replacing msgs [35000,35000+F); budget sampled every 25 gaps; q_init 20us; ring 1000, refresh 100, q=0.90\n");
    const long floods[] = {0, 25, 125, 250, 400, 450, 500, 550, 750, 1000};
    for (int rate = 0; rate < 2; rate++) {
        int64_t idle_ns = (rate == 0) ? 140000 : 340000;
        const char* rname = (rate == 0) ? "R75 " : "R37.5";
        for (int mode = 6; mode <= 7; mode++) {
            const char* mname = (mode == 6) ? "T100MAX" : "T100CAP";
            printf("  %s %s (idle %.0f us):\n", rname, mname, (double)idle_ns / 1000.0);
            for (long F : floods) {
                QuantState qs;
                qs.init(1000, 100, false, 0.90, 20000);
                qs.owd_ns = 0;
                qs.exclude_mode = mode;
                int64_t t = 0;
                long idx = 0;  // gap-event index (= message index; flood gaps replace normal gaps 1:1)
                std::vector<int64_t> samples;
                std::vector<long> sidx;
                auto feed_gap = [&](int64_t gap, bool is_b) {
                    t += gap;
                    qs.on_recv(t, is_b);
                    idx++;
                    if (idx % 25 == 0) { samples.push_back(qs.budget_ns()); sidx.push_back(idx); }
                };
                for (long i = 1; i < 50000; i++) {
                    if (i >= 35000 && i < 35000 + F) { feed_gap(0, false); continue; }
                    bool idle = (i % 5 == 0);
                    int64_t gap = idle ? idle_ns : 15000;
                    bool is_b;
                    if (!idle) is_b = false;
                    else if (i < 25000) is_b = ((i / 5) % 10 == 9);  // f=0.9 during keeper phase
                    else is_b = true;  // after keeper death, all idle gaps are boundary
                    feed_gap(gap, is_b);
                }
                auto win_med = [&](int w) -> double {
                    std::vector<int64_t> bv;
                    for (size_t j = 0; j < samples.size(); j++)
                        if (sidx[j] >= w * 5000 && sidx[j] < (w + 1) * 5000) bv.push_back(samples[j]);
                    if (bv.empty()) return -1;
                    return (double)pct(bv, 0.50);
                };
                printf("    F=%4ld: budget win4 %.0f win5 %.0f win6 %.0f win7 %.0f win8 %.0f win9 %.0f | q_final %.0f ns | %s\n",
                       F, win_med(4), win_med(5), win_med(6), win_med(7), win_med(8), win_med(9),
                       (double)qs.cached_q, qs.cached_q < 47000 ? "COLLAPSED" : (qs.cached_q > 100000 ? "frozen" : "partial"));
            }
        }
    }
}

struct Result {
    double makespan_ns, busy_ns, sender_busy_ns, lat_mean, lat_p50, lat_p99, lat_max;
    double lag_p50, lag_p99, lag_max;
    double lat_p50_c0, lat_p50_c1, lag_p50_c0, lag_p50_c1;  // 연결별 p50 (-1이면 없음)
    // W43: 송신 lag 꼬리 — 60us 초과(스핀 데드라인 200us를 넘는 c0 도착 공백을 만들 수 있는 수준) 및 1ms 초과 횟수 (연결별).
    long lag_over60_c0, lag_over60_c1, lag_over1ms_c0, lag_over1ms_c1;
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
    double kept_p50, kept_p10, kept_p90;                      // 임계값 아래라 남은 경계 간격 분포 (-1이면 없음)
    long kept_count;
    long zero_budget;
    long refresh_calls;
    // W37: 연결별 분위수 전용 — 연결별 예산 p50/최종 분위수/스핀 비중 (-1이면 없음)
    double budget_p50_c0, budget_p50_c1, q_final_c0, q_final_c1, spin_frac_c0, spin_frac_c1;
    // W42: c0 절벽 진단 — 비경계 유휴 간격 비중 f와 최종 윈도우 유휴 비중, 예산 전이(early/steady).
    long nonb_idle_c0, excl_idle_c0;
    double f_c0, win_idle_frac_c0, budget_early_c0, budget_steady_c0;
    // W44: 시간대(200ms)별 송신 lag/송신 간격 진단. 시간대 w는 스케줄 시각
    // [w*200ms,(w+1)*200ms)에 대응한다 (c0 창 w와 같은 시간대).
    // lag_bin: lag p50/p99, >60us/>100us/>1ms 개수. sendgap: 연속 송신
    // 반환 시각의 차이 — 구멍(스케줄 침묵)은 간격에만 보이고 lag에는 안 보인다.
    double lag_p50_bin[10][2], lag_p99_bin[10][2];
    long lag_over60_bin[10][2], lag_over100_bin[10][2], lag_over1ms_bin[10][2];
    long sendgap_over40_bin[10][2], sendgap_over100_bin[10][2], sendgap_over500_bin[10][2];
    int64_t sendgap_max_bin[10][2];
    int64_t silence100_bin[10][2];  // 송신 간격 중 100us 초과분의 합 (침묵 총량)
    // W44: 수신단 창별 CPU/벽시계 — 창 w = c0 [w*5k,(w+1)*5k) 구간.
    int64_t rx_cpu_win[10], rx_wall_win[10];
    long rx_eagain_win[10];
    long rx_recv_win[10];  // W49: 창별 recv 호출 수 (드레인 확산 진단)
    // W44: 1k-메시지 창 f 궤적 (c0, 50개 창) — 하락이 창 4 안에서 어디에 집중되는지 본다.
    double f_win1k_c0[50];
    long nonb_win1k_c0[50], excl_win1k_c0[50];
    long hole_n;  // W44: 삽입한 c1 스케줄 구멍 개수
    // W43: 5k-message windows — budget p50 + f trajectory (switch points 10k/25k/30k and keeper death at 25k all fall on 5k boundaries).
    double budget_win10_c0[10], f_win10_c0[10];
    long nonb_win10_c0[10], excl_win10_c0[10];
    long zero_win10_c0[10];  // W48: 창별 1us 미만 간격 수 (드레인 홍수 발자국 — 스톨 뒤 백로그 드레인 규모)
    double excl_p50_win10_c0[10];  // W43: 창별 제외 유휴 간격 중앙값 — 전환 직전 창의 경계 간격이 보통 유휴(~146us)인지 스톨성(ms)인지 가리는 진단.
    // W39: replay 분해 — 연결별 (전역 모드는 c0만). A=임계값 규칙(온라인 재현),
    // B=경계 전부 제외, C=제외 없음. nonb = 비경계 간격 분포.
    double replayA_c0, replayB_c0, replayC_c0, replayA_c1, replayB_c1, replayC_c1;
    double nonb_p50_c0, nonb_p90_c0, nonb_p50_c1, nonb_p90_c1;
    long kept_n_c0, kept_n_c1, excl_n_c0, excl_n_c1;
    double kept_p50_c0, kept_p50_c1, excl_p50_c0, excl_p50_c1;
    // W36: 회복 추적. recovery_idx = 예산이 정상 수준(steady)의 80%에 처음 도달한
    // 메시지 번호 (-1이면 50,000개 안에 회복 안 됨). recovery_idx_s = 5개 연속
    // 표본이 기준 위에 머문 시작점. steady_budget = 정상 수준 (냉시동: 표본
    // idx>=30000의 중앙값 / 스톨: 스톨 전 [20000,25000) 구간의 중앙값).
    long recovery_idx, recovery_idx_s;
    double steady_budget, pre_budget;
};

static Result run_once(int nconns, const std::vector<int>& patterns, int rx_mode,
                       int64_t spin_budget_ns, double alpha, int rep,
                       int64_t offset_ns, bool split,
                       int qwin, int qrefresh, bool qsort, double qquant, int sample_every,
                       int64_t q_init_ns, int stall_at, int64_t stall_ns, int rec_mode,
                       int64_t k_lo_ns, long switch_at,
                       long hole_start, long hole_end, long hole_every, int64_t hole_extra_ns,
                       int load_pct, long rx_stall_at, int64_t rx_stall_ns,
                       int load_win_pct, long load_win_start_at, int64_t load_win_dur_ns) {  // W48: 수신단 스톨 (c0 수신 수, ns); W49: 창 단위 부하 (듀티%, 시작 c0 수, 지속 ns)
    int total = nconns * NMSG_PER_CONN;
    ConnSet cs = make_conns(nconns);
    int64_t t0 = now_ns();
    g_load_go.store(false, std::memory_order_relaxed);  // W49: 창 단위 부하 트리거 초기화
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
                             qwin, qrefresh, qsort, qquant, sample_every, q_init_ns, k_lo_ns, switch_at,
                             rx_stall_at, rx_stall_ns, load_win_start_at);
        }
    } else {
        rxs.emplace_back(receiver_fn, cs.srv, t0, rx_mode, spin_budget_ns, alpha, &st, 1,
                         qwin, qrefresh, qsort, qquant, sample_every, q_init_ns, k_lo_ns, switch_at,
                         rx_stall_at, rx_stall_ns, load_win_start_at);
    }
    while (now_ns() - t0 < 2000000) { /* 2ms 대기: t0 기준은 유지 */ }
    t0 = now_ns();
    // 송신 스케줄: 연결마다 같은 패턴, 포아송은 rep별 시드(모드 간 동일 패턴).
    // 오프셋: 연결 c의 스케줄 전체를 c*offset_ns만큼 뒤로 민다.
    std::vector<std::vector<int64_t>> scheds;
    for (int c = 0; c < nconns; c++)
        scheds.push_back(build_sched(patterns[c], t0 + (int64_t)c * offset_ns, 0xC0FFEEULL + (uint64_t)rep * 7919ULL + (uint64_t)c));
    // W44: c1 스케줄 구멍 — [hole_start,hole_end) 구간의 every번째 간격마다
    // extra_ns를 삽입한다. 송신단은 구멍 뚫린 스케줄에 맞춰 페이싱하므로
    // 백로그/홍수가 없고, 수신단은 깨끗한 침묵만 본다.
    long hole_n = 0;
    if (nconns > 1 && hole_extra_ns > 0 && hole_every > 0 && hole_end > hole_start) {
        int64_t shift = 0;
        for (int i = 1; i < NMSG_PER_CONN; i++) {
            if (i >= hole_start && i < hole_end && (i % hole_every) == 0) { shift += hole_extra_ns; hole_n++; }
            if (shift != 0) scheds[1][i] += shift;
        }
        printf("  [run_once] c1 schedule holes: %ld holes of %lld ns in msgs [%ld,%ld) every %ld -> c1 stream stretched by %lld ns\n", hole_n, (long long)hole_extra_ns, hole_start, hole_end, hole_every, (long long)shift);
        fflush(stdout);
    }
    // W44: 수신단 CPU 부하 — CPU 1에 10ms 주기로 load_pct%만큼 바쁜 스레드를
    // 둬 스로틀을 재현한다. 수신단과 같은 CPU를 쓰므로 스핀 루프가 통째로
    // 얼었다 깨어난다. cgroup 쿼터(1.5코어)도 함께 더 먹는다.
    std::atomic<bool> load_stop{false};
    std::thread load_th;
    if (load_pct > 0) {
        load_th = std::thread([&]() {
            pin(1);
            int64_t busy_ns = (int64_t)load_pct * 100000LL;  // 주기 10ms 중 바쁜 시간
            while (!load_stop.load(std::memory_order_relaxed)) {
                int64_t end = now_ns() + busy_ns;
                volatile long x = 0;
                while (now_ns() < end) { for (int k = 0; k < 1000; k++) x += k; }
                (void)x;
                int64_t sl = 10000000LL - busy_ns;
                if (sl > 0) { timespec ts{0, sl}; nanosleep(&ts, nullptr); }
            }
        });
    }
    // W49: 창 단위 수신단 부하 — CPU 1에 10ms 주기로 load_win_pct%만큼 바쁜
    // 스레드를 둔다. 수신 스레드가 c0 수신 수 load_win_start_at번에 닿으면
    // g_load_go가 세팅되고, 그때부터 load_win_dur_ns 동안만 부하를 건다.
    // W44의 전 구간 부하와 달리 부하 구간이 끝나면 스레드가 스스로 끝난다.
    // 안전장치: 트리거가 30초 안에 안 오면 스레드가 스스로 종료한다
    // (수신단이 c0 30,000번에 못 닿는 비정상 실행에서 join 교착 방지).
    std::thread load_win_th;
    if (load_win_pct > 0) {
        load_win_th = std::thread([&]() {
            pin(1);
            while (!g_load_go.load(std::memory_order_relaxed)) {
                if (now_ns() - t0 > 30000000000LL) return;
                timespec ts{0, 100000};
                nanosleep(&ts, nullptr);
            }
            int64_t lw_start = now_ns();
            printf("  [load-win] START duty %d%% for %lld ms (wall %.1f ms after t0)\n",
                   load_win_pct, (long long)(load_win_dur_ns / 1000000LL), (double)(lw_start - t0) / 1e6);
            fflush(stdout);
            int64_t busy_ns = (int64_t)load_win_pct * 100000LL;  // 주기 10ms 중 바쁜 시간
            while (now_ns() - lw_start < load_win_dur_ns) {
                int64_t end = now_ns() + busy_ns;
                volatile long x = 0;
                while (now_ns() < end) { for (int k = 0; k < 1000; k++) x += k; }
                (void)x;
                int64_t sl = 10000000LL - busy_ns;
                if (sl > 0) { timespec ts{0, sl}; nanosleep(&ts, nullptr); }
            }
            printf("  [load-win] END after %.1f ms\n", (double)(now_ns() - lw_start) / 1e6);
            fflush(stdout);
        });
    }
    std::vector<int64_t> done_ns(nconns, 0), sender_cpu(nconns, 0);
    std::vector<long> sc(nconns, 0);
    std::vector<std::vector<int64_t>> lags(nconns);
    std::vector<std::thread> txs;
    for (int c = 0; c < nconns; c++)
        txs.emplace_back(sender_fn, cs.cli[c], c, std::cref(scheds[c]), &done_ns[c], &sender_cpu[c], &sc[c], &lags[c], stall_at, stall_ns);
    for (auto& t : txs) t.join();
    for (auto& t : rxs) t.join();
    if (load_pct > 0) { load_stop.store(true, std::memory_order_relaxed); load_th.join(); }  // W44
    if (load_win_pct > 0) load_win_th.join();  // W49 (부하 구간이 끝나면 스레드가 스스로 종료한다)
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
            st.kept_boundary_gaps.insert(st.kept_boundary_gaps.end(),
                                         split_st[c].kept_boundary_gaps.begin(), split_st[c].kept_boundary_gaps.end());
            // W39: split 수신단의 연결별 상태도 합친다 (각 스레드는 자기 연결 1개만 보므로 [0]번이 그 연결이다).
            if (st.budget_samples_c.size() <= (size_t)c) {
                st.budget_samples_c.resize(nconns);
                st.budget_sample_idx_c.resize(nconns);
                st.q_final_c.resize(nconns);
                st.spin_msgs_c.resize(nconns, 0);
                st.epoll_msgs_c.resize(nconns, 0);
                st.gap_log_c.resize(nconns);
                st.excluded_gaps_c.resize(nconns);
                st.kept_boundary_gaps_c.resize(nconns);
            }
            if (!split_st[c].budget_samples_c.empty()) {
                st.budget_samples_c[c] = split_st[c].budget_samples_c[0];
                st.budget_sample_idx_c[c] = split_st[c].budget_sample_idx_c[0];
            }
            if (!split_st[c].q_final_c.empty()) st.q_final_c[c] = split_st[c].q_final_c[0];
            if (!split_st[c].spin_msgs_c.empty()) st.spin_msgs_c[c] = split_st[c].spin_msgs_c[0];
            if (!split_st[c].epoll_msgs_c.empty()) st.epoll_msgs_c[c] = split_st[c].epoll_msgs_c[0];
            if (!split_st[c].gap_log_c.empty()) st.gap_log_c[c] = split_st[c].gap_log_c[0];
            if (!split_st[c].excluded_gaps_c.empty()) st.excluded_gaps_c[c] = split_st[c].excluded_gaps_c[0];
            if (!split_st[c].kept_boundary_gaps_c.empty()) st.kept_boundary_gaps_c[c] = split_st[c].kept_boundary_gaps_c[0];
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
    if ((nconns == 1 && patterns[0] == 3 || rec_mode == 2) && !split) {
        // SWITCH(패턴 3)와 스톨( rec_mode 2) 모두 메시지 25,000번을 경계로
        // 예산 창을 나눈다 — 경계는 [0,25k) [25k,25.1k) [25.1k,25.5k)
        // [25.5k,26.5k) [26.5k,30k) [30k,50k)로 동일하다.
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
    r.hole_n = hole_n;
    // W44/W45: 시간대별 lag/송신 간격 진단. 시간대 w는 스케줄 시각 기준이라
    // c0 창 w와 같은 시간대를 본다. W45: 빈 너비는 c1 수명의 1/5
    // (bin_ns = 50000 * c1 평균 간격 / 5; R75 200ms = W44와 동일).
    // 비례 셀에서는 c1이 5개 빈(1.0s@R75), c0이 10개 빈을 채운다.
    // 1:1 셀에서는 c0·c1 수명이 같아 c0 빈 5-9는 비어 있다.
    int64_t bin_ns = (int64_t)NMSG_PER_CONN * pattern_mean_ns(nconns > 1 ? patterns[1] : patterns[0]) / 5;
    for (int w = 0; w < 10; w++) for (int c = 0; c < 2; c++) {
        r.lag_p50_bin[w][c] = r.lag_p99_bin[w][c] = -1;
        r.lag_over60_bin[w][c] = r.lag_over100_bin[w][c] = r.lag_over1ms_bin[w][c] = 0;
        r.sendgap_over40_bin[w][c] = r.sendgap_over100_bin[w][c] = r.sendgap_over500_bin[w][c] = 0;
        r.sendgap_max_bin[w][c] = -1; r.silence100_bin[w][c] = 0;
    }
    for (int c = 0; c < nconns && c < 2; c++) {
        std::vector<int64_t> lg_bin[10];
        for (int i = 0; i < NMSG_PER_CONN; i++) {
            int w = (int)((scheds[c][i] - t0) / bin_ns);
            if (w < 0) w = 0; if (w > 9) w = 9;
            lg_bin[w].push_back(lags[c][i]);
            if (lags[c][i] > 60000) r.lag_over60_bin[w][c]++;
            if (lags[c][i] > 100000) r.lag_over100_bin[w][c]++;
            if (lags[c][i] > 1000000) r.lag_over1ms_bin[w][c]++;
            if (i + 1 < NMSG_PER_CONN) {
                int64_t gap = (scheds[c][i+1] + lags[c][i+1]) - (scheds[c][i] + lags[c][i]);
                if (gap > 40000) r.sendgap_over40_bin[w][c]++;
                if (gap > 100000) { r.sendgap_over100_bin[w][c]++; r.silence100_bin[w][c] += (gap - 100000); }
                if (gap > 500000) r.sendgap_over500_bin[w][c]++;
                if (gap > r.sendgap_max_bin[w][c]) r.sendgap_max_bin[w][c] = gap;
            }
        }
        for (int w = 0; w < 10; w++)
            if (!lg_bin[w].empty()) { r.lag_p50_bin[w][c] = (double)pct(lg_bin[w], 0.50); r.lag_p99_bin[w][c] = (double)pct(lg_bin[w], 0.99); }
    }
    // W43: 송신 lag 꼬리 개수 (전송 지체가 수신단 수면을 만드는지 보는 진단).
    auto cnt_over = [](const std::vector<int64_t>& v, int64_t thr) { long n = 0; for (int64_t x : v) if (x > thr) n++; return n; };
    r.lag_over60_c0 = lags.size() > 0 ? cnt_over(lags[0], 60000) : -1;
    r.lag_over60_c1 = lags.size() > 1 ? cnt_over(lags[1], 60000) : -1;
    r.lag_over1ms_c0 = lags.size() > 0 ? cnt_over(lags[0], 1000000) : -1;
    r.lag_over1ms_c1 = lags.size() > 1 ? cnt_over(lags[1], 1000000) : -1;
    r.budget_p10 = r.budget_p50 = r.budget_p90 = r.ewma_final = r.q_final = -1;
    r.exit_p10 = r.exit_p50 = r.exit_p90 = -1;
    r.excluded_p10 = r.excluded_p50 = r.excluded_p90 = -1;
    r.excluded_count = (long)st.excluded_gaps.size();
    r.kept_count = (long)st.kept_boundary_gaps.size();
    r.kept_p10 = r.kept_p50 = r.kept_p90 = -1;
    if (!st.kept_boundary_gaps.empty()) {
        std::vector<int64_t> kg = st.kept_boundary_gaps;
        r.kept_p10 = (double)pct(kg, 0.10);
        r.kept_p50 = (double)pct(kg, 0.50);
        r.kept_p90 = (double)pct(kg, 0.90);
    }
    r.zero_budget = 0;
    r.refresh_calls = 0;
    // W37: 연결별 분위수 전용 결과 — 연결별 예산 p50/최종 분위수/스핀 비중.
    r.budget_p50_c0 = r.budget_p50_c1 = r.q_final_c0 = r.q_final_c1 = -1;
    r.spin_frac_c0 = r.spin_frac_c1 = -1;
    r.nonb_idle_c0 = r.excl_idle_c0 = 0;
    r.f_c0 = r.win_idle_frac_c0 = r.budget_early_c0 = r.budget_steady_c0 = -1;
    for (int w = 0; w < 10; w++) { r.budget_win10_c0[w] = r.f_win10_c0[w] = -1; r.nonb_win10_c0[w] = r.excl_win10_c0[w] = 0; r.excl_p50_win10_c0[w] = -1; r.zero_win10_c0[w] = 0; }
    // W39: replay 분해 기본값.
    r.replayA_c0 = r.replayB_c0 = r.replayC_c0 = r.replayA_c1 = r.replayB_c1 = r.replayC_c1 = -1;
    r.nonb_p50_c0 = r.nonb_p90_c0 = r.nonb_p50_c1 = r.nonb_p90_c1 = -1;
    r.kept_n_c0 = r.kept_n_c1 = r.excl_n_c0 = r.excl_n_c1 = 0;
    r.kept_p50_c0 = r.kept_p50_c1 = r.excl_p50_c0 = r.excl_p50_c1 = -1;
    if (rx_mode == 14 || rx_mode == 15 || rx_mode == 16 || rx_mode == 17 || rx_mode == 18 || rx_mode == 19 || rx_mode == 20 || rx_mode == 21 || rx_mode == 22 || rx_mode == 23) {
        if (st.budget_samples_c.size() > 0 && !st.budget_samples_c[0].empty()) {
            std::vector<int64_t> b0 = st.budget_samples_c[0];
            r.budget_p50_c0 = (double)pct(b0, 0.50);
        }
        if (st.budget_samples_c.size() > 1 && !st.budget_samples_c[1].empty()) {
            std::vector<int64_t> b1 = st.budget_samples_c[1];
            r.budget_p50_c1 = (double)pct(b1, 0.50);
        }
        if (st.q_final_c.size() > 0) r.q_final_c0 = st.q_final_c[0];
        if (st.q_final_c.size() > 1) r.q_final_c1 = st.q_final_c[1];
        if (st.spin_msgs_c.size() > 0)
            r.spin_frac_c0 = st.spin_msgs_c[0] / (double)(st.spin_msgs_c[0] + st.epoll_msgs_c[0] + 1);
        if (st.spin_msgs_c.size() > 1)
            r.spin_frac_c1 = st.spin_msgs_c[1] / (double)(st.spin_msgs_c[1] + st.epoll_msgs_c[1] + 1);
        r.refresh_calls = st.refresh_calls;
        if (!st.excluded_gaps.empty()) {
            std::vector<int64_t> eg = st.excluded_gaps;
            r.excluded_p10 = (double)pct(eg, 0.10);
            r.excluded_p50 = (double)pct(eg, 0.50);
            r.excluded_p90 = (double)pct(eg, 0.90);
        }
    }
    // W39: replay 분해. 연결별 모드는 연결별 간격 로그로, 전역 분위수
    // 모드는 전역 간격 로그(단일 연결이면 그 연결의 스트림)로 계산한다.
    // A가 온라인 예산 p50과 어긋나면 replay 기계가 틀린 것이다.
    if (rx_mode == 14 || rx_mode == 15 || rx_mode == 16 || rx_mode == 17 || rx_mode == 18 || rx_mode == 19 || rx_mode == 20 || rx_mode == 21 || rx_mode == 22 || rx_mode == 23) {
        if (st.gap_log_c.size() > 0 && !st.gap_log_c[0].empty()) {
            ReplayRes rp = replay_gaps(st.gap_log_c[0], qwin, qrefresh, qquant, q_init_ns, sample_every, (rx_mode == 23) ? 150000 : (rx_mode == 21 || rx_mode == 22) ? 100000 : 50000, (rx_mode == 23) ? 7 : 0);
            r.replayA_c0 = rp.a_p50; r.replayB_c0 = rp.b_p50; r.replayC_c0 = rp.c_p50;
            r.nonb_p50_c0 = rp.nonb_p50; r.nonb_p90_c0 = rp.nonb_p90;
            r.kept_n_c0 = rp.kept_n; r.kept_p50_c0 = rp.kept_p50;
            r.excl_n_c0 = rp.excl_n; r.excl_p50_c0 = rp.excl_p50;
        }
        if (st.gap_log_c.size() > 1 && !st.gap_log_c[1].empty()) {
            ReplayRes rp = replay_gaps(st.gap_log_c[1], qwin, qrefresh, qquant, q_init_ns, sample_every, (rx_mode == 23) ? 150000 : (rx_mode == 21 || rx_mode == 22) ? 100000 : 50000, (rx_mode == 23) ? 7 : 0);
            r.replayA_c1 = rp.a_p50; r.replayB_c1 = rp.b_p50; r.replayC_c1 = rp.c_p50;
            r.nonb_p50_c1 = rp.nonb_p50; r.nonb_p90_c1 = rp.nonb_p90;
            r.kept_n_c1 = rp.kept_n; r.kept_p50_c1 = rp.kept_p50;
            r.excl_n_c1 = rp.excl_n; r.excl_p50_c1 = rp.excl_p50;
        }
    }
    // W42: c0 절벽 진단. gap_log_c[0]은 c0의 부호 있는 간격 로그 (음수=경계 간격).
    // 유휴 간격은 140us라 100us 문턱으로 짧은 간격(15us)과 분리한다.
    // f = 비경계 유휴 간격 / 전체 유휴 간격. 최종 윈도우 유휴 비중은
    // 윈도우에 들어간 마지막 1000개 간격 중 100us 초과 비중이다.
    if ((rx_mode == 16 || rx_mode == 19 || rx_mode == 20 || rx_mode == 21 || rx_mode == 22 || rx_mode == 23) && st.gap_log_c.size() > 0 && !st.gap_log_c[0].empty()) {
        long nonb_idle = 0, excl_idle = 0;
        for (int64_t e : st.gap_log_c[0]) {
            if (e > 100000) nonb_idle++;
            else if (e < -100000) excl_idle++;
        }
        r.nonb_idle_c0 = nonb_idle;
        r.excl_idle_c0 = excl_idle;
        if (nonb_idle + excl_idle > 0) r.f_c0 = (double)nonb_idle / (double)(nonb_idle + excl_idle);
        long win_n = 0, win_idle = 0;
        int64_t win_thr = (rx_mode == 23) ? 150000 : (rx_mode == 21 || rx_mode == 22) ? 100000 : 50000;  // W46: T100 모드의 제외 문턱, W47: CAP 모드는 상한 150us (최종 윈도우의 제외 판정 근사치 — 문턱이 q에 따라 100~150us를 오가므로, 붕괴 상태에서는 정확하고 얼어붙은 상태에서는 경계 유휴를 윈도우에 있는 것으로 셈)
        for (auto it = st.gap_log_c[0].rbegin(); it != st.gap_log_c[0].rend() && win_n < 1000; ++it) {
            int64_t e = *it;
            if (e < 0 && -e > win_thr) continue;  // 제외된 간격은 윈도우에 없음
            win_n++;
            if (e > 100000) win_idle++;
        }
        if (win_n > 0) r.win_idle_frac_c0 = (double)win_idle / (double)win_n;
        // 예산 전이: early = 표본 idx [1000,5000), steady = idx>=30000 (c0 연결별 표본).
        if (st.budget_samples_c.size() > 0 && !st.budget_samples_c[0].empty()) {
            std::vector<int64_t> early, steady;
            for (size_t k = 0; k < st.budget_samples_c[0].size(); k++) {
                long idx = st.budget_sample_idx_c[0][k];
                if (idx >= 1000 && idx < 5000) early.push_back(st.budget_samples_c[0][k]);
                else if (idx >= 30000) steady.push_back(st.budget_samples_c[0][k]);
            }
            if (!early.empty()) r.budget_early_c0 = (double)pct(early, 0.50);
            if (!steady.empty()) r.budget_steady_c0 = (double)pct(steady, 0.50);
        }
        // W43: 5k-메시지 창별 궤적. gap_log[j]는 메시지 j+1 앞의 간격이라
        // 창 경계가 1개 어긋날 수 있으나 진단용으로는 충분하다.
        for (int w = 0; w < 10; w++) {
            long nb = 0, ex = 0, z = 0;  // W48: z = 1us 미만 간격 (드레인 홍수 발자국)
            std::vector<int64_t> exg;  // W43: 이 창의 제외 유휴 간격 크기 분포 (중앙값으로 스톨성인지 판정)
            size_t lo = (size_t)w * 5000, hi = std::min((size_t)(w + 1) * 5000, st.gap_log_c[0].size());
            for (size_t j = lo; j < hi; j++) {
                int64_t e = st.gap_log_c[0][j];
                if (e > 100000) nb++;
                else if (e < -100000) { ex++; exg.push_back(-e); }
                if (e > -1000 && e < 1000) z++;
            }
            r.nonb_win10_c0[w] = nb; r.excl_win10_c0[w] = ex; r.zero_win10_c0[w] = z;
            if (nb + ex > 0) r.f_win10_c0[w] = (double)nb / (double)(nb + ex);
            if (!exg.empty()) r.excl_p50_win10_c0[w] = (double)pct(exg, 0.50);
        }
        if (st.budget_samples_c.size() > 0 && !st.budget_samples_c[0].empty()) {
            for (int w = 0; w < 10; w++) {
                std::vector<int64_t> bv;
                for (size_t k = 0; k < st.budget_samples_c[0].size(); k++) {
                    long idx = st.budget_sample_idx_c[0][k];
                    if (idx >= w * 5000 && idx < (w + 1) * 5000) bv.push_back(st.budget_samples_c[0][k]);
                }
                if (!bv.empty()) r.budget_win10_c0[w] = (double)pct(bv, 0.50);
            }
        }
    }
    // W44: 1k-메시지 창 f 궤적 + 수신단 창별 CPU/벽시계/EAGAIN.
    for (int w = 0; w < 50; w++) { r.f_win1k_c0[w] = -1; r.nonb_win1k_c0[w] = r.excl_win1k_c0[w] = 0; }
    for (int w = 0; w < 10; w++) { r.rx_cpu_win[w] = -1; r.rx_wall_win[w] = -1; r.rx_eagain_win[w] = -1; r.rx_recv_win[w] = -1; }
    if ((rx_mode == 16 || rx_mode == 19 || rx_mode == 20 || rx_mode == 21 || rx_mode == 22 || rx_mode == 23) && st.gap_log_c.size() > 0 && !st.gap_log_c[0].empty()) {
        for (int w = 0; w < 50; w++) {
            long nb = 0, ex = 0;
            size_t lo = (size_t)w * 1000, hi = std::min((size_t)(w + 1) * 1000, st.gap_log_c[0].size());
            for (size_t j = lo; j < hi; j++) {
                int64_t e = st.gap_log_c[0][j];
                if (e > 100000) nb++; else if (e < -100000) ex++;
            }
            r.nonb_win1k_c0[w] = nb; r.excl_win1k_c0[w] = ex;
            if (nb + ex > 0) r.f_win1k_c0[w] = (double)nb / (double)(nb + ex);
        }
    }
    if (st.win_recorded > 0) {
        for (int w = 0; w < 10; w++) {
            if (w + 1 < st.win_recorded) {
                r.rx_wall_win[w] = st.win_wall_ns[w+1] - st.win_wall_ns[w];
                r.rx_cpu_win[w] = st.win_cpu_ns[w+1] - st.win_cpu_ns[w];
                r.rx_eagain_win[w] = st.win_eagain[w+1] - st.win_eagain[w];
                r.rx_recv_win[w] = st.win_recv[w+1] - st.win_recv[w];  // W49
            }
        }
    }
    if (rx_mode == 5 || rx_mode == 7 || rx_mode == 9 || rx_mode == 11 || rx_mode == 12 || rx_mode == 13) {
        if (!st.gap_log.empty()) {
            ReplayRes rp = replay_gaps(st.gap_log, qwin, qrefresh, qquant, q_init_ns, sample_every);
            r.replayA_c0 = rp.a_p50; r.replayB_c0 = rp.b_p50; r.replayC_c0 = rp.c_p50;
            r.nonb_p50_c0 = rp.nonb_p50; r.nonb_p90_c0 = rp.nonb_p90;
            r.kept_n_c0 = rp.kept_n; r.kept_p50_c0 = rp.kept_p50;
            r.excl_n_c0 = rp.excl_n; r.excl_p50_c0 = rp.excl_p50;
        }
    }
    if (rx_mode == 4 || rx_mode == 5 || rx_mode == 6 || rx_mode == 7 || rx_mode == 8 || rx_mode == 9 || rx_mode == 10 || rx_mode == 11 || rx_mode == 12 || rx_mode == 13) {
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
    // W36: 회복 추적. 정상 수준(steady)은 자기 보정 기준이다 — 냉시동은
    // 표본 idx>=30000의 중앙값, 스톨은 스톨 전 [20000,25000) 구간의 중앙값.
    // 회복 = 예산이 steady의 80%에 처음 도달한 표본의 메시지 번호.
    // steady가 0이면(얼어붙음) thr=0이라 회복을 -1(없음)로 둔다.
    r.recovery_idx = r.recovery_idx_s = -1;
    r.steady_budget = r.pre_budget = -1;
    if (rec_mode != 0 && (rx_mode == 4 || rx_mode == 5 || rx_mode == 6 || rx_mode == 7 || rx_mode == 8 || rx_mode == 9 || rx_mode == 10 || rx_mode == 11 || rx_mode == 12 || rx_mode == 13)) {
        std::vector<int64_t> ref;
        for (size_t k = 0; k < st.budget_samples.size(); k++) {
            long idx = st.budget_sample_idx[k];
            if (rec_mode == 1 ? idx >= 30000 : (idx >= 20000 && idx < 25000))
                ref.push_back(st.budget_samples[k]);
        }
        if (!ref.empty()) {
            double steady = (double)pct(ref, 0.50);
            r.steady_budget = steady;
            r.pre_budget = steady;
            double thr = 0.8 * steady;
            if (thr > 0) {
                long start_idx = (rec_mode == 1) ? 0 : 25100;
                int run = 0;
                for (size_t k = 0; k < st.budget_samples.size(); k++) {
                    long idx = st.budget_sample_idx[k];
                    if (idx < start_idx) continue;
                    if (st.budget_samples[k] >= (int64_t)thr) {
                        if (r.recovery_idx < 0) r.recovery_idx = idx;
                        if (++run >= 5) { r.recovery_idx_s = idx - 4 * (long)sample_every; break; }
                    } else {
                        run = 0;
                    }
                }
            }
        }
    }
    return r;
}

struct Cell { const char* name; int nconns; std::vector<int> patterns; int rx_mode; int64_t spin_budget_ns; double alpha; int64_t offset_ns; bool split; int qwin; int qrefresh; bool qsort; double qquant; int sample_every; int64_t q_init_ns; int stall_at; int64_t stall_ns; int rec_mode; int64_t k_lo_ns; long switch_at; long hole_start; long hole_end; long hole_every; int64_t hole_extra_ns; int load_pct; long rx_stall_at; int64_t rx_stall_ns; int load_win_pct; long load_win_start_at; int64_t load_win_dur_ns; };  // W44: hole_* = c1 스케줄 구멍, load_pct = 수신단 CPU 부하(%); W48: rx_stall_* = 수신단 스톨 주입 (c0 수신 수, ns; -1이면 없음); W49: load_win_* = 창 단위 부하 (듀티%, 시작 c0 수, 지속 ns; -1/0이면 없음)
// rec_mode: 0=회복 추적 없음, 1=냉시동(steady=[30k,50k) 표본), 2=스톨(steady=[20k,25k) 표본, 회복은 25,100번 이후)

static void run_cell(const Cell& c) {
    Result rs[3];
    for (int i = 0; i < 3; i++) rs[i] = run_once(c.nconns, c.patterns, c.rx_mode, c.spin_budget_ns, c.alpha, i, c.offset_ns, c.split, c.qwin, c.qrefresh, c.qsort, c.qquant, c.sample_every, c.q_init_ns, c.stall_at, c.stall_ns, c.rec_mode, c.k_lo_ns, c.switch_at, c.hole_start, c.hole_end, c.hole_every, c.hole_extra_ns, c.load_pct, c.rx_stall_at, c.rx_stall_ns, c.load_win_pct, c.load_win_start_at, c.load_win_dur_ns);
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
    if (c.rx_mode == 20)
        printf("  floor switch: K %lld ns -> %lld ns at c0 msg %ld (keeper c1 ends at c0 msg 25000)\n",
               (long long)c.spin_budget_ns, (long long)c.k_lo_ns, c.switch_at);
    if (c.hole_extra_ns > 0)
        printf("  W44 c1 schedule holes: %ld holes of %lld ns in c1 msgs [%ld,%ld) every %ld (rep holes: %ld/%ld/%ld)\n",
               rs[0].hole_n, (long long)c.hole_extra_ns, c.hole_start, c.hole_end, c.hole_every,
               rs[0].hole_n, rs[1].hole_n, rs[2].hole_n);
    if (c.load_pct > 0)
        printf("  W44 receiver CPU load: %d%% duty on CPU 1 (10ms period)\n", c.load_pct);
    if (c.rx_stall_ns > 0)
        printf("  W48 receiver stall: %lld ns at c0 msg %ld (keeper c1 ends at c0 msg 25000; frozen state expected in windows 5-6)\n",
               (long long)c.rx_stall_ns, c.rx_stall_at);
    if (c.load_win_pct > 0)
        printf("  W49 receiver load window: %d%% duty on CPU 1 for %lld ms starting at c0 msg %ld (keeper c1 ends at c0 msg 25000; frozen state expected in windows 5-6)\n",
               c.load_win_pct, (long long)(c.load_win_dur_ns / 1000000LL), c.load_win_start_at);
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
    printf("  sender lag tail (per rep): >60us c0 %ld/%ld/%ld c1 %ld/%ld/%ld | >1ms c0 %ld/%ld/%ld c1 %ld/%ld/%ld (of %d msgs/conn)\n",
           rs[0].lag_over60_c0, rs[1].lag_over60_c0, rs[2].lag_over60_c0,
           rs[0].lag_over60_c1, rs[1].lag_over60_c1, rs[2].lag_over60_c1,
           rs[0].lag_over1ms_c0, rs[1].lag_over1ms_c0, rs[2].lag_over1ms_c0,
           rs[0].lag_over1ms_c1, rs[1].lag_over1ms_c1, rs[2].lag_over1ms_c1, NMSG_PER_CONN);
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
    if (c.rx_mode == 3 || c.rx_mode == 4 || c.rx_mode == 5 || c.rx_mode == 6 || c.rx_mode == 7 || c.rx_mode == 8 || c.rx_mode == 9 || c.rx_mode == 10 || c.rx_mode == 11 || c.rx_mode == 12 || c.rx_mode == 13 || c.rx_mode == 14 || c.rx_mode == 15 || c.rx_mode == 16 || c.rx_mode == 17 || c.rx_mode == 18 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  spin-phase msgs %ld %ld %ld | epoll-phase msgs %ld %ld %ld | spin fraction (median) %.3f\n",
               rs[0].spin_msgs, rs[1].spin_msgs, rs[2].spin_msgs,
               rs[0].epoll_msgs, rs[1].epoll_msgs, rs[2].epoll_msgs, spin_frac);
    if (c.rx_mode == 4 || c.rx_mode == 5 || c.rx_mode == 6 || c.rx_mode == 7 || c.rx_mode == 8 || c.rx_mode == 9 || c.rx_mode == 10 || c.rx_mode == 11 || c.rx_mode == 12 || c.rx_mode == 13)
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
    if (c.rec_mode != 0)
        printf("  recovery to 80%% of steady (sample every %d msgs): first-cross msg %ld %ld %ld | sustained-5 msg %ld %ld %ld | steady budget %.0f %.0f %.0f ns (-1 = never recovered within 50k msgs)\n",
               c.sample_every,
               rs[0].recovery_idx, rs[1].recovery_idx, rs[2].recovery_idx,
               rs[0].recovery_idx_s, rs[1].recovery_idx_s, rs[2].recovery_idx_s,
               rs[0].steady_budget, rs[1].steady_budget, rs[2].steady_budget);
    if (c.rec_mode == 2)
        printf("  budget p50 by window [0,25k) %.0f | [25k,25.1k) %.0f | [25.1k,25.5k) %.0f | [25.5k,26.5k) %.0f | [26.5k,30k) %.0f | [30k,50k) %.0f ns (median of 3 reps; stall at msg 25000)\n",
               median3(rs[0].budget_win[0], rs[1].budget_win[0], rs[2].budget_win[0]),
               median3(rs[0].budget_win[1], rs[1].budget_win[1], rs[2].budget_win[1]),
               median3(rs[0].budget_win[2], rs[1].budget_win[2], rs[2].budget_win[2]),
               median3(rs[0].budget_win[3], rs[1].budget_win[3], rs[2].budget_win[3]),
               median3(rs[0].budget_win[4], rs[1].budget_win[4], rs[2].budget_win[4]),
               median3(rs[0].budget_win[5], rs[1].budget_win[5], rs[2].budget_win[5]));
    if (c.rx_mode == 14 || c.rx_mode == 15 || c.rx_mode == 16 || c.rx_mode == 17 || c.rx_mode == 18 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  per-conn budget p50 c0 %.0f %.0f %.0f | c1 %.0f %.0f %.0f ns | q final c0 %.0f %.0f %.0f | c1 %.0f %.0f %.0f ns | spin frac c0 %.3f %.3f %.3f | c1 %.3f %.3f %.3f\n",
               rs[0].budget_p50_c0, rs[1].budget_p50_c0, rs[2].budget_p50_c0,
               rs[0].budget_p50_c1, rs[1].budget_p50_c1, rs[2].budget_p50_c1,
               rs[0].q_final_c0, rs[1].q_final_c0, rs[2].q_final_c0,
               rs[0].q_final_c1, rs[1].q_final_c1, rs[2].q_final_c1,
               rs[0].spin_frac_c0, rs[1].spin_frac_c0, rs[2].spin_frac_c0,
               rs[0].spin_frac_c1, rs[1].spin_frac_c1, rs[2].spin_frac_c1);
    // W39: replay 분해. A=온라인 재현(예산 p50과 일치해야 함), B=경계 전부 제외, C=제외 없음.
    if (c.rx_mode == 14 || c.rx_mode == 15 || c.rx_mode == 16 || c.rx_mode == 17 || c.rx_mode == 18 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  replay gap-stream (A=threshold, B=excl-all-boundary, C=no-excl): c0 A/B/C %.0f/%.0f/%.0f | c1 %.0f/%.0f/%.0f ns (rep: c0 %.0f/%.0f/%.0f %.0f/%.0f/%.0f %.0f/%.0f/%.0f | c1 %.0f/%.0f/%.0f %.0f/%.0f/%.0f %.0f/%.0f/%.0f)\n",
               median3(rs[0].replayA_c0, rs[1].replayA_c0, rs[2].replayA_c0),
               median3(rs[0].replayB_c0, rs[1].replayB_c0, rs[2].replayB_c0),
               median3(rs[0].replayC_c0, rs[1].replayC_c0, rs[2].replayC_c0),
               median3(rs[0].replayA_c1, rs[1].replayA_c1, rs[2].replayA_c1),
               median3(rs[0].replayB_c1, rs[1].replayB_c1, rs[2].replayB_c1),
               median3(rs[0].replayC_c1, rs[1].replayC_c1, rs[2].replayC_c1),
               rs[0].replayA_c0, rs[0].replayB_c0, rs[0].replayC_c0,
               rs[1].replayA_c0, rs[1].replayB_c0, rs[1].replayC_c0,
               rs[2].replayA_c0, rs[2].replayB_c0, rs[2].replayC_c0,
               rs[0].replayA_c1, rs[0].replayB_c1, rs[0].replayC_c1,
               rs[1].replayA_c1, rs[1].replayB_c1, rs[1].replayC_c1,
               rs[2].replayA_c1, rs[2].replayB_c1, rs[2].replayC_c1);
    if (c.rx_mode == 12 || c.rx_mode == 13)
        printf("  replay gap-stream (A=threshold, B=excl-all-boundary, C=no-excl): A/B/C %.0f/%.0f/%.0f ns (rep: %.0f/%.0f/%.0f %.0f/%.0f/%.0f %.0f/%.0f/%.0f)\n",
               median3(rs[0].replayA_c0, rs[1].replayA_c0, rs[2].replayA_c0),
               median3(rs[0].replayB_c0, rs[1].replayB_c0, rs[2].replayB_c0),
               median3(rs[0].replayC_c0, rs[1].replayC_c0, rs[2].replayC_c0),
               rs[0].replayA_c0, rs[0].replayB_c0, rs[0].replayC_c0,
               rs[1].replayA_c0, rs[1].replayB_c0, rs[1].replayC_c0,
               rs[2].replayA_c0, rs[2].replayB_c0, rs[2].replayC_c0);
    if (c.rx_mode == 14 || c.rx_mode == 15 || c.rx_mode == 16 || c.rx_mode == 17 || c.rx_mode == 18 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  non-boundary gaps p50/p90 c0 %.0f/%.0f | c1 %.0f/%.0f ns | kept boundary c0 n=%ld %ld %ld p50 %.0f | c1 n=%ld %ld %ld p50 %.0f | excl boundary c0 n=%ld %ld %ld p50 %.0f | c1 n=%ld %ld %ld p50 %.0f\n",
               median3(rs[0].nonb_p50_c0, rs[1].nonb_p50_c0, rs[2].nonb_p50_c0),
               median3(rs[0].nonb_p90_c0, rs[1].nonb_p90_c0, rs[2].nonb_p90_c0),
               median3(rs[0].nonb_p50_c1, rs[1].nonb_p50_c1, rs[2].nonb_p50_c1),
               median3(rs[0].nonb_p90_c1, rs[1].nonb_p90_c1, rs[2].nonb_p90_c1),
               rs[0].kept_n_c0, rs[1].kept_n_c0, rs[2].kept_n_c0, median3(rs[0].kept_p50_c0, rs[1].kept_p50_c0, rs[2].kept_p50_c0),
               rs[0].kept_n_c1, rs[1].kept_n_c1, rs[2].kept_n_c1, median3(rs[0].kept_p50_c1, rs[1].kept_p50_c1, rs[2].kept_p50_c1),
               rs[0].excl_n_c0, rs[1].excl_n_c0, rs[2].excl_n_c0, median3(rs[0].excl_p50_c0, rs[1].excl_p50_c0, rs[2].excl_p50_c0),
               rs[0].excl_n_c1, rs[1].excl_n_c1, rs[2].excl_n_c1, median3(rs[0].excl_p50_c1, rs[1].excl_p50_c1, rs[2].excl_p50_c1));
    // W42: c0 절벽 진단 — 모드 16/19/20 셀에서만.
    if (c.rx_mode == 16 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  c0 cliff: non-boundary idle gaps %ld %ld %ld | excluded idle gaps %ld %ld %ld | f (non-boundary share of idle) %.3f %.3f %.3f (median %.3f) | final-window idle fraction %.3f %.3f %.3f (median %.3f) | budget c0 early [1k,5k) %.0f %.0f %.0f | steady [30k,50k) %.0f %.0f %.0f ns\n",
               rs[0].nonb_idle_c0, rs[1].nonb_idle_c0, rs[2].nonb_idle_c0,
               rs[0].excl_idle_c0, rs[1].excl_idle_c0, rs[2].excl_idle_c0,
               rs[0].f_c0, rs[1].f_c0, rs[2].f_c0, median3(rs[0].f_c0, rs[1].f_c0, rs[2].f_c0),
               rs[0].win_idle_frac_c0, rs[1].win_idle_frac_c0, rs[2].win_idle_frac_c0, median3(rs[0].win_idle_frac_c0, rs[1].win_idle_frac_c0, rs[2].win_idle_frac_c0),
               rs[0].budget_early_c0, rs[1].budget_early_c0, rs[2].budget_early_c0,
               rs[0].budget_steady_c0, rs[1].budget_steady_c0, rs[2].budget_steady_c0);
    // W43: 5k-메시지 창별 궤적 (3회 반복 중앙값). 창 경계: 0-5k, 5-10k, ..., 45-50k.
    // 전환점 10k/25k/30k와 키퍼 종료 25k가 모두 창 경계에 걸린다.
    if (c.rx_mode == 16 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  c0 trajectory by 5k-msg window (median of 3 reps): budget %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f ns | f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f | nonb idle %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld | excl idle %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld | excl gap p50 %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f ns\n",
               median3(rs[0].budget_win10_c0[0], rs[1].budget_win10_c0[0], rs[2].budget_win10_c0[0]),
               median3(rs[0].budget_win10_c0[1], rs[1].budget_win10_c0[1], rs[2].budget_win10_c0[1]),
               median3(rs[0].budget_win10_c0[2], rs[1].budget_win10_c0[2], rs[2].budget_win10_c0[2]),
               median3(rs[0].budget_win10_c0[3], rs[1].budget_win10_c0[3], rs[2].budget_win10_c0[3]),
               median3(rs[0].budget_win10_c0[4], rs[1].budget_win10_c0[4], rs[2].budget_win10_c0[4]),
               median3(rs[0].budget_win10_c0[5], rs[1].budget_win10_c0[5], rs[2].budget_win10_c0[5]),
               median3(rs[0].budget_win10_c0[6], rs[1].budget_win10_c0[6], rs[2].budget_win10_c0[6]),
               median3(rs[0].budget_win10_c0[7], rs[1].budget_win10_c0[7], rs[2].budget_win10_c0[7]),
               median3(rs[0].budget_win10_c0[8], rs[1].budget_win10_c0[8], rs[2].budget_win10_c0[8]),
               median3(rs[0].budget_win10_c0[9], rs[1].budget_win10_c0[9], rs[2].budget_win10_c0[9]),
               median3(rs[0].f_win10_c0[0], rs[1].f_win10_c0[0], rs[2].f_win10_c0[0]),
               median3(rs[0].f_win10_c0[1], rs[1].f_win10_c0[1], rs[2].f_win10_c0[1]),
               median3(rs[0].f_win10_c0[2], rs[1].f_win10_c0[2], rs[2].f_win10_c0[2]),
               median3(rs[0].f_win10_c0[3], rs[1].f_win10_c0[3], rs[2].f_win10_c0[3]),
               median3(rs[0].f_win10_c0[4], rs[1].f_win10_c0[4], rs[2].f_win10_c0[4]),
               median3(rs[0].f_win10_c0[5], rs[1].f_win10_c0[5], rs[2].f_win10_c0[5]),
               median3(rs[0].f_win10_c0[6], rs[1].f_win10_c0[6], rs[2].f_win10_c0[6]),
               median3(rs[0].f_win10_c0[7], rs[1].f_win10_c0[7], rs[2].f_win10_c0[7]),
               median3(rs[0].f_win10_c0[8], rs[1].f_win10_c0[8], rs[2].f_win10_c0[8]),
               median3(rs[0].f_win10_c0[9], rs[1].f_win10_c0[9], rs[2].f_win10_c0[9]),
               (long)median3((double)rs[0].nonb_win10_c0[0], (double)rs[1].nonb_win10_c0[0], (double)rs[2].nonb_win10_c0[0]),
               (long)median3((double)rs[0].nonb_win10_c0[1], (double)rs[1].nonb_win10_c0[1], (double)rs[2].nonb_win10_c0[1]),
               (long)median3((double)rs[0].nonb_win10_c0[2], (double)rs[1].nonb_win10_c0[2], (double)rs[2].nonb_win10_c0[2]),
               (long)median3((double)rs[0].nonb_win10_c0[3], (double)rs[1].nonb_win10_c0[3], (double)rs[2].nonb_win10_c0[3]),
               (long)median3((double)rs[0].nonb_win10_c0[4], (double)rs[1].nonb_win10_c0[4], (double)rs[2].nonb_win10_c0[4]),
               (long)median3((double)rs[0].nonb_win10_c0[5], (double)rs[1].nonb_win10_c0[5], (double)rs[2].nonb_win10_c0[5]),
               (long)median3((double)rs[0].nonb_win10_c0[6], (double)rs[1].nonb_win10_c0[6], (double)rs[2].nonb_win10_c0[6]),
               (long)median3((double)rs[0].nonb_win10_c0[7], (double)rs[1].nonb_win10_c0[7], (double)rs[2].nonb_win10_c0[7]),
               (long)median3((double)rs[0].nonb_win10_c0[8], (double)rs[1].nonb_win10_c0[8], (double)rs[2].nonb_win10_c0[8]),
               (long)median3((double)rs[0].nonb_win10_c0[9], (double)rs[1].nonb_win10_c0[9], (double)rs[2].nonb_win10_c0[9]),
               (long)median3((double)rs[0].excl_win10_c0[0], (double)rs[1].excl_win10_c0[0], (double)rs[2].excl_win10_c0[0]),
               (long)median3((double)rs[0].excl_win10_c0[1], (double)rs[1].excl_win10_c0[1], (double)rs[2].excl_win10_c0[1]),
               (long)median3((double)rs[0].excl_win10_c0[2], (double)rs[1].excl_win10_c0[2], (double)rs[2].excl_win10_c0[2]),
               (long)median3((double)rs[0].excl_win10_c0[3], (double)rs[1].excl_win10_c0[3], (double)rs[2].excl_win10_c0[3]),
               (long)median3((double)rs[0].excl_win10_c0[4], (double)rs[1].excl_win10_c0[4], (double)rs[2].excl_win10_c0[4]),
               (long)median3((double)rs[0].excl_win10_c0[5], (double)rs[1].excl_win10_c0[5], (double)rs[2].excl_win10_c0[5]),
               (long)median3((double)rs[0].excl_win10_c0[6], (double)rs[1].excl_win10_c0[6], (double)rs[2].excl_win10_c0[6]),
               (long)median3((double)rs[0].excl_win10_c0[7], (double)rs[1].excl_win10_c0[7], (double)rs[2].excl_win10_c0[7]),
               (long)median3((double)rs[0].excl_win10_c0[8], (double)rs[1].excl_win10_c0[8], (double)rs[2].excl_win10_c0[8]),
               (long)median3((double)rs[0].excl_win10_c0[9], (double)rs[1].excl_win10_c0[9], (double)rs[2].excl_win10_c0[9]),
               median3(rs[0].excl_p50_win10_c0[0], rs[1].excl_p50_win10_c0[0], rs[2].excl_p50_win10_c0[0]),
               median3(rs[0].excl_p50_win10_c0[1], rs[1].excl_p50_win10_c0[1], rs[2].excl_p50_win10_c0[1]),
               median3(rs[0].excl_p50_win10_c0[2], rs[1].excl_p50_win10_c0[2], rs[2].excl_p50_win10_c0[2]),
               median3(rs[0].excl_p50_win10_c0[3], rs[1].excl_p50_win10_c0[3], rs[2].excl_p50_win10_c0[3]),
               median3(rs[0].excl_p50_win10_c0[4], rs[1].excl_p50_win10_c0[4], rs[2].excl_p50_win10_c0[4]),
               median3(rs[0].excl_p50_win10_c0[5], rs[1].excl_p50_win10_c0[5], rs[2].excl_p50_win10_c0[5]),
               median3(rs[0].excl_p50_win10_c0[6], rs[1].excl_p50_win10_c0[6], rs[2].excl_p50_win10_c0[6]),
               median3(rs[0].excl_p50_win10_c0[7], rs[1].excl_p50_win10_c0[7], rs[2].excl_p50_win10_c0[7]),
               median3(rs[0].excl_p50_win10_c0[8], rs[1].excl_p50_win10_c0[8], rs[2].excl_p50_win10_c0[8]),
               median3(rs[0].excl_p50_win10_c0[9], rs[1].excl_p50_win10_c0[9], rs[2].excl_p50_win10_c0[9]));
    // W48: 창별 0-간격(<1us) 수 — 스톨 뒤 드레인 홍수의 발자국. 정상 창에서는
    // 같은 rx 타임스탬프를 공유하는 드레인 메시지 때문에 0-간격이 어느 정도
    // 생기지만(버스트 5개가 한 recv로 들어오면 4개), 스톨 창에서는 백로그
    // 크기만큼 폭증해야 한다.
    if (c.rx_mode == 16 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  c0 zero-gaps (<1us, drain-flood footprint) by 5k window (median of 3 reps): %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld\n",
               (long)median3((double)rs[0].zero_win10_c0[0], (double)rs[1].zero_win10_c0[0], (double)rs[2].zero_win10_c0[0]),
               (long)median3((double)rs[0].zero_win10_c0[1], (double)rs[1].zero_win10_c0[1], (double)rs[2].zero_win10_c0[1]),
               (long)median3((double)rs[0].zero_win10_c0[2], (double)rs[1].zero_win10_c0[2], (double)rs[2].zero_win10_c0[2]),
               (long)median3((double)rs[0].zero_win10_c0[3], (double)rs[1].zero_win10_c0[3], (double)rs[2].zero_win10_c0[3]),
               (long)median3((double)rs[0].zero_win10_c0[4], (double)rs[1].zero_win10_c0[4], (double)rs[2].zero_win10_c0[4]),
               (long)median3((double)rs[0].zero_win10_c0[5], (double)rs[1].zero_win10_c0[5], (double)rs[2].zero_win10_c0[5]),
               (long)median3((double)rs[0].zero_win10_c0[6], (double)rs[1].zero_win10_c0[6], (double)rs[2].zero_win10_c0[6]),
               (long)median3((double)rs[0].zero_win10_c0[7], (double)rs[1].zero_win10_c0[7], (double)rs[2].zero_win10_c0[7]),
               (long)median3((double)rs[0].zero_win10_c0[8], (double)rs[1].zero_win10_c0[8], (double)rs[2].zero_win10_c0[8]),
               (long)median3((double)rs[0].zero_win10_c0[9], (double)rs[1].zero_win10_c0[9], (double)rs[2].zero_win10_c0[9]));
    // W45: 시간대 빈 너비 (run_once와 같은 공식 — c1 수명/5).
    int64_t bin_ns = (int64_t)NMSG_PER_CONN * pattern_mean_ns(c.nconns > 1 ? c.patterns[1] : c.patterns[0]) / 5;
    // W44: 시간대별 lag/송신 간격 진단 + 수신단 창별 CPU + 1k 창 f 궤적 (rep별).
    if (c.rx_mode == 16 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23) {
        for (int rep = 0; rep < 3; rep++) {
            printf("  W45 c1 time-bin (%lldms) rep%d: lag p50", (long long)(bin_ns / 1000000LL), rep);
            for (int w = 0; w < 5; w++) printf(" %.0f", rs[rep].lag_p50_bin[w][1]);
            printf(" ns | lag p99");
            for (int w = 0; w < 5; w++) printf(" %.0f", rs[rep].lag_p99_bin[w][1]);
            printf(" ns | lag>60us");
            for (int w = 0; w < 5; w++) printf(" %ld", rs[rep].lag_over60_bin[w][1]);
            printf(" | lag>100us");
            for (int w = 0; w < 5; w++) printf(" %ld", rs[rep].lag_over100_bin[w][1]);
            printf(" | lag>1ms");
            for (int w = 0; w < 5; w++) printf(" %ld", rs[rep].lag_over1ms_bin[w][1]);
            printf("\n  W45 c1 sendgap rep%d: >40us", rep);
            for (int w = 0; w < 5; w++) printf(" %ld", rs[rep].sendgap_over40_bin[w][1]);
            printf(" | >100us");
            for (int w = 0; w < 5; w++) printf(" %ld", rs[rep].sendgap_over100_bin[w][1]);
            printf(" | >500us");
            for (int w = 0; w < 5; w++) printf(" %ld", rs[rep].sendgap_over500_bin[w][1]);
            printf(" | max gap ns");
            for (int w = 0; w < 5; w++) printf(" %.0f", (double)rs[rep].sendgap_max_bin[w][1]);
            printf(" | silence>100us total ns");
            for (int w = 0; w < 5; w++) printf(" %.0f", (double)rs[rep].silence100_bin[w][1]);
            printf("\n  W45 c0 time-bin (%lldms) rep%d: lag p50", (long long)(bin_ns / 1000000LL), rep);
            for (int w = 0; w < 10; w++) printf(" %.0f", rs[rep].lag_p50_bin[w][0]);
            printf(" ns | lag p99");
            for (int w = 0; w < 10; w++) printf(" %.0f", rs[rep].lag_p99_bin[w][0]);
            printf(" ns | lag>60us");
            for (int w = 0; w < 10; w++) printf(" %ld", rs[rep].lag_over60_bin[w][0]);
            printf(" | sendgap>100us");
            for (int w = 0; w < 10; w++) printf(" %ld", rs[rep].sendgap_over100_bin[w][0]);
            printf(" | max gap ns");
            for (int w = 0; w < 10; w++) printf(" %.0f", (double)rs[rep].sendgap_max_bin[w][0]);
            printf("\n  W45 receiver windows rep%d: CPU ns", rep);
            for (int w = 0; w < 10; w++) printf(" %.0f", (double)rs[rep].rx_cpu_win[w]);
            printf(" | wall ns");
            for (int w = 0; w < 10; w++) printf(" %.0f", (double)rs[rep].rx_wall_win[w]);
            printf(" | CPU/wall");
            for (int w = 0; w < 10; w++) printf(" %.2f", rs[rep].rx_wall_win[w] > 0 ? (double)rs[rep].rx_cpu_win[w] / (double)rs[rep].rx_wall_win[w] : -1);
            printf(" | EAGAIN");
            for (int w = 0; w < 10; w++) printf(" %ld", rs[rep].rx_eagain_win[w]);
            printf(" | recv");
            for (int w = 0; w < 10; w++) printf(" %ld", rs[rep].rx_recv_win[w]);
            printf("\n  W45 c0 f by 1k-msg window rep%d:", rep);
            for (int w = 0; w < 50; w++) printf(" %.2f", rs[rep].f_win1k_c0[w]);
            printf(" | excl idle per 1k window:");
            for (int w = 0; w < 50; w++) printf(" %ld", rs[rep].excl_win1k_c0[w]);
            printf("\n");
        }
    }
    // W43: rep별 궤적 — 중앙값만으로는 전환 직전 창의 f 하락이 몇 개 rep에서 일어나는지 안 보인다.
    if (c.rx_mode == 16 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23) {
        for (int rep = 0; rep < 3; rep++) {
            printf("  c0 trajectory rep%d: budget %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f ns | f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n",
                   rep,
                   rs[rep].budget_win10_c0[0], rs[rep].budget_win10_c0[1], rs[rep].budget_win10_c0[2], rs[rep].budget_win10_c0[3], rs[rep].budget_win10_c0[4],
                   rs[rep].budget_win10_c0[5], rs[rep].budget_win10_c0[6], rs[rep].budget_win10_c0[7], rs[rep].budget_win10_c0[8], rs[rep].budget_win10_c0[9],
                   rs[rep].f_win10_c0[0], rs[rep].f_win10_c0[1], rs[rep].f_win10_c0[2], rs[rep].f_win10_c0[3], rs[rep].f_win10_c0[4],
                   rs[rep].f_win10_c0[5], rs[rep].f_win10_c0[6], rs[rep].f_win10_c0[7], rs[rep].f_win10_c0[8], rs[rep].f_win10_c0[9]);
        }
    }
    // W49: 붕괴 판정 — 창 7 [35k,40k) 또는 창 8 [40k,45k) 예산이 30us 아래면
    // 그 rep은 부하 뒤 무너진 것이다. 창 6 [30k,35k)은 부하 구간 자체다.
    if (c.rx_mode == 22 || c.rx_mode == 23) {
        printf("  W49 collapse verdict (budget <30us in win7 [35k,40k) or win8 [40k,45k)): rep0 %s rep1 %s rep2 %s | win6 budget (load window) %.0f %.0f %.0f ns | win7 %.0f %.0f %.0f | win8 %.0f %.0f %.0f ns\n",
               ((rs[0].budget_win10_c0[7] >= 0 && rs[0].budget_win10_c0[7] < 30000) || (rs[0].budget_win10_c0[8] >= 0 && rs[0].budget_win10_c0[8] < 30000)) ? "COLLAPSED" : "frozen",
               ((rs[1].budget_win10_c0[7] >= 0 && rs[1].budget_win10_c0[7] < 30000) || (rs[1].budget_win10_c0[8] >= 0 && rs[1].budget_win10_c0[8] < 30000)) ? "COLLAPSED" : "frozen",
               ((rs[2].budget_win10_c0[7] >= 0 && rs[2].budget_win10_c0[7] < 30000) || (rs[2].budget_win10_c0[8] >= 0 && rs[2].budget_win10_c0[8] < 30000)) ? "COLLAPSED" : "frozen",
               rs[0].budget_win10_c0[6], rs[1].budget_win10_c0[6], rs[2].budget_win10_c0[6],
               rs[0].budget_win10_c0[7], rs[1].budget_win10_c0[7], rs[2].budget_win10_c0[7],
               rs[0].budget_win10_c0[8], rs[1].budget_win10_c0[8], rs[2].budget_win10_c0[8]);
    }
    if (c.rx_mode == 12 || c.rx_mode == 13)
        printf("  non-boundary gaps p50/p90 %.0f/%.0f ns | kept boundary n=%ld %ld %ld p50 %.0f | excl boundary n=%ld %ld %ld p50 %.0f\n",
               median3(rs[0].nonb_p50_c0, rs[1].nonb_p50_c0, rs[2].nonb_p50_c0),
               median3(rs[0].nonb_p90_c0, rs[1].nonb_p90_c0, rs[2].nonb_p90_c0),
               rs[0].kept_n_c0, rs[1].kept_n_c0, rs[2].kept_n_c0, median3(rs[0].kept_p50_c0, rs[1].kept_p50_c0, rs[2].kept_p50_c0),
               rs[0].excl_n_c0, rs[1].excl_n_c0, rs[2].excl_n_c0, median3(rs[0].excl_p50_c0, rs[1].excl_p50_c0, rs[2].excl_p50_c0));
    if (c.rx_mode == 7 || c.rx_mode == 8 || c.rx_mode == 9 || c.rx_mode == 10 || c.rx_mode == 11 || c.rx_mode == 12 || c.rx_mode == 13 || c.rx_mode == 15 || c.rx_mode == 16 || c.rx_mode == 17 || c.rx_mode == 18 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  excluded boundary gaps: count %ld %ld %ld | p10/p50/p90 %.0f/%.0f/%.0f ns (median of reps: %.0f/%.0f/%.0f)\n",
               rs[0].excluded_count, rs[1].excluded_count, rs[2].excluded_count,
               median3(rs[0].excluded_p10, rs[1].excluded_p10, rs[2].excluded_p10),
               median3(rs[0].excluded_p50, rs[1].excluded_p50, rs[2].excluded_p50),
               median3(rs[0].excluded_p90, rs[1].excluded_p90, rs[2].excluded_p90),
               rs[0].excluded_p50, rs[1].excluded_p50, rs[2].excluded_p50);
    if (c.rx_mode == 11 || c.rx_mode == 12 || c.rx_mode == 13 || c.rx_mode == 15 || c.rx_mode == 16 || c.rx_mode == 18 || c.rx_mode == 19 || c.rx_mode == 20 || c.rx_mode == 21 || c.rx_mode == 22 || c.rx_mode == 23)
        printf("  kept boundary gaps (below threshold, stayed in window): count %ld %ld %ld | p10/p50/p90 %.0f/%.0f/%.0f ns\n",
               rs[0].kept_count, rs[1].kept_count, rs[2].kept_count,
               median3(rs[0].kept_p10, rs[1].kept_p10, rs[2].kept_p10),
               median3(rs[0].kept_p50, rs[1].kept_p50, rs[2].kept_p50),
               median3(rs[0].kept_p90, rs[1].kept_p90, rs[2].kept_p90));
    if (c.patterns.size() == 1 && c.patterns[0] == 3)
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


int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "sim") { sim_hysteresis(); sim_stall_flood(); return 0; }
    printf("Week 49 sustained receiver starvation into frozen state: does a 200ms load window collapse the metastable frozen budget? (W48 assignment 1)\n");
    printf("c0=BURST5 (5 @15us + idle) / c1=POISSON-TRUNC-SAME-RATE (mean = 1/rate, max = 2x mean), 50k msgs/conn\n");
    printf("sender S1s 1 thread/conn (cpu 0/2) / receiver cpu1; sleep-hybrid pacing (5us sleep-ahead); timerslack 1ns; 3 reps median per cell; budget sample every 25 msgs\n");
    printf("latency measured from message SCHEDULED time; sender lag (send-return minus schedule) reported separately\n");
    printf("mode 22 = max(3q,100us) (T100MAX), mode 23 = min(max(3q,100us),150us) (T100CAP); time bins are 1/5 of the c1 lifetime (200ms at R75, 400ms at R37.5)\n");
    printf("keeper c1 ends at c0 msg 25000 in all cells; receiver load window starts at c0 msg 30000 (window 6)\n");
    printf("\n########## Part A: R75-T100MAX frozen + receiver load window 200ms at c0 30000 (the core question) ##########\n");
    run_cell({"K0-R75-T100MAX-no-load     mixed K=0, threshold max(3q,100us), c0 25k + c1 50k = 75k/s (frozen control)", 2, {0, 5}, 22, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 0, -1, 0});
    run_cell({"K0-R75-T100MAX-load10-200ms mixed K=0, threshold max(3q,100us), c0 25k + c1 50k = 75k/s, rx load 10pct 200ms at c0 30000", 2, {0, 5}, 22, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 10, 30000, 200000000});
    run_cell({"K0-R75-T100MAX-load30-200ms mixed K=0, threshold max(3q,100us), c0 25k + c1 50k = 75k/s, rx load 30pct 200ms at c0 30000", 2, {0, 5}, 22, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 30, 30000, 200000000});
    run_cell({"K0-R75-T100MAX-load50-200ms mixed K=0, threshold max(3q,100us), c0 25k + c1 50k = 75k/s, rx load 50pct 200ms at c0 30000", 2, {0, 5}, 22, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 50, 30000, 200000000});
    printf("\n########## Part B: R37.5-T100MAX frozen + receiver load window 200ms at c0 30000 (higher cliff) ##########\n");
    run_cell({"K0-R37.5-T100MAX-no-load   mixed K=0, threshold max(3q,100us), c0 12.5k + c1 25k = 37.5k/s (frozen control)", 2, {14, 15}, 22, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 0, -1, 0});
    run_cell({"K0-R37.5-T100MAX-load30-200ms mixed K=0, threshold max(3q,100us), c0 12.5k + c1 25k = 37.5k/s, rx load 30pct 200ms at c0 30000", 2, {14, 15}, 22, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 30, 30000, 200000000});
    printf("\n########## Part C: R75-T100CAP frozen + receiver load window 200ms at c0 30000 (does the cap change resilience?) ##########\n");
    run_cell({"K0-R75-T100CAP-no-load     mixed K=0, threshold min(max(3q,100us),150us), c0 25k + c1 50k = 75k/s (frozen control)", 2, {0, 5}, 23, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 0, -1, 0});
    run_cell({"K0-R75-T100CAP-load30-200ms mixed K=0, threshold min(max(3q,100us),150us), c0 25k + c1 50k = 75k/s, rx load 30pct 200ms at c0 30000", 2, {0, 5}, 23, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 30, 30000, 200000000});
    printf("\n########## Part D: R75-T100MAX frozen + receiver load window 100ms / 400ms at c0 30000 (duty vs duration) ##########\n");
    run_cell({"K0-R75-T100MAX-load30-100ms mixed K=0, threshold max(3q,100us), c0 25k + c1 50k = 75k/s, rx load 30pct 100ms at c0 30000", 2, {0, 5}, 22, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 30, 30000, 100000000});
    run_cell({"K0-R75-T100MAX-load30-400ms mixed K=0, threshold max(3q,100us), c0 25k + c1 50k = 75k/s, rx load 30pct 400ms at c0 30000", 2, {0, 5}, 22, 0, 0.0, 0, false, 1000, 100, false, 0.90, 25, 20000, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, 30, 30000, 400000000});
    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
