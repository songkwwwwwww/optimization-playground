// Week 27. sendmmsg 천장 재측정 — W26 과제 1의 답 (천장 모델의 예측력 검증)
// W26 §3: 합산 400k msg/s는 애초에 도달 불가능했다 — 건당 CPU 합계 송신 4.3us +
// 수신 1.7us = 6.0us, 쿼터 1.5코어라 천장 약 250k msg/s, 실측 238~250k로
// 모델과 약 3% 이내 일치. 병목의 70%는 송신 send()였다.
// 질문: 송신 CPU를 줄이면 천장이 모델 예측대로 오르는가?
//   sendmmsg로 k개씩 묶어 보내면(W22 Part E는 pre-fill에서 vlen=1024 1.11~1.13배)
//   syscall 진입(약 440ns, W11)만 아끼는 것인지, 아니면 TCP 스택의 메시지당
//   고정 비용까지 아끼는 것인지 — 열린 루프(연결당 50k msg/s 페이싱)에서 재본다.
//   대조군으로 k개를 하나의 큰 send()로 합치는 coalesced 변형도 함께 잰다.
//   배치의 대가는 지연이다: k개 묶음은 마지막 메시지의 데드라인에 한꺼번에
//   나가므로, 메시지는 평균 (k-1)/2 * 20us만큼 송신 대기한다. 지연은 메시지의
//   "예정 시각(deadline)"부터 재서 배치 대기까지 포함한 end-to-end로 잰다.
//   덤으로 Part B: sleep-hybrid 페이싱의 clock_nanosleep 기상 지연이 기본
//   타이머 슬랙 50us 때문인지 프로브로 확인하고, S1s/C8s 변형으로 end-to-end
//   p50에 미치는 영향을 잰다.
//
// 조건: W26과 동일 — TCP 루프백, 64B 메시지 연결당 5만 개, TCP_NODELAY,
// 소켓 버퍼 4MiB 요청, 송신 스레드 연결마다 1개 CPU 0/2/3 / 수신 CPU 1 고정,
// 페이싱은 W24의 슬립 하이브리드(배치 데드라인 - 5us까지 자고 나머지 스핀).
// 수신은 C1(LT, 이벤트당 recv 1회)으로 고정해 송신 변수만 분리한다.
// 각 셀 3회 반복 중앙값, 전체 프로그램 2회 실행.
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week27_sendmmsg.cpp -o week27_sendmmsg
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

// 송신 변형:
//   mode 0 = S1: send() 1건/호출 (W26 베이스라인)
//   mode 1 = S8: sendmmsg vlen=8
//   mode 2 = S32: sendmmsg vlen=32
//   mode 3 = C8: coalesced send() 8건분 512B 1회
//   mode 4 = C32: coalesced send() 32건분 2048B 1회
//   mode 5 = S1s: send() 1건/호출 + 타이머 슬랙 1ns (Part B 프로브의 답)
//   mode 6 = C8s: coalesced send() 512B + 타이머 슬랙 1ns
// 배치 k는 마지막 메시지의 데드라인에 한꺼번에 나간다. tx 스탬프는 각 메시지의
// 예정 시각(deadline)이라, 지연에는 배치 대기 (k-1)/2 * 20us 평균이 포함된다.
static int batch_k(int mode) {
    switch (mode) { case 1: case 3: case 6: return 8; case 2: case 4: return 32; default: return 1; }
}
static bool use_sendmmsg(int mode) { return mode == 1 || mode == 2; }
static bool low_slack(int mode) { return mode == 5 || mode == 6; }

static void sender_fn(int fd, int conn_idx, int64_t t0, int mode,
                      int64_t* done_ns, int64_t* sender_cpu_ns,
                      long* send_calls, long* sendmmsg_calls, long* fallback_sends) {
    static const int sender_cpus[] = {0, 2, 3};  // 수신 CPU 1은 비워 둔다
    pin(sender_cpus[conn_idx % 3]);
    if (low_slack(mode)) {
        // Part B: 기본 타이머 슬랙 50us가 clock_nanosleep 기상을 ~57us 늦춘다.
        // 이 스레드에만 slack 1ns를 적용해 페이싱 정밀도를 되돌린다.
        if (prctl(PR_SET_TIMERSLACK, 1) != 0) { perror("prctl TIMERSLACK"); exit(1); }
    }
    const int K = batch_k(mode);
    const bool mm = use_sendmmsg(mode);
    int64_t cpu0 = thread_cpu_ns();
    // 배치 버퍼: K개 메시지 연속 (coalesced는 그대로 1회 send, sendmmsg는 iov로 나눔)
    std::vector<char> batch((size_t)K * MSGSZ);
    std::vector<struct mmsghdr> msgs(K);
    std::vector<struct iovec> iovs(K);
    for (int j = 0; j < K; j++) {
        iovs[j].iov_base = batch.data() + (size_t)j * MSGSZ;
        iovs[j].iov_len = MSGSZ;
        msgs[j].msg_hdr.msg_name = nullptr;
        msgs[j].msg_hdr.msg_namelen = 0;
        msgs[j].msg_hdr.msg_iov = &iovs[j];
        msgs[j].msg_hdr.msg_iovlen = 1;
        msgs[j].msg_hdr.msg_control = nullptr;
        msgs[j].msg_hdr.msg_controllen = 0;
        msgs[j].msg_hdr.msg_flags = 0;
        msgs[j].msg_len = 0;
    }
    long n_send = 0, n_mm = 0, n_fb = 0;
    int i = 0;
    while (i < NMSG_PER_CONN) {
        int k = std::min(K, NMSG_PER_CONN - i);
        // 배치의 마지막 메시지의 데드라인까지 페이싱 (W24 슬립 하이브리드,
        // sleep-ahead는 메시지 간격/4 = 5us로 고정 — 배치 간격/4로 두면
        // k=32에서 160us를 스핀으로 메우게 된다)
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
        if (mm) {
            int sent = sendmmsg(fd, msgs.data(), (unsigned)k, 0);
            n_mm++;
            if (sent < 0) { printf("  [sender c=%d] sendmmsg fail i=%d errno=%d\n", conn_idx, i, errno); exit(1); }
            // 미전송분은 send()로 폴백 (64B·큰 버퍼라 사실상 발생하지 않음 — 발생 시 카운트)
            for (int j = sent; j < k; j++) {
                size_t off = 0;
                while (off < MSGSZ) {
                    ssize_t r = send(fd, batch.data() + (size_t)j * MSGSZ + off, MSGSZ - off, 0);
                    if (r <= 0) { printf("  [sender c=%d] fallback send fail i=%d r=%zd errno=%d\n", conn_idx, i + j, r, errno); exit(1); }
                    off += (size_t)r;
                    n_fb++;
                }
            }
            n_send += 0;  // sendmmsg 호출은 n_mm에 셈
        } else {
            // S1(k=1)이든 coalesced(k>1)이든 하나의 send() 루프
            size_t total_bytes = (size_t)k * MSGSZ, off = 0;
            while (off < total_bytes) {
                ssize_t r = send(fd, batch.data() + off, total_bytes - off, 0);
                if (r <= 0) { printf("  [sender c=%d] send fail i=%d r=%zd errno=%d\n", conn_idx, i, r, errno); exit(1); }
                off += (size_t)r;
                n_send++;
            }
        }
        i += k;
    }
    *done_ns = now_ns();
    *sender_cpu_ns = thread_cpu_ns() - cpu0;
    *send_calls = n_send;
    *sendmmsg_calls = n_mm;
    *fallback_sends = n_fb;
}

// 수신: C1 고정 (LT, 이벤트당 recv 1회) — 송신 변수만 분리한다.
static void receiver_fn(const std::vector<int>& fds, int64_t t0, RxStats* st) {
    pin(1);
    int n = (int)fds.size();
    st->carries.assign(n, RxStats::Carry{});
    int efd = epoll_create1(0);
    if (efd < 0) die("epoll_create1");
    for (int i = 0; i < n; i++) {
        struct epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.u32 = (uint32_t)i;
        if (epoll_ctl(efd, EPOLL_CTL_ADD, fds[i], &ev)) die("epoll_ctl");
    }
    std::vector<char> buf(65536);
    int64_t cpu0 = thread_cpu_ns();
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
    st->cpu_ns = thread_cpu_ns() - cpu0;
    st->wall_ns = now_ns() - t0;
    close(efd);
    if (!st->ok()) { printf("  [receiver] CHECKSUM FAIL count=%d sum=%llu\n", st->count, (unsigned long long)st->sum); exit(1); }
}

struct Result {
    double makespan_ns, busy_ns, sender_busy_ns, lat_mean, lat_p50, lat_p99, lat_max;
    long waits, recvs, recv64, events, max_recv;
    double achieved_mps, achieved_rx_mps;
    int64_t sender_done_max_ns;
    long send_calls, sendmmsg_calls, fallback_sends;
};

static Result run_once(int nconns, int mode) {
    int total = nconns * NMSG_PER_CONN;
    ConnSet cs = make_conns(nconns);
    int64_t t0 = now_ns();
    RxStats st;
    st.total = total;
    st.lat.reserve((size_t)total);
    std::thread rx(receiver_fn, cs.srv, t0, &st);
    while (now_ns() - t0 < 2000000) { /* 2ms 대기: t0 기준은 유지 */ }
    t0 = now_ns();
    std::vector<int64_t> done_ns(nconns, 0), sender_cpu(nconns, 0);
    std::vector<long> sc(nconns, 0), smc(nconns, 0), fb(nconns, 0);
    std::vector<std::thread> txs;
    for (int c = 0; c < nconns; c++)
        txs.emplace_back(sender_fn, cs.cli[c], c, t0, mode, &done_ns[c], &sender_cpu[c], &sc[c], &smc[c], &fb[c]);
    for (auto& t : txs) t.join();
    rx.join();
    for (int fd : cs.cli) close(fd);
    for (int fd : cs.srv) close(fd);
    Result r{};
    r.makespan_ns = (double)st.wall_ns - 2000000.0;
    r.busy_ns = (double)st.cpu_ns / total;
    int64_t tx_cpu_sum = 0, done_max = 0;
    long ssum = 0, msum = 0, fsum = 0;
    for (int c = 0; c < nconns; c++) { tx_cpu_sum += sender_cpu[c]; done_max = std::max(done_max, done_ns[c]); ssum += sc[c]; msum += smc[c]; fsum += fb[c]; }
    r.sender_busy_ns = (double)tx_cpu_sum / total;
    r.sender_done_max_ns = done_max - t0;
    r.send_calls = ssum; r.sendmmsg_calls = msum; r.fallback_sends = fsum;
    r.waits = st.wait_calls; r.recvs = st.recv_calls; r.recv64 = st.recv_64b;
    r.events = st.events; r.max_recv = (long)st.max_recv;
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
    printf("Week 27 sendmmsg ceiling: 50k msg/s per conn, 64B, TCP loopback, TCP_NODELAY\n");
    printf("sender 1 thread/conn (cpu 0/2/3) / receiver C1 cpu1; sleep-hybrid pacing (5us sleep-ahead); 3 reps median per cell\n");
    printf("latency measured from message SCHEDULED time (deadline), so batching wait is included\n");
    const int nconns_list[] = {1, 4, 8};
    const char* modes[] = {
        "S1  send 1msg/call (baseline)",
        "S8  sendmmsg vlen=8",
        "S32 sendmmsg vlen=32",
        "C8  coalesced send 512B",
        "C32 coalesced send 2048B",
        "S1s send 1msg/call + timerslack 1ns",
        "C8s coalesced send 512B + timerslack 1ns",
    };
    for (int nc : nconns_list) {
        int total = nc * NMSG_PER_CONN;
        printf("\n########## connections: %d (per-conn 50k msg/s, aggregate target %.0f msg/s, total %d msgs) ##########\n",
               nc, nc * 50000.0, total);
        for (int m = 0; m < 7; m++) {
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
            double ach = median3(rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps);
            double achrx = median3(rs[0].achieved_rx_mps, rs[1].achieved_rx_mps, rs[2].achieved_rx_mps);
            long sc = (long)median3((double)rs[0].send_calls, (double)rs[1].send_calls, (double)rs[2].send_calls);
            long smc = (long)median3((double)rs[0].sendmmsg_calls, (double)rs[1].sendmmsg_calls, (double)rs[2].sendmmsg_calls);
            long fb = rs[0].fallback_sends + rs[1].fallback_sends + rs[2].fallback_sends;
            printf("%s\n", modes[m]);
            printf("  makespan %.1f ns/msg (%.1f ms total) | rx busy %.1f ns/msg | tx busy %.1f ns/msg\n",
                   mk / total, mk / 1e6, bs, sbs);
            printf("  tx busy per rep %.0f %.0f %.0f ns/msg | rx busy per rep %.0f %.0f %.0f ns/msg\n",
                   rs[0].sender_busy_ns, rs[1].sender_busy_ns, rs[2].sender_busy_ns,
                   rs[0].busy_ns, rs[1].busy_ns, rs[2].busy_ns);
            printf("  latency mean %.0f p50 %.0f p99 %.0f max %.0f ns\n", mn, p50, p99, mx);
            printf("  epoll_wait %ld %ld %ld (median %ld) | events %ld | recv %ld | 64B-only recv %ld %ld %ld | max recv %ld B\n",
                   rs[0].waits, rs[1].waits, rs[2].waits, waits,
                   evts, recvs,
                   rs[0].recv64, rs[1].recv64, rs[2].recv64,
                   rs[0].max_recv);
            printf("  send() calls %ld (median) | sendmmsg() calls %ld (median) | fallback sends total %ld\n", sc, smc, fb);
            printf("  achieved send rate %.0f %.0f %.0f msg/s (median %.0f) | achieved rx rate %.0f msg/s\n",
                   rs[0].achieved_mps, rs[1].achieved_mps, rs[2].achieved_mps, ach, achrx);
        }
    }
    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
