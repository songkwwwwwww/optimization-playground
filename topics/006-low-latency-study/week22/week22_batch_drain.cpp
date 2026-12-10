// Week 22. 배치 드레인 심화 — recv/recvmsg/recvmmsg, epoll 배치, sendmmsg
// TCP 루프백, 64B 메시지, 사전 채우기(pre-fill) 후 드레인 측정.
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week22_batch_drain.cpp -o week22_batch_drain
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/utsname.h>
#include <linux/net_tstamp.h>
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
static double median3(double a, double b, double c) {
    double v[3] = {a, b, c};
    std::sort(v, v + 3);
    return v[1];
}

// 64B 스트림 프레임을 재조립하며 seq 합을 검증하는 파서
struct Parser {
    char carry[MSGSZ]; int clen = 0;
    uint64_t sum = 0; int count = 0;
    void feed(const char* p, size_t n) {
        while (n > 0) {
            int need = MSGSZ - clen;
            size_t take = std::min<size_t>(n, (size_t)need);
            memcpy(carry + clen, p, take);
            clen += (int)take; p += take; n -= take;
            if (clen == MSGSZ) {
                uint32_t seq; memcpy(&seq, carry, 4);
                sum += seq; count++; clen = 0;
            }
        }
    }
    bool ok() const { return count == N && sum == EXPECT_SUM; }
};

struct Pair { int cli, srv; };
static Pair make_pair(int rcv_timeout_sec = 10) {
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
    timeval tv{rcv_timeout_sec, 0};
    setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (connect(c, (sockaddr*)&a, sizeof(a))) die("connect");
    int s = accept(l, nullptr, nullptr);
    if (s < 0) die("accept");
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, &snd, sizeof(snd));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    close(l);
    return {c, s};
}
static void close_pair(Pair p) { close(p.cli); close(p.srv); }

static void fill_msg(char* b, uint32_t seq) {
    memcpy(b, &seq, 4);
    for (int i = 4; i < MSGSZ; i++) b[i] = (char)((seq + i) & 0xff);
}

// N개를 send()로 블라스트. 반환: 송신 시간(ns). 수신 측은 읽지 않는다
// (4MiB 버퍼에 3.2MiB가 들어가 사전 채우기가 된다 — 프로브로 확인됨).
static int64_t blast_send(int fd) {
    char buf[MSGSZ];
    int64_t t0 = now_ns();
    for (int i = 0; i < N; i++) {
        fill_msg(buf, (uint32_t)i);
        ssize_t r = send(fd, buf, MSGSZ, 0);
        if (r != MSGSZ) { printf("  [blast_send] send fail i=%d r=%zd errno=%d\n", i, r, errno); exit(1); }
    }
    return now_ns() - t0;
}

// ---------- 드레인 방식들: 반환 ns, 부가 카운터는 참조자로 ----------

// A1: recv 64B씩 (MSG_WAITALL)
static int64_t drain_recv64(int fd, long* calls) {
    Parser p; char buf[MSGSZ]; long c = 0;
    int64_t t0 = now_ns();
    while (p.count < N) {
        ssize_t r = recv(fd, buf, MSGSZ, MSG_WAITALL);
        if (r != MSGSZ) { printf("  [recv64] r=%zd errno=%d\n", r, errno); exit(1); }
        c++; p.feed(buf, (size_t)r);
    }
    if (calls) *calls = c;
    if (!p.ok()) { printf("  [recv64] CHECKSUM FAIL count=%d sum=%llu\n", p.count, (unsigned long long)p.sum); exit(1); }
    return now_ns() - t0;
}

// A2: recvmsg 64B씩 (MSG_WAITALL), 타임스탬프 옵션
static int64_t drain_recvmsg64(int fd, bool ts, long* calls, long* stamped) {
    if (ts) {
        int t = SOF_TIMESTAMPING_RX_SOFTWARE | SOF_TIMESTAMPING_SOFTWARE;
        if (setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPING, &t, sizeof(t))) die("SO_TIMESTAMPING");
    }
    Parser p; char buf[MSGSZ], ctrl[256];
    struct iovec iov{buf, MSGSZ};
    struct msghdr m{};
    m.msg_iov = &iov; m.msg_iovlen = 1; m.msg_control = ctrl; m.msg_controllen = sizeof(ctrl);
    long c = 0, st = 0;
    int64_t t0 = now_ns();
    while (p.count < N) {
        ssize_t r = recvmsg(fd, &m, MSG_WAITALL);
        if (r != MSGSZ) { printf("  [recvmsg64] r=%zd errno=%d\n", r, errno); exit(1); }
        c++;
        if (ts) {
            for (cmsghdr* ch = CMSG_FIRSTHDR(&m); ch; ch = CMSG_NXTHDR(&m, ch))
                if (ch->cmsg_level == SOL_SOCKET && ch->cmsg_type == SCM_TIMESTAMPING) { st++; break; }
        }
        p.feed(buf, (size_t)r);
        m.msg_controllen = sizeof(ctrl);
    }
    if (calls) *calls = c;
    if (stamped) *stamped = st;
    if (!p.ok()) { printf("  [recvmsg64] CHECKSUM FAIL\n"); exit(1); }
    return now_ns() - t0;
}

// A3/D: recvmsg 배치 (버퍼 크기 bufsz, carry 재조립), 타임스탬프 옵션
static int64_t drain_recvmsg_batch(int fd, size_t bufsz, bool ts, long* calls, long* stamped_calls) {
    if (ts) {
        int t = SOF_TIMESTAMPING_RX_SOFTWARE | SOF_TIMESTAMPING_SOFTWARE;
        if (setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPING, &t, sizeof(t))) die("SO_TIMESTAMPING");
    }
    Parser p;
    std::vector<char> buf(bufsz);
    char ctrl[256];
    struct iovec iov{buf.data(), bufsz};
    struct msghdr m{};
    m.msg_iov = &iov; m.msg_iovlen = 1; m.msg_control = ctrl; m.msg_controllen = sizeof(ctrl);
    long c = 0, st = 0;
    int64_t t0 = now_ns();
    while (p.count < N) {
        ssize_t r = recvmsg(fd, &m, 0);
        if (r <= 0) { printf("  [recvmsg_batch %zu] r=%zd errno=%d\n", bufsz, r, errno); exit(1); }
        c++;
        if (ts) {
            for (cmsghdr* ch = CMSG_FIRSTHDR(&m); ch; ch = CMSG_NXTHDR(&m, ch))
                if (ch->cmsg_level == SOL_SOCKET && ch->cmsg_type == SCM_TIMESTAMPING) { st++; break; }
        }
        p.feed(buf.data(), (size_t)r);
        m.msg_controllen = sizeof(ctrl);
    }
    if (calls) *calls = c;
    if (stamped_calls) *stamped_calls = st;
    if (!p.ok()) { printf("  [recvmsg_batch %zu] CHECKSUM FAIL count=%d\n", bufsz, p.count); exit(1); }
    return now_ns() - t0;
}

// A4/A5/B3/B4: recvmmsg. iovsz=64면 메시지 단위, 크면 바이트 단위 파서.
// waitforone이 false면 vlen개를 채울 때까지 블록한다(꼬리 교착 주의).
static int64_t drain_recvmmsg(int fd, int vlen, size_t iovsz, bool waitforone, bool ts,
                              long* calls, long* stamped_msgs, long* stamped_calls) {
    if (ts) {
        int t = SOF_TIMESTAMPING_RX_SOFTWARE | SOF_TIMESTAMPING_SOFTWARE;
        if (setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPING, &t, sizeof(t))) die("SO_TIMESTAMPING");
    }
    std::vector<struct mmsghdr> msgs(vlen);
    std::vector<struct iovec> iovs(vlen);
    std::vector<char> payloads((size_t)vlen * iovsz);
    std::vector<char> ctrls((size_t)vlen * 256);
    memset(msgs.data(), 0, sizeof(struct mmsghdr) * vlen);
    for (int i = 0; i < vlen; i++) {
        iovs[i].iov_base = payloads.data() + (size_t)i * iovsz;
        iovs[i].iov_len = iovsz;
        msgs[i].msg_hdr.msg_iov = &iovs[i];
        msgs[i].msg_hdr.msg_iovlen = 1;
        msgs[i].msg_hdr.msg_control = ctrls.data() + (size_t)i * 256;
        msgs[i].msg_hdr.msg_controllen = 256;
    }
    Parser p;
    long c = 0, st_msgs = 0, st_calls = 0;
    int flags = waitforone ? MSG_WAITFORONE : 0;
    int64_t t0 = now_ns();
    int64_t worst_call_ns = 0;
    while (p.count < N) {
        int64_t c0 = now_ns();
        int n = recvmmsg(fd, msgs.data(), (unsigned)vlen, flags, nullptr);
        int64_t c1 = now_ns();
        if (c1 - c0 > worst_call_ns) worst_call_ns = c1 - c0;
        if (n <= 0) { printf("  [recvmmsg] n=%d errno=%d count=%d\n", n, errno, p.count); exit(1); }
        c++;
        bool call_stamped = false;
        for (int i = 0; i < n; i++) {
            bool has_ts = false;
            if (ts) {
                for (cmsghdr* ch = CMSG_FIRSTHDR(&msgs[i].msg_hdr); ch; ch = CMSG_NXTHDR(&msgs[i].msg_hdr, ch))
                    if (ch->cmsg_level == SOL_SOCKET && ch->cmsg_type == SCM_TIMESTAMPING) { has_ts = true; break; }
            }
            if (has_ts) { call_stamped = true; }
            if (iovsz == MSGSZ && msgs[i].msg_len == MSGSZ) {
                // 메시지 단위: 스탬프는 메시지마다 셈
                if (has_ts) st_msgs++;
                p.feed((const char*)payloads.data() + (size_t)i * iovsz, MSGSZ);
            } else {
                // 큰 iov: 바이트 단위 파서. 스탬프는 항목당 1개로 셈
                if (has_ts) st_msgs += (int)(msgs[i].msg_len / MSGSZ);
                p.feed((const char*)payloads.data() + (size_t)i * iovsz, msgs[i].msg_len);
            }
            msgs[i].msg_hdr.msg_controllen = 256;
        }
        if (call_stamped) st_calls++;
    }
    if (calls) *calls = c;
    if (stamped_msgs) *stamped_msgs = st_msgs;
    if (stamped_calls) *stamped_calls = st_calls;
    if (!p.ok()) { printf("  [recvmmsg] CHECKSUM FAIL count=%d sum=%llu\n", p.count, (unsigned long long)p.sum); exit(1); }
    printf("  [recvmmsg vlen=%d iov=%zu wf1=%d ts=%d] worst single call %.1f ms\n",
           vlen, iovsz, (int)waitforone, (int)ts, worst_call_ns / 1e6);
    return now_ns() - t0;
}

// C: epoll 드레인. mode 0 = LT, 이벤트당 recv 1회 / 1 = LT, EAGAIN까지 드레인 / 2 = ET, EAGAIN까지 드레인
static int64_t drain_epoll(int fd, int mode, long* wait_calls) {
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
    Parser p;
    std::vector<char> buf(65536);
    long wc = 0;
    int64_t t0 = now_ns();
    struct epoll_event rev[1];
    while (p.count < N) {
        int n = epoll_wait(efd, rev, 1, 10000);
        if (n < 0) { if (errno == EINTR) continue; die("epoll_wait"); }
        if (n == 0) { printf("  [epoll] timeout count=%d\n", p.count); exit(1); }
        wc++;
        if (mode == 0) {
            ssize_t r = recv(fd, buf.data(), buf.size(), 0);
            if (r <= 0) { printf("  [epoll LT1] r=%zd errno=%d\n", r, errno); exit(1); }
            p.feed(buf.data(), (size_t)r);
        } else {
            for (;;) {
                ssize_t r = recv(fd, buf.data(), buf.size(), 0);
                if (r > 0) { p.feed(buf.data(), (size_t)r); if (p.count >= N) break; continue; }
                if (r == 0) { printf("  [epoll drain] EOF\n"); exit(1); }
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                if (errno == EINTR) continue;
                printf("  [epoll drain] r=%zd errno=%d\n", r, errno); exit(1);
            }
        }
    }
    close(efd);
    if (wait_calls) *wait_calls = wc;
    if (!p.ok()) { printf("  [epoll mode=%d] CHECKSUM FAIL count=%d\n", mode, p.count); exit(1); }
    return now_ns() - t0;
}

// E: sendmmsg 블라스트. 반환: 송신 시간(ns)
static int64_t blast_sendmmsg(int fd, int vlen) {
    // 메시지 vlen개씩 미리 채워 둔다 (seq는 전역 오프셋으로 이어진다)
    std::vector<struct mmsghdr> msgs(vlen);
    std::vector<struct iovec> iovs(vlen);
    std::vector<char> payloads((size_t)vlen * MSGSZ);
    memset(msgs.data(), 0, sizeof(struct mmsghdr) * vlen);
    for (int i = 0; i < vlen; i++) {
        iovs[i].iov_base = payloads.data() + (size_t)i * MSGSZ;
        iovs[i].iov_len = MSGSZ;
        msgs[i].msg_hdr.msg_iov = &iovs[i];
        msgs[i].msg_hdr.msg_iovlen = 1;
    }
    int64_t t0 = now_ns();
    int sent = 0;
    while (sent < N) {
        int batch = std::min(vlen, N - sent);
        for (int i = 0; i < batch; i++) fill_msg((char*)payloads.data() + (size_t)i * MSGSZ, (uint32_t)(sent + i));
        int n = sendmmsg(fd, msgs.data(), (unsigned)batch, 0);
        if (n <= 0) { printf("  [sendmmsg] n=%d errno=%d sent=%d\n", n, errno, sent); exit(1); }
        sent += n;
    }
    return now_ns() - t0;
}

// 검증용 평범 드레인 (시간 측정 안 함)
static void drain_plain(int fd) {
    Parser p; std::vector<char> buf(65536);
    while (p.count < N) {
        ssize_t r = recv(fd, buf.data(), buf.size(), 0);
        if (r <= 0) { printf("  [drain_plain] r=%zd errno=%d\n", r, errno); exit(1); }
        p.feed(buf.data(), (size_t)r);
    }
    if (!p.ok()) { printf("  [drain_plain] CHECKSUM FAIL\n"); exit(1); }
}

static void print_ns(const char* label, double ns) {
    printf("    %-42s %8.1f ns/msg  (%7.1f ms total)\n", label, ns, ns * N / 1e6);
}

int main() {
    pin(0);
    utsname un; uname(&un);
    printf("Week 22 batch drain: N=%d x %dB, kernel %s, pre-fill (sender blasts, then receiver drains)\n",
           N, MSGSZ, un.release);
    printf("Sockets: SO_SNDBUF/SO_RCVBUF 4MiB requested (8MiB effective), TCP_NODELAY, client core 0\n\n");

    // ---------- Part A: 수신 호출 방식별 처리량 ----------
    printf("== Part A. 수신 호출 방식별 처리량 (3회 중앙값) ==\n");
    {
        double r[3]; long calls[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recv64(p.srv, &calls[i]) / N; close_pair(p); }
        print_ns("A1 recv 64B (MSG_WAITALL)", median3(r[0], r[1], r[2]));
        printf("       calls: %ld %ld %ld\n", calls[0], calls[1], calls[2]);
    }
    {
        double r[3]; long calls[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recvmsg64(p.srv, false, &calls[i], nullptr) / N; close_pair(p); }
        print_ns("A2 recvmsg 64B (MSG_WAITALL)", median3(r[0], r[1], r[2]));
        printf("       calls: %ld %ld %ld\n", calls[0], calls[1], calls[2]);
    }
    {
        double r[3]; long calls[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recvmsg_batch(p.srv, 65536, false, &calls[i], nullptr) / N; close_pair(p); }
        print_ns("A3 recvmsg 64KiB 배치", median3(r[0], r[1], r[2]));
        printf("       calls: %ld %ld %ld\n", calls[0], calls[1], calls[2]);
    }
    {
        double r[3]; long calls[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recvmmsg(p.srv, 64, 64, true, false, &calls[i], nullptr, nullptr) / N; close_pair(p); }
        print_ns("A4 recvmmsg vlen=64, 64B, WAITFORONE", median3(r[0], r[1], r[2]));
        printf("       calls: %ld %ld %ld\n", calls[0], calls[1], calls[2]);
    }
    {
        double r[3]; long calls[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recvmmsg(p.srv, 64, 4096, true, false, &calls[i], nullptr, nullptr) / N; close_pair(p); }
        print_ns("A5 recvmmsg vlen=64, 4KiB iov, WAITFORONE", median3(r[0], r[1], r[2]));
        printf("       calls: %ld %ld %ld\n", calls[0], calls[1], calls[2]);
    }
    // A6 데모: WAITFORONE 없이 recvmmsg — 꼬리에서 vlen개를 채울 때까지 블록한다.
    // 소켓 타임아웃을 1초로 줄여 1회만 시연한다.
    printf("  -- A6 demo (1 rep, SO_RCVTIMEO=1s): recvmmsg vlen=64 WITHOUT MSG_WAITFORONE --\n");
    {
        Pair p = make_pair(1);
        blast_send(p.cli);
        int64_t t = drain_recvmmsg(p.srv, 64, 64, false, false, nullptr, nullptr, nullptr);
        printf("    A6 recvmmsg vlen=64, no WAITFORONE: %.1f ns/msg (%.1f ms total) — tail stall included\n",
               (double)t / N, t / 1e6);
        close_pair(p);
    }

    // ---------- Part B: 타임스탬프 희석 ----------
    printf("\n== Part B. 타임스탬프 희석 — SO_TIMESTAMPING ON (3회 중앙값) ==\n");
    {
        double r[3]; long calls[3], st[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recvmsg64(p.srv, true, &calls[i], &st[i]) / N; close_pair(p); }
        print_ns("B1 recvmsg 64B + TS", median3(r[0], r[1], r[2]));
        printf("       stamped msgs: %ld %ld %ld / %d\n", st[0], st[1], st[2], N);
    }
    {
        double r[3]; long calls[3], st[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recvmsg_batch(p.srv, 65536, true, &calls[i], &st[i]) / N; close_pair(p); }
        print_ns("B2 recvmsg 64KiB 배치 + TS", median3(r[0], r[1], r[2]));
        printf("       stamped calls: %ld %ld %ld (calls %ld %ld %ld) — msgs stamped = calls\n",
               st[0], st[1], st[2], calls[0], calls[1], calls[2]);
    }
    {
        double r[3]; long calls[3], st[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recvmmsg(p.srv, 64, 64, true, true, &calls[i], &st[i], nullptr) / N; close_pair(p); }
        print_ns("B3 recvmmsg 64B + TS + WAITFORONE", median3(r[0], r[1], r[2]));
        printf("       stamped msgs: %ld %ld %ld / %d\n", st[0], st[1], st[2], N);
    }
    {
        double r[3]; long calls[3], st[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_recvmmsg(p.srv, 64, 4096, true, true, &calls[i], &st[i], nullptr) / N; close_pair(p); }
        print_ns("B4 recvmmsg 4KiB iov + TS + WAITFORONE", median3(r[0], r[1], r[2]));
        printf("       stamped msgs (per-entry stamp x msgs/entry): %ld %ld %ld / %d ; calls %ld %ld %ld\n",
               st[0], st[1], st[2], N, calls[0], calls[1], calls[2]);
    }

    // ---------- Part C: epoll 배치 ----------
    printf("\n== Part C. epoll 배치 드레인 (3회 중앙값) ==\n");
    {
        double r[3]; long wc[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_epoll(p.srv, 0, &wc[i]) / N; close_pair(p); }
        print_ns("C1 epoll LT, 이벤트당 recv 1회 (64KiB)", median3(r[0], r[1], r[2]));
        printf("       epoll_wait calls: %ld %ld %ld\n", wc[0], wc[1], wc[2]);
    }
    {
        double r[3]; long wc[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_epoll(p.srv, 1, &wc[i]) / N; close_pair(p); }
        print_ns("C2 epoll LT, EAGAIN까지 드레인", median3(r[0], r[1], r[2]));
        printf("       epoll_wait calls: %ld %ld %ld\n", wc[0], wc[1], wc[2]);
    }
    {
        double r[3]; long wc[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); blast_send(p.cli); r[i] = (double)drain_epoll(p.srv, 2, &wc[i]) / N; close_pair(p); }
        print_ns("C3 epoll ET, EAGAIN까지 드레인", median3(r[0], r[1], r[2]));
        printf("       epoll_wait calls: %ld %ld %ld\n", wc[0], wc[1], wc[2]);
    }

    // ---------- Part D: 배치 버퍼 크기 스윕 ----------
    printf("\n== Part D. recvmsg 배치 버퍼 크기 스윕 (3회 중앙값) ==\n");
    {
        const size_t sizes[] = {64, 1024, 4096, 16384, 65536, 262144};
        for (size_t s : sizes) {
            double r[3]; long calls[3];
            for (int i = 0; i < 3; i++) {
                Pair p = make_pair(); blast_send(p.cli);
                if (s == 64) r[i] = (double)drain_recvmsg64(p.srv, false, &calls[i], nullptr) / N;
                else r[i] = (double)drain_recvmsg_batch(p.srv, s, false, &calls[i], nullptr) / N;
                close_pair(p);
            }
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "D recvmsg 버퍼 %zu B%s", s, s == 64 ? " (MSG_WAITALL)" : "");
            print_ns(lbl, median3(r[0], r[1], r[2]));
            printf("       calls: %ld %ld %ld\n", calls[0], calls[1], calls[2]);
        }
    }

    // ---------- Part E: 송신 측 배치 ----------
    printf("\n== Part E. 송신 측 배치 — send vs sendmmsg (3회 중앙값, 송신 시간만) ==\n");
    {
        double r[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); r[i] = (double)blast_send(p.cli) / N; drain_plain(p.srv); close_pair(p); }
        print_ns("E1 send() 64B씩", median3(r[0], r[1], r[2]));
    }
    {
        double r[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); r[i] = (double)blast_sendmmsg(p.cli, 64) / N; drain_plain(p.srv); close_pair(p); }
        print_ns("E2 sendmmsg() vlen=64", median3(r[0], r[1], r[2]));
    }
    {
        double r[3];
        for (int i = 0; i < 3; i++) { Pair p = make_pair(); r[i] = (double)blast_sendmmsg(p.cli, 1024) / N; drain_plain(p.srv); close_pair(p); }
        print_ns("E3 sendmmsg() vlen=1024", median3(r[0], r[1], r[2]));
    }

    printf("\nALL CHECKSUMS OK\n");
    return 0;
}
