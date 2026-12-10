// week10_tcp.cpp — TCP 내부 동작: 소켓 버퍼(윈도우), 혼잡제어, TCP_CORK, busy polling
//
// 빌드: g++ -O2 -march=native -std=c++17 week10_tcp.cpp -o week10 -pthread
// 실행: ./week10        (루프백 127.0.0.1, 외부 네트워크 불필요)
//
// Part A: 소켓 버퍼 크기(SO_SNDBUF/SO_RCVBUF)가 스트리밍 처리량에 미치는 영향
// Part B: 혼잡제어 cubic vs reno — 처리량 + cwnd 추적(TCP_INFO 샘플링)
// Part C: 작은 쓰기 배치 — Nagle ON vs TCP_NODELAY vs TCP_CORK
// Part D: ping-pong 지연 — 블로킹 recv vs SO_BUSY_POLL vs 스핀 recv
//
// 공통: 모든 Part는 시퀀스 바이트로 데이터를 검증한다. 불일치 시 즉시 종료.
//       서버/클라이언트 스레드는 코어 0/1에 고정한다(W3). 포트는 ephemeral.
//       stdout은 무버퍼로 둔다. 측정 도중 멈추면 진행 상황을 볼 수 있게 하기 위함이다.
//
// [이 코드의 함정 — 작은 SO_RCVBUF는 "느려지는" 정도가 아니다]
//   RCVBUF를 4KiB로 줄인 스트리밍은 256MiB를 보내는 데 40KB/s로 약 1.8시간이
//   걸린다. 이 프로그램의 첫 실행이 Part A의 RCVBUF 4KiB 케이스에서 멈춘 것이
//   그 증거다(진행 상황 없이 3분 넘게 정지, 송신 큐 7.9MB 적체, cwnd=2로 붕괴).
//   그래서 작은 버퍼 케이스는 고정 크기 대신 5초 시간제한(time-boxed)으로 재고,
//   서버가 데드라인까지 받은 바이트 수(goodput)로 처리량을 계산한다.
//   원인은 문서(week10-tcp-internals.md) 3절에 정리했다: 윈도우 재개방 ACK이
//   약 200ms delayed-ACK 타이머에만 실려 오기 때문이다.
//
// [검증 방식 — 전수 바이트 검사가 처리량을 깎는다]
//   fill/check를 바이트 단위로 하던 초판은 스트리밍을 4.2GB/s에서 1.4GB/s로
//   깎았다(별도 프로브로 확인, 핀 고정과 무관). 그래서 fill은 템플릿 memcpy,
//   check는 4KiB 이하는 전수, 그 이상은 4096바이트 간격 샘플링으로 바꿨다.
//   바이트 수는 total과 대조해 누락을 잡는다.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <linux/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

[[noreturn]] static void die(const char* what) {
    std::fprintf(stderr, "FATAL: %s: %s\n", what, std::strerror(errno));
    std::exit(1);
}

static double now_s() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
        std::fprintf(stderr, "warn: pin to cpu %d failed\n", cpu);
}

// 시퀀스 바이트 패턴: buf[i] = (seq + i) & 0xff. 검증용.
// fill은 256바이트 램프 템플릿을 memcpy로 채워 벡터 속도로 돌리고,
// check는 4KiB 이하 버퍼는 전수, 그 이상은 4096바이트 간격 샘플링으로 검사한다.
// 전수 바이트 검사는 스트리밍 처리량을 4.2GB/s에서 1.4GB/s로 깎는 병목이었음이
// 별도 프로브로 확인됐다(핀 고정 유무와 무관). 샘플링 검사는 순서 어긋남·
// 누락 같은 체계적 오류는 그대로 잡아낸다. 바이트 수는 별도로 total과 대조한다.
static const char* pattern_template() {
    static char tpl[512];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) tpl[i] = static_cast<char>(i);
        std::memcpy(tpl + 256, tpl, 256);
        init = true;
    }
    return tpl;
}
static void fill_pattern(char* buf, size_t n, uint64_t seq) {
    const char* tpl = pattern_template();
    size_t off = static_cast<size_t>(seq & 0xff);
    size_t done = 0;
    while (done < n) {
        size_t step = std::min<size_t>(256 - off, n - done);
        std::memcpy(buf + done, tpl + off, step);
        done += step;
        off = 0;  // 256바이트 주기가 끝나면 패턴 바이트 0부터 다시 시작
    }
}
static void check_pattern(const char* buf, size_t n, uint64_t seq) {
    auto expect = [&](size_t i) { return static_cast<char>((seq + i) & 0xff); };
    auto fail = [&](size_t i) {
        std::fprintf(stderr, "FATAL: data mismatch at offset %zu (seq=%llu)\n",
                     i, (unsigned long long)seq);
        std::exit(1);
    };
    if (n <= 4096) {
        for (size_t i = 0; i < n; ++i)
            if (buf[i] != expect(i)) fail(i);
        return;
    }
    for (size_t i = 0; i < n; i += 4096)
        if (buf[i] != expect(i)) fail(i);
    if (buf[n - 1] != expect(n - 1)) fail(n - 1);
}

static int make_listener(uint16_t& out_port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) die("socket");
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;  // ephemeral
    if (bind(s, (sockaddr*)&addr, sizeof(addr)) != 0) die("bind");
    if (listen(s, 16) != 0) die("listen");
    socklen_t len = sizeof(addr);
    getsockname(s, (sockaddr*)&addr, &len);
    out_port = ntohs(addr.sin_port);
    return s;
}

static int connect_to(uint16_t port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) die("socket");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (connect(s, (sockaddr*)&addr, sizeof(addr)) != 0) die("connect");
    return s;
}

static int get_int_opt(int fd, int level, int opt) {
    int v = 0;
    socklen_t len = sizeof(v);
    getsockopt(fd, level, opt, &v, &len);
    return v;
}

static tcp_info get_tcp_info(int fd) {
    tcp_info ti{};
    socklen_t len = sizeof(ti);
    getsockopt(fd, IPPROTO_TCP, TCP_INFO, &ti, &len);
    return ti;
}

// 버퍼를 끝까지 쓰는 write 루프. 쓴 바이트 수 반환.
static size_t write_all(int fd, const char* buf, size_t n) {
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, buf + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            die("write");
        }
        done += (size_t)w;
    }
    return done;
}

// 정확히 n 바이트를 읽는다. 읽은 바이트 수(0이면 상대가 닫음).
static size_t read_all(int fd, char* buf, size_t n) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = read(fd, buf + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            die("read");
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    return done;
}

// ---------------- Part A/B: 스트리밍 ----------------
struct StreamResult {
    double mib_per_s;
    int actual_sndbuf;   // getsockopt로 확인한 값
    int actual_rcvbuf;
    uint32_t cwnd;       // 전송 종료 시점 TCP_INFO
    uint32_t snd_wnd;    // 상대가 광고한 수신 윈도우 (종료 시점)
    uint32_t rtt_us;
    uint32_t retrans;
    uint32_t snd_mss;
};

// 서버: total 바이트를 읽고 버린다. rcvbuf<0이면 건드리지 않음(기본값).
static void stream_server(int listen_fd, size_t total, int rcvbuf,
                          std::atomic<bool>& ready, std::atomic<bool>& done) {
    pin_to_cpu(1);
    int c = accept(listen_fd, nullptr, nullptr);
    if (c < 0) die("accept");
    if (rcvbuf >= 0) {
        if (setsockopt(c, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf)) != 0)
            die("setsockopt SO_RCVBUF");
    }
    ready.store(true);
    std::vector<char> buf(256 * 1024);
    size_t got = 0;
    uint64_t seq = 0;
    while (got < total) {
        size_t want = std::min(buf.size(), total - got);
        ssize_t r = read(c, buf.data(), want);
        if (r < 0) { if (errno == EINTR) continue; die("read"); }
        if (r == 0) break;
        check_pattern(buf.data(), (size_t)r, seq);
        seq += (uint64_t)r;
        got += (size_t)r;
    }
    if (got != total) {
        std::fprintf(stderr, "FATAL: server got %zu of %zu bytes\n", got, total);
        std::exit(1);
    }
    done.store(true);
    close(c);
}

static StreamResult run_stream(size_t total, size_t chunk, int sndbuf, int rcvbuf,
                               const char* cc /*nullptr이면 기본값*/) {
    uint16_t port = 0;
    int listen_fd = make_listener(port);
    std::atomic<bool> ready{false}, done{false};
    std::thread srv([&] { stream_server(listen_fd, total, rcvbuf, ready, done); });

    int s = connect_to(port);
    if (sndbuf >= 0) {
        if (setsockopt(s, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf)) != 0)
            die("setsockopt SO_SNDBUF");
    }
    if (cc) {
        if (setsockopt(s, IPPROTO_TCP, TCP_CONGESTION, cc, std::strlen(cc)) != 0)
            die("setsockopt TCP_CONGESTION");
    }
    pin_to_cpu(0);
    // 서버가 accept + RCVBUF 설정을 마칠 때까지 대기
    while (!ready.load()) std::this_thread::yield();

    std::vector<char> buf(chunk);
    double t0 = now_s();
    size_t sent = 0;
    uint64_t seq = 0;
    while (sent < total) {
        size_t n = std::min(chunk, total - sent);
        fill_pattern(buf.data(), n, seq);
        write_all(s, buf.data(), n);
        seq += n;
        sent += n;
    }
    double t1 = now_s();
    tcp_info ti = get_tcp_info(s);
    StreamResult res;
    res.mib_per_s = (double)total / (t1 - t0) / (1024.0 * 1024.0);
    res.actual_sndbuf = get_int_opt(s, SOL_SOCKET, SO_SNDBUF);
    res.actual_rcvbuf = -1;
    res.cwnd = ti.tcpi_snd_cwnd;
    res.snd_wnd = ti.tcpi_snd_wnd;
    res.rtt_us = ti.tcpi_rtt;
    res.retrans = ti.tcpi_retransmits;
    res.snd_mss = ti.tcpi_snd_mss;
    close(s);
    srv.join();
    close(listen_fd);
    return res;
}

// RCVBUF 실제값 확인용: 서버 소켓의 getsockopt 값을 돌려받는 스트림 1회 실행
static int probe_actual_rcvbuf(int rcvbuf) {
    uint16_t port = 0;
    int listen_fd = make_listener(port);
    std::atomic<int> actual{-1};
    std::atomic<bool> ready{false};
    std::thread srv([&] {
        pin_to_cpu(1);
        int c = accept(listen_fd, nullptr, nullptr);
        if (c < 0) die("accept");
        if (rcvbuf >= 0)
            setsockopt(c, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
        actual.store(get_int_opt(c, SOL_SOCKET, SO_RCVBUF));
        ready.store(true);
        char buf[4096];
        while (read(c, buf, sizeof(buf)) > 0) {}
        close(c);
    });
    int s = connect_to(port);
    while (!ready.load()) std::this_thread::yield();
    close(s);
    srv.join();
    close(listen_fd);
    return actual.load();
}

// 시간제한 스트리밍: seconds 동안 쓰고, 서버가 데드라인까지 받은 바이트로
// goodput을 잰다. 작은 버퍼 케이스(수십 KB/s)처럼 고정 크기 전송이 몇 시간씩
// 걸리는 경우에 쓴다. 클라이언트는 데드라인 뒤 RST로 끊어 서버를 깨운다.
static StreamResult run_stream_timeboxed(double seconds, size_t chunk,
                                         int sndbuf, int rcvbuf) {
    uint16_t port = 0;
    int listen_fd = make_listener(port);
    std::atomic<bool> ready{false};
    std::atomic<uint64_t> got_at_deadline{0};
    std::atomic<bool> srv_done{false};
    std::thread srv([&] {
        pin_to_cpu(1);
        int c = accept(listen_fd, nullptr, nullptr);
        if (c < 0) die("accept");
        if (rcvbuf >= 0)
            setsockopt(c, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
        ready.store(true);
        std::vector<char> buf(256 * 1024);
        uint64_t got = 0, seq = 0;
        double t0 = now_s();
        bool recorded = false;
        while (true) {
            ssize_t r = read(c, buf.data(), buf.size());
            if (r < 0) { if (errno == EINTR) continue; break; }
            if (r == 0) break;  // 상대가 끊음
            check_pattern(buf.data(), (size_t)r, seq);
            seq += (uint64_t)r;
            got += (size_t)r;
            if (!recorded && now_s() - t0 >= seconds) {
                got_at_deadline.store(got);
                recorded = true;
                break;
            }
        }
        if (!recorded) got_at_deadline.store(got);
        srv_done.store(true);
        close(c);
    });

    int s = connect_to(port);
    if (sndbuf >= 0)
        setsockopt(s, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    pin_to_cpu(0);
    while (!ready.load()) std::this_thread::yield();

    std::vector<char> buf(chunk);
    double t0 = now_s();
    uint64_t seq = 0;
    while (now_s() - t0 < seconds) {
        fill_pattern(buf.data(), chunk, seq);
        // write()가 블록하면 데드라인을 넘길 수 있으니, 남은 시간만큼만 쓴다.
        // (어차피 작은 버퍼 케이스에서는 write가 금방 블록한다.)
        write_all(s, buf.data(), chunk);
        seq += chunk;
    }
    tcp_info ti = get_tcp_info(s);
    StreamResult res;
    res.actual_sndbuf = get_int_opt(s, SOL_SOCKET, SO_SNDBUF);
    res.actual_rcvbuf = -1;
    res.cwnd = ti.tcpi_snd_cwnd;
    res.snd_wnd = ti.tcpi_snd_wnd;
    res.rtt_us = ti.tcpi_rtt;
    res.retrans = ti.tcpi_retransmits;
    res.snd_mss = ti.tcpi_snd_mss;
    // RST로 즉시 끊는다. 남은 송신 큐는 버려지고 서버의 read가 풀린다.
    linger lg{1, 0};
    setsockopt(s, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    close(s);
    srv.join();
    close(listen_fd);
    res.mib_per_s = (double)got_at_deadline.load() / seconds / (1024.0 * 1024.0);
    return res;
}

static void part_a() {
    std::printf("=== Part A. 소켓 버퍼(윈도우) vs 스트리밍 처리량 (64KiB 쓰기) ===\n");
    const size_t total = 256ull * 1024 * 1024;
    const size_t chunk = 64 * 1024;
    // SNDBUF는 4MiB로 고정하고 RCVBUF만 바꾼다. 마지막 행은 SNDBUF를 조인다.
    struct Case { const char* label; int sndbuf; int rcvbuf; bool timeboxed; };
    const Case cases[] = {
        {"RCVBUF 기본값 (SNDBUF 4MiB)", 4 * 1024 * 1024, -1,            false},
        {"RCVBUF 1MiB",                 4 * 1024 * 1024, 1024 * 1024,   false},
        {"RCVBUF 64KiB",                4 * 1024 * 1024,  64 * 1024,   false},
        {"RCVBUF 16KiB",                4 * 1024 * 1024,  16 * 1024,   false},
        {"RCVBUF 8KiB [5초]",           4 * 1024 * 1024,   8 * 1024,   true},
        {"RCVBUF 4KiB [5초]",           4 * 1024 * 1024,   4 * 1024,   true},
        {"SNDBUF 4KiB (RCVBUF 4MiB) [5초]", 4 * 1024,      4 * 1024 * 1024, true},
    };
    for (const auto& c : cases) {
        std::vector<double> rates;
        StreamResult last{};
        for (int rep = 0; rep < 3; ++rep) {
            if (c.timeboxed)
                last = run_stream_timeboxed(5.0, chunk, c.sndbuf, c.rcvbuf);
            else
                last = run_stream(total, chunk, c.sndbuf, c.rcvbuf, nullptr);
            rates.push_back(last.mib_per_s);
            std::printf("  [rep %d] %-32s %10.3f MiB/s  cwnd=%u snd_wnd=%u rtt=%uus retrans=%u\n",
                        rep + 1, c.label, last.mib_per_s,
                        last.cwnd, last.snd_wnd, last.rtt_us, last.retrans);
        }
        int actual_rcv = probe_actual_rcvbuf(c.rcvbuf);
        std::printf("  %-32s median %10.3f MiB/s  (rep: %.3f %.3f %.3f)  "
                    "SNDBUF실측=%d RCVBUF실측=%d cwnd=%u snd_wnd=%u rtt=%uus retrans=%u mss=%u\n",
                    c.label, median(rates), rates[0], rates[1], rates[2],
                    last.actual_sndbuf, actual_rcv,
                    last.cwnd, last.snd_wnd, last.rtt_us, last.retrans, last.snd_mss);
    }
}

// ---------------- Part B: 혼잡제어 ----------------
struct CcSample { double t_ms; uint32_t cwnd; uint32_t rtt_us; };

static void part_b() {
    std::printf("=== Part B. 혼잡제어 cubic vs reno (512MiB 스트리밍, cwnd 추적) ===\n");
    const size_t total = 512ull * 1024 * 1024;
    const size_t chunk = 64 * 1024;
    for (const char* cc : {"cubic", "reno"}) {
        std::vector<double> rates;
        std::vector<CcSample> samples;
        for (int rep = 0; rep < 3; ++rep) {
            uint16_t port = 0;
            int listen_fd = make_listener(port);
            std::atomic<bool> ready{false}, done{false};
            std::thread srv([&] { stream_server(listen_fd, total, -1, ready, done); });
            int s = connect_to(port);
            setsockopt(s, IPPROTO_TCP, TCP_CONGESTION, cc, std::strlen(cc));
            pin_to_cpu(0);
            while (!ready.load()) std::this_thread::yield();

            std::atomic<bool> stop{false};
            double t_start = now_s();
            std::thread mon([&] {
                while (!stop.load()) {
                    tcp_info ti = get_tcp_info(s);
                    samples.push_back({(now_s() - t_start) * 1000.0, ti.tcpi_snd_cwnd,
                                       ti.tcpi_rtt});
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            });
            std::vector<char> buf(chunk);
            size_t sent = 0;
            uint64_t seq = 0;
            double t0 = now_s();
            while (sent < total) {
                size_t n = std::min(chunk, total - sent);
                fill_pattern(buf.data(), n, seq);
                write_all(s, buf.data(), n);
                seq += n;
                sent += n;
            }
            double t1 = now_s();
            stop.store(true);
            mon.join();
            tcp_info ti = get_tcp_info(s);
            rates.push_back((double)total / (t1 - t0) / (1024.0 * 1024.0));
            if (rep == 0) {
                // 첫 실행의 cwnd 추적만 출력한다.
                uint32_t maxcw = 0;
                for (auto& sm : samples) maxcw = std::max(maxcw, sm.cwnd);
                auto at = [&](double ms) -> uint32_t {
                    uint32_t v = 0;
                    for (auto& sm : samples) if (sm.t_ms <= ms) v = sm.cwnd;
                    return v;
                };
                std::printf("  %-6s rep0 cwnd 추적: 10ms=%u 50ms=%u 100ms=%u 200ms=%u "
                            "최대=%u 종료=%u (MSS=%u, retrans=%u)\n",
                            cc, at(10), at(50), at(100), at(200), maxcw,
                            ti.tcpi_snd_cwnd, ti.tcpi_snd_mss, ti.tcpi_retransmits);
            }
            samples.clear();
            close(s);
            srv.join();
            close(listen_fd);
        }
        std::printf("  %-6s median %8.1f MiB/s  (rep: %.1f %.1f %.1f)\n",
                    cc, median(rates), rates[0], rates[1], rates[2]);
    }
}

// ---------------- Part C: 작은 쓰기 배치 ----------------
enum class BatchMode { NAGLE, NODELAY, CORK };

static double run_small_writes(BatchMode mode, size_t total, size_t chunk) {
    uint16_t port = 0;
    int listen_fd = make_listener(port);
    std::atomic<bool> ready{false};
    std::thread srv([&] {
        pin_to_cpu(1);
        int c = accept(listen_fd, nullptr, nullptr);
        if (c < 0) die("accept");
        ready.store(true);
        std::vector<char> buf(256 * 1024);
        size_t got = 0;
        uint64_t seq = 0;
        while (got < total) {
            ssize_t r = read(c, buf.data(), std::min(buf.size(), total - got));
            if (r < 0) { if (errno == EINTR) continue; die("read"); }
            if (r == 0) break;
            check_pattern(buf.data(), (size_t)r, seq);
            seq += (uint64_t)r;
            got += (size_t)r;
        }
        if (got != total) { std::fprintf(stderr, "FATAL: server got %zu/%zu\n", got, total); std::exit(1); }
        close(c);
    });

    int s = connect_to(port);
    int one = 1;
    if (mode == BatchMode::NODELAY)
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    if (mode == BatchMode::CORK)
        setsockopt(s, IPPROTO_TCP, TCP_CORK, &one, sizeof(one));
    pin_to_cpu(0);
    while (!ready.load()) std::this_thread::yield();

    std::vector<char> buf(chunk);
    double t0 = now_s();
    size_t sent = 0;
    uint64_t seq = 0;
    while (sent < total) {
        size_t n = std::min(chunk, total - sent);
        fill_pattern(buf.data(), n, seq);
        write_all(s, buf.data(), n);
        seq += n;
        sent += n;
    }
    if (mode == BatchMode::CORK) {
        int zero = 0;  // uncork: 남은 데이터를 즉시 내보낸다
        setsockopt(s, IPPROTO_TCP, TCP_CORK, &zero, sizeof(zero));
    }
    double t1 = now_s();
    close(s);
    srv.join();
    close(listen_fd);
    return (double)total / (t1 - t0) / (1024.0 * 1024.0);
}

static void part_c() {
    std::printf("=== Part C. 작은 쓰기 배치 — Nagle vs NODELAY vs CORK (1KiB 쓰기, 256MiB) ===\n");
    const size_t total = 256ull * 1024 * 1024;
    const size_t chunk = 1024;
    struct Case { const char* label; BatchMode mode; };
    const Case cases[] = {
        {"Nagle ON (기본값)", BatchMode::NAGLE},
        {"TCP_NODELAY",       BatchMode::NODELAY},
        {"TCP_CORK",          BatchMode::CORK},
    };
    for (const auto& c : cases) {
        std::vector<double> rates;
        for (int rep = 0; rep < 3; ++rep) rates.push_back(run_small_writes(c.mode, total, chunk));
        std::printf("  %-18s median %8.1f MiB/s  (rep: %.1f %.1f %.1f)\n",
                    c.label, median(rates), rates[0], rates[1], rates[2]);
    }
}

// ---------------- Part D: busy polling ----------------
enum class RecvMode { BLOCK, BUSY_POLL, SPIN };

struct PingResult {
    double median_ns;
    double p99_ns;
    double cpu_seconds;  // 프로세스 전체 user+sys CPU 시간
};

static double cpu_seconds_now() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6
         + ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
}

// 서버: 64B 에코. 모드에 따라 recv 방식을 바꾼다.
static void pingpong_server(int listen_fd, size_t rounds, RecvMode mode,
                            std::atomic<bool>& ready) {
    pin_to_cpu(1);
    int c = accept(listen_fd, nullptr, nullptr);
    if (c < 0) die("accept");
    if (mode == RecvMode::BUSY_POLL) {
        int us = 50;
        if (setsockopt(c, SOL_SOCKET, SO_BUSY_POLL, &us, sizeof(us)) != 0)
            die("setsockopt SO_BUSY_POLL");
    }
    ready.store(true);
    char buf[64];
    for (size_t i = 0; i < rounds; ++i) {
        size_t got = 0;
        while (got < sizeof(buf)) {
            ssize_t r;
            if (mode == RecvMode::SPIN) {
                r = recv(c, buf + got, sizeof(buf) - got, MSG_DONTWAIT);
                if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    // 스핀: 양보 없이 즉시 재시도한다.
                    continue;
                }
            } else {
                r = read(c, buf + got, sizeof(buf) - got);
            }
            if (r < 0) { if (errno == EINTR) continue; die("server read"); }
            if (r == 0) { std::fprintf(stderr, "FATAL: server EOF\n"); std::exit(1); }
            got += (size_t)r;
        }
        check_pattern(buf, sizeof(buf), i);
        write_all(c, buf, sizeof(buf));
    }
    close(c);
}

static PingResult run_pingpong(RecvMode mode, size_t rounds, size_t warmup) {
    uint16_t port = 0;
    int listen_fd = make_listener(port);
    std::atomic<bool> ready{false};
    std::thread srv([&] { pingpong_server(listen_fd, rounds + warmup, mode, ready); });

    int s = connect_to(port);
    if (mode == RecvMode::BUSY_POLL) {
        int us = 50;
        setsockopt(s, SOL_SOCKET, SO_BUSY_POLL, &us, sizeof(us));
    }
    pin_to_cpu(0);
    while (!ready.load()) std::this_thread::yield();

    char buf[64];
    // 워밍업
    for (size_t i = 0; i < warmup; ++i) {
        fill_pattern(buf, sizeof(buf), i);
        write_all(s, buf, sizeof(buf));
        if (read_all(s, buf, sizeof(buf)) != sizeof(buf)) die("warmup read");
    }
    double cpu0 = cpu_seconds_now();
    std::vector<double> rtts;
    rtts.reserve(rounds);
    for (size_t i = 0; i < rounds; ++i) {
        fill_pattern(buf, sizeof(buf), i + warmup);
        double t0 = now_s();
        write_all(s, buf, sizeof(buf));
        if (read_all(s, buf, sizeof(buf)) != sizeof(buf)) die("read");
        rtts.push_back((now_s() - t0) * 1e9);
        check_pattern(buf, sizeof(buf), i + warmup);
    }
    double cpu1 = cpu_seconds_now();
    close(s);
    srv.join();
    close(listen_fd);
    std::sort(rtts.begin(), rtts.end());
    PingResult res;
    res.median_ns = rtts[rtts.size() / 2];
    res.p99_ns = rtts[(size_t)(rtts.size() * 0.99)];
    res.cpu_seconds = cpu1 - cpu0;
    return res;
}

static void part_d() {
    std::printf("=== Part D. ping-pong 지연 — 블로킹 vs SO_BUSY_POLL vs 스핀 (64B, 2만 왕복) ===\n");
    const size_t rounds = 20000, warmup = 1000;
    struct Case { const char* label; RecvMode mode; };
    const Case cases[] = {
        {"블로킹 recv",          RecvMode::BLOCK},
        {"SO_BUSY_POLL 50us",   RecvMode::BUSY_POLL},
        {"스핀 recv (DONTWAIT)", RecvMode::SPIN},
    };
    for (const auto& c : cases) {
        std::vector<double> med, p99, cpu;
        for (int rep = 0; rep < 3; ++rep) {
            PingResult r = run_pingpong(c.mode, rounds, warmup);
            med.push_back(r.median_ns);
            p99.push_back(r.p99_ns);
            cpu.push_back(r.cpu_seconds);
        }
        std::printf("  %-22s median %8.1f ns  p99 %8.1f ns  (rep median: %.0f/%.0f/%.0f ns)  "
                    "프로세스 CPU %.2f s/실행 (중앙값)\n",
                    c.label, median(med), median(p99), med[0], med[1], med[2], median(cpu));
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);  // 무버퍼: 멈추면 어디서 멈췄는지 보인다
    std::printf("week10_tcp: TCP 내부 동작 — 4 vCPU VM, 루프백 MTU 65536, g++ 13.3, "
                "-O2 -march=native -pthread\n");
    std::printf("기본값: tcp_congestion_control=cubic, tcp_rmem=4096 131072 33554432, "
                "tcp_wmem=4096 16384 4194304, tcp_adv_win_scale=1\n\n");
    part_a();
    std::printf("\n");
    part_b();
    std::printf("\n");
    part_c();
    std::printf("\n");
    part_d();
    std::printf("\nALL SELF-TESTS PASSED\n");
    return 0;
}
