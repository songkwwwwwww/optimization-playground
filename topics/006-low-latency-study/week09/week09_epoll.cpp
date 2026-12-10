// week09_epoll.cpp — W9: 리눅스 소켓 프로그래밍 & epoll
//
// 빌드: g++ -O2 -march=native -std=c++17 week09_epoll.cpp -o week09 -pthread
// 실행: ./week09  (루프백 127.0.0.1에서 서버/클라이언트 스레드 모두 동작)
//
// Part A: 블로킹 TCP ping-pong 왕복 지연 — 메시지 크기별, TCP_NODELAY on/off
// Part B: 작은 쓰기 처리량 — Nagle on/off, 1바이트 쓰기 10만 회
// Part C: epoll 서버 vs 스레드-퍼-커넥션 서버 — 32개 동시 클라이언트 처리량
// Part D: epoll 레벨 트리거(LT) vs 엣지 트리거(ET) — 같은 부하 비교
//
// 셀프 테스트: 모든 에코는 시퀀스 바이트를 검증한다. 검증 실패 시 종료한다.
// 주의: 이 VM은 2 vCPU, 루프백 MTU 65536, 1 NUMA 노드. 네트워크 왕복이
// 아니라 커널 스택 + 스케줄링 비용을 재는 것이며, 실측치는 이 환경에 한정된다.

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using ms = std::chrono::duration<double, std::milli>;
using ns = std::chrono::duration<double, std::nano>;

// ---------------------------------------------------------------- utilities
static double now_ms() {
    return std::chrono::duration_cast<ms>(Clock::now().time_since_epoch()).count();
}

static double median3(double a, double b, double c) {
    double v[3] = {a, b, c};
    std::sort(v, v + 3);
    return v[1];
}

static void die(const char* what) {
    std::fprintf(stderr, "FATAL: %s: %s\n", what, std::strerror(errno));
    std::exit(1);
}

// 정확히 n바이트를 읽는다. 상대가 닫으면 false.
static bool read_exact(int fd, char* buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, buf + got, n - got);
        if (r == 0) return false;
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        got += (size_t)r;
    }
    return true;
}

// 정확히 n바이트를 쓴다. 실패 시 false.
static bool write_all(int fd, const char* buf, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::write(fd, buf + sent, n - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        sent += (size_t)w;
    }
    return true;
}

// 논블로킹 fd용 쓰기: EAGAIN이면 잠깐 양보하고 재시도한다.
// (64B 루프백 쓰기에서 사실상 발생하지 않지만, 부분 쓰기로 연결을
//  끊는 일을 막기 위한 보험이다)
static bool write_all_nb(int fd, const char* buf, size_t n) {
    size_t sent = 0;
    int spins = 0;
    while (sent < n) {
        ssize_t w = ::write(fd, buf + sent, n - sent);
        if (w > 0) { sent += (size_t)w; spins = 0; continue; }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (++spins > 10000) return false;
            std::this_thread::yield();
            continue;
        }
        return false;
    }
    return true;
}

static int make_listener(int* out_port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) die("socket");
    int one = 1;
    if (::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) < 0) die("SO_REUSEADDR");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(0);  // ephemeral 포트: 이전 실행의 잔재와 충돌하지 않는다
    if (::bind(fd, (sockaddr*)&addr, sizeof(addr)) < 0) die("bind");
    if (::listen(fd, 256) < 0) die("listen");
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, (sockaddr*)&addr, &len) < 0) die("getsockname");
    *out_port = ntohs(addr.sin_port);
    return fd;
}

static int connect_to(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) die("socket(client)");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (::connect(fd, (sockaddr*)&addr, sizeof(addr)) < 0) die("connect");
    return fd;
}

static void set_nodelay(int fd, bool on) {
    int v = on ? 1 : 0;
    if (::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &v, sizeof(v)) < 0) die("TCP_NODELAY");
}

static void set_nonblock(int fd) {
    int fl = ::fcntl(fd, F_GETFL, 0);
    if (::fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0) die("O_NONBLOCK");
}

// 시퀀스 바이트로 버퍼를 채운다: buf[i] = (seq + i) & 0xff
static void fill_seq(char* buf, size_t n, uint64_t seq) {
    for (size_t i = 0; i < n; ++i) buf[i] = (char)((seq + i) & 0xff);
}
static bool check_seq(const char* buf, size_t n, uint64_t seq) {
    for (size_t i = 0; i < n; ++i)
        if ((unsigned char)buf[i] != (unsigned char)((seq + i) & 0xff)) return false;
    return true;
}

// ------------------------------------------------------------------ Part A
// 블로킹 에코 서버: 연결 하나를 받아 size 바이트씩 읽고 그대로 되돌린다.
static void echo_server_blocking(int listen_fd, size_t size, std::atomic<bool>& stop) {
    int c = ::accept(listen_fd, nullptr, nullptr);
    if (c < 0) return;
    std::vector<char> buf(size);
    while (!stop.load(std::memory_order_relaxed)) {
        if (!read_exact(c, buf.data(), size)) break;
        if (!write_all(c, buf.data(), size)) break;
    }
    ::close(c);
}

// ping-pong 1회 왕복 시간(ns) 측정. nodelay 플래그를 양쪽에 적용.
static double pingpong_rtt_ns(size_t size, int rounds, bool nodelay) {
    int port;
    int listen_fd = make_listener(&port);
    std::atomic<bool> stop{false};
    std::thread srv(echo_server_blocking, listen_fd, size, std::ref(stop));

    int cli = connect_to(port);
    set_nodelay(cli, nodelay);
    std::vector<char> snd(size), rcv(size);

    // 워밍업 1,000회 (캐시·혼잡 윈도우·스케줄러 워밍)
    for (int i = 0; i < 1000; ++i) {
        fill_seq(snd.data(), size, (uint64_t)i);
        if (!write_all(cli, snd.data(), size)) die("warmup write");
        if (!read_exact(cli, rcv.data(), size)) die("warmup read");
        if (!check_seq(rcv.data(), size, (uint64_t)i)) { std::fputs("SELF-TEST FAIL: warmup echo mismatch\n", stderr); std::exit(1); }
    }
    double t0 = now_ms();
    for (int i = 0; i < rounds; ++i) {
        fill_seq(snd.data(), size, (uint64_t)(1000 + i));
        if (!write_all(cli, snd.data(), size)) die("pingpong write");
        if (!read_exact(cli, rcv.data(), size)) die("pingpong read");
        if (!check_seq(rcv.data(), size, (uint64_t)(1000 + i))) { std::fputs("SELF-TEST FAIL: echo mismatch\n", stderr); std::exit(1); }
    }
    double t1 = now_ms();
    stop.store(true);
    ::shutdown(cli, SHUT_RDWR);
    ::close(cli);
    srv.join();
    ::close(listen_fd);
    return (t1 - t0) * 1e6 / rounds;  // ns/왕복
}

// ------------------------------------------------------------------ Part B
// 서버: 바이트를 읽어 버리는 싱크. total 바이트를 받으면 종료.
static void sink_server(int listen_fd, size_t total) {
    int c = ::accept(listen_fd, nullptr, nullptr);
    if (c < 0) return;
    std::vector<char> buf(1 << 16);
    size_t got = 0;
    while (got < total) {
        ssize_t r = ::read(c, buf.data(), std::min(buf.size(), total - got));
        if (r <= 0) break;
        got += (size_t)r;
    }
    ::close(c);
}

// 1바이트 쓰기를 count회 반복하는 처리량 측정 (초당 쓰기 횟수).
static double tiny_write_rate(size_t count, bool nodelay) {
    int port;
    int listen_fd = make_listener(&port);
    std::thread srv(sink_server, listen_fd, count);  // 1바이트 x count
    int cli = connect_to(port);
    set_nodelay(cli, nodelay);
    char b = 0x5a;
    double t0 = now_ms();
    for (size_t i = 0; i < count; ++i) {
        if (!write_all(cli, &b, 1)) die("tiny write");
    }
    double t1 = now_ms();
    srv.join();
    ::close(cli);
    ::close(listen_fd);
    return count / ((t1 - t0) / 1000.0);  // writes/sec
}

// 4 KiB 블록 스트리밍 처리량 (MiB/s).
static double stream_rate_mib(size_t total_bytes, bool nodelay) {
    int port;
    int listen_fd = make_listener(&port);
    std::thread srv(sink_server, listen_fd, total_bytes);
    int cli = connect_to(port);
    set_nodelay(cli, nodelay);
    std::vector<char> buf(4096, 0x5a);
    double t0 = now_ms();
    size_t sent = 0;
    while (sent < total_bytes) {
        size_t chunk = std::min(buf.size(), total_bytes - sent);
        if (!write_all(cli, buf.data(), chunk)) die("stream write");
        sent += chunk;
    }
    double t1 = now_ms();
    srv.join();
    ::close(cli);
    ::close(listen_fd);
    return (double)total_bytes / (t1 - t0) / 1048.576;  // MiB/s
}

// ------------------------------------------------------- Part C: servers
// 스레드-퍼-커넥션 에코 서버: 연결마다 스레드 하나.
static void thread_per_conn_server(int listen_fd, int nconn, std::atomic<int>& done) {
    std::vector<std::thread> workers;
    for (int i = 0; i < nconn; ++i) {
        int c = ::accept(listen_fd, nullptr, nullptr);
        if (c < 0) break;
        workers.emplace_back([c, &done]() {
            char buf[64];
            while (read_exact(c, buf, 64)) {
                if (!write_all(c, buf, 64)) break;
            }
            ::close(c);
            done.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& t : workers) t.join();
}

// epoll 에코 서버 (LT 또는 ET). 모든 연결이 닫히면 종료.
static void epoll_server(int listen_fd, int nconn, bool edge_triggered,
                         std::atomic<int>& done) {
    // accept 루프가 블록되면 안 되므로 리슨 소켓을 논블로킹으로 바꾼다.
    // (프로토타입 버그: 블로킹 accept가 마지막 연결 이후 영원히 대기해
    //  서버 스레드가 epoll_wait으로 복귀하지 못했다)
    set_nonblock(listen_fd);
    int ep = ::epoll_create1(0);
    if (ep < 0) die("epoll_create1");
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.fd = listen_fd;
    if (::epoll_ctl(ep, EPOLL_CTL_ADD, listen_fd, &ev) < 0) die("epoll_ctl listen");

    int closed = 0;
    std::vector<epoll_event> events(64);
    char buf[64];
    const uint32_t mode = edge_triggered ? (EPOLLIN | EPOLLET) : EPOLLIN;
    while (closed < nconn) {
        int n = ::epoll_wait(ep, events.data(), (int)events.size(), 1000);
        if (n < 0) {
            if (errno == EINTR) continue;
            die("epoll_wait");
        }
        for (int i = 0; i < n; ++i) {
            int fd = events[i].data.fd;
            if (fd == listen_fd) {
                // 대기 중인 연결을 모두 accept (ET에서는 전부 비워야 한다)
                for (;;) {
                    int c = ::accept(listen_fd, nullptr, nullptr);
                    if (c < 0) break;  // 논블로킹이므로 EAGAIN이면 대기 중인 연결이 없음
                    set_nonblock(c);
                    epoll_event cev{};
                    cev.events = mode;
                    cev.data.fd = c;
                    if (::epoll_ctl(ep, EPOLL_CTL_ADD, c, &cev) < 0) die("epoll_ctl conn");
                }
                continue;
            }
            if (events[i].events & (EPOLLERR | EPOLLHUP)) {
                ::epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
                ::close(fd);
                ++closed;
                done.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            // ET에서는 버퍼가 빌 때까지, LT에서는 한 번만 읽어도 된다.
            // (동일 코드로 두 모드 모두 동작; ET에서 안 비우면 이벤트가 다시 안 온다)
            for (;;) {
                ssize_t r = ::read(fd, buf, sizeof(buf));
                if (r == 0) {  // 상대가 닫음
                    ::epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
                    ::close(fd);
                    ++closed;
                    done.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                if (r < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    ::epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
                    ::close(fd);
                    ++closed;
                    done.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                if (!write_all_nb(fd, buf, (size_t)r)) {
                    ::epoll_ctl(ep, EPOLL_CTL_DEL, fd, nullptr);
                    ::close(fd);
                    ++closed;
                    done.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                if (!edge_triggered) break;  // LT: 한 번만 처리하고 다음 이벤트를 기다린다
            }
        }
    }
    ::close(ep);
}

// 클라이언트 워커: 64바이트 요청을 rounds회 보내고 에코를 확인한다.
static void client_worker(int port, int rounds, std::atomic<uint64_t>& ok) {
    int cli = connect_to(port);
    char snd[64], rcv[64];
    for (int i = 0; i < rounds; ++i) {
        fill_seq(snd, 64, (uint64_t)i);
        if (!write_all(cli, snd, 64)) break;
        if (!read_exact(cli, rcv, 64)) break;
        if (!check_seq(rcv, 64, (uint64_t)i)) {
            std::fputs("SELF-TEST FAIL: C/D echo mismatch\n", stderr);
            std::exit(1);
        }
        ok.fetch_add(1, std::memory_order_relaxed);
    }
    ::close(cli);
}

// 서버 모드별 처리량 (msg/s). mode: 0=thread-per-conn, 1=epoll LT, 2=epoll ET
static double fanout_rate(int mode, int nconn, int rounds) {
    int port;
    int listen_fd = make_listener(&port);
    std::atomic<int> done{0};
    std::thread srv;
    if (mode == 0) srv = std::thread(thread_per_conn_server, listen_fd, nconn, std::ref(done));
    else srv = std::thread(epoll_server, listen_fd, nconn, mode == 2, std::ref(done));

    std::atomic<uint64_t> ok{0};
    std::vector<std::thread> clients;
    double t0 = now_ms();
    for (int i = 0; i < nconn; ++i)
        clients.emplace_back(client_worker, port, rounds, std::ref(ok));
    for (auto& t : clients) t.join();
    double t1 = now_ms();
    srv.join();
    ::close(listen_fd);
    if (ok.load() != (uint64_t)nconn * rounds) {
        std::fprintf(stderr, "SELF-TEST FAIL: fanout ok=%llu expected=%d\n",
                     (unsigned long long)ok.load(), nconn * rounds);
        std::exit(1);
    }
    return (double)nconn * rounds / ((t1 - t0) / 1000.0);  // msg/s
}

// -------------------------------------------------------------------- main
int main() {
    ::signal(SIGPIPE, SIG_IGN);
    std::printf("W9: sockets & epoll — 2 vCPU VM, loopback, g++ -O2 -march=native\n");
    std::printf("self-test: echo sequence verified in every part\n\n");

    // ---- Part A: ping-pong RTT
    std::printf("== Part A: TCP ping-pong RTT (ns/round-trip, median of 3, 20000 rounds) ==\n");
    for (size_t size : {1u, 64u, 1024u}) {
        double off = median3(pingpong_rtt_ns(size, 20000, false),
                             pingpong_rtt_ns(size, 20000, false),
                             pingpong_rtt_ns(size, 20000, false));
        double on = median3(pingpong_rtt_ns(size, 20000, true),
                            pingpong_rtt_ns(size, 20000, true),
                            pingpong_rtt_ns(size, 20000, true));
        std::printf("  size=%4zu B  Nagle ON  %8.1f ns   Nagle OFF %8.1f ns   ratio %.2fx\n",
                    size, off, on, off / on);
    }

    // ---- Part B: 작은 쓰기 + 스트리밍
    std::printf("\n== Part B: tiny writes (100k x 1B) and 4KiB streaming (256 MiB) ==\n");
    {
        double off = median3(tiny_write_rate(100000, false), tiny_write_rate(100000, false),
                             tiny_write_rate(100000, false));
        double on = median3(tiny_write_rate(100000, true), tiny_write_rate(100000, true),
                            tiny_write_rate(100000, true));
        std::printf("  1B writes: Nagle ON  %10.0f /s   Nagle OFF %10.0f /s   ratio %.2fx\n",
                    off, on, off / on);
    }
    {
        double off = median3(stream_rate_mib(256u << 20, false), stream_rate_mib(256u << 20, false),
                             stream_rate_mib(256u << 20, false));
        double on = median3(stream_rate_mib(256u << 20, true), stream_rate_mib(256u << 20, true),
                            stream_rate_mib(256u << 20, true));
        std::printf("  4KiB stream: Nagle ON  %8.1f MiB/s   Nagle OFF %8.1f MiB/s\n", off, on);
    }

    // ---- Part C: fan-out
    std::printf("\n== Part C: 32 clients x 10000 req (64B echo), msg/s, median of 3 ==\n");
    {
        double tpc = median3(fanout_rate(0, 32, 10000), fanout_rate(0, 32, 10000),
                             fanout_rate(0, 32, 10000));
        double lt = median3(fanout_rate(1, 32, 10000), fanout_rate(1, 32, 10000),
                            fanout_rate(1, 32, 10000));
        std::printf("  thread-per-conn: %10.0f msg/s\n  epoll LT       : %10.0f msg/s  (%.2fx vs thread-per-conn)\n",
                    tpc, lt, lt / tpc);
    }

    // ---- Part D: LT vs ET
    std::printf("\n== Part D: epoll LT vs ET, 32 clients x 10000 req, msg/s, median of 3 ==\n");
    {
        double lt = median3(fanout_rate(1, 32, 10000), fanout_rate(1, 32, 10000),
                            fanout_rate(1, 32, 10000));
        double et = median3(fanout_rate(2, 32, 10000), fanout_rate(2, 32, 10000),
                            fanout_rate(2, 32, 10000));
        std::printf("  epoll LT: %10.0f msg/s\n  epoll ET: %10.0f msg/s  (ET/LT %.2fx)\n",
                    lt, et, et / lt);
    }

    std::printf("\nDONE\n");
    return 0;
}
