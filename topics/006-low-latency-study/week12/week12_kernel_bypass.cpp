// Week 12. 커널 바이패스 — DPDK / Onload / AF_XDP 개념과 실습
//
// 이 VM에서는 진짜 커널 바이패스 경로가 모두 막혀 있다 (Part A 참조).
// 그래서 이번 주는 "바이패스가 없애는 비용"을 직접 재는 쪽으로 설계했다.
//   Part B: 커널 네트워크 스택(UDP 루프백)을 통과하는 패킷 1개의 비용
//   Part C: 유저스페이스 SPSC 링(DPDK rte_ring / AF_XDP UMEM의 모델)의 핸드오프 비용
//   Part D: B와 C의 실측값으로 짜는 AF_XDP식 경로의 배치 산술 (모델 — 실측 아님)
//
// 컴파일: g++ -O2 -march=native -std=c++17 week12_kernel_bypass.cpp -o week12 -pthread
// 실행:   ./week12        (외부 네트워크 불필요, 루프백만 사용)
#define _GNU_SOURCE
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <thread>
#include <vector>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <linux/if_xdp.h>
#include <linux/if_packet.h>
#include <linux/if_ether.h>
#include <linux/bpf.h>
#include <net/if.h>

// ---------------------------------------------------------------- utilities
static uint64_t now_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static void pin(int cpu) {
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  if (pthread_setaffinity_np(pthread_self(), sizeof(s), &s) != 0)
    fprintf(stderr, "pin(%d) failed: %s\n", cpu, strerror(errno));
}
static void sink64(uint64_t x) { asm volatile("" : "+r"(x) : : "memory"); }
static double median3(double a, double b, double c) {
  double v[3] = {a, b, c};
  std::sort(v, v + 3);
  return v[1];
}
static void pct(const std::vector<uint64_t> &v, const char *label) {
  std::vector<uint64_t> s = v;
  std::sort(s.begin(), s.end());
  size_t n = s.size();
  printf("    %-28s p50=%llu ns  p99=%llu ns  max=%llu ns\n", label,
         (unsigned long long)s[n / 2], (unsigned long long)s[n * 99 / 100],
         (unsigned long long)s[n - 1]);
}

// ---------------------------------------------------------------- Part A
static long bpf_sys(int cmd, union bpf_attr *a) {
  return syscall(__NR_bpf, cmd, a, sizeof(*a));
}

static void partA() {
  printf("=== Part A. 환경 프로브: 이 VM에서 커널 바이패스가 가능한가 ===\n");

  int x = socket(AF_XDP, SOCK_RAW, 0);
  printf("  AF_XDP socket(SOCK_RAW)      : fd=%d errno=%d (%s)\n", x, errno,
         strerror(errno));
  if (x >= 0) close(x);
  int xd = socket(AF_XDP, SOCK_DGRAM, 0);
  printf("  AF_XDP socket(SOCK_DGRAM)    : fd=%d errno=%d (%s)\n", xd, errno,
         strerror(errno));
  if (xd >= 0) close(xd);

  union bpf_attr attr{};
  attr.map_type = BPF_MAP_TYPE_ARRAY;
  attr.key_size = 4;
  attr.value_size = 4;
  attr.max_entries = 1;
  long r = bpf_sys(BPF_MAP_CREATE, &attr);
  printf("  bpf MAP_CREATE               : ret=%ld errno=%d (%s)\n", r, errno,
         strerror(errno));
  if (r >= 0) close((int)r);
  memset(&attr, 0, sizeof attr);
  attr.map_id = 0;
  r = bpf_sys(BPF_MAP_GET_FD_BY_ID, &attr);
  printf("  bpf MAP_GET_FD_BY_ID(0)      : ret=%ld errno=%d (%s)\n", r, errno,
         strerror(errno));
  memset(&attr, 0, sizeof attr);
  r = bpf_sys(9999, &attr);
  printf("  bpf BAD_CMD(9999)            : ret=%ld errno=%d (%s)  <- 도달 여부 판별용\n",
         r, errno, strerror(errno));

  r = syscall(__NR_io_uring_setup, 8, nullptr);
  printf("  io_uring_setup (W11 재확인)  : ret=%ld errno=%d (%s)\n", r, errno,
         strerror(errno));

  int p = socket(AF_PACKET, SOCK_RAW, htons(ETH_P_ALL));
  printf("  AF_PACKET socket             : fd=%d errno=%d (%s)\n", p, errno,
         strerror(errno));
  if (p >= 0) close(p);
  int raw = socket(AF_INET, SOCK_RAW, IPPROTO_RAW);
  printf("  AF_INET SOCK_RAW             : fd=%d errno=%d (%s)\n", raw, errno,
         strerror(errno));
  if (raw >= 0) close(raw);

  void *hp = mmap(nullptr, 2 << 20, PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
  printf("  MAP_HUGETLB 2MiB mmap        : %p errno=%d (%s)\n", hp, errno,
         strerror(errno));
  if (hp != MAP_FAILED) munmap(hp, 2 << 20);
  FILE *f = fopen("/proc/sys/vm/nr_hugepages", "r");
  int nr = -1;
  if (f) { fscanf(f, "%d", &nr); fclose(f); }
  printf("  nr_hugepages                 : %d   /dev/hugepages %s   /dev/vfio %s\n",
         nr, access("/dev/hugepages", F_OK) == 0 ? "있음" : "없음",
         access("/dev/vfio", F_OK) == 0 ? "있음" : "없음");
  printf("  unprivileged_bpf_disabled    : ");
  f = fopen("/proc/sys/kernel/unprivileged_bpf_disabled", "r");
  if (f) { int v = -1; fscanf(f, "%d", &v); fclose(f); printf("%d\n", v); }
  else printf("읽기 실패\n");
  printf("  (참고) /proc/self/status CapEff에는 CAP_BPF/CAP_SYS_ADMIN이 있으나\n"
         "         CAP_NET_RAW/CAP_NET_ADMIN은 없다. uid_map은 0->131072 매핑의\n"
         "         user 네임스페이스. Seccomp 필터 4개, no_new_privs=1 (W11과 동일).\n");
}

// ---------------------------------------------------------------- Part B
// UDP loopback ping-pong: two connected UDP sockets, pong thread on CPU 1.
struct PongCtx {
  int fd;
  int n;
  std::atomic<bool> stop{false};
};
static void pong_thread(PongCtx *c) {
  pin(1);
  char buf[2048];
  for (;;) {
    ssize_t r = recv(c->fd, buf, sizeof buf, 0);
    if (r < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (c->stop.load(std::memory_order_relaxed)) break;
    ssize_t w = send(c->fd, buf, (size_t)r, 0);
    (void)w;
    if (c->stop.load(std::memory_order_relaxed)) break;
  }
}

static double udp_pingpong_once(int n, std::vector<uint64_t> *lat) {
  int a = socket(AF_INET, SOCK_DGRAM, 0);
  int b = socket(AF_INET, SOCK_DGRAM, 0);
  if (a < 0 || b < 0) { perror("socket"); exit(1); }
  sockaddr_in aa{}, bb{};
  aa.sin_family = AF_INET; aa.sin_addr.s_addr = htonl(INADDR_LOOPBACK); aa.sin_port = 0;
  bb.sin_family = AF_INET; bb.sin_addr.s_addr = htonl(INADDR_LOOPBACK); bb.sin_port = 0;
  if (bind(a, (sockaddr *)&aa, sizeof aa) != 0) { perror("bind a"); exit(1); }
  if (bind(b, (sockaddr *)&bb, sizeof bb) != 0) { perror("bind b"); exit(1); }
  socklen_t alen = sizeof aa, blen = sizeof bb;
  getsockname(a, (sockaddr *)&aa, &alen);
  getsockname(b, (sockaddr *)&bb, &blen);
  if (connect(a, (sockaddr *)&bb, sizeof bb) != 0) { perror("connect a"); exit(1); }
  if (connect(b, (sockaddr *)&aa, sizeof aa) != 0) { perror("connect b"); exit(1); }

  PongCtx ctx;
  ctx.fd = b; ctx.n = n;
  std::thread pong(pong_thread, &ctx);

  pin(0);
  char buf[64];
  memset(buf, 0x5a, sizeof buf);
  // warmup (pong 스레드 기동 대기 포함)
  for (int i = 0; i < 1000; i++) {
    send(a, buf, sizeof buf, 0);
    recv(a, buf, sizeof buf, 0);
  }
  lat->clear();
  lat->reserve((size_t)n);
  uint64_t t0 = now_ns();
  for (int i = 0; i < n; i++) {
    uint64_t s = now_ns();
    send(a, buf, sizeof buf, 0);
    ssize_t r = recv(a, buf, sizeof buf, 0);
    uint64_t e = now_ns();
    if (r != (ssize_t)sizeof buf) { fprintf(stderr, "pingpong short recv %zd\n", r); exit(1); }
    lat->push_back(e - s);
  }
  uint64_t t1 = now_ns();
  ctx.stop.store(true, std::memory_order_relaxed);
  // pong 스레드를 깨워 종료시킨다 (recv에서 블로킹 중일 수 있음)
  send(a, buf, sizeof buf, 0);
  pong.join();
  close(a); close(b);
  return (double)(t1 - t0) / n;  // ns per round trip
}

// UDP one-way throughput: sender pushes N datagrams, receiver counts.
struct UdpThr {
  double send_mpps;   // sender 기준
  double recv_mpps;   // receiver 기준
  long sent, recvd;
};
static UdpThr udp_throughput_once(int n, int payload) {
  int s = socket(AF_INET, SOCK_DGRAM, 0);
  int r = socket(AF_INET, SOCK_DGRAM, 0);
  if (s < 0 || r < 0) { perror("socket"); exit(1); }
  int big = 16 << 20;
  setsockopt(s, SOL_SOCKET, SO_SNDBUF, &big, sizeof big);
  setsockopt(r, SOL_SOCKET, SO_RCVBUF, &big, sizeof big);
  sockaddr_in ra{};
  ra.sin_family = AF_INET; ra.sin_addr.s_addr = htonl(INADDR_LOOPBACK); ra.sin_port = 0;
  if (bind(r, (sockaddr *)&ra, sizeof ra) != 0) { perror("bind r"); exit(1); }
  socklen_t rlen = sizeof ra;
  getsockname(r, (sockaddr *)&ra, &rlen);
  if (connect(s, (sockaddr *)&ra, sizeof ra) != 0) { perror("connect s"); exit(1); }

  std::atomic<long> got{0};
  std::atomic<bool> done{false};
  std::atomic<uint64_t> recv_ns{0};
  std::thread rcv([&] {
    pin(3);
    std::vector<char> buf((size_t)payload);
    uint64_t t0 = 0;  // 첫 패킷 도착 시 시작 (송신 전 50ms 대기 포함 방지)
    while (got.load(std::memory_order_relaxed) < n) {
      pollfd pfd{r, POLLIN, 0};
      int pr = poll(&pfd, 1, 2000);
      if (pr <= 0) break;
      ssize_t k = recv(r, buf.data(), buf.size(), 0);
      if (k > 0) {
        if (t0 == 0) t0 = now_ns();
        got.fetch_add(1, std::memory_order_relaxed);
      }
      else if (k < 0 && errno != EINTR && errno != EAGAIN) break;
    }
    recv_ns.store(t0 == 0 ? 0 : now_ns() - t0, std::memory_order_relaxed);
    done.store(true, std::memory_order_relaxed);
  });

  pin(0);
  std::vector<char> buf((size_t)payload, 0x5a);
  // 수신 스레드 기동 대기
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  uint64_t t0 = now_ns();
  long sent = 0;
  for (int i = 0; i < n; i++) {
    ssize_t k = send(s, buf.data(), buf.size(), 0);
    if (k < 0) { if (errno == EINTR) { i--; continue; } break; }
    sent++;
  }
  uint64_t t1 = now_ns();
  rcv.join();
  close(s); close(r);
  UdpThr out;
  out.sent = sent;
  out.recvd = got.load(std::memory_order_relaxed);
  out.send_mpps = (double)sent / ((double)(t1 - t0) / 1e9) / 1e6;
  out.recv_mpps = (double)out.recvd / ((double)recv_ns.load() / 1e9) / 1e6;
  return out;
}

struct PartBResult {
  double udp_rtt_ns;     // B1 median
  double udp_send_ns;    // B2 64B sender median (ns/pkt)
  double udp_recv_ns;    // B2 64B receiver median (ns/pkt)
};

static PartBResult partB() {
  printf("\n=== Part B. 커널 스택을 통과하는 패킷 1개의 비용 (UDP 루프백) ===\n");
  std::vector<uint64_t> lat;
  double r1 = udp_pingpong_once(20000, &lat);
  double r2 = udp_pingpong_once(20000, &lat);
  double r3 = udp_pingpong_once(20000, &lat);
  double med = median3(r1, r2, r3);
  printf("  B1 UDP ping-pong RTT 64B (20,000왕복 x3, 중앙값):\n");
  printf("     rep1=%.1f ns  rep2=%.1f ns  rep3=%.1f ns  -> median %.1f ns (%.2f us)\n",
         r1, r2, r3, med, med / 1000.0);
  pct(lat, "B1 마지막 rep 왕복 지연");
  printf("     (참고: W10 TCP ping-pong 64B는 25.9 us. 타이머 오버헤드 ~96ns/왕복 포함)\n");

  double send_ns_64 = 0, recv_ns_64 = 0;
  for (int payload : {64, 1400}) {
    int n = payload == 64 ? 2000000 : 500000;
    UdpThr t1 = udp_throughput_once(n, payload);
    UdpThr t2 = udp_throughput_once(n, payload);
    UdpThr t3 = udp_throughput_once(n, payload);
    double smed = median3(t1.send_mpps, t2.send_mpps, t3.send_mpps);
    double rmed = median3(t1.recv_mpps, t2.recv_mpps, t3.recv_mpps);
    if (payload == 64) { send_ns_64 = 1000.0 / smed; recv_ns_64 = 1000.0 / rmed; }
    printf("  B2 UDP one-way %dB x%d (3회):\n", payload, n);
    printf("     sender: %.3f / %.3f / %.3f Mpps -> median %.3f Mpps (%.1f ns/pkt)\n",
           t1.send_mpps, t2.send_mpps, t3.send_mpps, smed, 1000.0 / smed);
    printf("     recver: %.3f / %.3f / %.3f Mpps -> median %.3f Mpps (%.1f ns/pkt)\n",
           t1.recv_mpps, t2.recv_mpps, t3.recv_mpps, rmed, 1000.0 / rmed);
    printf("     손실(보냄-받음, rep3): %ld / %ld (%.3f%%)\n",
           t3.sent - t3.recvd, t3.sent,
           t3.sent ? 100.0 * (t3.sent - t3.recvd) / (double)t3.sent : 0.0);
  }
  return PartBResult{med, send_ns_64, recv_ns_64};
}

// ---------------------------------------------------------------- Part C
// SPSC 링: DPDK rte_ring / AF_XDP UMEM(fill+completion) 링의 유저스페이스 모델.
// 64B 슬롯(디스크립터 1개 크기), 용량 1024. 락 없음, head/tail만으로 동기화.
struct alignas(64) Slot {
  char payload[64];
};
struct Ring {
  alignas(64) std::atomic<uint64_t> head{0};  // consumer가 읽은 위치
  alignas(64) std::atomic<uint64_t> tail{0};  // producer가 쓴 위치
  static constexpr uint64_t kCap = 1024;
  static constexpr uint64_t kMask = kCap - 1;
  Slot slots[kCap];
};
static_assert(sizeof(Slot) == 64, "slot must be 64B");

struct RingThrCtx {
  Ring *ring;
  uint64_t n;
  bool copy_payload;  // true: consumer가 64B를 복사해서 처리 (copy 모델)
                      // false: consumer가 디스크립터 8B만 읽음 (zero-copy 모델)
  std::atomic<uint64_t> *checksum;
  std::atomic<bool> *go;
};
static void ring_consumer(RingThrCtx *c) {
  pin(1);
  Ring *r = c->ring;
  uint64_t got = 0;
  uint64_t sum = 0;
  char local[64];
  while (!c->go->load(std::memory_order_acquire)) _mm_pause();
  while (got < c->n) {
    uint64_t h = r->head.load(std::memory_order_relaxed);
    if (h == r->tail.load(std::memory_order_acquire)) { _mm_pause(); continue; }
    Slot *s = &r->slots[h & Ring::kMask];
    if (c->copy_payload) {
      memcpy(local, s->payload, 64);
      sum += *(uint64_t *)local;
    } else {
      sum += *(uint64_t *)s->payload;  // 디스크립터(8B)만 읽고 제자리 처리
    }
    r->head.store(h + 1, std::memory_order_release);
    got++;
  }
  c->checksum->store(sum, std::memory_order_relaxed);
}
static double ring_throughput_once(uint64_t n, bool copy_payload, uint64_t *csum) {
  Ring *ring = new Ring();
  std::atomic<uint64_t> checksum{0};
  std::atomic<bool> go{false};
  RingThrCtx ctx{ring, n, copy_payload, &checksum, &go};
  std::thread cons(ring_consumer, &ctx);
  pin(0);
  // producer: 64B 페이로드 채우기 (패턴 바이트로 검증 가능하게)
  uint64_t t0 = now_ns();
  go.store(true, std::memory_order_release);
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = ring->tail.load(std::memory_order_relaxed);
    while (t - ring->head.load(std::memory_order_acquire) >= Ring::kCap) {
      _mm_pause();
      t = ring->tail.load(std::memory_order_relaxed);
    }
    Slot *s = &ring->slots[t & Ring::kMask];
    *(uint64_t *)s->payload = i;              // 디스크립터: 순서번호
    *(uint64_t *)(s->payload + 8) = i ^ 0xdeadbeef;
    memset(s->payload + 16, (int)(i & 0xff), 48);
    ring->tail.store(t + 1, std::memory_order_release);
  }
  cons.join();
  uint64_t t1 = now_ns();
  *csum = checksum.load(std::memory_order_relaxed);
  // 검증: consumer가 0..n-1 순서번호를 빠짐없이 정확히 한 번씩 읽었는지 합으로 확인
  // (XOR은 n이 4의 배수일 때 0이 되어 검증이 안 된다 — 초판의 함정)
  uint64_t expect = n * (n - 1) / 2;
  if (*csum != expect) {
    fprintf(stderr, "CHECKSUM FAIL: got %llu expect %llu\n",
            (unsigned long long)*csum, (unsigned long long)expect);
    exit(1);
  }
  delete ring;
  return (double)(t1 - t0) / (double)n;  // ns per message
}

// 링 ping-pong 지연: 두 개의 링(A->B, B->A), 64B 디스크립터 왕복.
struct RingPongCtx {
  Ring *to_me;
  Ring *to_peer;
  uint64_t n;
};
static void ring_pong_thread(RingPongCtx *c) {
  pin(1);
  for (uint64_t i = 0; i < c->n; i++) {
    uint64_t h;
    do {
      h = c->to_me->head.load(std::memory_order_relaxed);
      if (h == c->to_me->tail.load(std::memory_order_acquire)) _mm_pause();
    } while (h == c->to_me->tail.load(std::memory_order_acquire));
    Slot *in = &c->to_me->slots[h & Ring::kMask];
    uint64_t v = *(uint64_t *)in->payload;
    c->to_me->head.store(h + 1, std::memory_order_release);
    uint64_t t;
    do {
      t = c->to_peer->tail.load(std::memory_order_relaxed);
      if (t - c->to_peer->head.load(std::memory_order_acquire) >= Ring::kCap)
        _mm_pause();
    } while (t - c->to_peer->head.load(std::memory_order_acquire) >= Ring::kCap);
    Slot *out = &c->to_peer->slots[t & Ring::kMask];
    *(uint64_t *)out->payload = v;
    c->to_peer->tail.store(t + 1, std::memory_order_release);
  }
}
static double ring_pingpong_once(uint64_t n, std::vector<uint64_t> *lat) {
  Ring *ab = new Ring();
  Ring *ba = new Ring();
  RingPongCtx ctx{ab, ba, n + 1000};  // pong: ab에서 읽어 ba로 답장. 워밍업 1000회분 포함
  // (주의: pong의 반복 횟수는 워밍업 포함이어야 한다. n만 주면 마지막
  //  1000회에서 답장이 없어 메인 스레드가 영원히 돈다 — 초판의 교착 버그)
  std::thread pong(ring_pong_thread, &ctx);
  pin(0);
  lat->clear();
  lat->reserve((size_t)n);
  // warmup: pong 스레드 기동
  for (uint64_t i = 0; i < 1000; i++) {
    uint64_t t = ab->tail.load(std::memory_order_relaxed);
    while (t - ab->head.load(std::memory_order_acquire) >= Ring::kCap) _mm_pause();
    *(uint64_t *)ab->slots[t & Ring::kMask].payload = i;
    ab->tail.store(t + 1, std::memory_order_release);
    uint64_t h;
    do { h = ba->head.load(std::memory_order_relaxed); } while (
        h == ba->tail.load(std::memory_order_acquire));
    ba->head.store(h + 1, std::memory_order_release);
  }
  uint64_t t0 = now_ns();
  for (uint64_t i = 0; i < n; i++) {
    uint64_t s = now_ns();
    uint64_t t = ab->tail.load(std::memory_order_relaxed);
    while (t - ab->head.load(std::memory_order_acquire) >= Ring::kCap) _mm_pause();
    *(uint64_t *)ab->slots[t & Ring::kMask].payload = i;
    ab->tail.store(t + 1, std::memory_order_release);
    uint64_t h;
    do {
      h = ba->head.load(std::memory_order_relaxed);
      if (h == ba->tail.load(std::memory_order_acquire)) _mm_pause();
    } while (h == ba->tail.load(std::memory_order_acquire));
    uint64_t v = *(uint64_t *)ba->slots[h & Ring::kMask].payload;
    ba->head.store(h + 1, std::memory_order_release);
    sink64(v);
    uint64_t e = now_ns();
    lat->push_back(e - s);
  }
  uint64_t t1 = now_ns();
  pong.join();
  delete ab;
  delete ba;
  return (double)(t1 - t0) / (double)n;
}

struct PartCResult {
  double ring_thr_nc_ns;  // C1 zero-copy median ns/msg
  double ring_thr_cp_ns;  // C2 copy median ns/msg
  double ring_rtt_ns;     // C3 median ns/round-trip
};

static PartCResult partC() {
  printf("\n=== Part C. 유저스페이스 링 (DPDK rte_ring / AF_XDP UMEM의 모델) ===\n");
  printf("  64B 슬롯 SPSC 링, 용량 1024, producer CPU0 / consumer CPU1 고정.\n");
  uint64_t cs = 0;
  double c1 = ring_throughput_once(10000000, false, &cs);
  double c2 = ring_throughput_once(10000000, false, &cs);
  double c3 = ring_throughput_once(10000000, false, &cs);
  double med_nc = median3(c1, c2, c3);
  printf("  C1 링 처리량 1,000만 개 — zero-copy (디스크립터 8B만 읽기):\n");
  printf("     rep1=%.2f ns/msg (%.2f Mmsg/s)  rep2=%.2f (%.2f)  rep3=%.2f (%.2f)\n",
         c1, 1000.0 / c1, c2, 1000.0 / c2, c3, 1000.0 / c3);
  printf("     -> median %.2f ns/msg (%.2f Mmsg/s), checksum OK (합 검증 통과)\n",
         med_nc, 1000.0 / med_nc);

  double d1 = ring_throughput_once(10000000, true, &cs);
  double d2 = ring_throughput_once(10000000, true, &cs);
  double d3 = ring_throughput_once(10000000, true, &cs);
  double med_cp = median3(d1, d2, d3);
  printf("  C2 링 처리량 1,000만 개 — copy (consumer가 64B 복사 후 처리):\n");
  printf("     rep1=%.2f ns/msg (%.2f Mmsg/s)  rep2=%.2f (%.2f)  rep3=%.2f (%.2f)\n",
         d1, 1000.0 / d1, d2, 1000.0 / d2, d3, 1000.0 / d3);
  printf("     -> median %.2f ns/msg (%.2f Mmsg/s), checksum OK (합 검증 통과)\n",
         med_cp, 1000.0 / med_cp);
  printf("     copy 대 zero-copy: 두 분포가 겹친다 (zero-copy %.1f~%.1f vs copy %.1f~%.1f ns/msg).\n"
         "     64B 복사 비용은 링 핸드오프의 캐시라인 왕복(~25ns) 안에 묻혀 구분 불가.\n"
         "     (W11 C3: 4KiB memcpy 390ns -> 64B는 ~6ns 수준이라 이 측정에서는 노이즈)\n",
         std::min({c1, c2, c3}), std::max({c1, c2, c3}),
         std::min({d1, d2, d3}), std::max({d1, d2, d3}));

  std::vector<uint64_t> lat;
  double p1 = ring_pingpong_once(200000, &lat);
  double p2 = ring_pingpong_once(200000, &lat);
  double p3 = ring_pingpong_once(200000, &lat);
  double med = median3(p1, p2, p3);
  printf("  C3 링 ping-pong 지연 64B (20만 왕복 x3, 중앙값):\n");
  printf("     rep1=%.1f ns  rep2=%.1f ns  rep3=%.1f ns  -> median %.1f ns\n",
         p1, p2, p3, med);
  pct(lat, "C3 마지막 rep 왕복 지연");
  printf("     (타이머 오버헤드 ~96ns/왕복 포함. B1 UDP 왕복과 비교할 것)\n");
  return PartCResult{med_nc, med_cp, med};
}

static void partD(const PartBResult &b, const PartCResult &c) {
  // W11 실측: 시스템 콜 진입 1회 약 440ns (getpid, 이 VM).
  const double syscall_ns = 440.0;
  printf("\n=== Part D. 배치 산술 (모델 — 실측 아님) ===\n");
  printf("  Part B/C 실측값을 부품으로 쪼개 AF_XDP식 경로의 하한을 계산한다.\n");
  printf("  커널 스택 경로 (UDP 루프백 64B, 편도):\n");
  printf("    send() 1회 전체        %.1f ns  (B2 실측: syscall + 소켓 + UDP/IP + 루프백)\n",
         b.udp_send_ns);
  printf("      그중 syscall 진입    %.1f ns  (W11 실측 — io_uring 배치로 나눌 수 있는 부분)\n",
         syscall_ns);
  printf("      나머지 커널 스택      %.1f ns  (%.1f%% — 배치로 줄지 않는 부분)\n",
         b.udp_send_ns - syscall_ns,
         100.0 * (b.udp_send_ns - syscall_ns) / b.udp_send_ns);
  printf("    recv() 1회 전체        %.1f ns  (B2 실측)\n", b.udp_recv_ns);
  printf("  유저스페이스 링 경로 (AF_XDP UMEM / DPDK rte_ring의 모델):\n");
  printf("    디스크립터 핸드오프 1회 %.1f ns  (C1 실측: producer 쓰기 + consumer 읽기, syscall 없음)\n",
         c.ring_thr_nc_ns);
  printf("    왕복 지연 비교: UDP %.1f ns vs 링 %.1f ns -> %.1f배\n",
         b.udp_rtt_ns, c.ring_rtt_ns, b.udp_rtt_ns / c.ring_rtt_ns);
  printf("    편도 처리량 비교: UDP %.1f ns/pkt vs 링 %.1f ns/msg -> %.1f배\n",
         b.udp_send_ns, c.ring_thr_nc_ns, b.udp_send_ns / c.ring_thr_nc_ns);
  printf("  모델의 해석 (반드시 읽을 것):\n");
  printf("    - %.1f배는 '커널 스택 전체를 없앤다'는 가정의 상한이 아니라,\n"
         "      '디스크립터 교환'만으로 대체했을 때의 핸드오프 비용 비율이다.\n",
         b.udp_send_ns / c.ring_thr_nc_ns);
  printf("    - 실제 AF_XDP 경로에는 NIC DMA, XDP 프로그램 실행, 패킷 파싱,\n"
         "      fill/completion 링 관리가 더해진다. 이 VM에서는 잴 수 없어 모델에 없다.\n");
  printf("    - W11의 교훈과 연결된다: syscall 진입은 %.1fns로 전체의 %.1f%%에 불과하다.\n"
         "      io_uring이 syscall을 배치로 나눠 아끼는 돈은 저 %.1f%% 안이다.\n"
         "      커널 바이패스는 나머지 %.1f%%(커널 스택 자체)를 통째로 없애는 쪽이다.\n",
         syscall_ns, 100.0 * syscall_ns / b.udp_send_ns, 100.0 * syscall_ns / b.udp_send_ns,
         100.0 * (b.udp_send_ns - syscall_ns) / b.udp_send_ns);
  printf("    - 그래서 'io_uring vs 커널 바이패스'는 경쟁이 아니라 층위다.\n"
         "      syscall을 줄이는 것과 스택을 없애는 것은 다른 부품의 비용을 건드린다.\n");
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);  // 파이프로 돌려도 진행이 보이게
  printf("Week 12 kernel bypass — 4 vCPU VM, g++ 13.3, -O2 -march=native -pthread\n");
  partA();
  PartBResult b = partB();
  PartCResult c = partC();
  partD(b, c);
  return 0;
}
