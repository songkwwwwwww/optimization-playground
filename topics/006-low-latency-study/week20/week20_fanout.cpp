// week20_fanout.cpp — W20 멀티 컨슈머 팬아웃 (Disruptor 스타일 링 버퍼)
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week20_fanout.cpp -o week20_fanout
// 실행: ./week20_fanout   (전체 수십 초)
//
// 구조: 프로듀서 1개(코어 0)가 이벤트를 쓰고, 컨슈머 3개(코어 1~3)가
// 같은 이벤트를 전부 읽는 팬아웃. 각 컨슈머는 자기 시퀀스 커서만 전진시킨다.
//   A1: 컨슈머별 뮤텍스 큐 + 조건변수 (순진한 팬아웃)
//   A2: 링 버퍼, 컨슈머가 이벤트마다 커서 acquire 로드 (패딩된 시퀀스)
//   A3: 링 버퍼, 컨슈머가 배치로 읽음 (커서 로드 분할상환)
//   B:  publish -> 전 컨슈머 소비 완료까지의 지연 (p50/p99)
//   C1: 느린 컨슈머 1개가 있을 때 프로듀서 처리량 (게이팅 역압)
//   C2: 의존 체인 — 컨슈머2가 컨슈머1의 시퀀스를 보고 처리 (B와 지연 비교)
//   D:  매 발행마다 게이팅 체크, 패딩 vs 무패딩 컨슈머 시퀀스 (false sharing)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <vector>
#include <immintrin.h>

using Clock = std::chrono::steady_clock;

constexpr int64_t CAP = 65536;
constexpr int64_t MASK = CAP - 1;
constexpr int NCONS = 3;

static void pin(int cpu) {
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

static uint64_t payload_of(uint64_t seq) {
  return seq * 0x9E3779B97F4A7C15ULL + 0x123456789ABCDEF0ULL;
}

static uint64_t expected_sum(uint64_t n) {
  uint64_t s = 0;
  for (uint64_t i = 0; i < n; ++i) s += payload_of(i);
  return s;
}

static double median3(double a, double b, double c) {
  if (a > b) std::swap(a, b);
  if (b > c) std::swap(b, c);
  if (a > b) std::swap(a, b);
  return b;
}

// ---- 컨슈머 시퀀스 저장소: 패딩 vs 무패딩 ----
struct PaddedSeqs {
  struct S {
    alignas(64) std::atomic<int64_t> v{-1};
  };
  S s[NCONS];
  int64_t load(int i) const { return s[i].v.load(std::memory_order_relaxed); }
  int64_t load_acq(int i) const { return s[i].v.load(std::memory_order_acquire); }
  void store(int i, int64_t x) { s[i].v.store(x, std::memory_order_release); }
};

struct FlatSeqs {
  std::atomic<int64_t> s[NCONS];  // 24바이트, 한 캐시 라인 안에 셋 다 들어감
  FlatSeqs() {
    for (auto& a : s) a.store(-1, std::memory_order_relaxed);
  }
  int64_t load(int i) const { return s[i].load(std::memory_order_relaxed); }
  int64_t load_acq(int i) const { return s[i].load(std::memory_order_acquire); }
  void store(int i, int64_t x) { s[i].store(x, std::memory_order_release); }
};

struct Ring {
  alignas(64) std::atomic<int64_t> cursor{-1};  // 마지막 발행 시퀀스
  uint64_t* data;
  Ring() : data(new uint64_t[CAP]) {}
  ~Ring() { delete[] data; }
};

// 느린 컨슈머용 인위적 작업: 의존 곱셈 체인 (400회 ≈ 수백 ns)
static inline uint64_t slow_work(uint64_t x, int iters) {
  for (int i = 0; i < iters; ++i)
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
  return x;
}

template <typename Seqs>
static void publish(Ring& r, Seqs& seqs, int64_t n, int gate_every) {
  for (int64_t s = 0; s < n; ++s) {
    if (gate_every > 0 && s >= CAP && (s % gate_every) == 0) {
      // 덮어쓰기 전: 가장 느린 컨슈머가 s-CAP까지 소비했는지 확인.
      // 체크 후 gate_every-1건까지 더 발행하므로, need는
      // s+gate_every-1-CAP까지다 (s-CAP만 확인하면 다음 배치의
      // 슬롯을 아직 안 읽은 채로 덮어쓴다 — 체크섬 FAIL의 원인).
      int64_t need = s + gate_every - 1 - CAP;
      while (std::min({seqs.load(0), seqs.load(1), seqs.load(2)}) < need)
        _mm_pause();
    }
    r.data[s & MASK] = payload_of(s);
    r.cursor.store(s, std::memory_order_release);
  }
}

template <typename Seqs>
static uint64_t consume(Ring& r, Seqs& seqs, int id, int64_t n, int cpu,
                        const std::atomic<bool>& go,
                        std::atomic<int>& ready, bool batch,
                        int slow_iters, uint64_t* sink_out) {
  pin(cpu);
  ready.fetch_add(1, std::memory_order_release);
  while (!go.load(std::memory_order_acquire)) _mm_pause();
  uint64_t sum = 0, sink = 0;
  int64_t next = 0;
  while (next < n) {
    int64_t avail = r.cursor.load(std::memory_order_acquire);
    if (avail < next) {
      _mm_pause();
      continue;
    }
    if (batch) {
      while (next <= avail) {
        sum += r.data[next & MASK];
        if (slow_iters) sink += slow_work((uint64_t)next, slow_iters);
        ++next;
      }
      seqs.store(id, next - 1);
    } else {
      sum += r.data[next & MASK];
      if (slow_iters) sink += slow_work((uint64_t)next, slow_iters);
      seqs.store(id, next);
      ++next;
    }
  }
  if (sink_out) *sink_out = sink;
  return sum;
}

// 의존 컨슈머: 커서가 아니라 stage-1 컨슈머(시퀀스 1)의 진행을 보고 처리
static uint64_t consume_dep(Ring& r, PaddedSeqs& seqs, int64_t n, int cpu,
                            const std::atomic<bool>& go,
                            std::atomic<int>& ready) {
  pin(cpu);
  ready.fetch_add(1, std::memory_order_release);
  while (!go.load(std::memory_order_acquire)) _mm_pause();
  uint64_t sum = 0;
  int64_t next = 0;
  while (next < n) {
    int64_t avail = seqs.load_acq(1);
    if (avail < next) {
      _mm_pause();
      continue;
    }
    sum += r.data[next & MASK];
    seqs.store(2, next);
    ++next;
  }
  return sum;
}

template <typename Seqs>
static double run_ring(int64_t n, bool batch, int gate_every, Seqs& seqs,
                       uint64_t sums[NCONS], const int slow_iters[NCONS],
                       uint64_t sinks[NCONS]) {
  Ring r;
  std::atomic<bool> go{false};
  std::atomic<int> ready{0};
  std::thread th[NCONS];
  for (int i = 0; i < NCONS; ++i) {
    th[i] = std::thread([&, i] {
      sums[i] = consume(r, seqs, i, n, 1 + i, go, ready, batch,
                        slow_iters ? slow_iters[i] : 0,
                        sinks ? &sinks[i] : nullptr);
    });
  }
  pin(0);
  while (ready.load(std::memory_order_acquire) < NCONS) _mm_pause();
  go.store(true, std::memory_order_release);
  auto t0 = Clock::now();
  publish(r, seqs, n, gate_every);
  for (auto& t : th) t.join();
  auto t1 = Clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---- Part B/C2: 발행 -> 소비 완료 지연 ----
static void run_latency(int64_t n, bool dependent, std::vector<int64_t>& lat,
                        uint64_t sums[NCONS]) {
  Ring r;
  PaddedSeqs seqs;
  std::atomic<bool> go{false};
  std::atomic<int> ready{0};
  std::thread th[NCONS];
  for (int i = 0; i < NCONS; ++i) {
    if (dependent && i == 2) {
      th[i] = std::thread(
          [&] { sums[2] = consume_dep(r, seqs, n, 3, go, ready); });
    } else {
      th[i] = std::thread([&, i] {
        sums[i] = consume(r, seqs, i, n, 1 + i, go, ready, false, 0, nullptr);
      });
    }
  }
  pin(0);
  while (ready.load(std::memory_order_acquire) < NCONS) _mm_pause();
  go.store(true, std::memory_order_release);
  for (int64_t i = 0; i < n; ++i) {
    auto a = Clock::now();
    r.data[i & MASK] = payload_of(i);
    r.cursor.store(i, std::memory_order_release);
    if (dependent) {
      while (seqs.load(2) < i) _mm_pause();
    } else {
      while (std::min({seqs.load(0), seqs.load(1), seqs.load(2)}) < i)
        _mm_pause();
    }
    auto b = Clock::now();
    lat[i] =
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
  }
  for (auto& t : th) t.join();
}

// ---- Part A1: 뮤텍스 팬아웃 ----
struct MQueue {
  std::mutex m;
  std::condition_variable cv;
  std::deque<uint64_t> q;
  bool done = false;
};

static uint64_t mconsume(MQueue& mq, int64_t n, int cpu,
                         const std::atomic<bool>& go,
                         std::atomic<int>& ready) {
  pin(cpu);
  ready.fetch_add(1, std::memory_order_release);
  while (!go.load(std::memory_order_acquire)) _mm_pause();
  uint64_t sum = 0;
  int64_t got = 0;
  while (got < n) {
    std::unique_lock<std::mutex> lk(mq.m);
    mq.cv.wait(lk, [&] { return !mq.q.empty() || mq.done; });
    while (!mq.q.empty() && got < n) {
      sum += mq.q.front();
      mq.q.pop_front();
      ++got;
    }
  }
  return sum;
}

static double run_mutex(int64_t n, uint64_t sums[NCONS]) {
  MQueue qs[NCONS];
  std::atomic<bool> go{false};
  std::atomic<int> ready{0};
  std::thread th[NCONS];
  for (int i = 0; i < NCONS; ++i) {
    th[i] = std::thread([&, i] { sums[i] = mconsume(qs[i], n, 1 + i, go, ready); });
  }
  pin(0);
  while (ready.load(std::memory_order_acquire) < NCONS) _mm_pause();
  go.store(true, std::memory_order_release);
  auto t0 = Clock::now();
  for (int64_t s = 0; s < n; ++s) {
    uint64_t p = payload_of(s);
    for (int i = 0; i < NCONS; ++i) {
      {
        std::lock_guard<std::mutex> lk(qs[i].m);
        qs[i].q.push_back(p);
      }
      qs[i].cv.notify_one();
    }
  }
  for (int i = 0; i < NCONS; ++i) {
    {
      std::lock_guard<std::mutex> lk(qs[i].m);
      qs[i].done = true;
    }
    qs[i].cv.notify_all();
  }
  for (auto& t : th) t.join();
  auto t1 = Clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static bool check(const uint64_t sums[NCONS], uint64_t exp) {
  return sums[0] == exp && sums[1] == exp && sums[2] == exp;
}

static void report(const char* name, int64_t n, double ms,
                   const uint64_t sums[NCONS], uint64_t exp) {
  std::printf("%-34s %9.2f ms  %8.1f ns/ev  %8.2f Mev/s  checksum %s\n", name,
              ms, ms * 1e6 / (double)n, n / (ms / 1000.0) / 1e6,
              check(sums, exp) ? "OK" : "FAIL");
  std::fflush(stdout);
}

static void report_lat(const char* name, int64_t n,
                       const std::vector<int64_t>& lat,
                       const uint64_t sums[NCONS], uint64_t exp) {
  std::vector<int64_t> s = lat;
  std::sort(s.begin(), s.end());
  int64_t p50 = s[n / 2];
  int64_t p99 = s[(n * 99) / 100];
  int64_t mx = s.back();
  std::printf("%-34s p50 %6lld ns  p99 %7lld ns  max %8lld ns  checksum %s\n",
              name, (long long)p50, (long long)p99, (long long)mx,
              check(sums, exp) ? "OK" : "FAIL");
  std::fflush(stdout);
}

int main() {
  std::printf("W20 fanout: producer core 0, consumers cores 1-3, CAP=%lld\n",
              (long long)CAP);
  const int64_t NA = 200000;    // 링 파트 이벤트 수 (공유 CPU 쿼터 스로틀링 회피)
  const int64_t NA1 = 200000;   // 뮤텍스 파트 이벤트 수
  const int64_t NB = 20000;     // 지연 파트 이벤트 수
  const int64_t NC = 200000;    // 느린 컨슈머 파트 이벤트 수
  const uint64_t expA = expected_sum(NA);
  const uint64_t expA1 = expected_sum(NA1);
  const uint64_t expB = expected_sum(NB);
  const uint64_t expC = expected_sum(NC);

  // ---- Part A ----
  std::printf("== Part A: fanout throughput ==\n");
  {
    uint64_t sums[NCONS];
    double r1 = run_mutex(NA1, sums);
    report("A1 mutex fanout rep1", NA1, r1, sums, expA1);
    double r2 = run_mutex(NA1, sums);
    report("A1 mutex fanout rep2", NA1, r2, sums, expA1);
    double r3 = run_mutex(NA1, sums);
    report("A1 mutex fanout rep3", NA1, r3, sums, expA1);
    std::printf("A1 median %.2f ms (%.1f ns/ev)\n", median3(r1, r2, r3),
                median3(r1, r2, r3) * 1e6 / (double)NA1);
  }
  {
    uint64_t sums[NCONS];
    PaddedSeqs seqs;
    double r1 = run_ring(NA, false, 1024, seqs, sums, nullptr, nullptr);
    report("A2 ring per-event rep1", NA, r1, sums, expA);
    double r2 = run_ring(NA, false, 1024, seqs, sums, nullptr, nullptr);
    report("A2 ring per-event rep2", NA, r2, sums, expA);
    double r3 = run_ring(NA, false, 1024, seqs, sums, nullptr, nullptr);
    report("A2 ring per-event rep3", NA, r3, sums, expA);
    std::printf("A2 median %.2f ms (%.1f ns/ev)\n", median3(r1, r2, r3),
                median3(r1, r2, r3) * 1e6 / (double)NA);
  }
  {
    uint64_t sums[NCONS];
    PaddedSeqs seqs;
    double r1 = run_ring(NA, true, 1024, seqs, sums, nullptr, nullptr);
    report("A3 ring batch rep1", NA, r1, sums, expA);
    double r2 = run_ring(NA, true, 1024, seqs, sums, nullptr, nullptr);
    report("A3 ring batch rep2", NA, r2, sums, expA);
    double r3 = run_ring(NA, true, 1024, seqs, sums, nullptr, nullptr);
    report("A3 ring batch rep3", NA, r3, sums, expA);
    std::printf("A3 median %.2f ms (%.1f ns/ev)\n", median3(r1, r2, r3),
                median3(r1, r2, r3) * 1e6 / (double)NA);
  }

  // ---- Part B ----
  std::printf("== Part B: publish -> all-consumed latency ==\n");
  {
    uint64_t sums[NCONS];
    std::vector<int64_t> lat(NB);
    run_latency(NB, false, lat, sums);
    report_lat("B independent rep1", NB, lat, sums, expB);
    run_latency(NB, false, lat, sums);
    report_lat("B independent rep2", NB, lat, sums, expB);
    run_latency(NB, false, lat, sums);
    report_lat("B independent rep3", NB, lat, sums, expB);
  }

  // ---- Part C1: 느린 컨슈머 ----
  std::printf("== Part C1: slow consumer backpressure (200k events) ==\n");
  {
    uint64_t sums[NCONS];
    uint64_t sinks[NCONS] = {};
    const int noslow[NCONS] = {0, 0, 0};
    const int slow[NCONS] = {0, 0, 400};  // 컨슈머2만 건당 400회 곱셈 체인
    PaddedSeqs seqs;
    double r1 = run_ring(NC, false, 1024, seqs, sums, noslow, sinks);
    report("C0 no slow rep1", NC, r1, sums, expC);
    double r2 = run_ring(NC, false, 1024, seqs, sums, noslow, sinks);
    report("C0 no slow rep2", NC, r2, sums, expC);
    double r3 = run_ring(NC, false, 1024, seqs, sums, noslow, sinks);
    report("C0 no slow rep3", NC, r3, sums, expC);
    std::printf("C0 median %.2f ms (%.1f ns/ev)\n", median3(r1, r2, r3),
                median3(r1, r2, r3) * 1e6 / (double)NC);
    double s1 = run_ring(NC, false, 1024, seqs, sums, slow, sinks);
    report("C1 slow consumer rep1", NC, s1, sums, expC);
    double s2 = run_ring(NC, false, 1024, seqs, sums, slow, sinks);
    report("C1 slow consumer rep2", NC, s2, sums, expC);
    double s3 = run_ring(NC, false, 1024, seqs, sums, slow, sinks);
    report("C1 slow consumer rep3", NC, s3, sums, expC);
    std::printf("C1 median %.2f ms (%.1f ns/ev) sink=%llu\n",
                median3(s1, s2, s3), median3(s1, s2, s3) * 1e6 / (double)NC,
                (unsigned long long)sinks[2]);
  }

  // ---- Part C2: 의존 체인 지연 ----
  std::printf("== Part C2: dependent chain latency ==\n");
  {
    uint64_t sums[NCONS];
    std::vector<int64_t> lat(NB);
    run_latency(NB, true, lat, sums);
    report_lat("C2 dependent rep1", NB, lat, sums, expB);
    run_latency(NB, true, lat, sums);
    report_lat("C2 dependent rep2", NB, lat, sums, expB);
    run_latency(NB, true, lat, sums);
    report_lat("C2 dependent rep3", NB, lat, sums, expB);
  }

  // ---- Part D: false sharing — 매 발행마다 게이팅 체크 ----
  std::printf("== Part D: gating every publish, padded vs flat seqs ==\n");
  {
    uint64_t sums[NCONS];
    PaddedSeqs pseqs;
    double r1 = run_ring(NA, false, 1, pseqs, sums, nullptr, nullptr);
    report("D1 padded gate-every rep1", NA, r1, sums, expA);
    double r2 = run_ring(NA, false, 1, pseqs, sums, nullptr, nullptr);
    report("D1 padded gate-every rep2", NA, r2, sums, expA);
    double r3 = run_ring(NA, false, 1, pseqs, sums, nullptr, nullptr);
    report("D1 padded gate-every rep3", NA, r3, sums, expA);
    std::printf("D1 median %.2f ms (%.1f ns/ev)\n", median3(r1, r2, r3),
                median3(r1, r2, r3) * 1e6 / (double)NA);
    FlatSeqs fseqs;
    double f1 = run_ring(NA, false, 1, fseqs, sums, nullptr, nullptr);
    report("D2 flat gate-every rep1", NA, f1, sums, expA);
    double f2 = run_ring(NA, false, 1, fseqs, sums, nullptr, nullptr);
    report("D2 flat gate-every rep2", NA, f2, sums, expA);
    double f3 = run_ring(NA, false, 1, fseqs, sums, nullptr, nullptr);
    report("D2 flat gate-every rep3", NA, f3, sums, expA);
    std::printf("D2 median %.2f ms (%.1f ns/ev)\n", median3(f1, f2, f3),
                median3(f1, f2, f3) * 1e6 / (double)NA);
  }

  std::printf("done\n");
  return 0;
}
