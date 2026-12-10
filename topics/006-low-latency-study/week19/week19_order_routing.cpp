// Week 19. Order routing / risk-check pipeline
// g++ -O2 -march=native -std=c++17 -pthread week19_order_routing.cpp -o week19_order_routing
// Strategy signal -> risk checks -> order book / gateway. All decisions are
// identical across variants (same accept/reject per order); only the
// implementation differs, so checksums must match.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <time.h>
#include <pthread.h>
#include <sched.h>

#define NOINLINE __attribute__((noinline, noipa))

static uint64_t rng_state = 0x123456789abcdefULL;
static uint64_t xrng() {
  uint64_t x = rng_state;
  x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
  rng_state = x;
  return x * 0x2545F4914F6CDD1DULL;
}
static double now_ns() {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
static void pin_cpu(int cpu) {
  cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
  pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}
static uint64_t checksum64(uint64_t a, uint64_t b) {
  // FNV-1a style fold, order-sensitive enough for our purpose.
  uint64_t h = 1469598103934665603ULL;
  h ^= a; h *= 1099511628211ULL; h ^= b; h *= 1099511628211ULL;
  return h;
}

constexpr int NSYM = 256;
constexpr int NORD = 1000000;
constexpr int NHAND = 500000;

struct Order {
  uint16_t sym; int16_t side; // +1 buy, -1 sell
  int32_t price;              // ticks
  int32_t qty;
  uint64_t id;
  uint64_t arrival_ns;        // virtual arrival, 1000ns apart
};
struct Limits {
  int32_t lo, hi;      // price band (ticks)
  int32_t max_qty;
  int64_t max_pos;     // absolute position limit
  int32_t venue;       // 0..3
};
static std::array<Limits, NSYM> kLimits;
static std::array<int32_t, NSYM> kBase;
static std::vector<Order> kOrders;

static void gen_orders() {
  rng_state = 0x123456789abcdefULL;
  for (int s = 0; s < NSYM; ++s) {
    kBase[s] = 100000 + (int)(xrng() % 800000);
    kLimits[s] = {kBase[s] - 5000, kBase[s] + 5000, 700, 200000, s % 4};
  }
  kOrders.resize(NORD);
  for (int i = 0; i < NORD; ++i) {
    uint64_t r = xrng();
    int sym = (int)(r % NSYM);
    int32_t delta = (int)(xrng() % 16001) - 8000; // -8000..8000
    int32_t qty = 1 + (int)(xrng() % 1000);
    uint64_t id = (uint64_t)i * 7919ULL + 13;
    if (i > 0 && i % 10000 == 0) id = kOrders[i - 1].id; // deliberate duplicate
    kOrders[i] = {(uint16_t)sym, (i & 1) ? (int16_t)1 : (int16_t)-1,
                  kBase[sym] + delta, qty, id, (uint64_t)i * 1000ULL};
  }
}

// ---- shared risk state, reset per variant ----
struct RiskState {
  std::array<int64_t, NSYM> pos{};
  std::array<uint64_t, NSYM> last_id{};
  std::array<double, NSYM> tokens{};
  RiskState() { tokens.fill(1000.0); }
};
struct Result { long accepted = 0; long long qty_sum = 0; uint64_t hash = 0; };

// Naive: string symbol lookup + unordered_map state + clock per order.
// Decision logic identical to fast; virtual arrival time drives the bucket.
NOINLINE static Result check_naive(const std::unordered_map<std::string,int>& sym_map,
    const std::unordered_map<uint32_t,Limits>& lim_map) {
  std::unordered_map<uint32_t,int64_t> pos;
  std::unordered_map<uint32_t,uint64_t> last;
  std::unordered_map<uint32_t,double> tok;
  for (int s = 0; s < NSYM; ++s) { pos[s] = 0; last[s] = 0; tok[s] = 1000.0; }
  Result r;
  for (const auto& o : kOrders) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); (void)ts; // cost only
    std::string name = "SYM" + std::to_string((int)o.sym);
    auto it = sym_map.find(name); if (it == sym_map.end()) continue;
    int sym = it->second;
    const Limits& L = lim_map.at((uint32_t)sym);
    double& t = tok[(uint32_t)sym];
    // Virtual time: 1 order per 1000ns, bucket refills 1 token / 2000ns
    // => +0.5 token per order, capped at 1000. Same rule in every variant.
    t = std::min(1000.0, t + 0.5);
    if (o.qty <= 0 || o.qty > L.max_qty) continue;
    if (o.price < L.lo || o.price > L.hi) continue;
    int64_t np = pos[(uint32_t)sym] + (int64_t)o.side * o.qty;
    if (np > L.max_pos || np < -L.max_pos) continue;
    if (o.id == last[(uint32_t)sym]) continue;
    if (t < 1.0) continue;
    t -= 1.0;
    pos[(uint32_t)sym] = np; last[(uint32_t)sym] = o.id;
    ++r.accepted; r.qty_sum += o.qty; r.hash ^= checksum64(o.id, (uint64_t)o.qty);
  }
  return r;
}

// Fast A2: flat arrays, direct index, clock per order (cost only).
NOINLINE static Result check_flat_clock() {
  RiskState st;
  Result r;
  for (const auto& o : kOrders) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); (void)ts;
    const Limits& L = kLimits[o.sym];
    double& t = st.tokens[o.sym];
    t = std::min(1000.0, t + 0.5);
    if (o.qty <= 0 || o.qty > L.max_qty) continue;
    if (o.price < L.lo || o.price > L.hi) continue;
    int64_t np = st.pos[o.sym] + (int64_t)o.side * o.qty;
    if (np > L.max_pos || np < -L.max_pos) continue;
    if (o.id == st.last_id[o.sym]) continue;
    if (t < 1.0) continue;
    t -= 1.0;
    st.pos[o.sym] = np; st.last_id[o.sym] = o.id;
    ++r.accepted; r.qty_sum += o.qty; r.hash ^= checksum64(o.id, (uint64_t)o.qty);
  }
  return r;
}

// Fast A3: flat arrays + one clock read per 64 orders (batched).
NOINLINE static Result check_flat_batched() {
  RiskState st;
  Result r;
  for (int base = 0; base < NORD; base += 64) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); (void)ts;
    int end = std::min(NORD, base + 64);
    for (int i = base; i < end; ++i) {
      const auto& o = kOrders[i];
      const Limits& L = kLimits[o.sym];
      double& t = st.tokens[o.sym];
      t = std::min(1000.0, t + 0.5);
      if (o.qty <= 0 || o.qty > L.max_qty) continue;
      if (o.price < L.lo || o.price > L.hi) continue;
      int64_t np = st.pos[o.sym] + (int64_t)o.side * o.qty;
      if (np > L.max_pos || np < -L.max_pos) continue;
      if (o.id == st.last_id[o.sym]) continue;
      if (t < 1.0) continue;
      t -= 1.0;
      st.pos[o.sym] = np; st.last_id[o.sym] = o.id;
      ++r.accepted; r.qty_sum += o.qty; r.hash ^= checksum64(o.id, (uint64_t)o.qty);
    }
  }
  return r;
}

// Fast A4: fail-mask (single branch) + batched clock.
NOINLINE static Result check_flat_mask() {
  RiskState st;
  Result r;
  for (int base = 0; base < NORD; base += 64) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); (void)ts;
    int end = std::min(NORD, base + 64);
    for (int i = base; i < end; ++i) {
      const auto& o = kOrders[i];
      const Limits& L = kLimits[o.sym];
      double& t = st.tokens[o.sym];
      t = std::min(1000.0, t + 0.5);
      int64_t np = st.pos[o.sym] + (int64_t)o.side * o.qty;
      uint64_t fail = 0;
      fail |= (uint64_t)(o.qty <= 0 || o.qty > L.max_qty);
      fail |= (uint64_t)(o.price < L.lo || o.price > L.hi);
      fail |= (uint64_t)(np > L.max_pos || np < -L.max_pos);
      fail |= (uint64_t)(o.id == st.last_id[o.sym]);
      fail |= (uint64_t)(t < 1.0);
      if (fail) continue;
      t -= 1.0;
      st.pos[o.sym] = np; st.last_id[o.sym] = o.id;
      ++r.accepted; r.qty_sum += o.qty; r.hash ^= checksum64(o.id, (uint64_t)o.qty);
    }
  }
  return r;
}

template <typename F> static double bench_result(const char* name, F fn, Result& out) {
  double best = 1e18;
  for (int rep = 0; rep < 3; ++rep) {
    double t0 = now_ns();
    Result r = fn();
    double t1 = now_ns();
    double ns = (t1 - t0) / NORD;
    if (ns < best) best = ns;
    out = r;
  }
  std::printf("%s %.1f ns/order accepted=%ld qty=%lld hash=%016llx\n", name, best,
              out.accepted, out.qty_sum, (unsigned long long)out.hash);
  std::fflush(stdout);
  return best;
}

// ---- Part B: routing ----
NOINLINE static long route_naive(const std::unordered_map<std::string,int>& vm) {
  long s = 0;
  for (const auto& o : kOrders) {
    std::string name = "SYM" + std::to_string((int)o.sym);
    auto it = vm.find(name);
    s += (it == vm.end() ? -1 : it->second);
  }
  return s;
}
NOINLINE static long route_direct() {
  long s = 0;
  for (const auto& o : kOrders) s += kLimits[o.sym].venue;
  return s;
}
NOINLINE static long route_switch() {
  long s = 0;
  for (const auto& o : kOrders) {
    switch (kLimits[o.sym].venue) {
      case 0: s += 0; break; case 1: s += 1; break;
      case 2: s += 2; break; default: s += 3; break;
    }
  }
  return s;
}

// ---- Part C/D: handoff ----
struct Msg { uint64_t id; int32_t qty; int32_t price; uint16_t sym; char pad[40]; };
static_assert(sizeof(Msg) == 64, "Msg 64B");
template <size_t N> struct SpscRing {
  alignas(64) std::atomic<size_t> head{0};
  alignas(64) std::atomic<size_t> tail{0};
  alignas(64) Msg slot[N];
  bool push(const Msg& m) {
    size_t h = head.load(std::memory_order_relaxed);
    if (h - tail.load(std::memory_order_acquire) >= N) return false;
    slot[h & (N - 1)] = m;
    head.store(h + 1, std::memory_order_release);
    return true;
  }
  bool pop(Msg& m) {
    size_t t = tail.load(std::memory_order_relaxed);
    if (head.load(std::memory_order_acquire) == t) return false;
    m = slot[t & (N - 1)];
    tail.store(t + 1, std::memory_order_release);
    return true;
  }
};

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  pin_cpu(0);
  gen_orders();
  std::unordered_map<std::string,int> sym_map;
  std::unordered_map<uint32_t,Limits> lim_map;
  std::unordered_map<std::string,int> venue_map;
  for (int s = 0; s < NSYM; ++s) {
    std::string n = "SYM" + std::to_string(s);
    sym_map[n] = s; lim_map[(uint32_t)s] = kLimits[s]; venue_map[n] = kLimits[s].venue;
  }
  std::printf("orders=%d syms=%d\n", NORD, NSYM);

  // Part A
  Result rn, r2, r3, r4;
  auto naive_fn = [&]() { return check_naive(sym_map, lim_map); };
  double a1 = bench_result("A1 naive string+map+clock", naive_fn, rn);
  double a2 = bench_result("A2 flat+clock", check_flat_clock, r2);
  double a3 = bench_result("A3 flat+batched-clock", check_flat_batched, r3);
  double a4 = bench_result("A4 flat+mask+batched", check_flat_mask, r4);
  bool same = (rn.accepted == r2.accepted && rn.accepted == r3.accepted &&
               rn.accepted == r4.accepted && rn.hash == r2.hash &&
               rn.hash == r3.hash && rn.hash == r4.hash);
  std::printf("A decisions identical: %s (accepted=%ld)\n", same ? "YES" : "NO", rn.accepted);
  std::printf("A speedups vs A1: A2 %.2fx A3 %.2fx A4 %.2fx\n",
              a1 / a2, a1 / a3, a1 / a4);

  // Part B
  long b1 = 0, b2 = 0, b3 = 0; double t0, t1, bb1 = 1e18, bb2 = 1e18, bb3 = 1e18;
  for (int rep = 0; rep < 3; ++rep) {
    t0 = now_ns(); b1 = route_naive(venue_map); t1 = now_ns();
    bb1 = std::min(bb1, (t1 - t0) / NORD);
    t0 = now_ns(); b2 = route_direct(); t1 = now_ns();
    bb2 = std::min(bb2, (t1 - t0) / NORD);
    t0 = now_ns(); b3 = route_switch(); t1 = now_ns();
    bb3 = std::min(bb3, (t1 - t0) / NORD);
  }
  std::printf("B1 string-map route %.1f ns/order sum=%ld\n", bb1, b1);
  std::printf("B2 direct-index route %.1f ns/order sum=%ld\n", bb2, b2);
  std::printf("B3 switch route %.1f ns/order sum=%ld\n", bb3, b3);
  std::printf("B sums equal: %s\n", (b1 == b2 && b2 == b3) ? "YES" : "NO");

  // Part C: handoff of NHAND accepted-style messages
  std::vector<Msg> msgs(NHAND);
  for (int i = 0; i < NHAND; ++i)
    msgs[i] = {kOrders[i].id, kOrders[i].qty, kOrders[i].price, kOrders[i].sym, {0}};
  // C2 SPSC ring
  for (int rep = 0; rep < 3; ++rep) {
    SpscRing<4096> ring;
    std::atomic<long> got{0}; std::atomic<uint64_t> h{0};
    std::thread cons([&]() {
      pin_cpu(1); Msg m; long n = 0; uint64_t hh = 0;
      while (n < NHAND) { if (ring.pop(m)) { ++n; hh ^= checksum64(m.id, (uint64_t)m.qty); } else { __builtin_ia32_pause(); } }
      got = n; h = hh;
    });
    pin_cpu(0);
    t0 = now_ns();
    long sent = 0;
    while (sent < NHAND) { if (ring.push(msgs[sent])) ++sent; else { __builtin_ia32_pause(); } }
    cons.join();
    t1 = now_ns();
    std::printf("C2 SPSC ring rep%d %.1f ns/msg got=%ld hash=%016llx\n", rep,
                (t1 - t0) / NHAND, got.load(), (unsigned long long)h.load());
  }
  // C3 mutex + condvar
  for (int rep = 0; rep < 3; ++rep) {
    std::queue<Msg> q; std::mutex mu; std::condition_variable cv; bool done = false;
    std::atomic<long> got{0}; std::atomic<uint64_t> h{0};
    std::thread cons([&]() {
      pin_cpu(1); long n = 0; uint64_t hh = 0;
      for (;;) {
        Msg m; { std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return !q.empty() || done; });
          if (q.empty()) break; m = q.front(); q.pop(); }
        ++n; hh ^= checksum64(m.id, (uint64_t)m.qty);
        if (n >= NHAND) break;
      }
      got = n; h = hh;
    });
    pin_cpu(0);
    t0 = now_ns();
    for (int i = 0; i < NHAND; ++i) {
      { std::lock_guard<std::mutex> lk(mu); q.push(msgs[i]); }
      cv.notify_one();
    }
    { std::lock_guard<std::mutex> lk(mu); done = true; }
    cv.notify_one();
    cons.join();
    t1 = now_ns();
    std::printf("C3 mutex+cv rep%d %.1f ns/msg got=%ld hash=%016llx\n", rep,
                (t1 - t0) / NHAND, got.load(), (unsigned long long)h.load());
  }

  // Part D: end-to-end, integrated. Producer checks each of the first NHAND
  // orders (same 5 rules as Part A), stamps entry time into Msg.pad, and
  // pushes to the gateway; consumer stamps exit time. Latency = exit-entry.
  // Both variants pay one clock_gettime per message for the stamp, so the
  // comparison is apples-to-apples; the stamp cost itself is reported in §8.
  auto stamp_now = []() -> uint64_t {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
  };
  auto latency_stats = [](std::vector<uint64_t>& v, const char* n) {
    std::sort(v.begin(), v.end());
    auto pct = [&](double q) { return v[(size_t)(q * (v.size() - 1))]; };
    std::printf("%s latency ns p50=%llu p99=%llu p99.9=%llu max=%llu n=%zu\n", n,
                (unsigned long long)pct(0.50), (unsigned long long)pct(0.99),
                (unsigned long long)pct(0.999), (unsigned long long)v.back(), v.size());
  };
  // D1: naive check + mutex queue
  {
    std::unordered_map<uint32_t,int64_t> pos; std::unordered_map<uint32_t,uint64_t> last;
    std::unordered_map<uint32_t,double> tok;
    for (int s = 0; s < NSYM; ++s) { pos[s] = 0; last[s] = 0; tok[s] = 1000.0; }
    std::queue<Msg> q; std::mutex mu; std::condition_variable cv; bool done = false;
    std::vector<uint64_t> lat; lat.reserve(NHAND);
    std::atomic<long> got{0}; std::atomic<long> acc{0};
    std::thread cons([&]() {
      pin_cpu(1); long n = 0;
      for (;;) {
        Msg m; { std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return !q.empty() || done; });
          if (q.empty()) break; m = q.front(); q.pop(); }
        uint64_t entry; std::memcpy(&entry, m.pad, 8);
        lat.push_back(stamp_now() - entry);
        ++n; if (n >= NHAND) break;
      }
      got = n;
    });
    pin_cpu(0);
    t0 = now_ns();
    long accepted = 0;
    for (int i = 0; i < NHAND; ++i) {
      const auto& o = kOrders[i];
      (void)stamp_now(); // per-order clock cost, as in A1 (decision uses virtual time)
      std::string name = "SYM" + std::to_string((int)o.sym);
      int sym = sym_map.at(name);
      const Limits& L = lim_map.at((uint32_t)sym);
      double& t = tok[(uint32_t)sym]; t = std::min(1000.0, t + 0.5);
      if (o.qty <= 0 || o.qty > L.max_qty) continue;
      if (o.price < L.lo || o.price > L.hi) continue;
      int64_t np = pos[(uint32_t)sym] + (int64_t)o.side * o.qty;
      if (np > L.max_pos || np < -L.max_pos) continue;
      if (o.id == last[(uint32_t)sym]) continue;
      if (t < 1.0) continue;
      t -= 1.0; pos[(uint32_t)sym] = np; last[(uint32_t)sym] = o.id; ++accepted;
      Msg m = msgs[i]; uint64_t e = stamp_now(); std::memcpy(m.pad, &e, 8);
      { std::lock_guard<std::mutex> lk(mu); q.push(m); }
      cv.notify_one();
    }
    // Rejected orders still need a message to keep the consumer count honest:
    // instead, send filler messages for the rejected count with the same stamp.
    for (long i = accepted; i < NHAND; ++i) {
      Msg m = msgs[i % NHAND]; uint64_t e = stamp_now(); std::memcpy(m.pad, &e, 8);
      { std::lock_guard<std::mutex> lk(mu); q.push(m); }
      cv.notify_one();
    }
    { std::lock_guard<std::mutex> lk(mu); done = true; }
    cv.notify_one();
    cons.join();
    t1 = now_ns();
    acc = accepted;
    std::printf("D1 naive+mutex throughput %.1f ns/order accepted=%ld got=%ld\n",
                (t1 - t0) / NHAND, acc.load(), got.load());
    latency_stats(lat, "D1");
  }
  // D2: fast flat check + SPSC ring
  {
    RiskState st;
    SpscRing<4096> ring;
    std::vector<uint64_t> lat; lat.reserve(NHAND);
    std::atomic<long> got{0}; std::atomic<long> acc{0};
    std::thread cons([&]() {
      pin_cpu(1); Msg m; long n = 0;
      while (n < NHAND) {
        if (ring.pop(m)) {
          uint64_t entry; std::memcpy(&entry, m.pad, 8);
          lat.push_back(stamp_now() - entry);
          ++n;
        } else { __builtin_ia32_pause(); }
      }
      got = n;
    });
    pin_cpu(0);
    t0 = now_ns();
    long accepted = 0, sent = 0;
    for (int base = 0; base < NHAND; base += 64) {
      (void)stamp_now(); // batched clock, as in A3
      int end = std::min(NHAND, base + 64);
      for (int i = base; i < end; ++i) {
        const auto& o = kOrders[i];
        const Limits& L = kLimits[o.sym];
        double& t = st.tokens[o.sym]; t = std::min(1000.0, t + 0.5);
        if (o.qty <= 0 || o.qty > L.max_qty) continue;
        if (o.price < L.lo || o.price > L.hi) continue;
        int64_t np = st.pos[o.sym] + (int64_t)o.side * o.qty;
        if (np > L.max_pos || np < -L.max_pos) continue;
        if (o.id == st.last_id[o.sym]) continue;
        if (t < 1.0) continue;
        t -= 1.0; st.pos[o.sym] = np; st.last_id[o.sym] = o.id; ++accepted;
        Msg m = msgs[i]; uint64_t e = stamp_now(); std::memcpy(m.pad, &e, 8);
        while (!ring.push(m)) { __builtin_ia32_pause(); }
        ++sent;
      }
    }
    for (long i = sent; i < NHAND; ++i) {
      Msg m = msgs[i % NHAND]; uint64_t e = stamp_now(); std::memcpy(m.pad, &e, 8);
      while (!ring.push(m)) { __builtin_ia32_pause(); }
    }
    cons.join();
    t1 = now_ns();
    acc = accepted;
    std::printf("D2 fast+SPSC throughput %.1f ns/order accepted=%ld got=%ld\n",
                (t1 - t0) / NHAND, acc.load(), got.load());
    latency_stats(lat, "D2");
  }
  std::printf("DONE\n");
  return 0;
}
