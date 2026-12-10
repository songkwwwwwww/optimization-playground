// week18_market_data.cpp
// W18 마켓데이터 파이프라인 — 텍스트 파싱 vs 바이너리 디코드, 심볼 디스패치,
// 스레드 간 핸드오프, end-to-end 지연. 합성 피드(결정적 PRNG)로 실측한다.
//
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week18_market_data.cpp -o week18_market_data
// 실행: ./week18_market_data   (약 40~70초)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <sched.h>
#include <pthread.h>
#include <time.h>
#include <immintrin.h>
#include <unistd.h>

// ---------------------------------------------------------------- 공통
static uint64_t now_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static void pin_cpu(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  sched_setaffinity(0, sizeof(set), &set);
}
static uint64_t median3(uint64_t a, uint64_t b, uint64_t c) {
  if (a > b) std::swap(a, b);
  if (b > c) std::swap(b, c);
  if (a > b) std::swap(a, b);
  return b;
}
// xorshift64* — 결정적 생성기
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t x = s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    s = x;
    return x * 0x2545F4914F6CDD1DULL;
  }
};

// ---------------------------------------------------------------- 틱
// 내부 정규화 형태. 40바이트(enq_ns는 Part D의 파이프라인 진입 시각 스탬프).
struct Tick {
  int64_t  price;    // 정수 틱
  uint64_t ts;       // 거래소 시각(ns, 합성)
  uint64_t enq_ns;   // Part D 전용: 파이프라인 진입 시각(CLOCK_MONOTONIC)
  uint32_t seq;
  int32_t  qty;
  uint16_t sym;      // 0..255
  uint8_t  type;     // 0=trade, 1=quote
};
static_assert(sizeof(Tick) == 40, "Tick must be 40 bytes");

struct Acc { uint64_t vol = 0; int64_t val = 0; uint64_t n = 0; };

static uint64_t tick_mix(const Tick& t) {
  uint64_t h = 1469598103934665603ULL;
  h ^= t.type;                 h *= 1099511628211ULL;
  h ^= t.sym;                  h *= 1099511628211ULL;
  h ^= (uint64_t)t.price;      h *= 1099511628211ULL;
  h ^= (uint32_t)t.qty;        h *= 1099511628211ULL;
  h ^= t.ts;                   h *= 1099511628211ULL;
  h ^= t.seq;                  h *= 1099511628211ULL;
  return h;
}
static uint64_t acc_checksum(const Acc* acc, int n) {
  uint64_t h = 0;
  for (int i = 0; i < n; ++i)
    h += acc[i].vol * 0x9E3779B97F4A7C15ULL ^ (uint64_t)acc[i].val ^
         acc[i].n * 0xBF58476D1CE4E5B9ULL;
  return h;
}

constexpr int NSYM = 256;
constexpr int NAB = 1000000;   // Part A/B 틱 수
constexpr int NCD = 500000;    // Part C/D 틱 수

// ---------------------------------------------------------------- 피드 생성
// 텍스트: "T,042,150000,250,1700000000123456,1234567\n" (FIX-ish CSV)
// 바이너리: 32바이트 고정 레코드 (ITCH/SBE-ish)
//   [0]=type [1:3]=sym u16 LE [4:12]=price i64 [12:16]=qty i32
//   [16:24]=ts u64 [24:28]=seq u32 [28:32]=pad
static std::vector<char> text_buf;
static std::vector<unsigned char> bin_buf;
static uint64_t expected_tick_sum = 0;

static void gen_feed() {
  Rng rng(0xC0FFEE1234567ULL);
  text_buf.reserve((size_t)NAB * 48);
  bin_buf.assign((size_t)NAB * 32, 0);
  char line[96];
  for (int i = 0; i < NAB; ++i) {
    uint64_t r = rng.next();
    uint8_t type = (r & 1) ? 1 : 0;              // trade/quote 반반
    uint16_t sym = (uint16_t)((r >> 1) % NSYM);
    int64_t price = 100000 + (int64_t)((r >> 9) % 900000);
    int32_t qty = 1 + (int32_t)((r >> 29) % 1000);
    uint64_t ts = 1700000000000000000ULL + (uint64_t)i * 500 + (r >> 39) % 400;
    uint32_t seq = (uint32_t)i;
    // 텍스트
    int len = snprintf(line, sizeof(line), "%c,%03u,%lld,%d,%llu,%u\n",
                       type ? 'Q' : 'T', (unsigned)sym,
                       (long long)price, (int)qty,
                       (unsigned long long)ts, (unsigned)seq);
    text_buf.insert(text_buf.end(), line, line + len);
    // 바이너리
    unsigned char* rec = &bin_buf[(size_t)i * 32];
    rec[0] = type;
    memcpy(rec + 1, &sym, 2);
    memcpy(rec + 4, &price, 8);
    memcpy(rec + 12, &qty, 4);
    memcpy(rec + 16, &ts, 8);
    memcpy(rec + 24, &seq, 4);
    Tick t{};
    t.type = type; t.sym = sym; t.price = price; t.qty = qty; t.ts = ts; t.seq = seq;
    expected_tick_sum += tick_mix(t);
  }
}

// ---------------------------------------------------------------- Part A
static std::vector<Tick> ticks_ab;  // 파싱 결과 재사용 (Part B 입력)

// A1: 순진한 텍스트 파싱 — strtok_r + strtol (버퍼를 파괴하므로 사본 필요)
__attribute__((noinline, noipa))
static uint64_t parse_text_naive(const char* buf, size_t len, Tick* out, int n) {
  char* copy = (char*)malloc(len + 1);
  memcpy(copy, buf, len);
  copy[len] = '\0';
  char* save = nullptr;
  char* tok = strtok_r(copy, ",\n", &save);
  uint64_t sum = 0;
  for (int i = 0; i < n; ++i) {
    Tick& t = out[i];
    t.type = (tok[0] == 'Q') ? 1 : 0;
    tok = strtok_r(nullptr, ",\n", &save); t.sym = (uint16_t)strtol(tok, nullptr, 10);
    tok = strtok_r(nullptr, ",\n", &save); t.price = strtoll(tok, nullptr, 10);
    tok = strtok_r(nullptr, ",\n", &save); t.qty = (int32_t)strtol(tok, nullptr, 10);
    tok = strtok_r(nullptr, ",\n", &save); t.ts = strtoull(tok, nullptr, 10);
    tok = strtok_r(nullptr, ",\n", &save); t.seq = (uint32_t)strtoul(tok, nullptr, 10);
    t.enq_ns = 0;
    sum += tick_mix(t);
    tok = strtok_r(nullptr, ",\n", &save);
  }
  free(copy);
  return sum;
}

// A2: 손으로 짠 텍스트 파싱 — 구분자 스캔 + 수동 정수 변환 (버퍼 비파괴)
static inline const char* parse_u64(const char* p, uint64_t& out) {
  uint64_t v = 0;
  while (*p >= '0' && *p <= '9') { v = v * 10 + (uint64_t)(*p - '0'); ++p; }
  out = v;
  return p;
}
__attribute__((noinline, noipa))
static uint64_t parse_text_hand(const char* buf, size_t len, Tick* out, int n) {
  (void)len;
  const char* p = buf;
  uint64_t sum = 0;
  for (int i = 0; i < n; ++i) {
    Tick& t = out[i];
    t.type = (*p == 'Q') ? 1 : 0;
    p += 2;  // "T,"
    uint64_t v;
    p = parse_u64(p, v); t.sym = (uint16_t)v; ++p;
    p = parse_u64(p, v); t.price = (int64_t)v; ++p;
    p = parse_u64(p, v); t.qty = (int32_t)v; ++p;
    p = parse_u64(p, v); t.ts = v; ++p;
    p = parse_u64(p, v); t.seq = (uint32_t)v; ++p;  // '\n' 건너뜀
    t.enq_ns = 0;
    sum += tick_mix(t);
  }
  return sum;
}

// A3: 바이너리 디코드 — 고정 오프셋 memcpy
__attribute__((noinline, noipa))
static uint64_t parse_binary(const unsigned char* buf, Tick* out, int n) {
  uint64_t sum = 0;
  for (int i = 0; i < n; ++i) {
    const unsigned char* rec = buf + (size_t)i * 32;
    Tick& t = out[i];
    t.type = rec[0];
    memcpy(&t.sym, rec + 1, 2);
    memcpy(&t.price, rec + 4, 8);
    memcpy(&t.qty, rec + 12, 4);
    memcpy(&t.ts, rec + 16, 8);
    memcpy(&t.seq, rec + 24, 4);
    t.enq_ns = 0;
    sum += tick_mix(t);
  }
  return sum;
}

// ---------------------------------------------------------------- Part B
static char sym_name[NSYM][8];
static void init_sym_names() {
  for (int i = 0; i < NSYM; ++i) snprintf(sym_name[i], 8, "SYM%03d", i);
}

// B1: unordered_map<string,int> — 틱마다 std::string 생성 + 해시
__attribute__((noinline, noipa))
static uint64_t dispatch_strmap(const Tick* in, int n, Acc* acc) {
  std::unordered_map<std::string, int> tab;
  tab.reserve(NSYM * 2);
  for (int i = 0; i < NSYM; ++i) tab[sym_name[i]] = i;
  for (int i = 0; i < n; ++i) {
    const Tick& t = in[i];
    int idx = tab[std::string(sym_name[t.sym])];
    acc[idx].vol += (uint64_t)t.qty;
    acc[idx].val += t.price * t.qty;
    acc[idx].n += 1;
  }
  return acc_checksum(acc, NSYM);
}
// B2: unordered_map<uint32_t,int> — 정수 키 해시
__attribute__((noinline, noipa))
static uint64_t dispatch_intmap(const Tick* in, int n, Acc* acc) {
  std::unordered_map<uint32_t, int> tab;
  tab.reserve(NSYM * 2);
  for (int i = 0; i < NSYM; ++i) tab[(uint32_t)i] = i;
  for (int i = 0; i < n; ++i) {
    const Tick& t = in[i];
    int idx = tab[(uint32_t)t.sym];
    acc[idx].vol += (uint64_t)t.qty;
    acc[idx].val += t.price * t.qty;
    acc[idx].n += 1;
  }
  return acc_checksum(acc, NSYM);
}
// B3: 정렬 배열 + 이진 탐색
__attribute__((noinline, noipa))
static uint64_t dispatch_bsearch(const Tick* in, int n, Acc* acc) {
  static uint16_t ids[NSYM];
  static bool init = false;
  if (!init) { for (int i = 0; i < NSYM; ++i) ids[i] = (uint16_t)i; init = true; }
  for (int i = 0; i < n; ++i) {
    const Tick& t = in[i];
    const uint16_t* it = std::lower_bound(ids, ids + NSYM, t.sym);
    int idx = (int)(it - ids);
    acc[idx].vol += (uint64_t)t.qty;
    acc[idx].val += t.price * t.qty;
    acc[idx].n += 1;
  }
  return acc_checksum(acc, NSYM);
}
// B4: 직접 인덱스 — 심볼 id가 곧 배열 인덱스
__attribute__((noinline, noipa))
static uint64_t dispatch_direct(const Tick* in, int n, Acc* acc) {
  for (int i = 0; i < n; ++i) {
    const Tick& t = in[i];
    Acc& a = acc[t.sym];
    a.vol += (uint64_t)t.qty;
    a.val += t.price * t.qty;
    a.n += 1;
  }
  return acc_checksum(acc, NSYM);
}

// ---------------------------------------------------------------- Part C/D 공용
struct SPSCQueue {
  static constexpr size_t CAP = 4096;
  static constexpr size_t MASK = CAP - 1;
  alignas(64) std::atomic<size_t> head{0};  // consumer
  alignas(64) std::atomic<size_t> tail{0};  // producer
  alignas(64) Tick slots[CAP];
  bool push(const Tick& t) {
    size_t w = tail.load(std::memory_order_relaxed);
    if (w - head.load(std::memory_order_acquire) >= CAP) return false;
    slots[w & MASK] = t;
    tail.store(w + 1, std::memory_order_release);
    return true;
  }
  bool pop(Tick& t) {
    size_t r = head.load(std::memory_order_relaxed);
    if (r == tail.load(std::memory_order_acquire)) return false;
    t = slots[r & MASK];
    head.store(r + 1, std::memory_order_release);
    return true;
  }
};

struct MutexQueue {
  std::queue<Tick> q;
  std::mutex m;
  std::condition_variable cv;
  std::atomic<bool> done{false};
  void push(const Tick& t) {
    { std::lock_guard<std::mutex> lk(m); q.push(t); }
    cv.notify_one();
  }
  // false = 종료(비었고 done)
  bool pop(Tick& t) {
    std::unique_lock<std::mutex> lk(m);
    cv.wait(lk, [&] { return !q.empty() || done.load(std::memory_order_acquire); });
    if (q.empty()) return false;
    t = q.front(); q.pop();
    return true;
  }
};

static void aggregate_one(Acc* acc, const Tick& t) {
  Acc& a = acc[t.sym];
  a.vol += (uint64_t)t.qty;
  a.val += t.price * t.qty;
  a.n += 1;
}

// ---------------------------------------------------------------- Part C
// C1: 직접 호출(핸드오프 없음) — 동일 스레드에서 집계
__attribute__((noinline, noipa))
static uint64_t handoff_direct(const Tick* in, int n, Acc* acc) {
  for (int i = 0; i < n; ++i) aggregate_one(acc, in[i]);
  return acc_checksum(acc, NSYM);
}

struct CResult { uint64_t ns; uint64_t cksum; };

static CResult handoff_spsc(const Tick* in, int n, Acc* acc, int warmup) {
  SPSCQueue q;
  std::atomic<uint64_t> cksum{0};
  auto worker = [&](int cpu, bool producer) {
    pin_cpu(cpu);
    if (producer) {
      for (int i = 0; i < n; ++i) {
        Tick t = in[i];
        while (!q.push(t)) _mm_pause();
      }
    } else {
      int got = 0;
      Tick t;
      while (got < n) {
        if (q.pop(t)) { aggregate_one(acc, t); ++got; }
        else _mm_pause();
      }
      cksum.store(acc_checksum(acc, NSYM), std::memory_order_relaxed);
    }
  };
  if (warmup) {
    std::thread p(worker, 0, true), c(worker, 1, false);
    p.join(); c.join();
    memset(acc, 0, sizeof(Acc) * NSYM);
    q.head.store(0); q.tail.store(0);
  }
  uint64_t t0 = now_ns();
  std::thread p(worker, 0, true), c(worker, 1, false);
  p.join(); c.join();
  uint64_t t1 = now_ns();
  return {t1 - t0, cksum.load(std::memory_order_relaxed)};
}

static CResult handoff_mutex(const Tick* in, int n, Acc* acc, int warmup) {
  MutexQueue q;
  std::atomic<uint64_t> cksum{0};
  auto producer = [&] {
    pin_cpu(0);
    for (int i = 0; i < n; ++i) q.push(in[i]);
    q.done.store(true, std::memory_order_release);
    q.cv.notify_all();
  };
  auto consumer = [&] {
    pin_cpu(1);
    Tick t;
    while (q.pop(t)) aggregate_one(acc, t);
    cksum.store(acc_checksum(acc, NSYM), std::memory_order_relaxed);
  };
  if (warmup) {
    std::thread p(producer), c(consumer);
    p.join(); c.join();
    memset(acc, 0, sizeof(Acc) * NSYM);
    q.done.store(false, std::memory_order_release);
  }
  uint64_t t0 = now_ns();
  std::thread p(producer), c(consumer);
  p.join(); c.join();
  uint64_t t1 = now_ns();
  return {t1 - t0, cksum.load(std::memory_order_relaxed)};
}

// ---------------------------------------------------------------- Part D
struct DResult {
  uint64_t ns; uint64_t cksum;
  uint64_t p50, p99, p999, mx;  // end-to-end 지연(ns)
};
static void lat_stats(std::vector<uint64_t>& v, DResult& r) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  r.p50 = v[n / 2];
  r.p99 = v[n * 99 / 100];
  r.p999 = v[n * 999 / 1000];
  r.mx = v.back();
}

// D-naive: 텍스트(strtok) 파싱 + unordered_map<string> 디스패치 + mutex 큐
static DResult pipeline_naive(const char* text, size_t text_len, int n, Acc* acc) {
  MutexQueue q;
  std::vector<uint64_t> lat(n);
  std::atomic<uint64_t> cksum{0};
  char* copy = (char*)malloc(text_len + 1);
  memcpy(copy, text, text_len);
  copy[text_len] = '\0';
  auto producer = [&] {
    pin_cpu(0);
    char* save = nullptr;
    char* tok = strtok_r(copy, ",\n", &save);
    for (int i = 0; i < n; ++i) {
      Tick t{};
      t.type = (tok[0] == 'Q') ? 1 : 0;
      tok = strtok_r(nullptr, ",\n", &save); t.sym = (uint16_t)strtol(tok, nullptr, 10);
      tok = strtok_r(nullptr, ",\n", &save); t.price = strtoll(tok, nullptr, 10);
      tok = strtok_r(nullptr, ",\n", &save); t.qty = (int32_t)strtol(tok, nullptr, 10);
      tok = strtok_r(nullptr, ",\n", &save); t.ts = strtoull(tok, nullptr, 10);
      tok = strtok_r(nullptr, ",\n", &save); t.seq = (uint32_t)strtoul(tok, nullptr, 10);
      t.enq_ns = now_ns();
      q.push(t);
      tok = strtok_r(nullptr, ",\n", &save);
    }
    q.done.store(true, std::memory_order_release);
    q.cv.notify_all();
  };
  auto consumer = [&] {
    pin_cpu(1);
    std::unordered_map<std::string, int> tab;
    tab.reserve(NSYM * 2);
    for (int i = 0; i < NSYM; ++i) tab[sym_name[i]] = i;
    Tick t;
    int got = 0;
    while (q.pop(t)) {
      uint64_t t1 = now_ns();
      lat[got++] = t1 - t.enq_ns;
      int idx = tab[std::string(sym_name[t.sym])];
      acc[idx].vol += (uint64_t)t.qty;
      acc[idx].val += t.price * t.qty;
      acc[idx].n += 1;
    }
    cksum.store(acc_checksum(acc, NSYM), std::memory_order_relaxed);
  };
  uint64_t t0 = now_ns();
  std::thread p(producer), c(consumer);
  p.join(); c.join();
  uint64_t t1 = now_ns();
  free(copy);
  DResult r{};
  r.ns = t1 - t0;
  r.cksum = cksum.load(std::memory_order_relaxed);
  lat_stats(lat, r);
  return r;
}

// D-fast: 바이너리 디코드 + 직접 인덱스 디스패치 + SPSC 링
static DResult pipeline_fast(const unsigned char* bin, int n, Acc* acc) {
  SPSCQueue q;
  std::vector<uint64_t> lat(n);
  std::atomic<uint64_t> cksum{0};
  auto producer = [&] {
    pin_cpu(0);
    for (int i = 0; i < n; ++i) {
      const unsigned char* rec = bin + (size_t)i * 32;
      Tick t{};
      t.type = rec[0];
      memcpy(&t.sym, rec + 1, 2);
      memcpy(&t.price, rec + 4, 8);
      memcpy(&t.qty, rec + 12, 4);
      memcpy(&t.ts, rec + 16, 8);
      memcpy(&t.seq, rec + 24, 4);
      t.enq_ns = now_ns();
      while (!q.push(t)) _mm_pause();
    }
  };
  auto consumer = [&] {
    pin_cpu(1);
    Tick t;
    int got = 0;
    while (got < n) {
      if (q.pop(t)) {
        uint64_t t1 = now_ns();
        lat[got] = t1 - t.enq_ns;
        aggregate_one(acc, t);
        ++got;
      } else _mm_pause();
    }
    cksum.store(acc_checksum(acc, NSYM), std::memory_order_relaxed);
  };
  uint64_t t0 = now_ns();
  std::thread p(producer), c(consumer);
  p.join(); c.join();
  uint64_t t1 = now_ns();
  DResult r{};
  r.ns = t1 - t0;
  r.cksum = cksum.load(std::memory_order_relaxed);
  lat_stats(lat, r);
  return r;
}

// ---------------------------------------------------------------- main
int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  pin_cpu(0);
  printf("W18 market data pipeline — NAB=%d NCD=%d NSYM=%d\n", NAB, NCD, NSYM);
  init_sym_names();
  gen_feed();
  printf("feed: text=%zu B bin=%zu B expected_sum=0x%016llx\n",
         text_buf.size(), bin_buf.size(),
         (unsigned long long)expected_tick_sum);
  ticks_ab.assign(NAB, Tick{});

  // ---- Part A: 파싱 (3회 반복 중앙값)
  {
    uint64_t t[3], s[3];
    for (int r = 0; r < 3; ++r) {
      uint64_t t0 = now_ns();
      s[r] = parse_text_naive(text_buf.data(), text_buf.size(), ticks_ab.data(), NAB);
      t[r] = now_ns() - t0;
    }
    printf("A1 text-strtok   med=%llu ns/tick sum=0x%016llx (expect 0x%016llx) reps=%llu/%llu/%llu ns\n",
           (unsigned long long)(median3(t[0], t[1], t[2]) / NAB),
           (unsigned long long)s[0], (unsigned long long)expected_tick_sum,
           (unsigned long long)t[0], (unsigned long long)t[1], (unsigned long long)t[2]);
    for (int r = 0; r < 3; ++r) {
      uint64_t t0 = now_ns();
      s[r] = parse_text_hand(text_buf.data(), text_buf.size(), ticks_ab.data(), NAB);
      t[r] = now_ns() - t0;
    }
    printf("A2 text-hand     med=%llu ns/tick sum=0x%016llx reps=%llu/%llu/%llu ns\n",
           (unsigned long long)(median3(t[0], t[1], t[2]) / NAB),
           (unsigned long long)s[0],
           (unsigned long long)t[0], (unsigned long long)t[1], (unsigned long long)t[2]);
    for (int r = 0; r < 3; ++r) {
      uint64_t t0 = now_ns();
      s[r] = parse_binary(bin_buf.data(), ticks_ab.data(), NAB);
      t[r] = now_ns() - t0;
    }
    printf("A3 binary        med=%llu ns/tick sum=0x%016llx reps=%llu/%llu/%llu ns\n",
           (unsigned long long)(median3(t[0], t[1], t[2]) / NAB),
           (unsigned long long)s[0],
           (unsigned long long)t[0], (unsigned long long)t[1], (unsigned long long)t[2]);
  }

  // ---- Part B: 디스패치 (3회 반복 중앙값)
  {
    Acc acc[NSYM];
    uint64_t t[3], s[3];
    auto run = [&](const char* name, uint64_t (*fn)(const Tick*, int, Acc*)) {
      for (int r = 0; r < 3; ++r) {
        memset(acc, 0, sizeof(acc));
        uint64_t t0 = now_ns();
        s[r] = fn(ticks_ab.data(), NAB, acc);
        t[r] = now_ns() - t0;
      }
      printf("%s med=%llu ns/tick cksum=0x%016llx reps=%llu/%llu/%llu ns\n",
             name, (unsigned long long)(median3(t[0], t[1], t[2]) / NAB),
             (unsigned long long)s[0],
             (unsigned long long)t[0], (unsigned long long)t[1], (unsigned long long)t[2]);
    };
    run("B1 strmap        ", dispatch_strmap);
    run("B2 intmap        ", dispatch_intmap);
    run("B3 bsearch       ", dispatch_bsearch);
    run("B4 direct        ", dispatch_direct);
  }

  // ---- Part C: 핸드오프 (워밍업 1회 + 3회 반복 중앙값)
  {
    Acc acc[NSYM];
    const Tick* in = ticks_ab.data();
    uint64_t t0 = now_ns();
    memset(acc, 0, sizeof(acc));
    uint64_t s0 = handoff_direct(in, NCD, acc);
    uint64_t td = now_ns() - t0;
    printf("C1 direct        %llu ns/tick cksum=0x%016llx total=%llu ns\n",
           (unsigned long long)(td / NCD), (unsigned long long)s0,
           (unsigned long long)td);
    uint64_t t[3]; uint64_t s[3];
    for (int r = 0; r < 3; ++r) {
      memset(acc, 0, sizeof(acc));
      CResult res = handoff_spsc(in, NCD, acc, r == 0);
      t[r] = res.ns; s[r] = res.cksum;
    }
    printf("C2 spsc-ring     med=%llu ns/tick cksum=0x%016llx reps=%llu/%llu/%llu ns\n",
           (unsigned long long)(median3(t[0], t[1], t[2]) / NCD),
           (unsigned long long)s[0],
           (unsigned long long)t[0], (unsigned long long)t[1], (unsigned long long)t[2]);
    for (int r = 0; r < 3; ++r) {
      memset(acc, 0, sizeof(acc));
      CResult res = handoff_mutex(in, NCD, acc, r == 0);
      t[r] = res.ns; s[r] = res.cksum;
    }
    printf("C3 mutex+condvar med=%llu ns/tick cksum=0x%016llx reps=%llu/%llu/%llu ns\n",
           (unsigned long long)(median3(t[0], t[1], t[2]) / NCD),
           (unsigned long long)s[0],
           (unsigned long long)t[0], (unsigned long long)t[1], (unsigned long long)t[2]);
  }

  // ---- Part D: end-to-end (3회 반복 중앙값)
  {
    Acc acc[NSYM];
    DResult r[3];
    for (int rep = 0; rep < 3; ++rep) {
      memset(acc, 0, sizeof(acc));
      r[rep] = pipeline_naive(text_buf.data(), text_buf.size(), NCD, acc);
      printf("D1 naive rep%d total=%llu ns/tick=%llu cksum=0x%016llx lat p50=%llu p99=%llu p99.9=%llu max=%llu ns\n",
             rep, (unsigned long long)r[rep].ns,
             (unsigned long long)(r[rep].ns / NCD),
             (unsigned long long)r[rep].cksum,
             (unsigned long long)r[rep].p50, (unsigned long long)r[rep].p99,
             (unsigned long long)r[rep].p999, (unsigned long long)r[rep].mx);
    }
    DResult f[3];
    for (int rep = 0; rep < 3; ++rep) {
      memset(acc, 0, sizeof(acc));
      f[rep] = pipeline_fast(bin_buf.data(), NCD, acc);
      printf("D2 fast  rep%d total=%llu ns/tick=%llu cksum=0x%016llx lat p50=%llu p99=%llu p99.9=%llu max=%llu ns\n",
             rep, (unsigned long long)f[rep].ns,
             (unsigned long long)(f[rep].ns / NCD),
             (unsigned long long)f[rep].cksum,
             (unsigned long long)f[rep].p50, (unsigned long long)f[rep].p99,
             (unsigned long long)f[rep].p999, (unsigned long long)f[rep].mx);
    }
    printf("D medians: naive=%llu ns/tick fast=%llu ns/tick (%.2fx)\n",
           (unsigned long long)(median3(r[0].ns, r[1].ns, r[2].ns) / NCD),
           (unsigned long long)(median3(f[0].ns, f[1].ns, f[2].ns) / NCD),
           (double)median3(r[0].ns, r[1].ns, r[2].ns) /
           (double)median3(f[0].ns, f[1].ns, f[2].ns));
  }
  printf("DONE\n");
  return 0;
}
