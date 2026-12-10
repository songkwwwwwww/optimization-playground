// week14_orderbook.cpp
// W14: 오더북·매칭 엔진 미니 프로젝트 (price-time priority)
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week14_orderbook.cpp -o week14_orderbook
//
// 두 가지 구현을 같은 주문 스트림으로 돌려 비교한다.
//  - NaiveBook: std::map<가격, std::deque<주문*>> + new/delete + unordered_map(id->주문)
//  - FastBook : 가격 틱 인덱스 평탄 배열 + 레벨 내 intrusive 이중 연결 리스트
//               + 풀(아레나) 할당 + id->슬롯 직접 인덱싱
// 매칭 규칙은 둘 다 동일: price-time priority, 체결 가격은 메이커 가격, 레벨 내 FIFO.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <pthread.h>
#include <sched.h>
#include <unordered_map>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>

static void pin_cpu0() {
  cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(0, &cs);
  pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

// ---------- splitmix64 난수 ----------
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  uint64_t range(uint64_t n) { return next() % n; }
};

// ---------- 공통 타입 ----------
enum class OpType : uint8_t { Limit, Market, Cancel };
struct Op { OpType type; int side; int price; int qty; uint64_t id; }; // side: 0 매수, 1 매도
struct Trade { int price; int qty; uint64_t taker; uint64_t maker; };

static inline uint64_t mix64(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

// ---------- 주문 스트림 생성기 (시드 고정 -> 두 북에 동일 스트림 재생) ----------
// live 리스트: 발행한 지정가 주문 id를 모아두고 취소는 그 중에서 뽑는다.
// 단, 이미 전량 체결된 주문도 live에 남아 있을 수 있어 일부 취소는 no-op이 된다
// (실전에서도 stale cancel이 존재한다). 양쪽 북에 동일 스트림이 들어가므로
// 비교 자체는 공정하다.
struct Gen {
  Rng rng;
  uint64_t next_id = 1;
  std::vector<uint64_t> live;
  int cancel_pct, market_pct, spread;
  static constexpr int MID = 100000; // 1000.00달러를 센트 단위 틱으로 표현
  Gen(uint64_t seed, int c, int m, int sp)
      : rng(seed), cancel_pct(c), market_pct(m), spread(sp) { live.reserve(1 << 18); }
  Op next_op() {
    uint64_t r = rng.range(100);
    if (r < (uint64_t)market_pct) {
      uint64_t id = next_id++;
      return {OpType::Market, (int)rng.range(2), 0, 1 + (int)rng.range(100), id};
    }
    if (r < (uint64_t)(market_pct + cancel_pct) && !live.empty()) {
      size_t i = (size_t)rng.range(live.size());
      uint64_t id = live[i];
      live[i] = live.back(); live.pop_back();
      return {OpType::Cancel, 0, 0, 0, id};
    }
    int side = (int)rng.range(2);
    int price = MID + (int)rng.range(2 * spread + 1) - spread;
    int qty = 1 + (int)rng.range(100);
    uint64_t id = next_id++;
    live.push_back(id);
    return {OpType::Limit, side, price, qty, id};
  }
};

// =====================================================================
// NaiveBook: std::map + deque + new/delete + unordered_map
// =====================================================================
struct NOrder {
  uint64_t id;
  int price;
  int qty;
  int side; // 0 매수, 1 매도
};

struct NaiveBook {
  std::map<int, std::deque<NOrder*>> bids; // 오름차순, best = rbegin
  std::map<int, std::deque<NOrder*>> asks; // 오름차순, best = begin
  std::unordered_map<uint64_t, NOrder*> by_id;
  uint64_t trades = 0, traded_qty = 0, thash = 1469598103934665603ULL;
  uint64_t scan_steps = 0, scan_calls = 0; // NaiveBook에는 스캔이 없음 (인터페이스 통일용)
  std::vector<Trade> log;
  bool record = false;

  void add_trade(int price, int qty, uint64_t taker, uint64_t maker) {
    trades++; traded_qty += (uint64_t)qty;
    thash = mix64(thash, (uint64_t)(uint32_t)price);
    thash = mix64(thash, (uint64_t)(uint32_t)qty);
    thash = mix64(thash, taker);
    thash = mix64(thash, maker);
    if (record) log.push_back({price, qty, taker, maker});
  }

  void buy_limit(int price, int qty, uint64_t id) {
    while (qty > 0 && !asks.empty()) {
      auto it = asks.begin();
      if (it->first > price) break;
      auto &dq = it->second;
      NOrder *m = dq.front();
      int t = std::min(qty, m->qty);
      add_trade(it->first, t, id, m->id);
      qty -= t; m->qty -= t;
      if (m->qty == 0) {
        dq.pop_front();
        by_id.erase(m->id);
        delete m;
        if (dq.empty()) asks.erase(it);
      }
    }
    if (qty > 0) {
      NOrder *o = new NOrder{id, price, qty, 0};
      bids[price].push_back(o);
      by_id[id] = o;
    }
  }

  void sell_limit(int price, int qty, uint64_t id) {
    while (qty > 0 && !bids.empty()) {
      auto it = std::prev(bids.end());
      if (it->first < price) break;
      auto &dq = it->second;
      NOrder *m = dq.front();
      int t = std::min(qty, m->qty);
      add_trade(it->first, t, id, m->id);
      qty -= t; m->qty -= t;
      if (m->qty == 0) {
        dq.pop_front();
        by_id.erase(m->id);
        delete m;
        if (dq.empty()) bids.erase(it);
      }
    }
    if (qty > 0) {
      NOrder *o = new NOrder{id, price, qty, 1};
      asks[price].push_back(o);
      by_id[id] = o;
    }
  }

  void buy_market(int qty, uint64_t id) {
    while (qty > 0 && !asks.empty()) {
      auto it = asks.begin();
      auto &dq = it->second;
      NOrder *m = dq.front();
      int t = std::min(qty, m->qty);
      add_trade(it->first, t, id, m->id);
      qty -= t; m->qty -= t;
      if (m->qty == 0) {
        dq.pop_front();
        by_id.erase(m->id);
        delete m;
        if (dq.empty()) asks.erase(it);
      }
    }
  }

  void sell_market(int qty, uint64_t id) {
    while (qty > 0 && !bids.empty()) {
      auto it = std::prev(bids.end());
      auto &dq = it->second;
      NOrder *m = dq.front();
      int t = std::min(qty, m->qty);
      add_trade(it->first, t, id, m->id);
      qty -= t; m->qty -= t;
      if (m->qty == 0) {
        dq.pop_front();
        by_id.erase(m->id);
        delete m;
        if (dq.empty()) bids.erase(it);
      }
    }
  }

  bool cancel(uint64_t id) {
    auto it = by_id.find(id);
    if (it == by_id.end()) return false;
    NOrder *o = it->second;
    auto &m = (o->side == 0) ? bids : asks;
    auto lit = m.find(o->price);
    if (lit == m.end()) return false; // 일어나면 안 됨
    auto &dq = lit->second;
    for (auto dit = dq.begin(); dit != dq.end(); ++dit) {
      if (*dit == o) { dq.erase(dit); break; }
    }
    if (dq.empty()) m.erase(lit);
    by_id.erase(it);
    delete o;
    return true;
  }

  void apply(const Op &op) {
    switch (op.type) {
      case OpType::Limit:
        if (op.side == 0) buy_limit(op.price, op.qty, op.id);
        else sell_limit(op.price, op.qty, op.id);
        break;
      case OpType::Market:
        if (op.side == 0) buy_market(op.qty, op.id);
        else sell_market(op.qty, op.id);
        break;
      case OpType::Cancel: cancel(op.id); break;
    }
  }

  uint64_t book_hash() const {
    uint64_t h = 1469598103934665603ULL;
    for (auto it = bids.rbegin(); it != bids.rend(); ++it)
      for (NOrder *o : it->second) {
        h = mix64(h, (uint64_t)it->first); h = mix64(h, (uint64_t)o->qty); h = mix64(h, o->id);
      }
    for (auto it = asks.begin(); it != asks.end(); ++it)
      for (NOrder *o : it->second) {
        h = mix64(h, (uint64_t)it->first); h = mix64(h, (uint64_t)o->qty); h = mix64(h, o->id);
      }
    return h;
  }
  uint64_t resting() const { return by_id.size(); }
};

// =====================================================================
// FastBook: 가격 틱 인덱스 평탄 배열 + intrusive 이중 연결 리스트 + 풀 할당
//  - 가격 범위 [50000, 150000] 틱을 배열 인덱스로 직접 매핑 (트리 탐색 없음)
//  - best bid/ask는 정수 캐시 + 레벨이 빌 때만 선형 스캔
//  - 주문은 풀(벡터)에서 슬롯 단위로 할당, free-list로 재활용 (new/delete 없음)
//  - 레벨 내 순서는 intrusive next/prev 인덱스(포인터가 아니라 슬롯 번호)
//  - id -> 슬롯 직접 인덱싱 벡터 (unordered_map 없음)
//  total 관리 규칙: level_push에서 total += qty, 매칭에서 호출자가 total -= t,
//  level_pop_head는 연결만 끊고, level_remove는 남은 qty만큼 total -= qty.
// =====================================================================
struct FOrder {
  uint32_t id = 0;
  int32_t price = 0;
  int32_t qty = 0;
  int32_t side = 0;
  uint32_t next = 0, prev = 0; // 0 = 없음 (pool[0]은 센티넬)
};
struct Level {
  uint32_t head = 0, tail = 0;
  int64_t total = 0;
};

struct FastBook {
  static constexpr int MINP = 50000, MAXP = 150000;
  static constexpr int NLVL = MAXP - MINP + 1;
  std::vector<Level> bidLv, askLv;
  std::vector<FOrder> pool; // pool[0] = 센티넬, 절대 할당 안 함
  std::vector<uint32_t> freelist;
  std::vector<uint32_t> id2slot; // id -> 슬롯 (0 = 없음)
  int bestBid = 0, bestAsk = 0;  // 0 = 해당 side 비어 있음
  uint64_t trades = 0, traded_qty = 0, thash = 1469598103934665603ULL;
  uint64_t resting_n = 0;
  mutable uint64_t scan_steps = 0, scan_calls = 0; // 선형 스캔 진단용 카운터
  std::vector<Trade> log;
  bool record = false;

  FastBook() : bidLv(NLVL), askLv(NLVL) {
    pool.emplace_back(); // 센티넬
    id2slot.reserve(1 << 20);
    id2slot.push_back(0);
  }

  void add_trade(int price, int qty, uint64_t taker, uint64_t maker) {
    trades++; traded_qty += (uint64_t)qty;
    thash = mix64(thash, (uint64_t)(uint32_t)price);
    thash = mix64(thash, (uint64_t)(uint32_t)qty);
    thash = mix64(thash, taker);
    thash = mix64(thash, maker);
    if (record) log.push_back({price, qty, taker, maker});
  }

  void ensure_id(uint64_t id) {
    if (id >= id2slot.size()) id2slot.resize(id + 1024, 0);
  }
  uint32_t alloc_slot() {
    if (!freelist.empty()) { uint32_t s = freelist.back(); freelist.pop_back(); return s; }
    pool.push_back(FOrder{});
    return (uint32_t)pool.size() - 1;
  }
  void free_slot(uint32_t s) { pool[s] = FOrder{}; freelist.push_back(s); }

  void level_push(Level &lv, uint32_t s) {
    pool[s].prev = lv.tail; pool[s].next = 0;
    if (lv.tail) pool[lv.tail].next = s; else lv.head = s;
    lv.tail = s;
    lv.total += pool[s].qty;
  }
  void level_pop_head(Level &lv) { // 연결만 끊음 (total은 호출자가 이미 차감)
    uint32_t s = lv.head;
    lv.head = pool[s].next;
    if (lv.head) pool[lv.head].prev = 0; else lv.tail = 0;
  }
  void level_remove(Level &lv, uint32_t s) { // 취소: 남은 qty만큼 total 차감
    uint32_t pr = pool[s].prev, nx = pool[s].next;
    if (pr) pool[pr].next = nx; else lv.head = nx;
    if (nx) pool[nx].prev = pr; else lv.tail = pr;
    lv.total -= pool[s].qty;
  }

  int scan_up(int from) const { // 다음 비어 있지 않은 ask 레벨
    scan_calls++;
    for (int p = from; p <= MAXP; ++p) { scan_steps++; if (askLv[p - MINP].head) return p; }
    return 0;
  }
  int scan_down(int from) const { // 다음 비어 있지 않은 bid 레벨
    scan_calls++;
    for (int p = from; p >= MINP; --p) { scan_steps++; if (bidLv[p - MINP].head) return p; }
    return 0;
  }

  void rest_buy(int price, int qty, uint64_t id) { // 잔량을 bid 레벨에 얹음
    ensure_id(id);
    uint32_t s = alloc_slot();
    pool[s].id = (uint32_t)id; pool[s].price = price; pool[s].qty = qty;
    pool[s].side = 0; pool[s].next = pool[s].prev = 0;
    level_push(bidLv[price - MINP], s);
    id2slot[id] = s;
    resting_n++;
    if (bestBid == 0 || price > bestBid) bestBid = price;
  }
  void rest_sell(int price, int qty, uint64_t id) {
    ensure_id(id);
    uint32_t s = alloc_slot();
    pool[s].id = (uint32_t)id; pool[s].price = price; pool[s].qty = qty;
    pool[s].side = 1; pool[s].next = pool[s].prev = 0;
    level_push(askLv[price - MINP], s);
    id2slot[id] = s;
    resting_n++;
    if (bestAsk == 0 || price < bestAsk) bestAsk = price;
  }

  void buy_limit(int price, int qty, uint64_t id) {
    while (qty > 0 && bestAsk != 0 && bestAsk <= price) {
      Level &lv = askLv[bestAsk - MINP];
      uint32_t s = lv.head;
      FOrder &m = pool[s];
      int t = std::min(qty, m.qty);
      add_trade(bestAsk, t, id, m.id);
      qty -= t; m.qty -= t; lv.total -= t;
      if (m.qty == 0) {
        uint64_t mid = m.id;
        level_pop_head(lv);
        id2slot[mid] = 0;
        resting_n--;
        free_slot(s);
      }
      if (lv.head == 0) bestAsk = scan_up(bestAsk + 1);
    }
    if (qty > 0) rest_buy(price, qty, id);
  }

  void sell_limit(int price, int qty, uint64_t id) {
    while (qty > 0 && bestBid != 0 && bestBid >= price) {
      Level &lv = bidLv[bestBid - MINP];
      uint32_t s = lv.head;
      FOrder &m = pool[s];
      int t = std::min(qty, m.qty);
      add_trade(bestBid, t, id, m.id);
      qty -= t; m.qty -= t; lv.total -= t;
      if (m.qty == 0) {
        uint64_t mid = m.id;
        level_pop_head(lv);
        id2slot[mid] = 0;
        resting_n--;
        free_slot(s);
      }
      if (lv.head == 0) bestBid = scan_down(bestBid - 1);
    }
    if (qty > 0) rest_sell(price, qty, id);
  }

  void buy_market(int qty, uint64_t id) {
    while (qty > 0 && bestAsk != 0) {
      Level &lv = askLv[bestAsk - MINP];
      uint32_t s = lv.head;
      FOrder &m = pool[s];
      int t = std::min(qty, m.qty);
      add_trade(bestAsk, t, id, m.id);
      qty -= t; m.qty -= t; lv.total -= t;
      if (m.qty == 0) {
        uint64_t mid = m.id;
        level_pop_head(lv);
        id2slot[mid] = 0;
        resting_n--;
        free_slot(s);
      }
      if (lv.head == 0) bestAsk = scan_up(bestAsk + 1);
    }
  }

  void sell_market(int qty, uint64_t id) {
    while (qty > 0 && bestBid != 0) {
      Level &lv = bidLv[bestBid - MINP];
      uint32_t s = lv.head;
      FOrder &m = pool[s];
      int t = std::min(qty, m.qty);
      add_trade(bestBid, t, id, m.id);
      qty -= t; m.qty -= t; lv.total -= t;
      if (m.qty == 0) {
        uint64_t mid = m.id;
        level_pop_head(lv);
        id2slot[mid] = 0;
        resting_n--;
        free_slot(s);
      }
      if (lv.head == 0) bestBid = scan_down(bestBid - 1);
    }
  }

  bool cancel(uint64_t id) {
    if (id >= id2slot.size()) return false;
    uint32_t s = id2slot[id];
    if (s == 0) return false;
    int price = pool[s].price;
    int side = pool[s].side;
    Level &lv = (side == 0) ? bidLv[price - MINP] : askLv[price - MINP];
    level_remove(lv, s);
    id2slot[id] = 0;
    resting_n--;
    free_slot(s);
    if (lv.head == 0) {
      if (side == 0 && price == bestBid) bestBid = scan_down(price - 1);
      if (side == 1 && price == bestAsk) bestAsk = scan_up(price + 1);
    }
    return true;
  }

  void apply(const Op &op) {
    switch (op.type) {
      case OpType::Limit:
        if (op.side == 0) buy_limit(op.price, op.qty, op.id);
        else sell_limit(op.price, op.qty, op.id);
        break;
      case OpType::Market:
        if (op.side == 0) buy_market(op.qty, op.id);
        else sell_market(op.qty, op.id);
        break;
      case OpType::Cancel: cancel(op.id); break;
    }
  }

  uint64_t book_hash() const {
    uint64_t h = 1469598103934665603ULL;
    for (int p = MAXP; p >= MINP; --p) {
      const Level &lv = bidLv[p - MINP];
      for (uint32_t s = lv.head; s != 0; s = pool[s].next) {
        h = mix64(h, (uint64_t)p); h = mix64(h, (uint64_t)pool[s].qty); h = mix64(h, (uint64_t)pool[s].id);
      }
    }
    for (int p = MINP; p <= MAXP; ++p) {
      const Level &lv = askLv[p - MINP];
      for (uint32_t s = lv.head; s != 0; s = pool[s].next) {
        h = mix64(h, (uint64_t)p); h = mix64(h, (uint64_t)pool[s].qty); h = mix64(h, (uint64_t)pool[s].id);
      }
    }
    return h;
  }
  uint64_t resting() const { return resting_n; }
};

// =====================================================================
// 벤치마크 러너
// =====================================================================
static double calibrate_tsc_ghz() {
  auto w0 = std::chrono::steady_clock::now();
  uint64_t t0 = __rdtsc();
  usleep(200000);
  uint64_t t1 = __rdtsc();
  auto w1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(w1 - w0).count();
  return (double)(t1 - t0) / sec / 1e9;
}

struct Stats {
  double ns_per_op;
  double ops_per_sec;
  uint64_t trades, traded_qty, thash, bhash, resting;
  uint64_t scan_steps, scan_calls;
};

template <typename Book>
Stats bench(Book &b, uint64_t seed, int n, int cancel_pct, int market_pct, int spread) {
  Gen g(seed, cancel_pct, market_pct, spread);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; i++) { Op op = g.next_op(); b.apply(op); }
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  return {sec * 1e9 / n, n / sec, b.trades, b.traded_qty, b.thash, b.book_hash(), b.resting(),
          b.scan_steps, b.scan_calls};
}

static double median3(double a, double b, double c) {
  double v[3] = {a, b, c};
  std::sort(v, v + 3);
  return v[1];
}

// 주문 1개당 지연 분포 (생 rdtsc, W13 실측 오버헤드 약 20ns 포함)
template <typename Book>
std::vector<uint64_t> latency_run(Book &b, uint64_t seed, int n,
                                  int cancel_pct, int market_pct, int spread,
                                  double tsc_ghz) {
  Gen g(seed, cancel_pct, market_pct, spread);
  std::vector<uint64_t> lat;
  lat.reserve(n);
  for (int i = 0; i < n; i++) {
    Op op = g.next_op();
    uint64_t s = __rdtsc();
    b.apply(op);
    uint64_t e = __rdtsc();
    lat.push_back((uint64_t)((e - s) / tsc_ghz));
  }
  return lat;
}

static void print_pct(const char *name, std::vector<uint64_t> v) {
  std::sort(v.begin(), v.end());
  auto at = [&](double q) { return v[(size_t)(q * (v.size() - 1))]; };
  printf("  %-8s n=%zu  p50=%4llu  p90=%4llu  p99=%4llu  p99.9=%5llu  max=%6llu ns\n",
         name, v.size(),
         (unsigned long long)at(0.50), (unsigned long long)at(0.90),
         (unsigned long long)at(0.99), (unsigned long long)at(0.999),
         (unsigned long long)v.back());
}

// =====================================================================
// Part C: 결정적 시나리오 (price-time priority 검증)
//  기대 체결:
//   sell 7@100001 -> 5@100001 (taker 3, maker 2: 더 좋은 가격 100001이 100000보다 먼저)
//   sell 3@100000 -> 3@100000 (taker 4, maker 1)
//   buy  4@100001 -> 2@100001 (taker 5, maker 3: 남은 ask 2개)
//   mkt sell 5    -> 2@100001 (taker 6, maker 5)
//   sell 5@100002 -> 3@100002 (taker 9, maker 7: 같은 가격에서는 먼저 온 7이 8보다 먼저)
//                   -> 2@100002 (taker 9, maker 8)
//  최종 북: bid 1@99999 (id 10) 하나만 남음
// =====================================================================
static bool run_scenario() {
  std::vector<Op> scen = {
      {OpType::Limit, 0, 100000, 10, 1},
      {OpType::Limit, 0, 100001, 5, 2},
      {OpType::Limit, 1, 100001, 7, 3},
      {OpType::Limit, 1, 100000, 3, 4},
      {OpType::Limit, 0, 100001, 4, 5},
      {OpType::Cancel, 0, 0, 0, 1},
      {OpType::Market, 1, 0, 5, 6},
      {OpType::Limit, 0, 100002, 3, 7},
      {OpType::Limit, 0, 100002, 4, 8},
      {OpType::Limit, 1, 100002, 5, 9},
      {OpType::Cancel, 0, 0, 0, 8},
      {OpType::Limit, 0, 99999, 1, 10},
  };
  std::vector<Trade> expect = {
      {100001, 5, 3, 2}, {100000, 3, 4, 1}, {100001, 2, 5, 3},
      {100001, 2, 6, 5}, {100002, 3, 9, 7}, {100002, 2, 9, 8},
  };
  auto check = [&](const char *name, auto &book) {
    book.record = true;
    for (const Op &op : scen) book.apply(op);
    book.record = false;
    bool ok = book.log.size() == expect.size();
    if (ok)
      for (size_t i = 0; i < expect.size(); i++)
        if (book.log[i].price != expect[i].price || book.log[i].qty != expect[i].qty ||
            book.log[i].taker != expect[i].taker || book.log[i].maker != expect[i].maker)
          ok = false;
    printf("  %-8s trades=%zu (expect %zu)  resting=%llu  %s\n", name, book.log.size(),
           expect.size(), (unsigned long long)book.resting(), ok ? "PASS" : "FAIL");
    if (!ok)
      for (size_t i = 0; i < book.log.size(); i++)
        printf("    got trade %zu: %d x %d taker=%llu maker=%llu\n", i, book.log[i].price,
               book.log[i].qty, (unsigned long long)book.log[i].taker,
               (unsigned long long)book.log[i].maker);
    return ok;
  };
  NaiveBook nb;
  FastBook fb;
  bool ok1 = check("Naive", nb);
  bool ok2 = check("Fast", fb);
  bool hash_ok = nb.book_hash() == fb.book_hash();
  printf("  final book hash equal: %s\n", hash_ok ? "YES" : "NO");
  return ok1 && ok2 && hash_ok;
}

int main() {
  pin_cpu0();
  setvbuf(stdout, nullptr, _IONBF, 0); // 측정 도중 죽어도 출력이 남도록 무버퍼
  double tsc_ghz = calibrate_tsc_ghz();
  printf("TSC freq: %.4f GHz (calibrated, 200ms sleep)\n\n", tsc_ghz);

  printf("=== Part C: 결정적 시나리오 (price-time priority) ===\n");
  bool scen_ok = run_scenario();
  printf("  scenario overall: %s\n\n", scen_ok ? "PASS" : "FAIL");

  printf("=== Part A: 처리량 (100만 주문, 지정가 60%% / 시장가 20%% / 취소 20%%, 스프레드 +-1000틱) ===\n");
  {
    double n_ns[3], f_ns[3];
    Stats ns, fs;
    for (int r = 0; r < 3; r++) {
      NaiveBook nb; ns = bench(nb, 12345, 1000000, 20, 20, 1000); n_ns[r] = ns.ns_per_op;
      FastBook fb;  fs = bench(fb, 12345, 1000000, 20, 20, 1000); f_ns[r] = fs.ns_per_op;
    }
    printf("  Naive: %.1f ns/op (%.2f Mops/s)  reps %.1f/%.1f/%.1f\n",
           median3(n_ns[0], n_ns[1], n_ns[2]), 1000.0 / median3(n_ns[0], n_ns[1], n_ns[2]),
           n_ns[0], n_ns[1], n_ns[2]);
    printf("  Fast : %.1f ns/op (%.2f Mops/s)  reps %.1f/%.1f/%.1f\n",
           median3(f_ns[0], f_ns[1], f_ns[2]), 1000.0 / median3(f_ns[0], f_ns[1], f_ns[2]),
           f_ns[0], f_ns[1], f_ns[2]);
    printf("  speedup: %.2fx\n", median3(n_ns[0], n_ns[1], n_ns[2]) / median3(f_ns[0], f_ns[1], f_ns[2]));
    printf("  trades: naive=%llu fast=%llu  traded_qty: naive=%llu fast=%llu\n",
           (unsigned long long)ns.trades, (unsigned long long)fs.trades,
           (unsigned long long)ns.traded_qty, (unsigned long long)fs.traded_qty);
    printf("  trade hash equal: %s   book hash equal: %s   resting: naive=%llu fast=%llu\n",
           ns.thash == fs.thash ? "YES" : "NO", ns.bhash == fs.bhash ? "YES" : "NO",
           (unsigned long long)ns.resting, (unsigned long long)fs.resting);
    printf("  Fast scan: %llu calls, %llu steps (%.1f steps/op, %.1f steps/call)\n",
           (unsigned long long)fs.scan_calls, (unsigned long long)fs.scan_steps,
           (double)fs.scan_steps / 1000000.0,
           fs.scan_calls ? (double)fs.scan_steps / fs.scan_calls : 0.0);
  }
  printf("\n");

  printf("=== Probe: 생성기 단독 비용 (북 적용 없음, 100만 주문) ===\n");
  {
    Gen g(12345, 20, 20, 1000);
    auto t0 = std::chrono::steady_clock::now();
    uint64_t sink = 0;
    for (int i = 0; i < 1000000; i++) { Op op = g.next_op(); sink += (uint64_t)op.price + op.qty + op.id; }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    printf("  gen only: %.1f ns/op (sink=%llu, 컴파일러 제거 방지용)\n", sec * 1e9 / 1000000,
           (unsigned long long)sink);
  }
  printf("\n");

  printf("=== Part B: 주문 1개당 지연 분포 (20만 주문, 생 rdtsc, 오버헤드 ~20ns 포함) ===\n");
  {
    NaiveBook nb;
    print_pct("Naive", latency_run(nb, 777, 200000, 20, 20, 1000, tsc_ghz));
    FastBook fb;
    print_pct("Fast", latency_run(fb, 777, 200000, 20, 20, 1000, tsc_ghz));
  }
  printf("\n");

  printf("=== Part D1: 취소 과다 워크로드 (지정가 40%% / 시장가 10%% / 취소 50%%, 100만 주문) ===\n");
  {
    double n_ns[3], f_ns[3];
    Stats ns, fs;
    for (int r = 0; r < 3; r++) {
      NaiveBook nb; ns = bench(nb, 12345, 1000000, 50, 10, 1000); n_ns[r] = ns.ns_per_op;
      FastBook fb;  fs = bench(fb, 12345, 1000000, 50, 10, 1000); f_ns[r] = fs.ns_per_op;
    }
    printf("  Naive: %.1f ns/op  reps %.1f/%.1f/%.1f\n", median3(n_ns[0], n_ns[1], n_ns[2]),
           n_ns[0], n_ns[1], n_ns[2]);
    printf("  Fast : %.1f ns/op  reps %.1f/%.1f/%.1f\n", median3(f_ns[0], f_ns[1], f_ns[2]),
           f_ns[0], f_ns[1], f_ns[2]);
    printf("  speedup: %.2fx\n", median3(n_ns[0], n_ns[1], n_ns[2]) / median3(f_ns[0], f_ns[1], f_ns[2]));
    printf("  trade hash equal: %s   book hash equal: %s   resting: naive=%llu fast=%llu\n",
           ns.thash == fs.thash ? "YES" : "NO", ns.bhash == fs.bhash ? "YES" : "NO",
           (unsigned long long)ns.resting, (unsigned long long)fs.resting);
    printf("  Fast scan: %llu calls, %llu steps (%.1f steps/op, %.1f steps/call)\n",
           (unsigned long long)fs.scan_calls, (unsigned long long)fs.scan_steps,
           (double)fs.scan_steps / 1000000.0,
           fs.scan_calls ? (double)fs.scan_steps / fs.scan_calls : 0.0);
  }
  printf("\n");

  printf("=== Part D2: 가격 분산 워크로드 (스프레드 +-10000틱, 20만 주문) ===\n");
  {
    double n_ns[3], f_ns[3];
    Stats ns, fs;
    for (int r = 0; r < 3; r++) {
      NaiveBook nb; ns = bench(nb, 12345, 200000, 20, 20, 10000); n_ns[r] = ns.ns_per_op;
      FastBook fb;  fs = bench(fb, 12345, 200000, 20, 20, 10000); f_ns[r] = fs.ns_per_op;
    }
    printf("  Naive: %.1f ns/op  reps %.1f/%.1f/%.1f\n", median3(n_ns[0], n_ns[1], n_ns[2]),
           n_ns[0], n_ns[1], n_ns[2]);
    printf("  Fast : %.1f ns/op  reps %.1f/%.1f/%.1f\n", median3(f_ns[0], f_ns[1], f_ns[2]),
           f_ns[0], f_ns[1], f_ns[2]);
    printf("  speedup: %.2fx\n", median3(n_ns[0], n_ns[1], n_ns[2]) / median3(f_ns[0], f_ns[1], f_ns[2]));
    printf("  trade hash equal: %s   book hash equal: %s   resting: naive=%llu fast=%llu\n",
           ns.thash == fs.thash ? "YES" : "NO", ns.bhash == fs.bhash ? "YES" : "NO",
           (unsigned long long)ns.resting, (unsigned long long)fs.resting);
    printf("  Fast scan: %llu calls, %llu steps (%.1f steps/op, %.1f steps/call)\n",
           (unsigned long long)fs.scan_calls, (unsigned long long)fs.scan_steps,
           (double)fs.scan_steps / 200000.0,
           fs.scan_calls ? (double)fs.scan_steps / fs.scan_calls : 0.0);
  }
  return 0;
}
