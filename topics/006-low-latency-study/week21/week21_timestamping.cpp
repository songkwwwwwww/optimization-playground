// week21_timestamping.cpp — W21. 커널 타임스탬프 (SO_TIMESTAMPING)
// TCP loopback: RX/TX 소프트웨어 타임스탬프 분해, 오버헤드, 배치 드레인.
// 빌드: g++ -O2 -march=native -std=c++17 -pthread week21_timestamping.cpp -o week21_timestamping
// 실행: ./week21_timestamping   (전체 약 10~20초, 2회 실행해 재현 확인)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <linux/errqueue.h>
#include <linux/net_tstamp.h>
#include <linux/sockios.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <numeric>
#include <pthread.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

static long long now_ns(clockid_t c) {
  struct timespec ts;
  clock_gettime(c, &ts);
  return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static long long ts_to_ns(const struct timespec &t) {
  return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void pin(int cpu) {
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpu, &s);
  pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

struct Stats {
  long long median = 0, p99 = 0, p999 = 0, mn = 0, mx = 0;
  double mean = 0;
  size_t n = 0;
};
static Stats stats_of(std::vector<long long> v) {
  Stats st;
  st.n = v.size();
  if (v.empty()) return st;
  std::sort(v.begin(), v.end());
  auto pct = [&](double p) {
    return v[(size_t)std::min<double>(v.size() - 1, p * (v.size() - 1))];
  };
  st.median = pct(0.50);
  st.p99 = pct(0.99);
  st.p999 = pct(0.999);
  st.mn = v.front();
  st.mx = v.back();
  st.mean = std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size();
  return st;
}
static void print_stats(const char *label, const Stats &s, const char *unit = "ns") {
  printf("    %-28s n=%zu median=%lld p99=%lld p99.9=%lld min=%lld max=%lld mean=%.1f %s\n",
         label, s.n, s.median, s.p99, s.p999, s.mn, s.mx, s.mean, unit);
}

static const int kMsg = 64;  // 고정 메시지 크기 (바이트)

// 64바이트 메시지: seq + 타임스탬프 2개 + 패딩
struct Msg {
  uint64_t seq;
  uint64_t t0;  // 송신자 시각 (CLOCK_REALTIME ns) 또는 서버 RX 커널 타임스탬프
  uint64_t t1;  // 서버 유저 수신 시각
  uint64_t pad[5];
};
static_assert(sizeof(Msg) == 64, "Msg must be 64 bytes");

// recvmsg로 정확히 64바이트를 읽고 SCM_TIMESTAMPING ts[0]을 꺼낸다.
// cmsg가 없으면 has_ts=false. MSG_WAITALL로 64바이트를 한 번에 받는다.
static bool recv_msg_ts(int fd, Msg *m, long long *rx_sw, bool *has_ts) {
  char cbuf[256];
  struct msghdr msg{};
  struct iovec iov{m, sizeof(Msg)};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = cbuf;
  msg.msg_controllen = sizeof(cbuf);
  ssize_t n = recvmsg(fd, &msg, MSG_WAITALL);
  if (n != (ssize_t)sizeof(Msg)) return false;
  *has_ts = false;
  *rx_sw = 0;
  for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
    if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_TIMESTAMPING &&
        cm->cmsg_len >= CMSG_LEN(sizeof(struct scm_timestamping))) {
      struct scm_timestamping *t = (struct scm_timestamping *)CMSG_DATA(cm);
      *rx_sw = ts_to_ns(t->ts[0]);
      *has_ts = true;
    }
  }
  return true;
}

static bool set_ts(int fd, int flags) {
  return setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPING, &flags, sizeof(flags)) == 0;
}
static void set_timeouts(int fd, int sec) {
  struct timeval tv{sec, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
static void set_nodelay(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

// 연결된 TCP 루프백 쌍을 만든다. 서버 소켓(accept 결과)과 클라이언트 소켓 반환.
// 포트 0(ephemeral) + getsockname 사용 — W9의 고아 포트 교훈.
static bool make_pair(int *srv_out, int *cli_out) {
  int l = socket(AF_INET, SOCK_STREAM, 0);
  if (l < 0) return false;
  int one = 1;
  setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  struct sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin_port = 0;
  if (bind(l, (struct sockaddr *)&a, sizeof(a)) != 0) return false;
  if (listen(l, 4) != 0) return false;
  socklen_t alen = sizeof(a);
  if (getsockname(l, (struct sockaddr *)&a, &alen) != 0) return false;
  int c = socket(AF_INET, SOCK_STREAM, 0);
  if (c < 0) return false;
  if (connect(c, (struct sockaddr *)&a, sizeof(a)) != 0) return false;
  int s = accept(l, nullptr, nullptr);
  if (s < 0) return false;
  close(l);
  set_nodelay(c);
  set_nodelay(s);
  set_timeouts(c, 10);
  set_timeouts(s, 10);
  *srv_out = s;
  *cli_out = c;
  return true;
}

// ---------------- Part A: 환경 프로브 ----------------
static void part_a() {
  printf("== Part A. 환경 프로브 ==\n");
  printf("  /dev/ptp0: %s\n", access("/dev/ptp0", F_OK) == 0 ? "존재" : "없음");
  printf("  /dev/ptp*: ");
  fflush(stdout);
  int rc = system("ls /dev/ptp* 2>/dev/null | tr '\\n' ' '; echo");
  (void)rc;

  // 하드웨어 타임스탬핑 시도 (CAP_NET_ADMIN 필요 예상)
  int s = socket(AF_INET, SOCK_DGRAM, 0);
  struct hwtstamp_config hwc{};
  hwc.tx_type = HWTSTAMP_TX_ON;
  hwc.rx_filter = HWTSTAMP_FILTER_ALL;
  struct ifreq ifr{};
  strcpy(ifr.ifr_name, "lo");
  ifr.ifr_data = (char *)&hwc;
  int r = ioctl(s, SIOCSHWTSTAMP, &ifr);
  printf("  SIOCSHWTSTAMP lo: rc=%d errno=%d (%s)\n", r, errno, strerror(errno));

  // CLOCK_TAI vs CLOCK_REALTIME (윤초 오프셋 37s가 설정돼 있는가)
  std::vector<long long> d;
  for (int i = 0; i < 1000; i++)
    d.push_back(now_ns(CLOCK_TAI) - now_ns(CLOCK_REALTIME));
  Stats st = stats_of(d);
  printf("  CLOCK_TAI - CLOCK_REALTIME (1000회): median=%lld p99=%lld (기대: 윤초 설정 시 +37,000,000,000)\n",
         st.median, st.p99);

  // 이 샌드박스에서 UDP sendto가 막히는지 프로브
  int u = socket(AF_INET, SOCK_DGRAM, 0);
  struct sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin_port = htons(9);
  char b = 0;
  ssize_t n = sendto(u, &b, 1, 0, (struct sockaddr *)&a, sizeof(a));
  int e = errno;
  printf("  UDP sendto loopback: n=%zd errno=%d (%s)\n", n, e, strerror(e));
  close(u);

  // SO_TIMESTAMPING 설정 가능 여부
  int flags = SOF_TIMESTAMPING_TX_SOFTWARE | SOF_TIMESTAMPING_RX_SOFTWARE |
              SOF_TIMESTAMPING_SOFTWARE;
  printf("  SO_TIMESTAMPING 설정: %s\n", set_ts(s, flags) ? "OK" : "실패");
  close(s);
}

// ---------------- Part B: 핑퐁 분해 (타임스탬핑 ON) ----------------
static void part_b() {
  printf("== Part B. 핑퐁 분해 — 커널 타임스탬프 vs 유저 시계 (64B, 3회 × 20,000왕복) ==\n");
  const int kReps = 3, kN = 20000, kWarm = 1000;
  for (int rep = 0; rep < kReps; rep++) {
    int srv, cli;
    if (!make_pair(&srv, &cli)) { printf("  make_pair 실패\n"); return; }
    int flags = SOF_TIMESTAMPING_TX_SOFTWARE | SOF_TIMESTAMPING_RX_SOFTWARE |
                SOF_TIMESTAMPING_SOFTWARE;
    int one = 1;
    set_ts(srv, flags);
    set_ts(cli, flags);
    setsockopt(srv, SOL_SOCKET, SO_TIMESTAMPNS, &one, sizeof(one));
    setsockopt(cli, SOL_SOCKET, SO_TIMESTAMPNS, &one, sizeof(one));

    std::atomic<bool> stop{false};
    std::thread server([&] {
      pin(1);
      Msg m{};
      for (int i = 0; i < kWarm + kN; i++) {
        long long rx_sw = 0;
        bool has_ts = false;
        if (!recv_msg_ts(srv, &m, &rx_sw, &has_ts)) break;
        long long srv_recv = now_ns(CLOCK_REALTIME);
        Msg r{};
        r.seq = m.seq;
        r.t0 = (uint64_t)rx_sw;     // 서버 커널 RX 타임스탬프
        r.t1 = (uint64_t)srv_recv;  // 서버 유저 수신 시각
        if (send(srv, &r, sizeof(r), 0) != (ssize_t)sizeof(r)) break;
      }
      (void)stop;
    });

    pin(0);
    std::vector<long long> d1, d2, rtt;
    d1.reserve(kN); d2.reserve(kN); rtt.reserve(kN);
    long long missing_ts = 0;
    Msg m{}, r{};
    for (int i = 0; i < kWarm + kN; i++) {
      m.seq = (uint64_t)i;
      long long t_send = now_ns(CLOCK_REALTIME);
      m.t0 = (uint64_t)t_send;
      if (send(cli, &m, sizeof(m), 0) != (ssize_t)sizeof(m)) break;
      // 응답은 타임스탬프 없이 읽는다 (클라이언트 RX 타임스탬프는 안 쓴다)
      ssize_t n = recv(cli, &r, sizeof(r), MSG_WAITALL);
      if (n != (ssize_t)sizeof(r)) break;
      long long t_recv = now_ns(CLOCK_REALTIME);
      if (i >= kWarm) {
        long long rx_sw = (long long)r.t0;
        long long srv_recv = (long long)r.t1;
        if (rx_sw == 0) missing_ts++;
        d1.push_back(rx_sw - t_send);      // 커널이 잰 단방향 지연
        d2.push_back(srv_recv - rx_sw);    // 커널 스탬프 → 유저 recv() 사이
        rtt.push_back(t_recv - t_send);    // 유저 왕복
      }
    }
    server.join();
    close(srv); close(cli);
    printf("  rep %d: 타임스탬프 누락 %lld건\n", rep + 1, missing_ts);
    print_stats("d1 커널 단방향 (rx_sw - t_send)", stats_of(d1));
    print_stats("d2 커널→유저 전달 (srv_recv - rx_sw)", stats_of(d2));
    print_stats("RTT 유저 왕복", stats_of(rtt));
  }
}

// ---------------- Part C: 타임스탬핑 ON/OFF 핑퐁 비용 ----------------
static void part_c() {
  printf("== Part C. 타임스탬핑 오버헤드 — 핑퐁 RTT ON vs OFF (3회 × 20,000왕복) ==\n");
  const int kReps = 3, kN = 20000, kWarm = 1000;
  for (int rep = 0; rep < kReps; rep++) {
    for (int mode = 0; mode < 2; mode++) {  // 0=OFF, 1=ON
      int srv, cli;
      if (!make_pair(&srv, &cli)) { printf("  make_pair 실패\n"); return; }
      if (mode == 1) {
        int flags = SOF_TIMESTAMPING_TX_SOFTWARE | SOF_TIMESTAMPING_RX_SOFTWARE |
                    SOF_TIMESTAMPING_SOFTWARE;
        int one = 1;
        set_ts(srv, flags);
        set_ts(cli, flags);
        setsockopt(srv, SOL_SOCKET, SO_TIMESTAMPNS, &one, sizeof(one));
        setsockopt(cli, SOL_SOCKET, SO_TIMESTAMPNS, &one, sizeof(one));
      }
      std::thread server([&] {
        pin(1);
        Msg m{};
        for (int i = 0; i < kWarm + kN; i++) {
          ssize_t n = recv(srv, &m, sizeof(m), MSG_WAITALL);
          if (n != (ssize_t)sizeof(m)) break;
          if (send(srv, &m, sizeof(m), 0) != (ssize_t)sizeof(m)) break;
        }
      });
      pin(0);
      std::vector<long long> rtt;
      rtt.reserve(kN);
      Msg m{}, r{};
      for (int i = 0; i < kWarm + kN; i++) {
        m.seq = (uint64_t)i;
        long long t0 = now_ns(CLOCK_REALTIME);
        if (send(cli, &m, sizeof(m), 0) != (ssize_t)sizeof(m)) break;
        ssize_t n = recv(cli, &r, sizeof(r), MSG_WAITALL);
        if (n != (ssize_t)sizeof(r)) break;
        long long t1 = now_ns(CLOCK_REALTIME);
        if (i >= kWarm) rtt.push_back(t1 - t0);
      }
      server.join();
      close(srv); close(cli);
      char label[64];
      snprintf(label, sizeof(label), "rep %d %s RTT", rep + 1, mode ? "ON " : "OFF");
      print_stats(label, stats_of(rtt));
    }
  }
}

// ---------------- Part D: TX 타임스탬프 (error queue + OPT_ID) ----------------
// 패킷을 하나 보내고 그 TX 스탬프를 바로 error queue에서 읽는다 (순서로 상관관계 확정).
// OPT_ID의 tskey(ee_info)가 몇부터 시작하는지, 페이로드가 tskey와 일치하는지도 기록한다.
static void part_d() {
  printf("== Part D. TX 타임스탬프 — error queue + OPT_ID 상관관계 (10,000패킷) ==\n");
  const int kN = 10000;
  int srv, cli;
  if (!make_pair(&srv, &cli)) { printf("  make_pair 실패\n"); return; }
  int flags = SOF_TIMESTAMPING_TX_SOFTWARE | SOF_TIMESTAMPING_RX_SOFTWARE |
              SOF_TIMESTAMPING_SOFTWARE | SOF_TIMESTAMPING_OPT_ID;
  int one = 1;
  set_ts(cli, flags);
  setsockopt(cli, SOL_SOCKET, SO_TIMESTAMPNS, &one, sizeof(one));
  // 서버는 평범하게 받기만 한다 (타임스탬핑 OFF)
  std::atomic<uint64_t> recv_sum{0};
  std::atomic<int> recv_cnt{0};
  std::thread server([&] {
    pin(1);
    Msg m{};
    uint64_t sum = 0;
    int cnt = 0;
    while (cnt < kN) {
      ssize_t n = recv(srv, &m, sizeof(m), MSG_WAITALL);
      if (n != (ssize_t)sizeof(m)) break;
      sum += m.seq;
      cnt++;
    }
    recv_sum = sum;
    recv_cnt = cnt;
  });

  pin(0);
  std::vector<long long> dtx;
  dtx.reserve(kN);
  long long missing = 0, no_ts = 0, no_id = 0, payload_mismatch = 0;
  long long first_tskey = -1, prev_tskey = -1, tskey_gap = 0;
  Msg m{};
  for (int i = 0; i < kN; i++) {
    m.seq = (uint64_t)i;
    long long t_send = now_ns(CLOCK_REALTIME);
    if (send(cli, &m, sizeof(m), 0) != (ssize_t)sizeof(m)) break;
    // 이 패킷의 TX 스탬프를 error queue에서 기다린다 (최대 5ms 폴링)
    bool got = false;
    long long tx_sw = 0;
    uint32_t tskey = 0;
    bool has_id = false;
    Msg em{};
    for (int attempt = 0; attempt < 5000 && !got; attempt++) {
      char cbuf[256];
      struct msghdr msg{};
      struct iovec iov{&em, sizeof(em)};
      msg.msg_iov = &iov;
      msg.msg_iovlen = 1;
      msg.msg_control = cbuf;
      msg.msg_controllen = sizeof(cbuf);
      em.seq = 0xFFFFFFFFFFFFFFFFULL;  // 0바이트 반환 시 식별용
      ssize_t n = recvmsg(cli, &msg, MSG_ERRQUEUE | MSG_DONTWAIT);
      if (n < 0) {
        if (errno == EAGAIN) { _mm_pause(); continue; }
        break;
      }
      got = true;
      bool has_ts = false;
      for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_TIMESTAMPING &&
            cm->cmsg_len >= CMSG_LEN(sizeof(struct scm_timestamping))) {
          struct scm_timestamping *t = (struct scm_timestamping *)CMSG_DATA(cm);
          tx_sw = ts_to_ns(t->ts[0]);
          has_ts = true;
        } else if (cm->cmsg_level == SOL_IP && cm->cmsg_type == IP_RECVERR) {
          struct sock_extended_err *ee = (struct sock_extended_err *)CMSG_DATA(cm);
          tskey = ee->ee_info;
          has_id = true;
        }
      }
      if (!has_ts) no_ts++;
      if (!has_id) no_id++;
      if (has_id) {
        if (first_tskey < 0) first_tskey = (long long)tskey;
        if (prev_tskey >= 0 && (long long)tskey != prev_tskey + 1) tskey_gap++;
        prev_tskey = (long long)tskey;
      }
      if (n >= (ssize_t)sizeof(uint64_t) && has_id && em.seq != tskey) payload_mismatch++;
      if (has_ts) dtx.push_back(tx_sw - t_send);  // 송신 시점 → 커널 TX 스탬프
    }
    if (!got) missing++;
  }
  server.join();
  close(srv); close(cli);
  uint64_t expect = (uint64_t)kN * (kN - 1) / 2;
  printf("  서버 수신: %d건, 체크섬 %s (기대 %llu)\n", recv_cnt.load(),
         recv_sum.load() == expect ? "OK" : "FAIL", (unsigned long long)expect);
  printf("  TX 스탬프: %zu건 수집, 누락(5ms 내 미도착) %lld, 스탬프 없음 %lld, ID 없음 %lld\n",
         dtx.size(), missing, no_ts, no_id);
  printf("  OPT_ID tskey: 시작=%lld, 마지막=%lld, 간격 어긋남 %lld회 (SYN이 tskey를 먹으면 시작≠0)\n",
         first_tskey, prev_tskey, tskey_gap);
  printf("  error-queue 페이로드 seq≠tskey: %lld건 (TCP error queue 페이로드는 식별용으로 믿을 수 없음)\n",
         payload_mismatch);
  print_stats("TX 스탬프 - 유저 송신 시각", stats_of(dtx));
}

// ---------------- Part E: 수신 배치 드레인 ----------------
// 64KiB 버퍼로 recv/recvmsg 한다: 블라스트된 패킷이 소켓 버퍼에 쌓이면
// 한 번의 호출이 여러 메시지(64B 단위)를 가져온다. 타임스탬핑 ON 모드에서는
// 호출당 커널 타임스탬프가 몇 개인지도 센다 (배치되면 메시지마다 스탬프가 안 온다).
static void part_e() {
  printf("== Part E. 수신 배치 드레인 — 100,000패킷 블라스트 후 64KiB 버퍼 드레인 ==\n");
  const int kN = 100000;
  const int kBufMsgs = 1024;  // 64KiB 버퍼
  for (int mode = 0; mode < 2; mode++) {  // 0=OFF, 1=ON
    int srv, cli;
    if (!make_pair(&srv, &cli)) { printf("  make_pair 실패\n"); return; }
    if (mode == 1) {
      int flags = SOF_TIMESTAMPING_TX_SOFTWARE | SOF_TIMESTAMPING_RX_SOFTWARE |
                  SOF_TIMESTAMPING_SOFTWARE;
      int one = 1;
      set_ts(srv, flags);
      setsockopt(srv, SOL_SOCKET, SO_TIMESTAMPNS, &one, sizeof(one));
    }
    std::atomic<bool> go{false};
    std::atomic<long long> drain_ns{0};
    std::atomic<long long> calls{0};
    std::atomic<long long> ts_calls{0};   // 타임스탬프가 붙은 호출 수
    std::atomic<long long> msgs{0};
    std::atomic<uint64_t> recv_sum{0};
    std::thread server([&] {
      pin(1);
      while (!go.load(std::memory_order_acquire)) _mm_pause();
      std::vector<char> buf(kBufMsgs * sizeof(Msg));
      std::vector<char> carry;  // 64B 경계가 깨진 나머지 바이트
      uint64_t sum = 0;
      long long n_calls = 0, n_ts = 0, n_msgs = 0;
      long long t_first = 0, t_last = 0;
      while (n_msgs < kN) {
        ssize_t n = 0;
        bool has_ts = false;
        if (mode == 1) {
          char cbuf[256];
          struct msghdr msg{};
          struct iovec iov{buf.data(), buf.size()};
          msg.msg_iov = &iov;
          msg.msg_iovlen = 1;
          msg.msg_control = cbuf;
          msg.msg_controllen = sizeof(cbuf);
          n = recvmsg(srv, &msg, 0);
          if (n > 0) {
            for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm))
              if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_TIMESTAMPING) has_ts = true;
          }
        } else {
          n = recv(srv, buf.data(), buf.size(), 0);
        }
        if (n <= 0) break;
        if (t_first == 0) t_first = now_ns(CLOCK_MONOTONIC);
        t_last = now_ns(CLOCK_MONOTONIC);
        n_calls++;
        if (has_ts) n_ts++;
        // carry + 이번 수신분을 합쳐 64B 단위로 자른다
        size_t total = carry.size() + (size_t)n;
        size_t whole = (total / sizeof(Msg)) * sizeof(Msg);
        std::vector<char> all;
        all.reserve(total);
        all.insert(all.end(), carry.begin(), carry.end());
        all.insert(all.end(), buf.begin(), buf.begin() + n);
        for (size_t off = 0; off < whole; off += sizeof(Msg)) {
          Msg *mp = (Msg *)(all.data() + off);
          sum += mp->seq;
          n_msgs++;
        }
        carry.assign(all.begin() + whole, all.end());
        if (n_msgs > kN) break;  // 안전장치 (정확히 kN개만 보냄)
      }
      drain_ns = t_last - t_first;
      calls = n_calls;
      ts_calls = n_ts;
      msgs = n_msgs;
      recv_sum = sum;
    });
    pin(0);
    go.store(true, std::memory_order_release);
    Msg m{};
    long long t0 = now_ns(CLOCK_MONOTONIC);
    for (int i = 0; i < kN; i++) {
      m.seq = (uint64_t)i;
      if (send(cli, &m, sizeof(m), 0) != (ssize_t)sizeof(m)) break;
    }
    long long t1 = now_ns(CLOCK_MONOTONIC);
    server.join();
    close(srv); close(cli);
    uint64_t expect = (uint64_t)kN * (kN - 1) / 2;
    printf("  %s: 송신 %.1f ms (%.0f ns/건) / 드레인 %.1f ms (%.1f ns/건), "
           "호출 %lld회 (%.1f건/호출), 타임스탬프 붙은 호출 %lld/%lld, 체크섬 %s (%lld건)\n",
           mode ? "ON " : "OFF",
           (t1 - t0) / 1e6, (double)(t1 - t0) / kN,
           drain_ns.load() / 1e6, (double)drain_ns.load() / std::max<long long>(1, msgs.load()),
           calls.load(), (double)msgs.load() / (double)std::max<long long>(1, calls.load()),
           ts_calls.load(), calls.load(),
           recv_sum.load() == expect ? "OK" : "FAIL", msgs.load());
  }
}

int main() {
  printf("W21. 커널 타임스탬프 (SO_TIMESTAMPING) — TCP loopback, 4 vCPU VM\n");
  printf("g++ %s, %s %s\n", __VERSION__, __DATE__, __TIME__);
  part_a();
  part_b();
  part_c();
  part_d();
  part_e();
  printf("== 완료 ==\n");
  return 0;
}
