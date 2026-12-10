# Modern C++17 Low-Latency Study

빅테크/퀀트 개발자 채용 대비 실전 스킬 구축을 위한 데일리 스터디 기록. 2026-10-17 시작, 매일 08:00 KST 1주제.

형식: 각 주차마다 설명 마크다운 1개 + 실행 가능한 C++17 코드 1개. 모든 벤치마크 수치는 직접 컴파일·실행한 실측값이다 (`g++ -O2 -march=native -std=c++17`).

## 빌드

```bash
g++ -O2 -march=native -std=c++17 -pthread weekNN/*.cpp -o /tmp/weekNN
```

## 목차

- [Week 1. 캐시 지역성: False Sharing과 AoS vs SoA](week01/week01-cache-locality.md)
- [Week 2. 소프트웨어 프리페칭: `__builtin_prefetch`와 루프 타일링](week02/week02-software-prefetching.md)
- [Week 3. CPU Affinity & 스레드 피닝: 스레드를 어느 코어에 올릴 것인가](week03/week03-cpu-affinity.md)
- [Week 4. 커스텀 메모리 할당자: 풀(pool)과 아레나(arena)](week04/week04-custom-allocator.md)
- [Week 5. Lock-free I: atomics와 메모리 오더](week05/week05-lockfree-atomics.md)
- [Week 6. Lock-free ②: MPMC 큐 — 여러 생산자, 여러 소비자를 한 번에](week06/week06-mpmc-queue.md)
- [Week 7. 분기 예측 & 브랜치리스 코드 — 분기가 살아남을 때만 비싸다](week07/week07-branch-prediction.md)
- [Week 8. SIMD 입문 — 한 번의 명령으로 8개·16개를 한꺼번에](week08/week08-simd-intro.md)
- [Week 9. 리눅스 소켓 프로그래밍 & epoll — 스레드 32개보다 epoll 하나가 느렸던 날](week09/week09-sockets-epoll.md)
- [Week 10. TCP 내부 동작 — 수신 버퍼 8KiB가 스트리밍을 2만 배 무너뜨린 날](week10/week10-tcp-internals.md)
- [Week 11. io_uring — 시스템 콜을 배치로 묶는다는 것, 그리고 이 VM에서 막힌 링](week11/week11-io-uring.md)
- [Week 12. 커널 바이패스 — DPDK / Onload / AF_XDP, 그리고 이 VM에서 막힌 문](week12/week12-kernel-bypass.md)
- [Week 13. 지연 측정 심화 — RDTSC, 히스토그램, 테일 레이턴시](week13/week13-latency-measurement.md)
- [Week 14. 오더북·매칭 엔진 미니 프로젝트 — price-time priority](week14/week14-orderbook.md)
- [Week 15. Huge page / TLB — 페이지 크기가 지연을 가른다](week15/week15-huge-pages-tlb.md)
- [Week 16. NUMA — 메모리는 어디에 있는가](week16/week16-numa.md)
- [Week 17. Cache-oblivious 레이아웃 — 캐시 크기를 몰라도 빠르게](week17/week17-cache-oblivious.md)
- [Week 18. 마켓데이터 파이프라인 — 틱이 전략에 닿기까지의 모든 ns](week18/week18-market-data-pipeline.md)
- [Week 19. 주문 라우팅 / 리스크 체크 파이프라인 — 신호가 거래소로 가기 전](week19/week19-order-routing-risk.md)
- [Week 20. 멀티 컨슈머 팬아웃 — 하나의 이벤트를 세 명이 동시에 읽을 때](week20/week20-multi-consumer-fanout.md)
- [Week 21. 커널 타임스탬프 — 패킷이 커널을 지난 시각을 재는 법 (SO_TIMESTAMPING)](week21/week21-timestamping.md)
- [Week 22. 배치 드레인 심화 — 메시지마다 받을 것인가, 한 번에 쓸어 담을 것인가](week22/week22-batch-drain.md)
- [Week 23. 실시간 스트림에서 epoll 배치 재측정 — 열린 루프에서는 `epoll_wait`이 언제 병목이 되는가](week23/week23-openloop-epoll.md)
- [Week 24. 슬립 페이싱으로 송신 스핀을 없애면 수신 CPU가 떨어지는가 — W23 §4 가설의 답](week24/week24-sleep-pacing.md)
- [Week 25. 멀티 커넥션 팬인에서 epoll 드레인은 다시 벌어지는가 — W24 과제 3의 답](week25/week25-multi-conn-fanin.md)
- [Week 26. 연결당 속도를 고정하면 epoll 드레인은 다시 벌어지는가 — W25 과제 1의 답](week26/week26-per-conn-rate.md)
- [Week 27. sendmmsg 천장 재측정 — W26 과제 1의 답](week27/week27-sendmmsg-ceiling.md)
- [Week 28. 수신 busy-polling으로 p50 하한 재기 — W27 과제 1의 답](week28/week28-busypoll-floor.md)
- [Week 29. 적응형 스핀 수신 — W28 과제 1의 답](week29/week29-adaptive-spin.md)
- [Week 30. 버스트 도착 하이브리드 재측정 — W29 과제 1의 답](week30/week30-burst-hybrid.md)
- [Week 31. 연결 2개 하이브리드 이득 소멸 분리 실험 — W30 과제 1의 답](week31/week31-conn2-offset.md)
- [Week 32. EWMA 적응형 스핀 예산 — W29 과제 2 / W30 과제 2 / W31 과제 1의 답](week32/week32-ewma-adaptive-budget.md)
- [Week 33. 분위수(p90/p95) 기반 적응형 스핀 예산 — W32 과제 1의 답](week33/week33-quantile-budget.md)
- [Week 34. 유휴 간격 제외 분위수 — W33 과제 1의 답](week34/week34-idle-excluded-quantile.md)
- [Week 35. 임계값 기반 제외 — W34 과제 1의 답](week35/week35-threshold-exclusion.md)
- [W36 강제 붕괴-회복 실험 — 적응형 스핀 예산은 스스로 치유되는가](week36/week36-collapse-recovery.md)
- [W37 연결당 분위수 (per-connection quantile) — 느린 연결이 빠른 연결의 예산을 오염시키는가](week37/week37-per-conn-quantile.md)
- [Week 38. 고정 임계값(T50) 연결별 윈도우 — W37 과제 1의 답](week38/week38-fixed-threshold-per-conn.md)
- [Week 39. 혼합 예산 상승 분리 실험 — W38 과제 1의 답](week39/week39-drain-vs-boundary.md)
- [Week 40. 꼬리 절단 포아송으로 스핀 유지 가설 직접 반증 — W39 과제 1의 답](week40/week40-trunc-poisson.md)
- [Week 41. 같은 속도 절단으로 속도 교란 제거 — W40 과제 1의 답](week41/week41-same-rate-trunc.md)
- [Week 42. c0 예산 절벽 직접 검증 — W41 과제 1의 답](week42/week42-c0-budget-cliff.md)
- [Week 43. 히스테리시스 — 플로어를 꺼도 예산은 100us 클램프에 머무는가 — W42 과제 1의 답](week43/week43-hysteresis.md)
- [Week 44. 전환 직전 창 f 하락 분리 실험 — 송신 lag 지터 vs 수신단 스로틀 — W43 과제 1의 답](week44/week44-fdip-separation.md)
- [Week 45. 구제(relief) 실험 — 총 CPU를 쿼터 아래로 낮추면 lag 폭발과 창 4 하락이 사라지는가 (W44 과제 1의 답)](week45/week45-relief.md)
- [Week 46. T50 임계값 100us 재측정 — R37.5 키퍼 부트스트랩 검증 (W45 과제 1의 답)](week46/week46-threshold100.md)
- [Week 47. 임계값 상한 min(max(3q,100us),150us) 재측정 — T100MAX 밸브 사망의 직접 검증 (W46 과제 1의 답)](week47/week47-threshold-cap.md)
- [Week 48. 얼어붙은 상태에 스톨 주입 — 준안정성 직접 검증 (W47 과제 1의 답)](week48/week48-stall-injection.md)
- [Week 49. 지속적 수신단 기아 주입 — 얼어붙은 상태는 무너지지 않는다 (W48 과제 1의 답)](week49/week49-sustained-starvation.md)
