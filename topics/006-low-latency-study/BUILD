load("@rules_cc//cc:defs.bzl", "cc_binary")

# Low-latency study: one standalone benchmark program per week.
# Build a single week: bazel build //topics/006-low-latency-study:week01
# Build all: bazel build //topics/006-low-latency-study/...

cc_binary(
    name = "week01_cache_locality",
    srcs = ["week01/week01_cache_locality.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week02_prefetch",
    srcs = ["week02/week02_prefetch.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week03_affinity",
    srcs = ["week03/week03_affinity.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week04_allocator",
    srcs = ["week04/week04_allocator.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week05_atomics",
    srcs = ["week05/week05_atomics.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week06_mpmc",
    srcs = ["week06/week06_mpmc.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week07_branch_prediction",
    srcs = ["week07/week07_branch_prediction.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week08_simd",
    srcs = ["week08/week08_simd.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week09_epoll",
    srcs = ["week09/week09_epoll.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week10_tcp",
    srcs = ["week10/week10_tcp.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week11_io_uring",
    srcs = ["week11/week11_io_uring.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week12_kernel_bypass",
    srcs = ["week12/week12_kernel_bypass.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week13_latency",
    srcs = ["week13/week13_latency.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week14_orderbook",
    srcs = ["week14/week14_orderbook.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week15_hugepages",
    srcs = ["week15/week15_hugepages.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week16_numa",
    srcs = ["week16/week16_numa.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week17_cache_oblivious",
    srcs = ["week17/week17_cache_oblivious.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week18_market_data",
    srcs = ["week18/week18_market_data.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week19_order_routing",
    srcs = ["week19/week19_order_routing.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week20_fanout",
    srcs = ["week20/week20_fanout.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week21_timestamping",
    srcs = ["week21/week21_timestamping.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week22_batch_drain",
    srcs = ["week22/week22_batch_drain.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week23_openloop_epoll",
    srcs = ["week23/week23_openloop_epoll.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week24_sleep_pacing",
    srcs = ["week24/week24_sleep_pacing.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week25_multi_conn_fanin",
    srcs = ["week25/week25_multi_conn_fanin.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week26_per_conn_rate",
    srcs = ["week26/week26_per_conn_rate.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week27_sendmmsg",
    srcs = ["week27/week27_sendmmsg.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week28_busypoll_floor",
    srcs = ["week28/week28_busypoll_floor.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week29_adaptive_spin",
    srcs = ["week29/week29_adaptive_spin.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week30_burst_hybrid",
    srcs = ["week30/week30_burst_hybrid.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week31_conn2_offset",
    srcs = ["week31/week31_conn2_offset.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week32_ewma_budget",
    srcs = ["week32/week32_ewma_budget.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week33_quantile_budget",
    srcs = ["week33/week33_quantile_budget.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week34_idle_excluded_quantile",
    srcs = ["week34/week34_idle_excluded_quantile.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week35_threshold_exclusion",
    srcs = ["week35/week35_threshold_exclusion.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week36_collapse_recovery",
    srcs = ["week36/week36_collapse_recovery.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week37_per_conn_quantile",
    srcs = ["week37/week37_per_conn_quantile.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week38_t50_per_conn",
    srcs = ["week38/week38_t50_per_conn.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week39_drain_vs_boundary",
    srcs = ["week39/week39_drain_vs_boundary.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week40_trunc_poisson",
    srcs = ["week40/week40_trunc_poisson.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week41_same_rate_trunc",
    srcs = ["week41/week41_same_rate_trunc.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week42_c0_cliff",
    srcs = ["week42/week42_c0_cliff.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week43_hysteresis",
    srcs = ["week43/week43_hysteresis.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week44_fdip_separation",
    srcs = ["week44/week44_fdip_separation.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week45_relief",
    srcs = ["week45/week45_relief.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week46_threshold100",
    srcs = ["week46/week46_threshold100.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week47_threshold_cap",
    srcs = ["week47/week47_threshold_cap.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week48_stall_injection",
    srcs = ["week48/week48_stall_injection.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

cc_binary(
    name = "week49_sustained_starvation",
    srcs = ["week49/week49_sustained_starvation.cpp"],
    copts = ["-O2", "-march=native", "-std=c++17"],
    linkopts = ["-pthread"],
)

