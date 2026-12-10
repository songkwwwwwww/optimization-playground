// Week 7: Branch prediction & branchless code -- when does a branch cost,
// and when does rewriting it away change nothing?
// Compile: g++ -O2 -march=native -std=c++17 week07_branch_prediction.cpp -o week07
// Run:     ./week07
//
// What this file is, and what it is NOT:
//  - It measures four situations where a data-dependent branch either
//    survives compilation or does not, and where removing it either
//    helps enormously or not at all. The point of the week is the
//    distinction, not "branchless is faster" as a slogan.
//  - Part A shows BOTH sides of the compiler question: the plain
//    `if` version shows no sorted/shuffled difference at all (the
//    compiler removed the branch), while the "forced branch" version
//    -- identical except for an asm barrier inside the branch --
//    shows a ~14x gap. The asm barrier is a MEASUREMENT DEVICE, not
//    production code: it stops the compiler from turning the branch
//    into predicated/vectorised code so that the predictor itself
//    can be measured. Real code in which a branch survives looks
//    like Part B, not like Part A-forced.
//  - Part B (filter/compaction) is the realistic case: the branch
//    guards a store through a data-dependent index, which the
//    compiler cannot speculate cheaply. The branchless rewrite
//    stores unconditionally and advances the index conditionally.
//  - Part C (opcode dispatch) replaces an if/else chain with a
//    table lookup: control flow becomes data flow.
//  - Part D (binary search) is the negative control: rewriting the
//    search "branchless" changes nothing, because the loop is a
//    serial dependency chain bounded by load latency, and the
//    compiler did not even emit fully branchless code for the
//    "branchless" source (see the md). Rewriting without checking
//    the assembly and the bottleneck is guesswork.
//  - It does NOT measure branch mispredictions directly: no perf
//    counters are available on this VM (the `perf` tool is absent),
//    so every conclusion is drawn from wall-clock time plus the
//    sorted/shuffled contrast, which isolates predictability from
//    every other variable (same data, same sum, different order).
//
// LIMITS, stated up front:
//  - 2 vCPU cloud VM (AMD EPYC), g++ 13.3, -O2 -march=native.
//    All numbers are this machine + this compiler. The branch
//    predictor, pipeline depth and vectoriser of another CPU or
//    compiler version will move them; the *pattern* (surviving
//    branch + unpredictable data = large cost) is what transfers.
//  - Part A's forced-branch numbers include the asm barrier's own
//    effect (it serialises the accumulator). The sorted and shuffled
//    runs carry the SAME barrier, so the RATIO isolates
//    predictability; the absolute ms are not a "cost of an if".
//  - The branchless filter in Part B performs one store per input
//    element instead of one per qualifying element. It wins here
//    because the store hits L1 and the qualifying rate is 50%.
//    At a 1% qualifying rate the extra stores change the trade-off
//    (see the exercises).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

static double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <typename F>
static double bench_ms(F&& f) {
    auto t0 = std::chrono::steady_clock::now();
    f();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---------------------------------------------------------------------------
// Part A variants. All three compute the same sum: values >= 128.
// ---------------------------------------------------------------------------
static long long sum_plain_if(const std::vector<int>& d) {
    long long sum = 0;
    for (int v : d) {
        if (v >= 128) sum += v;
    }
    return sum;
}

static long long sum_ternary(const std::vector<int>& d) {
    long long sum = 0;
    for (int v : d) {
        sum += (v >= 128) ? v : 0;
    }
    return sum;
}

// Measurement device only: the empty asm statement with a "+r"
// constraint on sum prevents the compiler from converting the
// branch into a predicated/vectorised form, so the branch -- and
// therefore the predictor -- is what gets measured. Do not copy
// this into production code; see Part B for a surviving branch
// that arises naturally.
static long long sum_forced_branch(const std::vector<int>& d) {
    long long sum = 0;
    for (int v : d) {
        if (v >= 128) {
            sum += v;
            asm volatile("" : "+r"(sum));
        }
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Part B: filter / compaction. Branched: store only qualifiers.
// Branchless: always store, advance the write index conditionally.
// The unconditional store writes a value that the next qualifying
// store overwrites, so out[0..j) is identical in both versions.
// ---------------------------------------------------------------------------
static std::pair<long long, long long> filter_branched(
    const std::vector<int>& d, std::vector<int>& out) {
    long long j = 0, sum = 0;
    for (int v : d) {
        if (v >= 128) {
            out[static_cast<std::size_t>(j++)] = v;
            sum += v;
        }
    }
    return {j, sum};
}

static std::pair<long long, long long> filter_branchless(
    const std::vector<int>& d, std::vector<int>& out) {
    long long j = 0, sum = 0;
    for (int v : d) {
        out[static_cast<std::size_t>(j)] = v;
        j += (v >= 128);
        sum += (v >= 128) ? v : 0;
    }
    return {j, sum};
}

// ---------------------------------------------------------------------------
// Part C: 8-way dispatch. Chain: if/else on the opcode.
// Table: the per-opcode multiplier/addend are data, not control flow.
// ---------------------------------------------------------------------------
static long long dispatch_chain(const std::vector<unsigned char>& ops,
                                const std::vector<int>& vals) {
    long long sum = 0;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        int x = vals[i];
        int op = ops[i];
        if (op == 0) sum += x + 1;
        else if (op == 1) sum += x * 2;
        else if (op == 2) sum += x * 3 + 1;
        else if (op == 3) sum += x * 4;
        else if (op == 4) sum += x * 5 + 2;
        else if (op == 5) sum += x * 6;
        else if (op == 6) sum += x * 7 + 3;
        else sum += x * 8;
    }
    return sum;
}

static long long dispatch_table(const std::vector<unsigned char>& ops,
                                const std::vector<int>& vals) {
    static const int kMult[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    static const int kAdd[8] = {1, 0, 1, 0, 2, 0, 3, 0};
    long long sum = 0;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        sum += vals[i] * kMult[ops[i]] + kAdd[ops[i]];
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Part D: binary search over a sorted array of multiples of 3.
// Branchy: early exit on equality, separate lo/hi updates.
// Branchless: half-open interval, no early exit, one conditional
// assignment per step (which the compiler may or may not turn
// into cmov -- check the assembly; see the md).
// ---------------------------------------------------------------------------
static int search_branchy(const std::vector<int>& a, int key) {
    int lo = 0, hi = static_cast<int>(a.size()) - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (a[static_cast<std::size_t>(mid)] == key) return mid;
        if (a[static_cast<std::size_t>(mid)] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static int search_branchless(const std::vector<int>& a, int key) {
    int lo = 0, hi = static_cast<int>(a.size());
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (a[static_cast<std::size_t>(mid)] < key) lo = mid + 1;
        else hi = mid;
    }
    return (lo < static_cast<int>(a.size()) &&
            a[static_cast<std::size_t>(lo)] == key)
               ? lo
               : -1;
}

static void report(const char* label, const std::vector<double>& runs,
                   long long checksum) {
    std::printf("  %-42s median %8.1f ms  (runs:", label,
                median_ms(runs));
    for (double x : runs) std::printf(" %.1f", x);
    std::printf(")  checksum=%lld\n", checksum);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::mt19937 rng(42);

    // ---- Self-checks (before any timing) -------------------------------
    bool ok = true;

    // Part B: both filters must produce the same sequence and sum.
    {
        std::vector<int> small = {0, 127, 128, 255, 129, 1, 200, 127};
        std::vector<int> out1(small.size()), out2(small.size());
        auto p1 = filter_branched(small, out1);
        auto p2 = filter_branchless(small, out2);
        ok = ok && p1 == p2;
        for (long long i = 0; i < p1.first; ++i)
            ok = ok && out1[static_cast<std::size_t>(i)] ==
                             out2[static_cast<std::size_t>(i)];
    }
    // Part C: chain and table must agree on random opcodes.
    {
        std::uniform_int_distribution<int> od(0, 7);
        std::vector<unsigned char> ops(10000);
        std::vector<int> vals(10000);
        for (std::size_t i = 0; i < ops.size(); ++i) {
            ops[i] = static_cast<unsigned char>(od(rng));
            vals[i] = static_cast<int>(i % 997);
        }
        ok = ok && dispatch_chain(ops, vals) == dispatch_table(ops, vals);
    }
    // Part D: exhaustive step-7 agreement over the whole key range.
    std::vector<int> bs_arr(262144);
    std::iota(bs_arr.begin(), bs_arr.end(), 0);
    for (auto& x : bs_arr) x *= 3;
    for (int k = 0; k <= 3 * 262144; k += 7) {
        if (search_branchy(bs_arr, k) != search_branchless(bs_arr, k)) {
            ok = false;
            break;
        }
    }
    std::printf("self-test: %s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;

    // ---- Part A ---------------------------------------------------------
    const int kN = 32000000;
    std::uniform_int_distribution<int> dist(0, 255);
    std::vector<int> data(static_cast<std::size_t>(kN));
    for (auto& x : data) x = dist(rng);
    std::vector<int> sorted = data;
    std::sort(sorted.begin(), sorted.end());

    std::printf("\n== Part A: conditional sum, 32M values, threshold 128 ==\n"
                "  (same data, same sum; only the ORDER differs)\n");
    {
        std::vector<double> ps, pu, ts, fs, fu;
        long long c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0;
        for (int r = 0; r < 3; ++r) {
            ps.push_back(bench_ms([&] { c1 = sum_plain_if(sorted); }));
            pu.push_back(bench_ms([&] { c2 = sum_plain_if(data); }));
            ts.push_back(bench_ms([&] { c3 = sum_ternary(data); }));
            fs.push_back(bench_ms([&] { c4 = sum_forced_branch(sorted); }));
            fu.push_back(bench_ms([&] { c5 = sum_forced_branch(data); }));
        }
        report("plain if, sorted", ps, c1);
        report("plain if, shuffled", pu, c2);
        report("ternary (hand-branchless), shuffled", ts, c3);
        report("forced branch (asm barrier), sorted", fs, c4);
        report("forced branch (asm barrier), shuffled", fu, c5);
        std::printf("  sums equal: %s\n",
                    (c1 == c2 && c2 == c3 && c3 == c4 && c4 == c5) ? "yes"
                                                                    : "NO");
    }

    // ---- Part B ---------------------------------------------------------
    std::printf("\n== Part B: filter/compaction, 32M values, keep >= 128 ==\n");
    {
        std::vector<int> out(static_cast<std::size_t>(kN));
        std::vector<double> bs, bu, ls, lu;
        long long j1 = 0, j2 = 0, j3 = 0, j4 = 0;
        for (int r = 0; r < 3; ++r) {
            bs.push_back(bench_ms(
                [&] { j1 = filter_branched(sorted, out).first; }));
            bu.push_back(bench_ms(
                [&] { j2 = filter_branched(data, out).first; }));
            ls.push_back(bench_ms(
                [&] { j3 = filter_branchless(data, out).first; }));
            lu.push_back(bench_ms(
                [&] { j4 = filter_branchless(sorted, out).first; }));
        }
        report("branched, sorted", bs, j1);
        report("branched, shuffled", bu, j2);
        report("branchless, shuffled", ls, j3);
        report("branchless, sorted", lu, j4);
        std::printf("  kept counts equal: %s\n",
                    (j1 == j2 && j2 == j3 && j3 == j4) ? "yes" : "NO");
    }

    // ---- Part C ---------------------------------------------------------
    const int kK = 16000000;
    std::uniform_int_distribution<int> od(0, 7);
    std::uniform_int_distribution<int> vd(0, 1000);
    std::vector<unsigned char> ops_rand(static_cast<std::size_t>(kK));
    std::vector<unsigned char> ops_runs(static_cast<std::size_t>(kK));
    std::vector<int> vals(static_cast<std::size_t>(kK));
    for (int i = 0; i < kK; ++i) {
        ops_rand[static_cast<std::size_t>(i)] =
            static_cast<unsigned char>(od(rng));
        ops_runs[static_cast<std::size_t>(i)] =
            static_cast<unsigned char>((i / 2000000) % 8);
        vals[static_cast<std::size_t>(i)] = vd(rng);
    }

    std::printf("\n== Part C: 8-way dispatch, 16M operations ==\n");
    {
        std::vector<double> cr, tr, cs, ts;
        long long s1 = 0, s2 = 0, s3 = 0, s4 = 0;
        for (int r = 0; r < 3; ++r) {
            cr.push_back(
                bench_ms([&] { s1 = dispatch_chain(ops_rand, vals); }));
            tr.push_back(
                bench_ms([&] { s2 = dispatch_table(ops_rand, vals); }));
            cs.push_back(
                bench_ms([&] { s3 = dispatch_chain(ops_runs, vals); }));
            ts.push_back(
                bench_ms([&] { s4 = dispatch_table(ops_runs, vals); }));
        }
        report("if/else chain, random opcodes", cr, s1);
        report("table lookup, random opcodes", tr, s2);
        report("if/else chain, long runs of one opcode", cs, s3);
        report("table lookup, long runs of one opcode", ts, s4);
        std::printf("  chain==table on random input: %s; on runs input: %s\n",
                    (s1 == s2) ? "yes" : "NO", (s3 == s4) ? "yes" : "NO");
    }

    // ---- Part D ---------------------------------------------------------
    std::printf("\n== Part D: binary search, 1MiB array, 5M random keys ==\n");
    {
        std::uniform_int_distribution<int> kd(0, 3 * 262144);
        std::vector<int> keys(5000000);
        for (auto& k : keys) k = kd(rng);
        std::vector<double> by, bl;
        long long f1 = 0, f2 = 0;
        for (int r = 0; r < 3; ++r) {
            by.push_back(bench_ms([&] {
                long long s = 0;
                for (int k : keys) s += search_branchy(bs_arr, k);
                f1 = s;
            }));
            bl.push_back(bench_ms([&] {
                long long s = 0;
                for (int k : keys) s += search_branchless(bs_arr, k);
                f2 = s;
            }));
        }
        report("branchy (early exit)", by, f1);
        report("branchless (half-open interval)", bl, f2);
        std::printf("  result sums equal: %s\n", (f1 == f2) ? "yes" : "NO");
    }
    return 0;
}
