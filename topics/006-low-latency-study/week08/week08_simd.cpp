// Week 8: SIMD introduction -- one instruction, many lanes.
// Compile (primary, same flags as Weeks 1-7):
//   g++ -O2 -march=native -std=c++17 week08_simd.cpp -o week08
// Second build, to see what the auto-vectoriser does when allowed:
//   g++ -O3 -march=native -std=c++17 week08_simd.cpp -o week08_o3
// Run: ./week08   (and ./week08_o3 for the Part A scalar row at -O3)
//
// What this file is, and what it is NOT:
//  - It measures four SIMD situations: (A) elementwise add on a hot
//    array, scalar vs AVX2 vs AVX-512 intrinsics vs the same scalar
//    source rebuilt at -O3; (B) a floating-point reduction, where
//    the serial dependency chain, not the width, is the first
//    bottleneck; (C) normalise-and-clamp, an elementwise kernel with
//    arithmetic plus a bound, the shape of a market-data
//    normalisation pass; (D) two negative controls -- a streaming
//    pass over arrays far larger than L3, where memory bandwidth
//    caps the gain, and a dependent recurrence, which no SIMD
//    rewrite can parallelise across its own lanes.
//  - The scalar functions are plain loops on purpose. At the
//    established -O2 -march=native flags GCC 13 does NOT loop-
//    vectorise them: -ftree-vectorize is switched on at -O3, not
//    -O2. This was verified, not assumed: the -O2 object code for
//    add_scalar contains only scalar vmovss/vaddss, and
//    -fopt-info-vec-missed reports the loops as not vectorised.
//    Rebuilding the identical source at -O3 makes the scalar row
//    jump to AVX-512 (zmm) code. So "the compiler already
//    vectorises it" is true at -O3 and false at -O2, for this
//    compiler and these flags. Check your own flags before
//    repeating either claim.
//  - Each kernel is a separate noinline single-pass function.
//    That is deliberate: it keeps one pass as one compilation unit
//    for the vectoriser, and it keeps the repetition loop (in the
//    timing harness) from being fused with the kernel. The
//    intrinsics kernels use unaligned loads/stores (_loadu/_storeu)
//    deliberately: the inputs are ordinary std::vector<float>
//    buffers, and the aligned forms (_mm256_load_ps) fault on a
//    misaligned address. Alignment is discussed in the md and left
//    as an exercise; it is not silently assumed here.
//  - It does NOT claim SIMD is a general speedup. Part D exists
//    because the two most common SIMD disappointments --
//    bandwidth-bound streaming and dependent recurrences -- look
//    exactly like Part A until measured.
//
// LIMITS, stated up front:
//  - 2 vCPU cloud VM (AMD EPYC 9D25, znver4), g++ 13.3,
//    -O2 -march=native (and -O3 for the one labelled row). AVX2
//    and AVX-512F/BW are present on this CPU; the AVX-512 kernels
//    are compiled only when __AVX512F__ is defined, and the
//    program prints "skipped (no AVX-512F)" otherwise. All numbers
//    are this machine + this compiler. Widths, frequency behaviour
//    and vectoriser choices differ elsewhere; the *conditions*
//    (hot vs streaming, dependent vs independent) are what transfer.
//  - Floating-point SIMD changes summation ORDER, so reduction
//    results are not bitwise equal to the scalar result. Part B
//    compares every variant against a double-precision reference
//    and reports the relative error. The vector order is not
//    "wrong": on this data it is measurably more accurate than the
//    scalar order (absorption -- see the md). Bitwise
//    reproducibility across orders is a separate requirement, and
//    SIMD reassociation breaks it; that is stated, not hidden.
//  - The kernels carry __attribute__((noinline, noipa)). The
//    noipa part is load-bearing, not cosmetic: without it GCC's
//    interprocedural analysis cloned the pure kernels
//    (reduce/chain, which only read memory) with constant
//    propagation and then deleted 199 of 200 repeated calls in
//    the timing loop, because no result was consumed between
//    calls. The first build measured 1.1 ms for "200 passes" of
//    a 1M-element dependent reduction -- physically impossible,
//    and the disassembly showed a .constprop clone. With noipa
//    the same loop measures 228 ms. This is the same family of
//    pitfall as the folded loops in Weeks 4-5, caught here by
//    checking the time against the latency arithmetic before
//    believing it.
//  - No perf counters are available on this VM, so vector width
//    is established from the disassembly (objdump), not from a
//    counter. The md names the exact checks performed.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <immintrin.h>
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

// One measurement = `reps` single passes. The output buffer is reset
// by the caller before each measurement, outside the timed region.
template <typename F>
static double bench_passes(F&& f, int reps) {
    return bench_ms([&] {
        for (int r = 0; r < reps; ++r) f();
    });
}

static void report(const char* label, const std::vector<double>& runs,
                   double checksum) {
    std::printf("  %-44s median %8.1f ms  (runs:", label, median_ms(runs));
    for (double x : runs) std::printf(" %.1f", x);
    std::printf(")  checksum=%.4g\n", checksum);
}

// ---------------------------------------------------------------------------
// Part A: c[i] += a[i] + b[i], one pass. Hot array: 8192 floats
// (32 KiB per array, resident in L2 across passes).
// ---------------------------------------------------------------------------
__attribute__((noinline, noipa)) static void add_scalar(float* c, const float* a,
                                                 const float* b, int n) {
    for (int i = 0; i < n; ++i) c[i] += a[i] + b[i];
}

__attribute__((noinline, noipa)) static void add_avx2(float* c, const float* a,
                                               const float* b, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vc = _mm256_loadu_ps(c + i);
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(a + i),
                                 _mm256_loadu_ps(b + i));
        _mm256_storeu_ps(c + i, _mm256_add_ps(vc, v));
    }
    for (; i < n; ++i) c[i] += a[i] + b[i];  // tail: the remainder < 8
}

#if defined(__AVX512F__)
__attribute__((noinline, noipa)) static void add_avx512(float* c, const float* a,
                                                 const float* b, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vc = _mm512_loadu_ps(c + i);
        __m512 v = _mm512_add_ps(_mm512_loadu_ps(a + i),
                                 _mm512_loadu_ps(b + i));
        _mm512_storeu_ps(c + i, _mm512_add_ps(vc, v));
    }
    for (; i < n; ++i) c[i] += a[i] + b[i];
}
#endif

// ---------------------------------------------------------------------------
// Part B: reduction sum(d[0..n)). The scalar version is a serial
// dependency chain: each add waits for the previous sum. The
// 4-accumulator versions break the chain into independent lanes.
// The horizontal sum at the end is O(width) and is paid once.
// ---------------------------------------------------------------------------
__attribute__((noinline, noipa)) static float reduce_scalar1(const float* d,
                                                      int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += d[i];
    return s;
}

__attribute__((noinline, noipa)) static float reduce_scalar4(const float* d,
                                                      int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += d[i];
        s1 += d[i + 1];
        s2 += d[i + 2];
        s3 += d[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += d[i];
    return s;
}

static float hsum256(__m256 v) {
    // Store the 8 lanes and add them scalar: 8 adds, paid once per
    // whole reduction. (The _mm256_hadd_ps shuffle tree does the
    // same work with shuffles; the store version is easier to read
    // and its cost is identical at this scale.)
    float tmp[8];
    _mm256_storeu_ps(tmp, v);
    return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
           ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
}

__attribute__((noinline, noipa)) static float reduce_avx2_1(const float* d, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(d + i));
    float s = hsum256(acc);
    for (; i < n; ++i) s += d[i];
    return s;
}

__attribute__((noinline, noipa)) static float reduce_avx2_4(const float* d, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(d + i));
        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(d + i + 8));
        a2 = _mm256_add_ps(a2, _mm256_loadu_ps(d + i + 16));
        a3 = _mm256_add_ps(a3, _mm256_loadu_ps(d + i + 24));
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1),
                               _mm256_add_ps(a2, a3));
    for (; i + 8 <= n; i += 8)
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(d + i));
    float s = hsum256(acc);
    for (; i < n; ++i) s += d[i];
    return s;
}

#if defined(__AVX512F__)
static float hsum512(__m512 v) {
    float tmp[16];
    _mm512_storeu_ps(tmp, v);
    float s = 0.0f;
    for (int k = 0; k < 16; ++k) s += tmp[k];
    return s;
}

__attribute__((noinline, noipa)) static float reduce_avx512_1(const float* d,
                                                       int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16)
        acc = _mm512_add_ps(acc, _mm512_loadu_ps(d + i));
    float s = hsum512(acc);
    for (; i < n; ++i) s += d[i];
    return s;
}
#endif

__attribute__((noinline, noipa)) static double reduce_double_ref(const float* d,
                                                          int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += d[i];
    return s;
}

// ---------------------------------------------------------------------------
// Part C: normalise and clamp: o[i] = clamp(x[i]*scale + bias, 0, 1).
// Same shape as a market-data normalisation pass: arithmetic plus a
// bound, no branch in the scalar source (ternary) and no branch in
// the SIMD source (min/max lanes).
// ---------------------------------------------------------------------------
__attribute__((noinline, noipa)) static void norm_scalar(float* o, const float* x,
                                                  int n, float scale,
                                                  float bias) {
    for (int i = 0; i < n; ++i) {
        float v = x[i] * scale + bias;
        o[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
}

__attribute__((noinline, noipa)) static void norm_avx2(float* o, const float* x,
                                                int n, float scale,
                                                float bias) {
    const __m256 vs = _mm256_set1_ps(scale), vb = _mm256_set1_ps(bias);
    const __m256 lo = _mm256_setzero_ps(), hi = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        v = _mm256_add_ps(_mm256_mul_ps(v, vs), vb);
        v = _mm256_max_ps(v, lo);
        v = _mm256_min_ps(v, hi);
        _mm256_storeu_ps(o + i, v);
    }
    for (; i < n; ++i) {
        float v = x[i] * scale + bias;
        o[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
}

#if defined(__AVX512F__)
__attribute__((noinline, noipa)) static void norm_avx512(float* o, const float* x,
                                                  int n, float scale,
                                                  float bias) {
    const __m512 vs = _mm512_set1_ps(scale), vb = _mm512_set1_ps(bias);
    const __m512 lo = _mm512_setzero_ps(), hi = _mm512_set1_ps(1.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        v = _mm512_add_ps(_mm512_mul_ps(v, vs), vb);
        v = _mm512_max_ps(v, lo);
        v = _mm512_min_ps(v, hi);
        _mm512_storeu_ps(o + i, v);
    }
    for (; i < n; ++i) {
        float v = x[i] * scale + bias;
        o[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
}
#endif

// ---------------------------------------------------------------------------
// Part D1: streaming add over arrays far larger than L3 (32M floats
// = 128 MiB per array). One pass per call; the harness repeats 3
// passes per measurement. Same kernel as Part A, different regime.
// ---------------------------------------------------------------------------
__attribute__((noinline, noipa)) static void stream_scalar(float* c,
                                                    const float* a,
                                                    const float* b, int n) {
    for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

__attribute__((noinline, noipa)) static void stream_avx2(float* c, const float* a,
                                                  const float* b, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(c + i, _mm256_add_ps(_mm256_loadu_ps(a + i),
                                              _mm256_loadu_ps(b + i)));
    for (; i < n; ++i) c[i] = a[i] + b[i];
}

#if defined(__AVX512F__)
__attribute__((noinline, noipa)) static void stream_avx512(float* c,
                                                    const float* a,
                                                    const float* b, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(c + i, _mm512_add_ps(_mm512_loadu_ps(a + i),
                                              _mm512_loadu_ps(b + i)));
    for (; i < n; ++i) c[i] = a[i] + b[i];
}
#endif

// ---------------------------------------------------------------------------
// Part D2: a dependent recurrence. x_{i+1} = x_i * a[i] + b[i].
// Lane i+1 needs lane i, so there is no SIMD version of THIS
// recurrence: splitting it across lanes would compute a different
// sequence. The 4-chain variant is four INDEPENDENT recurrences
// (four symbols' state updated in one pass), which is the shape
// that does parallelise -- across sequences, not within one.
// ---------------------------------------------------------------------------
__attribute__((noinline, noipa)) static float chain_scalar(const float* a,
                                                    const float* b, int n,
                                                    float seed) {
    float x = seed;
    for (int i = 0; i < n; ++i) x = x * a[i] + b[i];
    return x;
}

__attribute__((noinline, noipa)) static float chain4_scalar(const float* a,
                                                     const float* b, int n,
                                                     float seed) {
    // Four independent states, each consuming a quarter of the
    // input. Same total element count as chain_scalar.
    float x0 = seed, x1 = seed, x2 = seed, x3 = seed;
    const int q = n / 4;
    for (int i = 0; i < q; ++i) {
        x0 = x0 * a[i] + b[i];
        x1 = x1 * a[q + i] + b[q + i];
        x2 = x2 * a[2 * q + i] + b[2 * q + i];
        x3 = x3 * a[3 * q + i] + b[3 * q + i];
    }
    return x0 + x1 + x2 + x3;
}

static double sum_vec(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += x;
    return s;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::mt19937 rng(42);
    std::printf("SIMD intro: AVX2 %s, AVX-512F %s\n",
#if defined(__AVX2__)
                "available",
#else
                "UNAVAILABLE",
#endif
#if defined(__AVX512F__)
                "available"
#else
                "UNAVAILABLE"
#endif
    );

    // ---- Self-checks (before any timing) -------------------------------
    bool ok = true;
    {
        // Odd size: exercises every tail path (n % 8 and n % 16).
        const int n = 8191;
        std::uniform_real_distribution<float> ud(-2.0f, 3.0f);
        std::vector<float> a(n), b(n), c1(n), c2(n);
        for (int i = 0; i < n; ++i) {
            a[i] = ud(rng);
            b[i] = ud(rng);
        }
        std::fill(c1.begin(), c1.end(), 0.0f);
        std::fill(c2.begin(), c2.end(), 0.0f);
        add_scalar(c1.data(), a.data(), b.data(), n);
        add_avx2(c2.data(), a.data(), b.data(), n);
        ok = ok && c1 == c2;
#if defined(__AVX512F__)
        std::fill(c2.begin(), c2.end(), 0.0f);
        add_avx512(c2.data(), a.data(), b.data(), n);
        ok = ok && c1 == c2;
#endif
        // Clamp: exact elementwise equality (no NaNs in the input).
        std::vector<float> x(n), o1(n), o2(n);
        for (int i = 0; i < n; ++i) x[i] = ud(rng);
        norm_scalar(o1.data(), x.data(), n, 0.7f, 0.3f);
        norm_avx2(o2.data(), x.data(), n, 0.7f, 0.3f);
        ok = ok && o1 == o2;
#if defined(__AVX512F__)
        norm_avx512(o2.data(), x.data(), n, 0.7f, 0.3f);
        ok = ok && o1 == o2;
#endif
        // Streaming kernel: exact on the odd size.
        std::fill(c2.begin(), c2.end(), 0.0f);
        stream_scalar(c1.data(), a.data(), b.data(), n);
        stream_avx2(c2.data(), a.data(), b.data(), n);
        ok = ok && c1 == c2;
        // Reduction: tolerance against the double reference, not
        // bitwise equality (summation order differs by design).
        const int m = 1001;
        std::vector<float> d(m);
        for (int i = 0; i < m; ++i) d[i] = (i % 13) * 0.001f;
        const double ref = reduce_double_ref(d.data(), m);
        auto close = [&](float s) {
            return std::fabs(s - ref) / std::fabs(ref) < 1e-3;
        };
        ok = ok && close(reduce_scalar1(d.data(), m));
        ok = ok && close(reduce_scalar4(d.data(), m));
        ok = ok && close(reduce_avx2_1(d.data(), m));
        ok = ok && close(reduce_avx2_4(d.data(), m));
#if defined(__AVX512F__)
        ok = ok && close(reduce_avx512_1(d.data(), m));
#endif
        // Dependent chain: scalar chain vs double recurrence.
        std::vector<float> ca(m), cb(m);
        for (int i = 0; i < m; ++i) {
            ca[i] = 0.999f;
            cb[i] = 0.001f * (i % 5);
        }
        double xr = 1.0;
        for (int i = 0; i < m; ++i) xr = xr * ca[i] + cb[i];
        ok = ok && std::fabs(chain_scalar(ca.data(), cb.data(), m, 1.0f) -
                             xr) /
                            std::fabs(xr) <
                        1e-3;
    }
    std::printf("self-test: %s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;

    // ---- Part A ---------------------------------------------------------
    {
        const int n = 8192, reps = 5000;
        std::vector<float> a(n), b(n), c(n);
        for (int i = 0; i < n; ++i) {
            a[i] = i * 0.001f;
            b[i] = 1.0f - (i % 7) * 0.01f;
        }
        std::printf("\n== Part A: c += a + b, 8192 floats (L2-hot), "
                    "%d passes ==\n",
                    reps);
        std::vector<double> s, v2;
#if defined(__AVX512F__)
        std::vector<double> v5;
#endif
        double cs = 0, cv2 = 0;
#if defined(__AVX512F__)
        double cv5 = 0;
#endif
        for (int r = 0; r < 3; ++r) {
            std::fill(c.begin(), c.end(), 0.0f);
            s.push_back(bench_passes(
                [&] { add_scalar(c.data(), a.data(), b.data(), n); },
                reps));
            cs = sum_vec(c);
            std::fill(c.begin(), c.end(), 0.0f);
            v2.push_back(bench_passes(
                [&] { add_avx2(c.data(), a.data(), b.data(), n); }, reps));
            cv2 = sum_vec(c);
#if defined(__AVX512F__)
            std::fill(c.begin(), c.end(), 0.0f);
            v5.push_back(bench_passes(
                [&] { add_avx512(c.data(), a.data(), b.data(), n); },
                reps));
            cv5 = sum_vec(c);
#endif
        }
        report("scalar loop (plain C++ source)", s, cs);
        report("AVX2 intrinsics (8 floats/lane)", v2, cv2);
#if defined(__AVX512F__)
        report("AVX-512 intrinsics (16 floats/lane)", v5, cv5);
#else
        std::printf("  AVX-512 intrinsics: skipped (no AVX-512F)\n");
#endif
        std::printf("  checksums equal (scalar==AVX2%s): %s\n",
#if defined(__AVX512F__)
                    "==AVX-512",
#else
                    "",
#endif
                    (cs == cv2
#if defined(__AVX512F__)
                     && cv2 == cv5
#endif
                     )
                        ? "yes"
                        : "NO");
        std::printf("  NOTE: rebuild this file with -O3 and the scalar "
                    "row changes: GCC 13 loop-vectorises it to zmm "
                    "code. The -O3 scalar row is reported in the md.\n");
    }

    // ---- Part B ---------------------------------------------------------
    {
        const int n = 1 << 20, reps = 200;
        std::vector<float> d(n);
        for (int i = 0; i < n; ++i) d[i] = (i % 13) * 0.001f;
        const double ref = reduce_double_ref(d.data(), n);
        std::printf("\n== Part B: reduction sum, 1M floats x %d passes ==\n"
                    "  double reference sum = %.6f\n",
                    reps, ref);
        auto run_red = [&](auto fn, const char* label) {
            std::vector<double> runs;
            float s = 0;
            for (int r = 0; r < 3; ++r)
                runs.push_back(bench_passes([&] { s = fn(); }, reps));
            std::printf("  %-44s median %8.1f ms  (runs:", label,
                        median_ms(runs));
            for (double x : runs) std::printf(" %.1f", x);
            std::printf(")  sum=%.4f rel.err=%.2e\n", (double)s,
                        std::fabs(s - ref) / std::fabs(ref));
        };
        run_red([&] { return reduce_scalar1(d.data(), n); },
                "scalar, 1 accumulator");
        run_red([&] { return reduce_scalar4(d.data(), n); },
                "scalar, 4 accumulators");
        run_red([&] { return reduce_avx2_1(d.data(), n); },
                "AVX2, 1 vector accumulator");
        run_red([&] { return reduce_avx2_4(d.data(), n); },
                "AVX2, 4 vector accumulators");
#if defined(__AVX512F__)
        run_red([&] { return reduce_avx512_1(d.data(), n); },
                "AVX-512, 1 vector accumulator");
#endif
    }

    // ---- Part C ---------------------------------------------------------
    {
        const int n = 8192, reps = 5000;
        std::vector<float> x(n), o(n);
        for (int i = 0; i < n; ++i) x[i] = -1.5f + (i % 17) * 0.2f;
        std::printf("\n== Part C: clamp(x*0.7+0.3, 0, 1), 8192 floats, "
                    "%d passes ==\n",
                    reps);
        std::vector<double> s, v2;
#if defined(__AVX512F__)
        std::vector<double> v5;
#endif
        double cs = 0, cv2 = 0;
#if defined(__AVX512F__)
        double cv5 = 0;
#endif
        for (int r = 0; r < 3; ++r) {
            s.push_back(bench_passes(
                [&] { norm_scalar(o.data(), x.data(), n, 0.7f, 0.3f); },
                reps));
            cs = sum_vec(o);
            v2.push_back(bench_passes(
                [&] { norm_avx2(o.data(), x.data(), n, 0.7f, 0.3f); },
                reps));
            cv2 = sum_vec(o);
#if defined(__AVX512F__)
            v5.push_back(bench_passes(
                [&] { norm_avx512(o.data(), x.data(), n, 0.7f, 0.3f); },
                reps));
            cv5 = sum_vec(o);
#endif
        }
        report("scalar loop (ternary clamp)", s, cs);
        report("AVX2 intrinsics (min/max lanes)", v2, cv2);
#if defined(__AVX512F__)
        report("AVX-512 intrinsics (min/max lanes)", v5, cv5);
#endif
        std::printf("  checksums equal: %s\n",
                    (cs == cv2
#if defined(__AVX512F__)
                     && cv2 == cv5
#endif
                     )
                        ? "yes"
                        : "NO");
    }

    // ---- Part D1 --------------------------------------------------------
    {
        const int n = 32 * 1024 * 1024, reps = 3;
        std::vector<float> a(n), b(n), c(n);
        for (int i = 0; i < n; ++i) {
            a[i] = i * 1e-7f;
            b[i] = 1.0f;
        }
        std::printf("\n== Part D1: streaming c = a + b, 32M floats "
                    "(128 MiB/array), %d passes ==\n",
                    reps);
        auto sample = [&] {
            double s = 0;
            for (int i = 0; i < n; i += 1 << 20) s += c[static_cast<std::size_t>(i)];
            return s;
        };
        std::vector<double> s, v2;
#if defined(__AVX512F__)
        std::vector<double> v5;
#endif
        double cs = 0, cv2 = 0;
#if defined(__AVX512F__)
        double cv5 = 0;
#endif
        for (int r = 0; r < 3; ++r) {
            s.push_back(bench_passes(
                [&] { stream_scalar(c.data(), a.data(), b.data(), n); },
                reps));
            cs = sample();
            v2.push_back(bench_passes(
                [&] { stream_avx2(c.data(), a.data(), b.data(), n); },
                reps));
            cv2 = sample();
#if defined(__AVX512F__)
            v5.push_back(bench_passes(
                [&] { stream_avx512(c.data(), a.data(), b.data(), n); },
                reps));
            cv5 = sample();
#endif
        }
        report("scalar loop (streaming)", s, cs);
        report("AVX2 intrinsics (streaming)", v2, cv2);
#if defined(__AVX512F__)
        report("AVX-512 intrinsics (streaming)", v5, cv5);
#endif
        const double gbs = 3.0 * reps * n * 4.0 / 1e9;
        std::printf("  traffic per measurement: %.2f GiB (3 arrays x "
                    "%d passes); divide by the median to get GiB/s.\n",
                    gbs, reps);
        std::printf("  sampled checksums equal: %s\n",
                    (cs == cv2
#if defined(__AVX512F__)
                     && cv2 == cv5
#endif
                     )
                        ? "yes"
                        : "NO");
    }

    // ---- Part D2 --------------------------------------------------------
    {
        const int n = 1 << 20, reps = 200;
        std::vector<float> a(n), b(n);
        for (int i = 0; i < n; ++i) {
            a[i] = 0.999f;
            b[i] = 0.001f * (i % 5);
        }
        std::printf("\n== Part D2: dependent recurrence x = x*a + b, "
                    "1M elements x %d passes ==\n",
                    reps);
        std::printf("  (no SIMD variant: lane i+1 needs lane i; see md)\n");
        std::vector<double> s1, s4;
        float f1 = 0, f4 = 0;
        for (int r = 0; r < 3; ++r) {
            s1.push_back(bench_passes(
                [&] { f1 = chain_scalar(a.data(), b.data(), n, 1.0f); },
                reps));
            s4.push_back(bench_passes(
                [&] { f4 = chain4_scalar(a.data(), b.data(), n, 1.0f); },
                reps));
        }
        report("1 dependent chain (scalar)", s1, f1);
        report("4 independent chains (scalar)", s4, f4);
        std::printf("  ns/element: chain1 %.2f, chain4 %.2f (per pass)\n",
                    median_ms(s1) * 1e6 / (reps * n),
                    median_ms(s4) * 1e6 / (reps * n));
    }
    return 0;
}
