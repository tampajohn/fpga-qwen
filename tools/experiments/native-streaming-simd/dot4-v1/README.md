# Streaming dot4 v1 standalone semantic probe

Prepared source only. The preparing agent did not compile or execute it. Keep this directory outside model builder source globs. No engine or production routing changes.

Root compilation (under the existing guard, when other guarded work is finished):

```sh
.venv/bin/python tools/benchmark_guard.py --name 'Compile streaming dot4 semantic probe' -- /usr/bin/clang++ -std=c++20 -O3 -mcpu=native -flto=thin -ffp-contract=fast -fno-math-errno build/native-cpu/streaming-dot4-v1-tests/probe.cpp -o build/native-cpu/streaming-dot4-v1-probe
.venv/bin/python tools/benchmark_guard.py --name 'Validate streaming dot4 semantics' -- build/native-cpu/streaming-dot4-v1-probe
```

The code requires SME before any streaming call, and each streaming helper checks exactly16 FP32 lanes before accessing its fixed arrays. Unsupported hardware/vector length exits2. Semantic failure exits1; success exits0 with JSON counts. The original NEON dot4 is extracted unchanged into baseline_dot4.inc from the existing baseline-compatible fixture. Reference partial sums use a separate explicit per-row NEON loop. Compile with unchanged production arithmetic flags; do not enable fast-math to make failures disappear.

Coverage:

- All65,536 FP16 encodings: finite and infinity conversion outputs must match NEON bits. NaNs must remain NaNs; payload differences are counted diagnostically, not silently equated or treated as finite model evidence. Half encodings are initialized by bit copy. FPCR is observed before/inside/after streaming, not modified; signaling-NaN tests may set FPSR exception flags.
- Explicit even/odd widening and repeated four-element activation mapping tests, independent of final dot output.
- 256 deterministic pairwise-reduction cases, including cancellation, signed zero, FP32 subnormals and magnitudes around2^24. These compare against vaddvq(vaddq(...)); no full-vector horizontal sum.
- Four widths8/1024/2048/3072, six data patterns, eight deterministic repetitions:192 full four-row kernels. Finite random, signed-zero, FP32+FP16 subnormal, alternating-sign, conversion-boundary/maxfinite, and distinct row/column patterns. Both low/high partial accumulators and final outputs must match bitwise.
- Exact packing correspondence, one-element payload offsets, output sentinels and read-only input/canonical/packed weights. Sentinels detect writes, not arbitrary reads; no guarded-page claim.

The fixed packed tile is four rows, each with halfwords[w0,w4,w1,w5,w2,w6,w3,w7]. svcvt_f32_f16_x and svcvtlt_f32_f16_x should yield respective low/high weights; this is a hypothesis grounded in instruction semantics until root execution passes. Two 16-lane accumulators preserve the original eight partials per output. Final lane-wise low+high is stored to64-byte scratch, then each four-lane group is reduced as(s0+s1)+(s2+s3). It deliberately avoids treating SVE svaddp as identical to NEON reduction.

Inspect compiled instructions after success: conversions, FMA/reduction order, scratch traffic, streaming entry/exit, and no unexpected hot-loop spills/calls. This probe captures partials and crosses a streaming boundary per standalone kernel; it is not a performance kernel or benchmark. No Pool concurrency, matrix-tail dispatch, fallback-to-baseline integration, grouped projection, migration, model quality or performance evidence follows. Those remain separately required before production integration. The broader design is ../streaming-simd-projection-design-v1.md.
