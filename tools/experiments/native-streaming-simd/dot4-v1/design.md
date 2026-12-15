# Fixed streaming-SIMD projection design v1

Prepared by source review only. No kernel implementation, build, numerical execution, or timing occurred for this design. The existing capability probe established only that one locally streaming FP32 FMA executes with 16 FP32 lanes on this machine. It did not establish conversion, reduction, worker integration, or model correctness.

## Proposed fixed mapping

Use exactly four output rows and two 16-lane FP32 accumulators A/B. Lanes 4*r+k, r=0..3 and k=0..3, hold precisely the original dot4 low and high partial sums for row r. Both start at positive zero. Iterate columns j in increasing steps of eight; A receives x[j+k]*w[r,j+k], B receives x[j+4+k]*w[r,j+4+k]. Each lane receives one FP32 fused multiply-add per original iteration. Never merge low/high accumulators early, widen the original eight-partial reduction, or seed them with residual values.

For each four-row/eight-column block, pack FP16 bits in this order for each successive row:

    w[j+0],w[j+4],w[j+1],w[j+5],w[j+2],w[j+6],w[j+3],w[j+7]

The resulting 32 halfwords occupy one 64-byte load. Proposed conversion uses svcvt_f32_f16_x for even halfwords and svcvtlt_f32_f16_x for odd halfwords, giving the respective 16 low/high weights. Both declarations exist in the installed Apple Clang 21 arm_sve.h. Architecture references describe these even/odd mappings and SME availability, but they are NOT yet proven by execution on this machine/compiler. Use all-active FP32 predicates and explicit halfword load predicate. Avoid the x2 conversion variants initially: the local headers contain distinct svcvt and svcvtl x2 variants, with differing mapping/feature requirements that the existing probe has not tested.

Use two svld1rq_f32 loads to replicate x[j..j+3] and x[j+4..j+7] across four row groups. The instruction reference describes replication of the loaded 128-bit group. This also needs local execution verification. Then perform two svmla_f32_m operations, preserving their respective chains.

After the last column, C=svadd(A,B). For the first implementation, store C to aligned 16-float local scratch and compute each row as (C[4*r]+C[4*r+1])+(C[4*r+2]+C[4*r+3]), preserving separate rounded additions. This matches the baseline's low-plus-high followed by pairwise four-lane reduction. Do not use a full-vector horizontal reduction. SVE svaddp interleaves results from its two inputs and is NOT a drop-in replacement for NEON vaddvq. Inspect emitted reduction instructions before accepting this scratch-based implementation. No residual fusion in this independent candidate.

## Production scope and ownership

If the isolated kernel passes, initial model scope is hidden B1 projections only, independently based on build20. Keep canonical FP16 storage, FP32 batched cache, B2, vocabulary projection, Pool scheduling, compiler flags, and sampling unchanged. This layout is different from hidden-rowpack4-v1 and must not be conflated with its layout or evidence.

Packing all 196 hidden matrices adds 880,803,840 bytes (840 MiB) while canonical matrices and the wide prefill cache remain. Packing requires a full read/write pass plus allocation/page-touch costs. No startup or resident-memory improvement is claimed. The packed weight bytes per decode are unchanged; instruction/load organization is the hypothesis. Keep the previous head-rowpack negative result visible.

Preserve each existing static worker slice and matrix-local row boundaries. Scalar leading/trailing rows use original canonical dot outside the streaming region; complete packed groups require row index divisible by four and must remain inside the worker's slice. Grouped projections must use matrix-local offsets, never flattened global alignment.

Use a compiler-managed __arm_locally_streaming helper with pointer/integer arguments and ordinary nonstreaming ABI, called from the existing worker callback. Stream across all complete row groups for a worker/matrix range, never transition per four-row tile. First integration may perform one transition pair per participating matrix segment; grouped jobs can have multiple segments. Do not claim one transition pair per whole Pool job unless the implementation really batches its segments into one streaming helper. Returning to ordinary mode before scalar tails and Pool completion avoids exposing the existing synchronization/runtime code to streaming assumptions. No ZA is used. Do not pass SVE vectors or predicates through a boundary that changes vector length, or call ordinary helpers inside the streaming hot loop.

Require a supported-feature dispatch and exactly 16 streaming FP32 lanes before using this fixed layout. Other lane counts fall back safely to original code. Check the length on the actual executing worker path, not only on the coordinator. The existing capability result does not prove all worker/core migration behavior. No affinity policy is added.

## Required executable tests before model integration

1. Conversion-only test: uniquely identify all 32 loaded halfwords and verify each even/odd output lane against baseline NEON conversion. Exhaust all finite half encodings, signed zeros, minimum/maximum subnormals, and normal extrema. Include infinity/NaN diagnostic cases separately; the model loader rejects nonfinite weights and no NaN-payload equivalence claim is needed for model scope. Record actual FPCR behavior rather than changing it silently.
2. Replication/reduction test: unique activation values verify all four repeated groups. Distinct row/lane inputs verify no cross-row contamination. Cancellation, signed zero, subnormal, and large/small magnitude combinations distinguish the exact pairwise tree from sequential/full-vector sums. Compare bits against baseline dot/dot4 under production arithmetic flags.
3. Packing test: bitwise round-trip, correct last blocks, bounds, overflow handling, immutable canonical payload, and no access outside each matrix. Use guarded allocations for actual overread detection; ordinary sentinels alone detect writes, not arbitrary reads.
4. Kernel test: widths 8/1024/2048/3072, multiple row counts, offsets, empty slices, all leading/trailing row residues, workers 1/2/6/12/64, and grouped segment seams. Test every row's exact bits; include original baseline accumulators or partial captures where a mismatch needs localization.
5. ABI/concurrency test: execute the helper through actual Pool jobs on several workers; verify outputs, subsequent ordinary NEON jobs, repeated entry/exit, and feature/lane fallback. Existing sequential slice tests are not sufficient to establish this integration.
6. Inspect actual production binary: expected conversion/load/FMA order, two independent 16-lane accumulator chains, separate exact reduction tree, no column-loop spills or external calls, and transitions at the intended range boundaries. Inspect scratch traffic and callee-save costs rather than assuming source intent survived compilation.
7. Full existing relative model qualification before timing: 100 arrays including actual63/64 and STEP boundaries, API36, prefix/suffix lifecycle, cancellation/restart, CLI, fixed quality and seeded streams. Disclose inherited absolute NumPy failures. Predeclare one fixed screening design only after qualification, with all pairs retained, followed by independent confirmation and release gates if it advances.

## Practical risks

Two wide vector chains may expose FMA dependency latency that eight independent NEON chains hide. Vector width does not establish proportional throughput. Conversion, replication, scratch reduction, streaming transitions, ABI saves, and memory bandwidth may erase any instruction-count benefit. Packing adds 840 MiB and startup work. SME support alone does not validate every chosen instruction/compiler lowering. These are reasons to test the fixed kernel, not reasons to predict a speedup or tune many variants after observing scores.

## References consulted

- Local headers: /Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/clang/21/include/arm_sve.h and arm_sme.h.
- Local capability source: build/native-cpu/sme-capability-probe-v1.cpp; no FP16 conversion in that probe.
- [Arm ACLE: streaming mode and function boundaries](https://arm-software.github.io/acle/main/acle.html#changing-streaming-mode-locally).
- [Arm ISA mirror: FCVT, even halfword widening](https://www.scs.stanford.edu/~zyedidia/arm64/fcvt_z_p_z.html).
- [Arm ISA mirror: FCVTLT, odd halfword widening](https://www.scs.stanford.edu/~zyedidia/arm64/fcvtlt_z_p_z.html).
- [Arm ISA mirror: LD1RQW replication](https://www.scs.stanford.edu/~zyedidia/arm64/ld1rqw_z_p_bi.html).
- [Arm ISA mirror: FADDP interleaved pairwise results](https://www.scs.stanford.edu/~zyedidia/arm64/faddp_z_p_zz.html).

External instruction semantics are design evidence, not local execution evidence. No llama source was consulted.
