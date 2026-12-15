# Fixed eight-row hidden B1 microkernel: source-only

Baseline is build20, not rowqueue/active8. Fresh build20 diagnostics attribute about75% of short-context model wall to hidden projection groups, including waits/residuals. This identifies a target, not an instruction bottleneck or predicted gain.

Eight independent output rows share activation-vector loads. Each retains its two FP32 accumulators, increasing j+=8 fused multiply-add order, and original vaddvq(vadd(a,b)). Weights stay row-major FP16. No arithmetic reassociation, half activations, split-K, quantization, context threshold, flags or allocations change.

Ordinary B1 project selects dot8 only for matrices with the existing nonempty FP32 prefill cache. Initialization creates this for hidden matrices and never tied embedding/vocabulary. Head therefore stays dot4, including final prefill head. Grouped ordinary B1 QKV/gate-up runs dot8 only within one original worker/matrix intersection. Each slice finishes with original dot4/scalar tails. Eight-row groups need no global alignment. Batch>1, dedicated B2, Pool, KV and all external APIs stay unchanged.

## Register and traffic budget

Source carries16 accumulator vectors,2 activation vectors and approximately2 transient packed/widened weight vectors: around20 live SIMD registers before compiler scheduling. Per-row scopes reduce source liveness but do not constrain allocation. Eight weight address streams also increase integer-register pressure. Root must inspect compiled hot loops for spills/reloads/calls and verify per-output FMA/reduction topology; distinguish ABI prologue saves from actual loop spills. Reject this fixed candidate if spills defeat reuse, without a tile-size sweep.

Relative to two dot4 calls, activation loads are reused across twice as many outputs and more accumulator chains are independent. FP16 weight bytes, conversions and FMA count do not decrease. Activations were already cache-resident; this is not a DRAM-byte reduction. Eight streams, code size and register pressure can erase benefit. Rejected head-rowpack changed layout/storage of the vocabulary head; this is hidden instruction scheduling without repacking. Neither earlier result predicts speed here.

## Standalone source comparison design

Neighboring tests/kernels.inc is the exact candidate dot/dot4/dot8 source substring. Recheck its hash and source extraction before compilation. Test source stays outside the build helper's root *.cpp glob. No compilation/run occurred during preparation.

The unexecuted standalone kernel_compare.cpp fixture compares all FP32 output bits at widths8/1024/2048/3072, small row counts around4/8 boundaries, worker slices1/6/12/64, and group segment crossings. Include deterministic signed finite, signed-zero and subnormal activations, unaligned slice beginnings, 8-to4-to-scalar tails, and endpoint sentinels. Such a fixture validates sampled helper/slice behavior only; production dispatch, thread publication and full-model routing still need Model gates.

Root alone runs guarded compilation/execution. After source/assembly/fixture review, require relative full-logit gates including actual63/64 and STEP boundaries, worker-count B2 API, prefix/suffix/lifecycle/CLI and sampled trajectories. Baseline absolute NumPy failures remain failures. Only then predeclare a short matched whole-request screen; retain all contexts/outliers, stop unfavorable/inconclusive candidates, and require fresh >=10 alternating pairs before speed claims. Direct tuned-llama and browser/release checks remain separate. No automatic promotion, crossover fit or composition.
