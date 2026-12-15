# Fixed B1 residual epilogue candidate

Baseline is immutable build20 only. No rowqueue, dot8, active8, packing, compiler-flag or row-tile changes. The profiler attributes approximately75% of short-context model wall to projection groups plus residuals, including waits; it does not isolate residual cost. No speed forecast follows from that number. Weight streaming remains unchanged and dominates bytes compared with these temporary activations.

## Removed work and preserved arithmetic

Ordinary B1 O and down projections currently write residual[], complete the existing Pool barrier, and then the coordinator performs x+=residual over1024 rows. This candidate sends those two projections to project_residual: same static row slices, same dot4 groups and scalar tails, same single Pool submission/completion per projection. Each worker first completes the original dot's FP32 low/high accumulator reductions, then separately adds the result to its existing x element. The x value is never an accumulator seed. No addition moves inside a reduction and no floating-point reassociation is authorized.

The intended removed work is the residual temporary store/reload and two coordinator vector passes per layer. Existing residual capacity/allocation is retained for batched and B2 paths. This is not removal of a Pool barrier, weight-byte reduction, or an energy claim. Source-level temporary elimination may not survive compilation: inspect the actual hot loop and final additions for spills, stack traffic and distinct reduction/add instructions before asserting it occurred.

B>1 retains original project followed by the original scalar residual pass. Dedicated B2 verify_chunk is byte-unchanged. Vocabulary project, grouped QKV/gate-up, norm/attention/KV, original dot/dot4, Pool and flags are unchanged. Ordinary B1 prefill tails also take this path, so prefill and canonical-prefix cases must be checked.

## Ownership and nonalias proof

For O, input is attended (Q*D floats), output is x (H floats). For down, input is gate (F floats), output is x. These are distinct nonempty std::vector allocations in Model::Impl; neither is a view into x. Weights reference read-only mapped storage, separate from both. No resize, allocation or vector movement occurs during either Pool job. Workers retain count*i/n through count*(i+1)/n slices, write only their own x elements, and complete before the caller performs subsequent norm or next-layer work. Other outputs do not read x during these jobs. This proof concerns the two actual internal call sites, not arbitrary overlapping external buffers; project_residual is not a public API.

## Standalone and model gates

The sibling tests/kernels.inc is the exact contiguous candidate source containing original dot/dot4 and new dot4_residual. Parent/source hashes bind the build20 baseline and candidate. Keep test cpp outside the builder's root source glob. The standalone comparator emulates unchanged static slices for1/6/12/64 workers; empty/tiny/nonmultiple4/1024 row counts; widths8/1024/2048/3072; signed finite, signed-zero, subnormal and large residual/alternating-sign activation patterns. Inputs/outputs are offset one element; it checks output bits, endpoint sentinels, read-only input/weights and unique row ownership. This is finite helper/slice coverage, not concurrent Pool or Model routing verification. It must be compiled with production arithmetic flags before interpretation.

Require compiled source/routing review, standalone success, full100-array relative gates including actual63/64 and STEP boundaries, API36, prefix28/suffix35+7/cancellation/restart/CLI5, unchanged quality9+18 and seeded trajectories before timing. Keep baseline absolute NumPy failures disclosed. Root alone executes all guarded builds/tests/model runs. Only after qualification predeclare one fixed matched screen against build20 across85/452/1024/2048/3968, retain all pairs/outliers, and require fresh independent confirmation plus tuned-llama/browser release gates for any release. No context threshold, tile sweep, composition or automatic promotion.
