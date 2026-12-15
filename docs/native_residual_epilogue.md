# B1 residual epilogue experiment

This isolated Build 20 candidate writes O/down projection results directly into
the existing residual destination after completing each original dot reduction.
It removes the intermediate output store/reload and two coordinator addition
passes per layer. Weight traffic, worker scheduling, barriers, and batched/B2
paths remain unchanged. Ordinary B1 prefill tails also use the new path.

The production-flags standalone comparator passed 896 bitwise cases. Inspection
of the compiled worker found eight original FP32 accumulators, the original
pairwise reductions, and separate final residual additions, with no stack spills
or calls in that worker. These checks do not establish concurrent model routing
or a speed improvement. The [initial evidence](../reports/native-cpu-residual-epilogue-initial-validation.json)
records their scope and provenance; the [frozen design](../tools/experiments/native-residual-epilogue/design.md)
defines the remaining gates.

The [initial model controller](../reports/native-cpu-residual-epilogue-initial36-controller.json)
completed successfully. Its [exact comparison](../reports/native-cpu-residual-epilogue-initial36-exact.json)
matched **36 complete vocabulary arrays** across 85/452/1024/2048/3968-token
prompts, using two repeats and decode12/prefill6. All candidate captures are fresh;
the immutable reference captures come from pristine Build 20, even though their
local paths contain the earlier rowqueue experiment name.

The [full B2 API matrix](../reports/native-cpu-residual-epilogue-verify-api.json)
also passed **36 prefix/commit cases**, with workers1/12/64, prefixes
0/1/511/512/513/3966, and commit lengths1/2. This test compiles the candidate's
core/header with a dedicated harness; it is separate from the chat executable.

The [archive inventory](../reports/native-cpu-residual-epilogue-initial36-api-archive.json)
binds the completed controller, capture metadata, API results, build manifest,
and unchanged source/design/test/adapter snapshots. Raw arrays, binaries and
weights remain local. The full relative gate contains100 arrays, including
these36 rather than adding them again.

The subsequent [full relative qualification](../reports/native-cpu-residual-epilogue-qualification.json)
and [controller](../reports/native-cpu-residual-epilogue-qualification-controller.json)
completed successfully. The exact gates matched100 arrays: historical56,
time-boundary12, actual63/64 controls8, and ordinary STEP-edge24. The initial36
are included in that total. Prefix28, suffix35 plus7 cached cases and
cancellation/restart, CLI5, quality9 plus18, and six seeded cases with two repeats
also passed. The [qualification archive](../reports/native-cpu-residual-epilogue-qualification-archive.json)
preserves the reports, remaining capture metadata and STEP fixtures.

These are finite equivalence and nonregression checks. Both engines retain the
baseline wrong answers; no answer-quality improvement or universal correctness
is claimed. The [fixed discovery design](../tools/experiments/native-residual-epilogue/residual_epilogue_discovery_design_v1.md)
and controller are prepared for three paired rounds at each standard and extended
workload. Full qualification is a prerequisite. Advancement requires a geometric
mean of five median decode ratios above1 and every median request ratio at
least0.95; a favorable screen would permit independent confirmation only.
No timing result or release claim is made in this qualification record.
Build 20 remains the serving default. Its existing absolute numerical failures
at actual contexts 63/64 remain unresolved; relative equality must not be
reported as passing those absolute tolerances.
