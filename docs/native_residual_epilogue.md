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

Full model qualification is in progress. No timing or release claim is made.
Build 20 remains the serving default. Its existing absolute numerical failures
at actual contexts 63/64 remain unresolved; relative equality must not be
reported as passing those absolute tolerances.
