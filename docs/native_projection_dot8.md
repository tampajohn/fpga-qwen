# Experimental eight-row hidden projection kernel

**Parked after its preregistered exploratory screen.** Full relative correctness
qualification passed, but the three-pair performance screen failed both advancement
conditions. Favorable long-context results remain in the evidence; this small
screen does not establish universal regression. Build20 remains selected.

This isolated build20 candidate shares activation loads across eight hidden
projection rows instead of four. Every output retains its original two FP32
accumulators, increasing-column FMA order and final reduction. FP16 weights stay
row-major, worker scheduling stays static, and the vocabulary head remains dot4.
Batched prefill and B2 verification are unchanged. This is separate from rowqueue;
there is no composed candidate or speed claim.

The source design targets the large hidden-projection share in buffered build20
profiles. It saves some repeated activation loads and offers more independent
accumulator chains, but does not reduce weight bytes, conversions or FMA count.
Eight row streams and register pressure may outweigh those savings.

The [build manifest](../reports/native-cpu-dot8-build.json) binds the executed
candidate. [Compiled inspection](../reports/native-cpu-dot8-assembly-review.json)
found sixteen independent accumulator chains and original low/high FP16 widening
and per-output reductions in ordinary project, grouped QKV and grouped gate/up.
No stack accesses or calls appeared inside their dot8 hot loops; integer-register
prologue/epilogue saves remain. This combines syntactic checks and manual review,
not formal address/control-flow equivalence or performance evidence.

The [standalone observation](../reports/native-cpu-dot8-standalone-observation.json)
records root's successful 1,152-case extracted-helper comparison, covering widths,
worker/matrix boundaries, tails, signed-zero and subnormal inputs. It is explicitly
a retrospective record with post-run hashes, not a compile-time attestation.

The [initial full-model check](../reports/native-cpu-dot8-initial85-exact.json)
matched **16 complete vocabulary arrays** against a fresh build20 capture: one
85-token prompt, eight predictions, two repeats, decode12/prefill6. The reference
path contains “rowqueue” because that investigation captured it, but its bound
binary is pristine build20, not the rowqueue candidate. Both [candidate capture](../reports/native-cpu-dot8-initial85-candidate-capture.json)
and [reference capture](../reports/native-cpu-dot8-initial85-reference-capture.json)
retain IDs, configuration and dump hashes.

The [archive inventory](../reports/native-cpu-dot8-initial-archive.json) binds
unchanged source, design, tests, inspection helper, build and capture metadata.
Historical preparation flags remain unchanged; later artifacts record the build
and initial checks. Raw float arrays, weights and binaries remain local.

The subsequent [initial validation controller](../reports/native-cpu-dot8-initial-validation.json)
completed the five-context comparison: **36 complete vocabulary arrays** across
85/452/1024/2048/3968 tokens, including the earlier16 rather than adding them
again. New candidate captures reuse immutable fresh build20 controls; the
[aggregate exact report](../reports/native-cpu-dot8-initial36-exact.json) retains
all bindings. The [full B2 API matrix](../reports/native-cpu-dot8-verify-api.json)
also passed36 prefix/commit cases with1/12/64 workers. API qualification compiles
the same core/header with a dedicated harness, not the chat executable.

The [initial36/API archive](../reports/native-cpu-dot8-initial36-api-archive.json)
includes full capture/controller/API metadata and frozen historical exactness
helpers. Subsequent exactness checks passed **100 complete vocabulary arrays**:
[historical56](../reports/native-cpu-dot8-exact-gate.json),
[time-boundary12](../reports/native-cpu-dot8-timeboundary-exact-gate.json),
[actual63/64 controls8](../reports/native-cpu-dot8-newboundary-relative-exact-gate.json),
and [STEP-edge24](../reports/native-cpu-dot8-step-edge-exact-gate.json).
The initial36, including the earlier16, are subsets of100, not additional arrays.
Historical references are explicitly bound through build20's existing bridge;
relative identity does not repair the known absolute numerical failures.

The [exact100 archive](../reports/native-cpu-dot8-exact100-archive.json) preserves
remaining capture metadata, fixtures and frozen lifecycle helper sources.
The subsequent [full relative qualification](../reports/native-cpu-dot8-qualification.json)
and [completed controller](../reports/native-cpu-dot8-qualification-controller.json)
passed. This includes [prefix28](../reports/native-cpu-dot8-qualification-prefix.json),
[suffix35 plus7 cached cases and cancellation/restart](../reports/native-cpu-dot8-qualification-suffix.json),
[CLI5](../reports/native-cpu-dot8-qualification-cli.json),
[nine-case quality](../reports/native-cpu-dot8-qualification-quality.json),
[eighteen-case quality](../reports/native-cpu-dot8-qualification-extended.json),
and [seeded sampled streams](../reports/native-cpu-dot8-qualification-seeded.json).
The [qualification archive](../reports/native-cpu-dot8-qualification-archive.json)
binds complete results and the frozen executed helpers.

Both engines scored **4/9 and10/18**, retaining all baseline wrong answers.
Passing means trajectory agreement and no new regressions on these finite suites,
not universal correctness or improved answer accuracy. Known absolute63/64
numerical failures remain failures. Full qualification preceded the exploratory
timing below; qualification alone does not authorize release.

## Completed exploratory screen: parked

The [frozen design](../tools/experiments/native-projection-dot8/dot8_discovery_design_v1.md)
specified three alternating pairs per suite, baseline first in rounds0/2,
decode12/prefill6 and one warmup per visit. Standard85/452 used32 outputs;
extended1024/2048/3968 used128. The complete
[standard](../reports/native-cpu-dot8-standard-discovery.json) and
[extended](../reports/native-cpu-dot8-extended-discovery.json) reports retain every
visit, workload, token stream and outlier.

The [decision](../reports/native-cpu-dot8-discovery-decision.json) reports a geometric
mean of five median paired decode ratios of **0.9633189**. The fixed rule required
this value above1 and every median whole-request ratio at least0.95. Both conditions
failed: the85-token request median was **0.8682588**. No thresholds changed after
measurement.

| Prompt tokens | Decode median ratio | TTFT median ratio | Request median ratio |
|---:|---:|---:|---:|
|85|0.8279|0.9784|0.8683|
|452|0.9773|0.9874|0.9838|
|1024|0.9734|1.0184|0.9841|
|2048|0.9629|1.0248|1.0067|
|3968|1.0939|1.0114|1.0300|

Ratios above1 favor the candidate: candidate/reference decode throughput and
reference/candidate TTFT/request latency. These are medians of paired ratios.
The favorable3968-token result is retained, as are favorable individual pairs
elsewhere. Three pairs and uncontrolled host activity do not support confidence
intervals, a universal slowdown conclusion or a performance guarantee.

The [controller](../reports/native-cpu-dot8-discovery-controller.json) and
[archive inventory](../reports/native-cpu-dot8-discovery-archive.json) bind full
raw reports, unchanged executed source and design. The fixed candidate is parked;
no tile-size sweep, context threshold, selective rerun or composition follows from
this result. It is not deployed, and no independent confirmation or direct llama
performance claim is authorized by this screen.
