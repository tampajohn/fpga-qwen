# Experimental projection row queue

**Parked for promotion after independent confirmation.** The five-context
aggregate decode ratio was1.0603 with95% interval[1.0090,1.1085], but the preset
per-context regression bounds were not met. Build20 remains selected. This is
positive aggregate evidence with unresolved context-specific risks, not a
universal slowdown. The complete result and all metric intervals appear below.

This isolated build20 candidate changes how workers claim ordinary single-token
projection rows. Each job has one atomic cursor: workers claim fixed blocks of
64 rows for hidden projections or 256 rows for the vocabulary head. The physical
worker counts remain 12 for decode and 6 for prefill. The final vocabulary
projection after prefill also uses the queue. Batched projections, B2 verification,
weight/KV formats and per-output arithmetic remain unchanged.

Buffered profiles motivated examining projections, but did not establish that
static worker partitions were the bottleneck. Dynamic claims add contention and
change cache ownership; small output matrices have only 16 blocks to distribute.
This is a scheduling hypothesis, with no promised speedup or core placement.
It is separate from the parked eight-worker attention candidate and the separate
[eight-row hidden-projection kernel experiment](native_projection_dot8.md).

The standalone concurrency test passed 960 jobs and checked 13,108,000 rows with
1/6/8/12/64 workers. It covers empty/odd ranges, matrix boundaries, idle wakeup,
callback exceptions and subsequent reuse. The exception's executing worker is
scheduler-selected; the test does not guarantee separate caller/worker exceptions.
Its stored observation is retrospective, not compile-time provenance.

Source hashes bind the candidate to build20. Both build manifests record identical
Apple clang 21 versions and optimization flags. Inspection of emitted scalar/dot4
conversion, FMA and reduction sequences found equivalence after consistent register
renaming. This excludes zero-width fallback reductions and does not prove complete
address/control-flow equivalence or runtime performance.

Full relative qualification passed: **100 complete vocabulary-logit arrays**,
the 36-case B2 API matrix across 1/12/64 workers, 28 prefix cases, suffix35+7 with
cancellation/restart, five suffix CLI cases, and seeded full-stream comparisons
with seeds42/1337 and two repeats. The initial36 arrays at
85/452/1024/2048/3968 are a reused subset of100, not an additional36. Seeded
requests allow up to20 outputs and respect EOS.

Both conversation suites preserved build20 trajectories. Strict answer scores
remain **4/9 and10/18**, not universally correct answers. Known absolute numerical
failures at63/64 tokens remain unresolved. This qualification does not establish
performance, independent absolute accuracy or browser release acceptance.

The preregistered screen uses three alternating pairs, baseline first, with one
warmup per visit: 32 outputs at 85/452 tokens and 128 outputs at 1024/2048/3968.
All pairs remain in the reports. Advancement requires the geometric mean of the
five median paired decode ratios to exceed 1, with every median whole-request
ratio at least 0.95. No block-size sweep, context threshold, outlier removal or
automatic release is allowed. A favorable screen still requires full qualification
and fresh independent confirmation.

The [initial archive inventory](../reports/native-cpu-rowqueue-initial-archive.json) binds
the source, build, stress observation, assembly review, controllers, fresh captures
and API results. Raw arrays and weights remain local; their paths and hashes are
retained in the reports. Snapshots preserve original execution paths and are not
relocated runnable controllers.

The [full qualification archive](../reports/native-cpu-rowqueue-qualification-archive.json)
binds the final lifecycle, seeded and qualification reports to the initial,
exact-matrix and completed lifecycle-stage inventories. The
[confirmation design](../tools/experiments/native-projection-rowqueue/rowqueue_confirmation_design_v1.md)
specifies twenty fresh paired rounds per standard/extended suite, separate from
the exploratory observations. Both suites completed; the result is below.

Build20 remains the selected release; this candidate is not deployed.

## Completed exploratory screen: proceed to full qualification

The complete [standard32](../reports/native-cpu-rowqueue-standard-discovery.json)
and [extended128](../reports/native-cpu-rowqueue-extended-discovery.json) reports
retain all three alternating pairs per context. The [decision record](../reports/native-cpu-rowqueue-discovery-decision.json)
applies the fixed triage rule: the geometric mean of the five median paired
decode ratios was **1.086236**, and every median complete-request ratio was at
least 0.95. This permits further qualification; it does not establish a speedup.

| Prompt tokens | Decode median ratio | TTFT median ratio | Complete-request median ratio |
|---:|---:|---:|---:|
|85|1.2865|0.9993|1.1945|
|452|1.0754|1.0243|1.0421|
|1024|0.9970|0.9761|0.9868|
|2048|1.0526|0.9679|1.0257|
|3968|1.0416|0.9639|1.0048|

Ratios above 1 favor the candidate. These are medians of paired ratios, not
quotients of aggregate medians. The 1024-token median decode/request result and
several TTFT medians remain unfavorable. Individual pairs include slower requests
at 452/1024/2048/3968; none were removed. Standard and extended suites ran
sequentially, each starting baseline first. Three pairs and uncontrolled host
activity do not support confidence, equivalence or general performance claims.

The [controller report](../reports/native-cpu-rowqueue-discovery-controller.json)
and [discovery archive](../reports/native-cpu-rowqueue-discovery-archive.json) bind
the frozen source and full raw reports without modifying their contents.
Independent confirmation followed completed functional qualification.
No exploratory samples were pooled into that confirmation; no
block-size or context-threshold tuning follows from these results. Build20 remains
the selected release; the row queue is not deployed.

## Independent confirmation: aggregate gain, advancement gate failed

The complete [standard32](../reports/native-cpu-rowqueue-standard-confirmation.json)
and [extended128](../reports/native-cpu-rowqueue-extended-confirmation.json) runs
each retained20 fresh paired rounds. The
[frozen analysis](../reports/native-cpu-rowqueue-confirmation-analysis.json) found
an equal-weight geometric mean of five context median decode ratios of
**1.0603437**, with95% percentile interval **[1.0089501,1.1084954]**. This supports
an aggregate gain for this measured comparison; it is not a universal6% gain or
a comparison against llama.

Every table cell gives the median paired speed ratio followed by its99% interval.
Ratios above1 favor the candidate. Decode uses candidate/reference throughput;
TTFT and request use reference/candidate latency.

| Prompt tokens | Decode ratio [99% interval] | TTFT ratio [99% interval] | Request ratio [99% interval] |
|---:|---:|---:|---:|
|85|0.9870 [0.8698,1.0640]|1.0060 [0.9420,1.0958]|0.9903 [0.9011,1.0529]|
|452|1.0903 [1.0103,1.3615]|0.9987 [0.9366,1.0586]|1.0223 [1.0045,1.2472]|
|1024|1.0391 [0.9258,1.1484]|1.0037 [0.9746,1.0263]|1.0103 [0.9567,1.0651]|
|2048|0.9992 [0.8369,1.1347]|0.9916 [0.9720,1.0079]|0.9775 [0.9419,1.0379]|
|3968|1.1998 [1.0086,1.4840]|0.9993 [0.9858,1.0129]|1.0270 [0.9809,1.0755]|

The frozen advancement rule required the primary95% lower bound above1 and
**every decode and request99% lower bound above0.95**. The first condition passed.
The second failed at85 tokens for decode/request,1024 for decode, and2048 for
decode/request. These intervals leave material regressions unexcluded; they do
not prove those regressions occur universally. TTFT intervals are reported in
full and were not part of that advancement rule.

The analyzer resamples whole paired rounds jointly within each suite and draws
the two sequential suites independently. Five99% intervals give nominal95%
Bonferroni coverage within each metric family, not simultaneous coverage across
all three families. Twenty pairs and percentile bootstrap do not eliminate
host activity, thermal, placement, sleep or cross-suite dependence. All observations
remain included and no discovery samples enter the confirmation estimates.

The [confirmation archive](../reports/native-cpu-rowqueue-confirmation-archive.json)
binds both raw reports, controller, analysis and frozen sources. The candidate is
**parked for promotion under the preregistered criteria**. No retuned context
threshold, block size, selective rerun or release follows from this result.
Work continues on the separate eight-row projection candidate.
