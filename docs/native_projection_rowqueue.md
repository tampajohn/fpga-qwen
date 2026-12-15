# Experimental projection row queue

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
It is separate from the parked eight-worker attention candidate and the source-only
eight-row hidden-projection kernel experiment.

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

The initial fresh build20 comparison passed **36 complete vocabulary-logit arrays**
across 85/452/1024/2048/3968 prompt tokens. The full B2 API acceptance matrix also
passed: 36 prefix/commit cases across 1/12/64 workers. These are exploratory
prerequisites, not the full historical 100-array
release gate, conversation-quality, seeded sampling, prefix/suffix or browser
acceptance. Known absolute numerical failures at 63/64 tokens remain unresolved.

The preregistered screen uses three alternating pairs, baseline first, with one
warmup per visit: 32 outputs at 85/452 tokens and 128 outputs at 1024/2048/3968.
All pairs remain in the reports. Advancement requires the geometric mean of the
five median paired decode ratios to exceed 1, with every median whole-request
ratio at least 0.95. No block-size sweep, context threshold, outlier removal or
automatic release is allowed. A favorable screen still requires full qualification
and fresh independent confirmation.

The [archive inventory](../reports/native-cpu-rowqueue-initial-archive.json) binds
the source, build, stress observation, assembly review, controllers, fresh captures
and API results. Raw arrays and weights remain local; their paths and hashes are
retained in the reports. Snapshots preserve original execution paths and are not
relocated runnable controllers.

Build20 remains the selected release; this candidate is not deployed.
