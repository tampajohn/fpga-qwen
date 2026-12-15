# Streaming dot4 hidden discovery screen, frozen before timing

Compare immutable streaming-dot4-hidden-v1 against pristine build20 using the existing benchmark_native_cpu.py. Independent ordinary B1 hidden projections use exactly four output rows and two16-lane SME FP32 accumulator chains, exact FP16 low/high-interleaved auxiliary packing, original column/reduction order and static worker ranges. Head, B2, batched projection, residual passes and sampling remain unchanged. No other experimental candidate is composed. Both use12decode/6prefill, FP16 weights/KV and CPU-only execution. No affinity, context threshold, tile sweep or tuning follows observed scores.

Full qualification is a hard prerequisite: current validate(full=True) must equal qualification.json exactly. Bind initial36/API36 and all aggregate reports, including main100 and worker40 (eight worker arrays reused, therefore132 unique main+worker arrays), prefix/suffix/CLI/quality/seeded evidence and hardware-specific840MiB ready metadata. Exact baseline equivalence retains the known absolute63/64 NumPy failures; it is not an independent absolute pass or universal answer correctness.

Also bind reports/native-cpu-streaming-dot4-hidden-initial-validation.json and every listed artifact: actual Pool240cases/1680jobs,1644streamed/8688fallback ranges,24guard-page cases,7invalid shapes, successful guarded compile/run, and actual candidate compiled inspection. The model manifest must equal the observation's build record. Required compiled observations are two independent16-laneFMLA chains, even/odd conversion, replicated activation loads, exact final reduction, no column-loop spills/calls, one normal transition pair per range and worker width check before output writes. ABI/scratch overhead remains. Forced wrong-vector-length execution is explicitly untested.

Bind the original single-thread semantic report and all its artifact hashes:16FP32lanes,63,488finite conversions,2infinities,2,046NaN classifications,256reduction cases and192kernels. Both standalone reports are retrospective root-observed evidence with hashes after execution, not compile-time attestation. They supplement rather than replace full model qualification.

Run standard85/452 with32outputs first, then extended1024/2048/3968 with128outputs. Each suite receives three fresh paired rounds: baseline first in rounds0/2, candidate first in round1, with one warmup per visit/profile. Preserve historical fixture token IDs and every raw visit, output, EOS/work check and outlier. Incomplete/error reports require review, not selective replacement.

Fixed exploratory rule: advance only if the equal-weight geometric mean of all five median paired decode ratios exceeds1 AND every median whole-request ratio is at least0.95. Decode is candidate/reference throughput; TTFT/request ratios are reference/candidate time. Report all three metrics for every context. Three pairs establish no confidence interval or performance claim. No context, row or outlier may be dropped. Failure parks this fixed candidate; passing permits fresh independent confirmation only. Discovery samples do not enter confirmation.

The controller freezes itself, this design, helpers, qualification and prerequisite artifacts, fixtures, checkpoint, weights and binaries at runtime; it checks them after both suites and again before/after guarded analysis. Workloads and analysis use separate benchmark guards. No outer guard around the controller. No model execution, arithmetic analysis or syntax test was performed by the preparing agent.

This candidate adds880,803,840bytes(840MiB) immutable packed payload plus allocator/page costs. Constructor packing time and memory cost are outside timed requests and cannot be represented as free. Native reset/mode, startup and warmup remain excluded by the unchanged timers. Host activity, placement and thermal effects remain uncontrolled.

This screen cannot authorize promotion. Independent confirmation, fresh direct tuned-llama comparison and browser/release gates remain separate. Build20 stays selected.

Root command after source/syntax review:

    .venv/bin/python build/native-cpu/run_streaming_dot4_hidden_discovery_v1.py
