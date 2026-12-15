# Residual epilogue discovery screen, frozen before timing

Compare immutable residual-epilogue-b1-v1 against pristine build20, using the
existing benchmark_native_cpu.py. This is the fixed ordinary B1 O/down residual epilogue: each original dot
reduction completes before a separate FP32 addition into the existing x row.
Original dot4 grouping, vocabulary projection and static worker slices remain.
It is not composed with rowqueue, active8, or any other experimental change.
Physical workers remain12 decode/6 prefill; FP16 weights/KV and CPU-only execution
are unchanged. No affinity, crossover threshold or tile-size search is introduced.

Require full qualification before timing: the current fail-closed validate(full=True)
result must equal qualification.json exactly. Also bind initial36/API36, the896-case
standalone observation and its current artifact hashes, compiled worker inspection and both
binary/manifests. The standalone record is retrospective, not compile-time provenance.
Full relative qualification preserves known failing absolute63/64 outputs; it does
not establish an independent oracle pass or universally correct answers.

Run standard85/452 with32 outputs first, then extended1024/2048/3968 with128 outputs.
Each suite has three new paired rounds: baseline first in rounds0/2, candidate first
in round1, with one warmup per visit/profile. Use the unchanged historical fixtures.
Preserve all raw visits, token IDs, EOS/work checks and outliers. Incomplete/error
reports are failures for review, not permission to replace selected observations.

The fixed exploratory triage rule advances only when the equal-weight geometric
mean of the five median paired decode ratios exceeds1 AND every median whole-request
ratio is at least0.95. Decode ratio is candidate/reference throughput; TTFT/request
ratios are reference/candidate latency. Report all three metrics at all contexts.
No confidence or performance claim follows from three pairs. No rows, contexts or
samples may be dropped, and no tile size or context threshold may be tuned after
seeing results. Failed triage parks the candidate; positive triage permits a fresh
independent confirmation only. Discovery samples do not enter that confirmation.

The controller freezes this design, itself, helpers, qualification, fixtures,
checkpoint, weights and binaries at runtime; it checks them after both suites.
Model work and final triage execute under separate benchmark guards. Raw reports
remain intact. Native timers exclude reset/mode and process startup/warmup; host
activity, placement and thermal effects remain uncontrolled.

This screen cannot authorize promotion. Independent confirmation, a direct tuned
llama comparison, and browser/release gates remain separate. Build20 stays selected.
