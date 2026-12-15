# Prepared qualification adapters — streaming dot4 hidden v1

Source preparation only. Preparing agent has not executed, syntax-tested or built these adapters. Candidate engine/tests and other candidates' adapters are unchanged. New adapters derive from the reviewed hidden-rowpack4 controllers, preserving their counts and explicit baseline bridges.

Root runs the following sequentially from the repository root, after guarded standalone/Pool/build/assembly checks. Controllers launch their own guarded stages; do not wrap those controllers in an outer benchmark guard. The report-only metadata checker is separately guarded. No command below measures performance or promotes a build.

```sh
.venv/bin/python build/native-cpu/run_streaming_dot4_hidden_validation_v1.py
.venv/bin/python tools/benchmark_guard.py --name 'Check streaming dot4 hidden ready metadata' -- .venv/bin/python build/native-cpu/check_streaming_dot4_hidden_metadata_v1.py
bash build/native-cpu/run-streaming-dot4-hidden-v1-exact-gates.sh
.venv/bin/python build/native-cpu/run-streaming-dot4-hidden-v1-newboundary.py
.venv/bin/python build/native-cpu/run-streaming-dot4-hidden-v1-step-edges.py
.venv/bin/python build/native-cpu/run-streamingdot4-worker-boundaries-v1.py
.venv/bin/python build/native-cpu/run_streaming_dot4_hidden_qualification_v1.py
```

Executable is `build/native-cpu/streaming-dot4-hidden-v1-build/qwen_cpu`. All output paths are new and guarded against overwrite.

Initial validation executes fresh candidate captures at85/452/1024/2048/3968 and compares36 arrays with immutable build20 reference captures from the rowqueue experiment. API36 follows. Those36 arrays are reused inside historical56; they are not additional unique arrays. Twelve time-boundary, eight actual63/64 and twenty-four STEP comparisons yield the main100-array gate. Historical build19 controls retain explicit build20 bridges; initial36 and STEP controls are direct build20. Existing absolute NumPy failures remain disclosed.

Worker partition coverage reuses the12-worker tiny capture and records fresh1/2/6/64-worker captures. Its40-array comparison permits only decode-worker count differences against the explicitly bridged tiny reference. Eight arrays are reused from historical56. It is a separate coverage gate, not40 unique additional arrays.

The metadata gate is intentionally **hardware-specific** for this SME evaluation on this machine. Each of the five fresh initial processes must report:

- `streaming_hidden_enabled` exactly true;
- integer `streaming_hidden_cache_bytes` exactly880,803,840 (840MiB);
- finite positive `streaming_hidden_startup_seconds`;
- ready position0,12decode/6prefill, CPU and noPyTorch.

All five worker-partition capture processes must also report the same eligibility/payload/positive-time fields, with their expected worker counts. Correct fallback-only execution on other hardware does not meet this candidate's path requirement. Eligibility is a constructor/dispatch flag, not proof every worker range used SME; actual Pool evidence and compiled routing review remain separate prerequisites. The startup fields do not independently measure RSS, total startup overhead or speedup.

The aggregate checker requires initial-related metadata and worker reports as well as exact100/API36. It binds metadata inputs and verifies the five context records and their eligibility/payload/time constraints again. Final controller then checks prefix28, suffix35+7 plus cancellation/restart, CLI5, quality9+18 trajectories and seeded streams. Quality equivalence does not imply every answer is correct.

A separate frozen timing plan may be prepared only after qualification. No automatic deployment, performance claim or absolute oracle pass follows from these adapters.
