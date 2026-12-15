# Residual epilogue qualification adapters

Prepared source only from the completed dot8 qualification adapters. No adapter, syntax check, model run or numerical test was executed by the preparation agent. Root must execute and inspect terminal results.

Builder output is `build/native-cpu/residual-epilogue-b1-v1-build/qwen_cpu`; `tools/build_native_cpu.py` fixes the executable basename to qwen_cpu and writes manifest.json alongside it.

Run from repository root, serially, stopping at any failure:

```sh
.venv/bin/python build/native-cpu/run_residual_epilogue_validation_v1.py
bash build/native-cpu/run-residual-epilogue-b1-v1-exact-gates.sh
.venv/bin/python build/native-cpu/run-residual-epilogue-b1-v1-newboundary.py
.venv/bin/python build/native-cpu/run-residual-epilogue-b1-v1-step-edges.py
.venv/bin/python build/native-cpu/run_residual_epilogue_qualification_v1.py
```

Each controller owns per-stage benchmark guards; do not wrap the controller in another guard. Outputs are exclusive/immutable: a failed controller must be inspected and any continuation explicitly adapted, not blindly restarted. Freeze candidate, helpers and controls while these run.

Initial validation captures fresh candidate arrays at85/452/1024/2048/3968, with two repeats each and8/4/2/2/2 positions respectively:36 arrays. It reuses the immutable build20 references captured during rowqueue qualification and verifies their prior gate bindings. There is no old dot8 initial85 dependency. API validation covers36 prefix/commit cases at workers1/12/64 and prefixes0/1/511/512/513/3966.

The historical ordinary gate reuses those36 candidate arrays and adds tiny and511/512/513 captures for56 total. Time boundaries add12, actual63/64 add8, ordinary STEP edges add24:100 total, not136. Older19 controls are explicitly bridged to20 by active8_baseline_bridge.py; STEP controls reuse immutable active8 build20 references. No model reruns are needed for baseline captures unless their bindings fail.

Remaining qualification includes prefix28, suffix35+7 with cancellation/restart, CLI5, fixed quality9 and extended18 exact trajectories, and six seeded cases at seeds42/1337 with two repeats and20 requested tokens. Relative quality equivalence does not imply all answers are correct. Known build20 absolute63/64 oracle failures remain inherited and disclosed.

check_residual_epilogue_qualification_v1.py validates all full-gate evidence and candidate bindings; it additionally checks candidate source hashes, the build20 binary manifest, API case count and seeded case count. It grants no release authorization. Standalone comparator and compiled assembly evidence are separate prerequisites owned by root. No discovery or timing adapter is included; design requires full qualification before timing.
