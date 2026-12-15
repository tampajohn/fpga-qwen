# Local streaming SIMD capability probe

The local Apple ARM machine reported SME and SME2 support. Apple clang 21
compiled a small locally streaming FP32 multiply-add probe with `-mcpu=native`;
the guarded executable passed and reported 16 FP32 lanes (512 bits). Disassembly
contains streaming-mode entry/exit and a predicated vector multiply-add.

The [observation record](../reports/native-cpu-streaming-simd-capability.json)
preserves the command, compiler, observed result and retrospective artifact
hashes. The [source](../tools/experiments/native-streaming-simd/sme-capability-probe-v1.cpp)
checks the local SME capability before entering streaming mode. An attempted
`hw.optional.arm.FEAT_SME_F32F32` query returned an unknown OID; that is not
evidence that the corresponding instruction capability is absent.

A subsequent isolated four-row semantic probe passed all 63,488 finite FP16
conversion encodings, two infinities, 2,046 NaN classification checks, 256
pairwise-reduction cases, and 192 kernel cases. Low/high partial accumulators and
final outputs matched the original NEON implementation bitwise. FPCR remained
zero; no NaN payload differences were observed. The
[semantic observation](../reports/native-cpu-streaming-dot4-semantics.json) and
[test source](../tools/experiments/native-streaming-simd/dot4-v1/probe.cpp) preserve
the scope. This adds single-thread arithmetic evidence, not Pool, model, or speed
evidence. It uses a different packed layout from the separate rowpack experiment.

The original probe is a capability check, not a model kernel or benchmark. Neither
probe establishes full model equivalence, throughput, or energy use.
The serving engine remains unchanged. Any wider-vector projection experiment
still needs an explicit lane-to-output mapping, preserved accumulation/reduction
order, runtime feature handling, and the existing model acceptance gates.

Arm documents compiler-managed streaming interfaces in the
[ACLE specification](https://arm-software.github.io/acle/main/acle.html) and
[streaming-mode guide](https://learn.arm.com/learning-paths/cross-platform/multiplying-matrices-with-sme2/3-streaming-mode/).
