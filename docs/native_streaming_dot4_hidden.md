# Streaming SIMD hidden projections

This independent Build 20 candidate uses two 16-lane FP32 accumulator vectors
for four output rows, preserving the original eight partial sums per output.
Interleaved FP16 weights add 840 MiB of immutable storage. Canonical weights,
batched prefill, B2 verification, vocabulary projection and scheduling remain
unchanged. Each aligned worker/matrix range enters streaming mode once; scalar
boundary rows use the original kernels.

The actual-Pool comparator passed 240 cases comprising 1,680 jobs, including
1,644 streamed ranges and 8,688 fallback ranges. Twenty-four protected-end memory
cases and seven invalid-shape cases also passed. The machine exercised 16-lane
streaming; wrong-hardware-vector-length fallback remains source-reviewed and
untested. Disabled and missing-pack fallback paths were executed.

The model executable built successfully. Its inspected column loop contains
the intended two FMA chains and conversions, with no calls or stack spills.
The exact reduction still uses 64 bytes of scratch per four output rows; ABI
saves and streaming transitions also remain. These observations establish
neither model correctness nor speed.

The [initial evidence](../reports/native-cpu-streaming-dot4-hidden-initial-validation.json)
records the retrospective test observations, build and compiled-code review.
The [frozen design](../tools/experiments/native-streaming-dot4-hidden/source/design.md)
defines the remaining qualification.

The completed [initial model controller](../reports/native-cpu-streaming-dot4-hidden-initial36-controller.json)
passed [36 complete vocabulary-array comparisons](../reports/native-cpu-streaming-dot4-hidden-initial36-exact.json)
across85/452/1024/2048/3968-token prompts, two repeats each, decode12/prefill6.
Candidate captures are fresh; the reference metadata is reused from immutable
pristine Build 20 captures, despite their local rowqueue experiment path names.
These36 arrays are a subset of the pending full100-array gate, not additional data.

The [B2 API matrix](../reports/native-cpu-streaming-dot4-hidden-verify-api.json)
passed36 prefix/commit cases at workers1/12/64 and prefixes0/1/511/512/513/3966.
It compiles the same core/header with its own harness, separately from the chat
executable. The [ready metadata check](../reports/native-cpu-streaming-dot4-hidden-packed-metadata.json)
also passed for all five fresh processes: streaming eligibility true,880,803,840
packed bytes, and positive finite reported packing time. Eligibility and payload
accounting do not independently prove every worker range streamed, measure RSS,
or establish startup overhead or inference speed.

The [initial36/API archive](../reports/native-cpu-streaming-dot4-hidden-initial36-api-archive.json)
binds the completed reports and captures, with links to existing exact baseline
metadata copies. Full qualification remains pending: boundaries, worker partitions,
prefix/suffix lifecycle, quality and seeded trajectories. No timing claim or
promotion follows. Inherited Build 20 absolute numerical failures remain unresolved;
Build 20 continues serving browser chat.
