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
defines the remaining qualification. Full-model checks precede timing, and
inherited Build 20 absolute numerical failures remain unresolved. Build 20
continues serving browser chat.
