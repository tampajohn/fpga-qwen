# Experimental eight-row hidden projection kernel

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

Dot8 remains queued behind rowqueue qualification. Broader exactness, actual63/64
fixtures, B2 API, prefix/suffix/lifecycle, quality and seeded-stream checks still
remain before release qualification. Known baseline absolute numerical failures
are unresolved. No timing has been performed or improvement established, and
build20 remains the selected release.
