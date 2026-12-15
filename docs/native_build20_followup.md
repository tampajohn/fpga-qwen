# Performance work after build 20

Build 20 remains the selected release baseline. This follow-up keeps CPU-only execution,
FP16 weights/KV, unchanged numerical limits, and original kernels. It does not
restart the previous four-hour timebox or imply that inherited numerical failures
have been fixed.

Investigations run in parallel at the source/review level. Builds, model
runs, numerical calculations and benchmarks run serially under the browser-visible
benchmark guard. Candidates use isolated source/build directories; live sources
and release defaults change only after validation.

The recent projection candidates tested worker scheduling and activation-load
reuse, motivated by buffered profiles. Both are now parked under their respective
preregistered criteria. Their results remain separate from each other and from
the attention-worker experiment; timing ratios are not pooled or multiplied into
a predicted benefit.

The residual-epilogue, dot8, rowqueue, attention-worker, greedy-selector and numerical-repair
investigations below are parked. Their evidence remains useful, but they are not
ongoing release work.

Every candidate needs source/binary-bound correctness evidence before performance
claims. Arithmetic-preserving changes must retain exact baseline trajectories,
including the known failing 63/64 fixtures; arithmetic changes remain subject to
the unchanged absolute numerical gates. Comparative quality checks are not claims
that the small model answers every test correctly. Complete-request latency,
TTFT and decode throughput remain separate metrics, with alternating pairs and
uncertainty reported. A new release requires isolated and live browser checks,
rollback artifacts, current documentation and published evidence.

## Findings and current work

- [Adapter and sampler diagnostics](native_decode_overhead.md) found less than
  1% command residual on the tested 452-token streams. Protocol batching is not
  the current priority. Greedy selection passed standalone equivalence checks, but its exploratory
  end-to-end screen was unfavorable and noisy; that prototype is parked.
- The [fixed attention-worker candidate](native_active_attention_workers.md)
  passed relative exactness, API, lifecycle, quality and seeded-stream checks.
  Independent 20-pair confirmation did not establish a gain: aggregate decode
  ratio 0.9294, 95% interval [0.8402, 1.0061]. The run spanned long gaps and
  substantial host activity; all observations are retained. This candidate is
  parked, with no context threshold fitted or promotion authorized.
- The [projection row queue](native_projection_rowqueue.md) passed its standalone
  concurrency test, compiled arithmetic inspection, full 100-array relative
  comparison, B2 API36, prefix28, suffix35+7, CLI5, conversation trajectories and
  seeded streams. Strict answer scores remain4/9 and10/18. Independent20-pair
  confirmation found aggregate decode ratio1.0603 with95% interval[1.0090,1.1085],
  preserving a positive measured aggregate result. However, the preset decode/request
  regression bounds failed at85/1024/2048; the candidate is parked for promotion.
  This is unresolved context-specific uncertainty, not universal slowdown. All
  context/metric99% intervals and raw pairs remain available, and no context
  threshold was retuned.
- The [eight-row hidden-projection alternative](native_projection_dot8.md) passed
  compiled inspection, an extracted-helper fixture, all100 relative full-logit
  arrays and the full API36 matrix. The initial36 are included in100. Full
  prefix/suffix/lifecycle, quality and seeded qualification also passed, with
  baseline scores4/9 and10/18 unchanged. Its three-pair discovery screen failed
  both fixed advancement conditions: aggregate decode ratio0.9633189 and85-token
  median request ratio0.8682588. The candidate is parked. Favorable3968-token
  medians and all individual pairs remain in the evidence; this is an exploratory
  outcome, not proof of universal regression. No context threshold or tile size
  was retuned, and no release follows.
- [Controlled numerical diagnostics](native_kv_rounding_diagnosis.md) reproduce
  the native and oracle operations exactly on captured inputs. Smaller local
  discrepancies and fewer changed FP16 bins did not consistently improve error
  magnitude. Further speculative arithmetic repairs are parked; finer prefix
  blocks remain held under unchanged acceptance limits.
- The [B1 residual epilogue](native_residual_epilogue.md) passed its896-case
  helper comparison, compiled inspection, full100-array/API36 and lifecycle,
  quality and seeded qualification. Its fixed three-pair screen failed both
  advancement rules: aggregate decode ratio0.9321127 and a failed0.95 median
  request floor. The favorable452-token result and every raw pair are retained.
  This exploratory result parks the candidate; it does not prove universal
  slowdown. No context threshold, selective rerun or parameter sweep follows.

Build 20 remains the selected release. No follow-up candidate has been promoted.
Runtime availability is a separate operational check; these artifacts do not
assert that the localhost server is currently running.
