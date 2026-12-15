# Performance work after build 20

Build 20 remains the selected release baseline. This follow-up keeps CPU-only execution,
FP16 weights/KV, unchanged numerical limits, and original kernels. It does not
restart the previous four-hour timebox or imply that inherited numerical failures
have been fixed.

Investigations run in parallel at the source/review level. Builds, model
runs, numerical calculations and benchmarks run serially under the browser-visible
benchmark guard. Candidates use isolated source/build directories; live sources
and release defaults change only after validation.

The current source hypotheses target projections, where buffered profiling found
most short-context model wall time:

1. **Fixed projection row queue.** Workers claim 64-row hidden-projection blocks
   and 256-row vocabulary blocks through a per-job cursor. This tests scheduling
   without changing physical worker counts or per-output arithmetic. Full relative
   qualification and a fixed five-context exploratory screen passed their gates.
   Independent confirmation remains required; no block-size tuning or context
   threshold is selected.
2. **Eight-row hidden-projection kernel.** A separate isolated candidate shares
   activation loads across eight rows while retaining each output's arithmetic
   order, original static scheduling and vocabulary kernel. Register pressure and
   spills must be inspected before assuming any benefit. It is not composed with
   the row queue or attention-worker experiments.

The attention-worker, greedy-selector and numerical-repair investigations below
are parked. Their evidence remains useful, but they are not ongoing release work.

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
  seeded streams. Strict answer scores remain4/9 and10/18. Its three-pair exploratory
  screen met the fixed advancement rule: geometric mean decode ratio 1.086236,
  with all median request ratios at least 0.95. This is promising exploratory
  evidence, not an established speedup: unfavorable contexts/pairs are retained,
  and independent confirmation remains required.
  The [eight-row hidden-projection alternative](native_projection_dot8.md) passed
  compiled inspection, an extracted-helper fixture and an initial 16-array check
  on one 85-token prompt. It remains queued, without full qualification or timing.
- [Controlled numerical diagnostics](native_kv_rounding_diagnosis.md) reproduce
  the native and oracle operations exactly on captured inputs. Smaller local
  discrepancies and fewer changed FP16 bins did not consistently improve error
  magnitude. Further speculative arithmetic repairs are parked; finer prefix
  blocks remain held under unchanged acceptance limits.

Build 20 remains the selected release. No follow-up candidate has been promoted.
Runtime availability is a separate operational check; these artifacts do not
assert that the localhost server is currently running.
