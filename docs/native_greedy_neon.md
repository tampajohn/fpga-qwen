# Experimental greedy NEON selector

This isolated build20-based candidate scans four logits per instruction group while retaining the lowest token ID for equal maxima, including signed zero. It rejects any NaN or infinity and falls back to the original scalar scan whenever FPCR is nonzero. Chat scoring, RNG, model math, and weight layout remain unchanged. This is not deployed and has no measured speed claim.

The root-run standalone test passed **879 cases**, including six real full-vocabulary vectors, adversarial ties/nonfinite/subnormal cases, nondefault FPCR rounding and flush modes with restoration, and seeded chat histories. The contract is token/error equivalence, not identical floating-point sticky exception flags. Inspection of the actual linked binary confirms NEON loads/comparisons/selects, accumulated nonfinite checks, integer lowest-ID tie resolution, and the scalar FPCR fallback.

Fresh baseline20 controls passed **eight full-logit arrays** at contexts452 and3968; greedy/suffix trajectories35+7, suffix CLI5, and seeded stream controls also passed. These are diagnostic relative checks, not the full100-array release matrix or an independent numerical repair. The inherited baseline numerical limitations remain.

The first validation attempt failed before model inference because a three-ID teacher continuation was supplied to a capture requiring exactly one. That failure and controller are preserved. V2 uses the pinned first teacher ID, fresh destinations, and the same candidate binary; its complete validation passed. No failed sample was discarded from a speed test—no timing had started.

Complete evidence and exact source/controller/disassembly snapshots are linked by the [archive inventory](../reports/native-cpu-greedy-neon-v2-archive.json). Native stage profiling suggested only a small possible target (about2% for greedy selection on one workload); it is not an achieved end-to-end gain. Exploratory timing and any eventual release decision remain separate.

## Exploratory outcome: parked

The separate three-pair standard-context screen completed and did **not** establish a benefit. At85 prompt tokens, paired decode ratios were1.2167,0.6016,0.9566 (median0.9566); median paired request ratio was1.0046. At452 tokens, decode ratios were0.7587,0.7492,1.5572 (median0.7587); median request ratio was0.9154. Ratios above1 favor the candidate. These few, highly variable observations do not establish universal regression or explain the variability.

The candidate is **parked**: no full100-array qualification, confirmation run, or release is justified by this screen. Passing879 correctness cases does not demonstrate a performance improvement. The [complete discovery report](../reports/native-cpu-greedy-neon-v2-standard-discovery.json), [controller](../reports/native-cpu-greedy-neon-v2-discovery-controller.json), and [decision record](../reports/native-cpu-greedy-neon-v2-screen-decision.json) retain all visits and outliers; no samples were removed or pooled with another experiment.
