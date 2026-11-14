# Experimental greedy NEON selector

This isolated build20-based candidate scans four logits per instruction group while retaining the lowest token ID for equal maxima, including signed zero. It rejects any NaN or infinity and falls back to the original scalar scan whenever FPCR is nonzero. Chat scoring, RNG, model math, and weight layout remain unchanged. This is not deployed and has no measured speed claim.

The root-run standalone test passed **879 cases**, including six real full-vocabulary vectors, adversarial ties/nonfinite/subnormal cases, nondefault FPCR rounding and flush modes with restoration, and seeded chat histories. The contract is token/error equivalence, not identical floating-point sticky exception flags. Inspection of the actual linked binary confirms NEON loads/comparisons/selects, accumulated nonfinite checks, integer lowest-ID tie resolution, and the scalar FPCR fallback.

Fresh baseline20 controls passed **eight full-logit arrays** at contexts452 and3968; greedy/suffix trajectories35+7, suffix CLI5, and seeded stream controls also passed. These are diagnostic relative checks, not the full100-array release matrix or an independent numerical repair. The inherited baseline numerical limitations remain.

The first validation attempt failed before model inference because a three-ID teacher continuation was supplied to a capture requiring exactly one. That failure and controller are preserved. V2 uses the pinned first teacher ID, fresh destinations, and the same candidate binary; its complete validation passed. No failed sample was discarded from a speed test—no timing had started.

Complete evidence and exact source/controller/disassembly snapshots are linked by the [archive inventory](../reports/native-cpu-greedy-neon-v2-archive.json). Native stage profiling suggested only a small possible target (about2% for greedy selection on one workload); it is not an achieved end-to-end gain. Exploratory timing and any eventual release decision remain separate.
