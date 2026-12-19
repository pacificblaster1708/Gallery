# How to challenge the proofs

A proof establishes a mathematical claim under its assumptions. A finite experiment can expose a counterexample, a coding error, a loose bound or a broken assumption. Even a perfect audit cannot establish the claim for all inputs or guarantee a gain on real data. Keep these three levels of evidence separate.

1. Read the derivation at the named statement and the corresponding expanded appendix.
2. The command `bash h100.sh campaign N` runs the training grid and all theory cases. The theory queue uses seeds 0, 1 and 2 for each seeded setting. Exact seedless enumerations run once. Tensor calculations use H100s. Enumeration, reference solvers, I/O and combinatorial processing also use the host.
3. Inspect both reports. Preserve negative findings, exceptions and any disagreement between exact and approximate checks.

The exact grid is in `plans/theory.csv`. Run `bash h100.sh theory-plan` and compare counts before submitting. The case hash includes the study, family and all parameters. `bash h100.sh theory-status` checks saved evidence. `bash h100.sh theory-collect` verifies the recorded device, evidence digest, code identity, case coverage and row counts. The theory ZIP contains one CSV per family, a ledger and per-case JSON. Preserve a failed input and exception for investigation. Do not average a numerical contradiction into successful rows.

| Study | Family | Constructed cases |
|---|---|---:|
| Gallery | `ap` | 162 |
| Gallery | `capacity` | 162 |
| Gallery | `corners` | 180 |
| Gallery | `inclusion` | 36 |
| Gallery | `wiring` | 60 |
| **Total** | | **600** |

## Gallery

See the appendix sections *Translation proofs*, *Pending pulses*, *Tests of the guarantees*, *How much clock simulation does a search require?*, *From a gap to a precision guarantee* and *A hard limit on outgoing pulses*.

| Statement | Independent check | What would contradict it |
|---|---|---|
| Sharp gap bound | `corners` enumerates every endpoint vector for up to twelve wires. Compare the greatest possible change of a relative distance with twice the clipped query displacement. Check the original archive separately. | A box disagreement or a larger observed change. A strict inequality on a correlated archive is allowed. |
| Optimal wiring and unequal reliability | `wiring` enumerates permutations and legal output times for each tiny clock. Four prices, four constraint sets and clean, erasure, heterogeneous and jitter channels. It compares optima and checks the uniform-erasure special case. | An admissible cheaper translator. Different minimizers of the same cost are allowed. |
| Simultaneous inclusion and nested retrieval | `inclusion` compares the rank event with inclusion at every deadline, including a data-dependent stop. Check leave-one-out ranks, ties and an intentionally changed law. | Loss of a required neighbor while the deterministic event holds. A frequency change outside exchangeability tests assumptions. |
| Shared completion | `corners` exhausts completions with shared latent coordinates. Compare exact maxima and retained winners. Use the separate future-query analysis on real primary runs. | Loss of a possible target, an increase in a nested survivor set or a wrong maximum on a Cartesian product. |
| Constant segment with incoming charge | `tests/test_static.py` and `bash h100.sh verify 1` compare explicit stepping with the closed form, including initial residue, nonpositive drives and overshoot. `collapsed` in the benchmark logs differences on frozen weights. | An exact-arithmetic contradiction. Floating-point differences near a boundary require an implementation audit and remain reportable. |
| Extremal rankings and unlabeled precision limit | `ap` exhausts nonempty binary relevance assignments, integer box errors and all cutoffs on two to seven records. Stable tie breaking is held fixed. | Any endpoint mismatch or a change above the unlabeled bound. A loose interval need not be informative in practice. |
| A fixed output with two backward rules | `tests/test_alternatives.py` compares all triples over ten levels and four step counts. Check the two winner indices, the hard count, both Jacobians from automatic differentiation and their squared distance. Repeat a two-edge probe in H100 preflight. | A hard forward difference at fixed weights, or a local derivative inconsistent with detached resets. Trained models are allowed to diverge. |
| Peak output traffic | `capacity` covers 2 to 7 wires, three clock lengths and three input laws. Enumerate full permutations for both action sets and every cap. Check smaller cases again with every subset. Construct an arrival vector that realizes the maximum, verify packet decoding and test diminishing savings. | A better legal matching, any traffic violation or an increasing marginal gain for the optimized surrogate. The same statement for AP is not predicted. |

The deterministic bound concerns a relaxed set. A legal spike process can generate only a subset of the relaxed completions. The assignment minimizes the stated surrogate. A learned projection or a new search index can still achieve higher retrieval quality. No probability guarantee follows after choosing a deadline outside the calibrated family.

## Reporting rules

After `theory-collect`, open `diagnostics.csv` in the separate theory archive. Each row names its source CSV, line number including the header, first attaining case, number of ties and full-precision maximum. Each study has a standalone `*-checks.tex`. A blank tolerance denotes a descriptive comparison, such as observed harm or a pointwise boundary. Exact residuals are checked individually. The collector stops on a violated tolerance. Keep the failing output for diagnosis.


- Count trials, comparisons and independent training seeds in separate columns. Repeated algebraic constructions and overlapping records cannot substitute for independent fits.
- For exact tests report maximum discrepancy, count examined and count failed. For floating optimization keep solver tolerances from the source, absolute residuals, the witness, feasibility and the case ID. A failed assertion stops the worker.
- Report potential failures of assumptions separately from violations of an implementation invariant. Show width and decision utility beside coverage. A trivial interval or an always-declining rule can look safe.
- Avoid selecting the strongest result from a large secondary grid and reporting it as the main outcome. Any unplanned change deserves a new output root and an explicit exploratory label.
