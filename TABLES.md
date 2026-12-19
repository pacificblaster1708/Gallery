# From H100 outputs to the paper

Read the PDF caption before copying any value. The row labels below refer to the frozen draft. If LaTeX moves a float, the source label in the second column still identifies it, with the prefix `tab:`. The main ZIP puts the CSV and TeX files under `report/`. The constructed-case ZIP uses `theory/`. It has a separate ledger. Publication tables in the paper stay blank.

## Selection and units

- The default configuration has `mode=spike`, width 128, `q=32`, local encoding, one preview bit, 1,024 points or 64 time bins, ungrouped roles, `plain=False` and the primary variant for each study. In Python, `evidence.main_setting` specifies it completely. All configurations use the same three seeds (0, 1 and 2). Hold dataset, input hashes, training configuration and seed fixed for comparisons.
- `measurements.csv` gives one main-grid entry per seed and condition. `means.csv` reports seed summaries. `paired_interventions.csv` compares the changes at all three matched seeds. `other_controls.csv` stores the additional measurements, indexed by `family` in this document. `control_means.csv` omits open-ended traces and averages repeated draws within a seed before combining seeds.
- Use `primary.csv` for the signed primary difference and uncertainty. Check `main_conditions.csv` against the individual records. `*-results.tex` and `*-frontier.tex` are separate documents. `*-rows.tex` contains only the main table body. Never treat several deadlines, counter values, queries or resampled mixtures as independent fits. With three pairs the smallest two-sided sign-flip p-value is 0.25, so describe the observations without claims of significance.
- Rates, AP and errors are fractions unless otherwise specified. Use 100 times the raw value for a percentage or a difference in percentage points. Counts, weights, solver tolerances, milliseconds, memory and bits retain the native units specified by each caption. A column with no observations is unavailable. Do not convert missing values to zero.
- Hardware scopes come from `hardware.csv`. Use `environments.csv` to stratify by accelerator and software. Report the median and tail statistic as measured within a job, then describe their variation over seeds. A mean of batch medians is not the pooled per-request median. Never combine GPU profiling with training or installation time.
- Finite-case files below are named by study and family. Use `diagnostics.csv` to locate each maximum, then check the detailed row and case ID. Distinguish all-input bounds, finite-population diagnostics, claimed coverage under assumptions and actual deployment outcomes.

## Gallery

Default variant `fresh`. Deadlines are 1, 2, 4 and 8. The primary AP at ten first averages over the four deadlines with equal weight. Use the same archive and deterministic identifier order at each comparison. Pooling two archives can change distances, relevance and the ranking.

| Table | Label | Source and reduction |
|---|---|---|
| 1 | nested | `shortlist` with method `clock`. Cross `rule` and `alpha`. Use `simultaneous`, `live_coverage`, `live_sizes_8` and `live_read_fraction`. |
| 2 | main | `gallery-rows.tex`. The rebuilt archive is in `refreshed`. Join it only as a comparison. It holds different keys. Use `primary.csv` for the paired timed versus immediate contrast. |
| 3 | agreement | Main grid at tick 8. Report `overlap`, `map10`, `top1` and `tie`. Check tie-averaged AP separately. |
| 4 | ablate | Main grid plus `shortlist`. Methods in row order are `clock`, `wire`, `drop`, `monotone`, `unclipped`, `reuse`, `last_only`, `event_price` and `shuffled`. Hold the calibration rule and level fixed. |
| 5 | hardware | Separate query encoding, translation, lookup and whole paths. Report synchronized timings and memory by batch. Report J per query only when energy collection succeeded. |
| 6 | channel | `stress`. Match the same fault, level and draw within a seed across `wire`, `clock`, `protected` and `jitter_fit`. |
| 7 | shiftgallery | `transfer` for frozen search at tick 8. Use `target` and the source dataset to fix direction. Include the shifted PB split only in its designated role. |
| 8 | pending | `future`. Keep `access` separate. For each tick report `fraction`, `determined` and `removed_target`. The retained list is relative to the final translated answer. |
| 9 | solver | `gallery-wiring.csv`. Group by dimension, time, noise law, price and method. Summarize `optimum` and maximum `abs_error`. |
| 10 | geometry | `gallery-corners.csv`. Preserve the two different residuals. Report the archive slack and survivor statistics by law. |
| 11 | stopping | `gallery-inclusion.csv`. Group by `m`, `alpha`, scale and condition. Compare `worst_loo_failures` to `loo_limit`. Coverage, nested coverage, size and reads remain separate. |
| 12 | collapse | `collapsed` for the new classifier and `translated` rows. Pair `count_diff`, `first_diff` and `pred_diff` with the requested `delta_map10` and stepped/direct hardware scopes. |
| 13 | aplimits | `ap_limits`. At each tick keep method and calibration rule fixed. Report actual change, worst category, unlabeled bound, category-specific and intersected values, and failures. Check unbounded cutoffs. |
| 14 | apverify | `gallery-ap.csv`. Sum comparisons within each law. Maximize `max_endpoint_error` and the positive part of `actual_maximum - blind_cap` before rounding. |
| 15 | querytypes | `cases.csv`, family `failure`. Separate old top-one correctness from ties in the immediate search. For tie-averaged change pair `tie_mean_map10` for `clock` and `wire`. |
| 16 | architecture | `training.csv` for both model sizes. Use three matched seeds for `old_full` at tick 8 and four-deadline AP for `wire` and `clock` in each training mode. |
| 17 | cap | `gallery-frontier.csv` at `cap=32`. Use mean cost, active links and events, the maximum observed peak, mean AP and tick-eight AP. Keep the other caps in the supplement. |
| 18 | capcost | `capacity` plus `messages` for the dense reference. Use `wire_cap` hardware scopes at caps 0, 32, 64, 128 and dense, grouped by actual batch. The dense route has no extra index. |
| 19 | routing | `gradient` on each frozen fit, with separate rows for old and new roles, training mode and graph layer. Use `flat`, `rerouted`, `same_derivative`, `gradient_mass`, `tied_mass` and `rms_jacobian`. Inspect the local slope before interpreting any change in AP. |
