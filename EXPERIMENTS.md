# Frozen experiment protocol

Each run has a training unit, an evaluation grid and additional mechanism checks. A classifier fit can support many paired evaluations. The primary claim is fixed separately for each dataset. All other comparisons are diagnostic unless a new protocol is frozen before collecting fresh evidence.

## Budget and units

Every training configuration uses seeds 0, 1 and 2. The complete schedule has 64 configurations, 192 training jobs and 600 theory cases. The schedules in `plans/tiers.csv` overlap. Use `bash h100.sh campaign N` once after preparation on a single host. Check `plans/confirm.csv` for the settings of each job.

Point classifiers use 180 epochs and a batch size of 32. Event classifiers use 80 epochs and a batch size of 128. Classifier training uses AdamW, initial learning rate 0.002, weight decay 0.0001 and cosine decay. Keep the development-selected checkpoint. See `nets.py` for the exact dynamics, loss, checkpoint logic, point augmentation and per-epoch seeding. Hold splits fixed across model seeds. Check participant overlap and acquisition changes before interpreting a drop in performance.

## Gallery · upgrading an archive

**Primary.** For each test query measure AP at ten at deadlines 1, 2, 4 and 8. Average the four within-query changes, timed translator (`clock`) minus immediate permutation (`wire`). Average queries and then paired training seeds. Run independently on ModelNet10, ModelNet40, OBJ-BG and OBJ-ONLY. A higher value favors the timed rule.

The training partition supplies the classifier, development set, paired anchors, old search records and shortlist calibration. Reserve the unstratified calibration tenth first. Split the rest in the ratio 55/10/10/15. The old classifier uses three fifths of the training role. The new classifier uses the whole role. Archive contents, anchors and validation examples do not overlap. The test set supplies queries. An old-key observer and a rebuilt archive require resources that the deployed translator lacks.

**Interventions.** Cross fresh training with warm starts, distillation, conflict-dependent anchoring and a frozen head where listed. Compare analog, constant, one integration step per block, removal of neighbors, 10 and 40 neighbors, and code widths 64, 128 and 256. The default uses 20 neighbors. A family reuses a frozen legacy fit across update strategies. Pair all comparisons within the same dataset and seed. Width and architecture interventions can also change the legacy problem.

- Each job evaluates 22 methods at four deadlines. Include unchanged, immediate, delay, drop, monotonic, relaxed wiring, different prices, anchor fractions, dense and orthogonal mappings, an offline control and old-encoder references. `refreshed` measures four extra rebuilt-archive cells.
- Inspect `shortlist`, `future` and `ap_limits` independently. These address simultaneous old-list inclusion, safe elimination under pending pulses, and precision distortions. Check the size of an interval along with its coverage.
- `classification`, `permutation`, `collapsed`, `transfer` and `stress` cover encoder quality, point ordering, direct arithmetic, cross-acquisition queries and link degradation. PB_T50_RS contributes only shifted test queries. Never add the shifted query pool to anchor fitting.
- A separate `mode=count_tie` retrains both encoders with the first edge attaining the maximal count as the gradient carrier. At identical weights the hard output stays fixed. `gradient` describes each trained model on a fixed validation subset. Hold the four stages, degree, augmentation, code width and seed fixed. Pair each run with the default fit at the same seed.
- `capacity` compares a new fit under each hard limit against trimming, random truncation and refitting immediate links. The eight budgets start at zero and end at the full width. Cross four rules with four deadlines for 128 rows per job. Check packed routing tables, an auxiliary index with a per-record offset, dense distance equality and the peak. The `wire_cap` scope times the resident search after installation. It excludes the encoder and construction of the auxiliary index.
- `gallery-frontier.csv` has 128 three-seed cells across all four collections. It separates improvement in the fitting cost from AP, event count, peak and packet size. Refit difference uses the timed cap-specific assignment minus the named row.
- `query_metrics.npz` has per-query outcomes. `cases.csv` splits them by category, old nearest-category correctness and a final rank-ten tie. A second AP calculation averages within equal-distance groups. Interpret large effects that vanish under uniform tie breaking cautiously.

**Decision.** Establish retrieval utility against the immediate rule on each dataset. Report differences from dense mappings and the refreshed reference, resource costs and failure cases even if the constrained rule loses. Optimal assignment for its surrogate cannot guarantee higher AP.

## Statistics and reporting

`primary.csv` contains the signed difference on each dataset for each of `seed0`, `seed1` and `seed2`, the mean and sample standard deviation. Paired estimates use the same seed on both sides. `paired_controls.csv` compares methods. `paired_curves.csv` varies the operating point. `paired_interventions.csv` subtracts the default advantage from the changed advantage within the same dataset and seed. The collector rejects missing or duplicated pairs.

The exact two-sided sign-flip probability is the fraction of the eight sign patterns whose absolute mean is at least the observed absolute mean. Under independent, symmetric null differences, the smallest possible p-value is 2/8 = 0.25. Holm correction cannot lower it. Interpret the differences and leave-one-out ranges descriptively. Query and participant bootstrap intervals condition on the fitted models. Meter batches can share items. Repeated target draws, deadlines, timing samples, finite cases and internal random streams do not provide extra training replicates.

`hardware.csv` preserves the timing scope. Separate training, preprocessing, model inference and downstream operations. Compare measurements under the same hardware and software conditions. Report any missing controls.
