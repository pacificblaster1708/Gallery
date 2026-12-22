# Gallery | Which pulses are worth sending to a frozen search index?

A sensor has been upgraded, but the archive holds first-spike times from the old encoder. The receiver is fixed. A pulse on output wire j irreversibly records its current time. If the sender can afford only one more pulse, it should ask which one best restores the differences between archive scores that determine rank.

In the December fresh-update results, timing beat immediate assignment on only one of four collections on mean AP@10. Suppression alone often gave similar retrieval quality. We therefore treat suppression as the main opponent. The new sender can pool incoming events and assign an output dynamically. This extra expressiveness and its GPU cost must be disclosed.

## Research position

[Shen et al.](https://openaccess.thecvf.com/content_CVPR_2020/papers/Shen_Towards_Backward-Compatible_Representation_Learning_CVPR_2020_paper.pdf) study backward-compatible retrieval. [Meng et al.](https://openaccess.thecvf.com/content/ICCV2021/papers/Meng_Learning_Compatible_Embeddings_ICCV_2021_paper.pdf) learn transformations between embeddings. The proposed question is narrower. Can a prefix-dependent sender approximate archive score differences through irrevocable timestamp writes at every deadline, while never exceeding the cumulative traffic of a simpler sender on the same query? A second question asks when a receiver can prove that the ordered top ten cannot change under any remaining packet. The contribution depends on both the controlled experiment and the restriction to this interface. No priority claim is assumed.

## Protocol to freeze before the run

* Use ModelNet10, ModelNet40, ScanObjectNN OBJ-BG and OBJ-ONLY, seeds 0, 1, 2 and the fresh successor. Give each collection equal weight. Primary endpoint is **gap_under_drop minus drop** on mean category AP@10 across ticks 1, 2, 4 and 8 at cap 64. Compute each difference on the same queries and archive. Report per-collection signs. Timing cannot be credited if the matched no_wait policy wins.
* Next compare coordinate_under_drop to separate archive geometry from sender capacity. Compare wire, clock, unchanged, refit with exact matching cardinality, unconstrained-by-drop gap and their pulse counts. Use independent old/new anchor permutation, half the anchors, nearest-neighbor score boosting and forced waiting until the last tick as mechanism controls. Label-free fitting uses paired anchor codes and the old gallery. Old test queries and class labels enter diagnostic evaluation only.
* Dense ridge and Procrustes can rewrite their codes. Score_ridge directly sends a mutable score vector and tests the continuous teacher before packetization. Old_prefix has access to the former encoder. Old_full also sees the future. These are access comparisons and cannot establish a same-budget gain.
* Full mode crosses caps 8, 16, 32, 64, 96, 128 with fresh, warm-start, distillation, latched and frozen-head successors. Analyze each successor separately. On the cap-64 input, drop 20% of arrivals independently, delay each arrival uniformly by 0 to 2 ticks, or disable a fixed random subset of wires with probability .25 across queries. Delays beyond tick 8 become silence. Freeze the senders and reuse the same perturbed queries. Each stress type uses one realization per fit. Stress rows are secondary.
* Every job reports stable-order and tie-averaged AP, top-1 category accuracy, overlap with the old full top ten, pair-gap error, cutoff ties, final traffic and peak pulses. Report per-query win and loss fractions and mean downside against the same control. Equal AP can hide large ranking changes. Overlap measures compatibility with the old encoder and can disagree with category quality.
* The old and new models use separate selections from the same training partition. A held-out anchor split supplies pairs. The archive and anchors are disjoint. No old test codes, query labels or archive class labels are used to choose the sending rule. The earlier experiments informed this proposal. These releases are follow-up benchmarks. Use independently acquired future queries or a new collection before claiming broader transfer.

## Method and proofs

### Why distances should be centered

Write T=8, silence S=9, archive size M, width D and legacy symbol $g_{ij}$ for record i at wire j. Queries use Manhattan distance. Let $s_i(q)=-\|q-g_i\|_1$ and $Cz=z-\bar z\mathbf 1$. If e is the error vector between two score vectors, expansion gives
$$\frac{1}{M^2}\sum_{i,l}(e_i-e_l)^2=\frac{2}{M}\|Ce\|_2^2.$$
A constant score offset has zero cost. The equality follows by summing each squared term M times and subtracting twice the square of the sum. It holds even when scores tie. Small average gap error alone does not certify retrieval quality.

Let $u_{ij}=S-g_{ij}$ and $a=S-t$. Changing a silent wire to t contributes $u_{ij}-|u_{ij}-a|=2\min(u_{ij},a)-a$ to record i. Centering removes the last term. Thus, with
$$s_0=C(-\textstyle\sum_j u_{\cdot j}),\qquad A_{tj}=2C\min(u_{\cdot j},S-t),$$
the centered score is exactly $s_0+\sum_{(t,j)\in E}A_{tj}$ for any valid packet E. Each wire may appear only once. This decomposition supplies a local objective for a fixed receiver.

### A sender with no runtime gallery scan

At tick t the visible feature is $(S-x_j)/8$ if incoming wire j has fired and zero otherwise. For each paired anchor define $Y=Cs(q_{\rm old})-s_0$. Stack atoms as rows of A. At each tick fit ridge regression with an unpenalized intercept and penalty one to $YA^\top$. Regression with a fixed design is linear in its targets. Multiplying the full ridge score prediction by $A^\top$ therefore gives the same inner products in exact arithmetic. Learn and cache only the projected coefficients and $AA^\top$ at the sender.

If the estimated residual is r, committing a pulse with atom a changes its squared error by
$$\|r\|^2-\|r-a\|^2=2\langle r,a\rangle-\|a\|^2.$$
The sender subtracts one Gram row from all future inner products after each accepted action. For each unused j it compares the present gain against the best nonnegative later gain on that same wire evaluated with the **current** residual. Discount each future action by its fraction of remaining deadlines. Greedily commit the largest positive excess above a small numerical tolerance or wait if none exists. A positive excess ensures positive immediate improvement for that frozen prediction. The next tick can change the prediction. There is no claim of global optimality, expected AP improvement or guaranteed gain relative to the unknown true old query.

Each incoming first event earns one credit. Credits may be saved and spent on other output wires. At t the emission count is bounded by the minimum of B and the number of arrivals seen. For the paired test add the cumulative count emitted by the fixed drop route to the list of ceilings. At each tick subtract prior emissions before allowing any new ones. Induction gives the prefix invariant on each individual query. The route is causal and its count through t needs no future information. The batched replay computes all counts together but reads only entry t. Equal prefixes give equal decisions through that tick. Unit tests perturb every unseen suffix and every later ceiling.

The sender caches $T(D+1)TD$ fitted floats, $(TD)^2$ Gram entries and TD norms. These are material costs even though the table size is independent of M. Building the sender needs anchor and archive access. Refit the score model if the archive changes. The receiver keeps its original distances. A wire protocol uses one count byte at each tick and one ID byte for every emitted pulse, limited to D at most 255. With D=128 and B=64 the cap is 72 bytes, including eight headers. A full fixed 4-bit symbol vector is 64 bytes, so the cap alone does not imply smaller packets. Count the benefit of early answers separately.

### Exact ordered top-k stopping under a remaining cap

After t, a silent wire may stay silent or fire later. For current record i ahead of l, let $d_l-d_i$ be its signed distance margin. The largest increase in l's score relative to i on silent wire j is
$$b_j=2[\min(u_{lj},T-t)-\min(u_{ij},T-t)]_+.$$
If $u_{lj}\le u_{ij}$, silence is optimal. Otherwise the difference of the two clipped strengths is nondecreasing in pulse strength, so firing at t+1 attains the maximum. With r remaining pulses, the exact worst margin loss is the sum of the r largest $b_j$ on unused wires. All maximizing pulses may be sent together. This is exact over the relaxed packet family that ignores additional future arrival and suppression restrictions. It is conservative for a particular sender.

Stable sorting preserves this pair for every allowed continuation if the margin minus worst loss is positive, or zero with i earlier in archive order. Because distances are integers, subtract one from the allowed margin whenever l wins a tie. Apply this test to consecutive pairs in the current top k and to the kth record against every outsider. If all pass, transitivity fixes the entire ordered prefix. If one fails, its maximizing continuation breaks a necessary ordering, so some admissible completion changes the ordered list. For comparison, a uniform bound charges $2(T-t)r$ to every pair.

At ticks 1, 2 and 4 replay the first certified exit for four senders. Freeze the packet after exit and check all later lists against actual continuations. The theorem protects rankings of the translated query under the stable tie rule. It cannot certify relevance, agreement with an unavailable old encoder or equality of tie-averaged metrics. The reported saved pulses assume instant feedback. Certificate computation and feedback need a separate live-system benchmark before any latency claim.

## Report interpretation

Read primary.csv for the equal-weight summary, measurements.csv for each deadline and paired.csv for per-seed query contrasts. Tick 0 is an average over deadlines, budget -1 marks special access, and the full-path pulse counts use the last tick. Multiply AP fractions by 100 to obtain percentage points. The mean downside is the unconditional average of the positive part of the control advantage. Stop means repeat the final savings on each look row, so do not sum them.

At budget 64, score_index.py checks dense and posting-based top-10 equality on every query. Timing includes all four deadlines per invocation on resident inputs at batch sizes 1 and up to 32. Incremental posting and posting restart still sort the full archive. Logical reads are counted separately from wall time. Hardware.csv separates receiver-only calls, sender-only calls and the sender followed by dense retrieval. Encoder inference, network transfer, framing and early-stop feedback are outside those timed regions. Use an exclusive H100. Report slower paths and larger memory footprints. Three paired training seeds permit no two-sided exact sign-flip p below .25.
