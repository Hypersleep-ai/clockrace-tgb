# ClockRace 2 on the Temporal Graph Benchmark

Tero Keski-Valkama · Hypersleep.ai · 17 December 2026

## Results

The largest gain over our original submission was on **thgl-forum**, from 0.816212 to **0.907705** test MRR. A prediction ranks the true destination among the alternatives supplied by [TGB](https://tgb.complexdatalab.com/). Putting it first earns 1, second earns ½ and third earns ⅓. The mean of these scores is mean reciprocal rank (MRR). Higher is better.

| Task | Original ClockRace test | ClockRace 2 validation | ClockRace 2 test | Change from original test |
| --- | ---: | ---: | ---: | ---: |
| tgbl-flight-v2 | 0.9085458889 | 0.9214068983 ± 0.0000918286 | **0.9160301249 ± 0.0001401660** | +0.0074842360 |
| thgl-forum | 0.8162117745 | 0.9069879115 ± 0.0010448603 | **0.9077047496 ± 0.0012297327** | +0.0914929751 |
| tgbl-review-v2 | 0.5398379152 | 0.5069032276 ± 0.0001367557 | **0.5623476781 ± 0.0001782904** | +0.0225097628 |
| thgl-myket | 0.9157926293 | 0.9560884698 ± 0.0001556728 | **0.9551884708 ± 0.0001719508** | +0.0393958416 |

The original entries had feedback at each new timestamp. ClockRace 2 waits for a block of 200 events to close and uses a stronger predictor. To separate these effects, we also [replayed the original models with both schedules](../README.md#delayed-feedback) on identical validation questions. Waiting alone reduced MRR on five of seven tasks. The two increases were below 0.0001. The large gains came with changes to the predictor.

On Flight our test mean was 0.0004477644 below [Route Memory](https://github.com/Arnav66692/tgbl-flight-route-memory/blob/0d92eb8b5794a94ed31e4ddaf39215f826594f90/REPORT.md) (0.9164778894), the highest listed method we found on 17 December 2026. The two implementations can differ in feedback timing.

We also exceeded our stronger 4 December per-timestamp test results on Review (0.5475613977) and Myket (0.9304740362).

These are our own measurements under the benchmark rules. The [TGB link](https://tgb.complexdatalab.com/docs/leader_linkprop/) and [heterogeneous link](https://tgb.complexdatalab.com/docs/leader_thg/) tables are maintained separately. TGB determines which entries it lists.

## Runs

The ClockRace 2 columns above report the mean and sample standard deviation over five fits. Each row below pairs one original seed with the corresponding new fit. We average scores across runs only after ranking. [Reproduce the scores and refit the models](README.md).

| Task | Seed | Validation MRR | Test MRR |
| --- | ---: | ---: | ---: |
| tgbl-flight-v2 | 0 | 0.9214990851 | 0.9162290510 |
| tgbl-flight-v2 | 1 | 0.9212875819 | 0.9159971315 |
| tgbl-flight-v2 | 2 | 0.9214699224 | 0.9160917453 |
| tgbl-flight-v2 | 3 | 0.9214454262 | 0.9159805303 |
| tgbl-flight-v2 | 4 | 0.9213324760 | 0.9158521665 |
| thgl-forum | 0 | 0.9077166719 | 0.9086002237 |
| thgl-forum | 1 | 0.9080360591 | 0.9089839929 |
| thgl-forum | 2 | 0.9074121638 | 0.9080790584 |
| thgl-forum | 3 | 0.9056278279 | 0.9060972515 |
| thgl-forum | 4 | 0.9061468348 | 0.9067632214 |
| tgbl-review-v2 | 0 | 0.5069671632 | 0.5624324649 |
| tgbl-review-v2 | 1 | 0.5067487178 | 0.5620880112 |
| tgbl-review-v2 | 2 | 0.5070958235 | 0.5624760087 |
| tgbl-review-v2 | 3 | 0.5068999143 | 0.5625032062 |
| tgbl-review-v2 | 4 | 0.5068045194 | 0.5622386994 |
| thgl-myket | 0 | 0.9559883325 | 0.9551530053 |
| thgl-myket | 1 | 0.9559707322 | 0.9550732449 |
| thgl-myket | 2 | 0.9562397608 | 0.9553356674 |
| thgl-myket | 3 | 0.9562765855 | 0.9553927777 |
| thgl-myket | 4 | 0.9559669382 | 0.9549876589 |

## What the model can see

Order the file from zero. For row i in a split starting at a, use a past event j only when both of these conditions hold.

- j < a + 200 ⌊(i − a) / 200⌋
- time(j) < time(i)

The split boundary restarts the batch counter and retains prior history. The first question in the second block cannot see the 200th event if both have the same timestamp. A later question can use it once time advances. The last block can be short. Weights remain fixed throughout validation and test. State advances using only eligible observations.

The source, query time, relation where supplied and offered destinations are known. Every offer goes through the same score function. We use official py-tgb 2.3.0 negatives for every occurrence, preserve multiplicity and ignore padding. With g rivals scoring higher than the true target and t tying it, the contribution is 1 / (1 + g + t/2). We checked 50 evenly spaced positions per run against the official evaluator. No external data.

## How we rank a destination

We start with the corresponding trained [ClockRace](https://arxiv.org/abs/2611.35910) predictor, called the anchor here. We train two additional stages on delayed histories. A new link can connect two familiar endpoints. Their other connections can help predict the first interaction between them.

Counts, elapsed times, intervals, decays, distinct partners, streaks and transitions describe an offer and its source. We include activity in the reverse direction, calendar comparisons and the lag between the latest visible event and the question. [The implementation](stream.py) specifies the 56 candidate fields, 16 source fields and 24 further compact fields including their rounding and clipping.

**Flight.** We count repeat services and active days, including the last eight route records, reverse trips and earlier activity by region. We compare day, week, month and year patterns. Airport size, country, region and distance come from TGB’s airport table. An airport must first appear in disclosed history. This benchmark uses a static table whose contents may change in service.

**Forum.** We summarize board transitions, shared topics and peers, recency, overlap, board size and the last 16 peer events. We pair opposite edge types for a source and timestamp in disclosed order. This estimates co-occurrence without using message text or identifying a particular message.

**Item histories.** We use the last eight distinct items, co-visits, recency and popularity. Each snapshot uses the latest eligible observation of each user–item pair. Keep user and item roles separate and normalize transitions in each direction. If P goes from users to items and Q goes back, PQP connects a user to an item through a shared item and a second user. The model uses path mass, direction, concentration, support, background frequency and lift. Add the weighted path mass, normalized over valid offers, to the anchor probabilities before taking logs. Changing the other offers can therefore change an item’s score. All valid offers enter the normalization symmetrically, including repeated offers. Zero path mass leaves the anchor unchanged. We accumulate intermediate items in order of last disclosure. After correcting that order, we refitted and repeated validation before final selection. The [walk implementation](walk.cpp) gives the arithmetic.

**Review.** Use all earlier history with a 365-day half-life. Multiply the time weight by the observed star rating divided by five. The loader treats a zero rating as one star. Use three-step mass for previously unseen pairs only, with coefficient 0.1. Snapshots span 14 days for training and one day for evaluation.

**Myket.** Use 30 days of history with a seven-day half-life. Combine 0.09 P + 0.729 PQP. The multiplier is 3 for relation 0 and 0.3 otherwise. Snapshots span one day for training and six hours for evaluation.

A count model supplies one score. The first learned stage also produces an independent score and a correction to the prior. Each width-32 residual level computes four groups of eight SiLU outputs, weights each group by four times its softmax probability and applies a linear map with a learned residual scale. Every group contributes.

Freeze that stage. The next one uses the additional context and distinguishes a known pair, a known destination, a known source alone and an unseen case. It can revise its score using the anchor, prior, independent, corrected and count scores, clipped to ±30 and divided by six as inputs. It learns common and case-specific corrections. The full model uses four lower and four upper residual levels. The short version keeps one of each. The residual alternative uses the contextual correction to the prior. See [the score functions](model.py).

## Fitting and selection

We used seeds 0 through 4. Each added stage trains on TRAIN with the corresponding original anchor, including in-sample predictions. We retained each original anchor's per-timestamp checkpoint selection. New training questions come in complete blocks of 200 sampled across TRAIN with draw seed 20261216. All fits share those draws. The optimizer minibatch size is ⌊16,384 / (1 + rivals)⌋ for these tasks. The 200-event rule controls feedback independently of that size.

| Task | Blocks | Training rivals | Other true offers excluded per pass in stage two | Final equal blend of log scores |
| --- | ---: | ---: | ---: | --- |
| tgbl-flight-v2 | 10,000 | 20 | 1,607,259 | Short and full |
| thgl-forum | 3,500 | 100 | 0 | Residual and full |
| tgbl-review-v2 | 3,500 | 100 | 2,695 | Short and full |
| thgl-myket | 10,000 | 20 | 1 | Residual and full |

On the typed tasks we draw rivals of the destination type with replacement. On the other tasks we draw up to half from distinct prior partners, then try to fill from outside that history. We exclude the target itself. The [sampling code](training_data.py) gives the retry limits. Stage two also excludes other correct outcomes for the same source, timestamp and relation from the loss. All valid offers remain in the forward pass.

We minimize the sum of three losses at each stage. The first uses the count, independent and corrected scores. The second uses context, residual and full scores. Each loss is cross-entropy plus a weighted smooth rank penalty. For each rival take the sigmoid of twice its score minus twice the target score. With sum S over eligible rivals the penalty is S / (1 + S). AdamW uses weight decay 0.002 and gradient norm clipping at 3. Each stage has three passes.

| Stage | Learning rates | Penalty weights |
| --- | --- | --- |
| First | 0.002, 0.0009, 0.00032 | 0, 0, 0.4 |
| Second | 0.0017, 0.0008, 0.00026 | 0, 0.15, 0.6 |

We selected the highest five-run validation MRR in a fixed order. Candidates were the anchor, count, independent, corrected and prior scores, the context, residual and full scores, a recent-history control, three short versions and three within-run blends. On Flight we also tried the three second-stage scores with the earlier negative-label rule. The blends pair corrected with full, residual with full, or short with full. The blend never combines two different seeds.

Original anchor settings and validation choices appear below. An asterisk marks the selected value.

- **tgbl-flight-v2** — `competitors: [20* (val 0.91476), 40 (val 0.91432)], training_span: [all TRAIN*, latest 15M queries with 3 epochs (val 0.91506)], epochs: [2*] (best validation epoch kept), hidden: [64*], lr: [0.003*], weight_decay: [0.0001*]. registered rule: highest validation. within 0.002 of it, the arms in the registered order (20 competitors over all TRAIN, then the latest-15M arm)`
- **thgl-forum** — `reverse_pair_and_source_clocks: [on* (val 0.8163), off (val 0.7716)] (100 competitors, 2 epochs), competitors x epochs: [100 x 2 (val 0.8163), 200 x 4* (val 0.8171), 300 x 3 (val 0.8161)], hidden: [64*], relation_dim: [8*], lr: [0.003*]`
- **tgbl-review-v2** — `refractory_pair_clocks: [on (val 0.48792), off* (val 0.48802)], identity_tables: [on, off*] (development ablation on validation), satiation_race: [0.5*], competitors: [20*], epochs: [3*] (best validation epoch kept), hidden: [64*], lr: [0.003*], weight_decay: [0.0001*]. rule: higher validation, within 0.002 the smaller model`
- **thgl-myket** — `relation_typed_slots: [on* (val 0.9165), off (val 0.9127)], competitors: [20*], epochs: [3*] (best validation epoch kept), hidden: [64*], relation_dim: [8*], lr: [0.003*]`

## Evaluation history

The benchmark questions had been used before. These earlier evaluations in 2026, including some results for subgroups, and published scores were known during development.

| Task | Original five-run evaluation | Other known uses before ClockRace 2 |
| --- | --- | --- |
| tgbl-flight-v2 | 5–6 November | A full-file count on 8 November without scoring. Seed 0 retrained for an internal reproduction on 30 November. |
| thgl-forum | 5 November | Seed 1 retrained for an internal reproduction on 29–30 November. |
| tgbl-review-v2 | 2 November | Five variants with live updates on 3 November under a separate training rule. Seed 3 retrained for an internal reproduction on 29 November. Five runs of a stronger model on 4 December. |
| thgl-myket | 3–4 November | Seed 3 retrained for an internal reproduction on 30 November. Five runs of a stronger model on 4 December. |

On the item tasks, the 4 December comparison included the original models in the same pass. The result informed the choice of item history. We selected the new entries on validation, fixed the models and ran each through its test questions once with all five fits. We used the result to decide whether it improved on the previous score. We made no further model choices on that result.

Repeated attempts on a fixed benchmark can gradually reveal what works on those particular questions. These results measure performance on this benchmark with that history. New data collected after selection would give an independent test of generalization.

## Resources

The added stages were fitted on AMD Ryzen 9 7950X3D CPUs with one thread per fit. Frozen evaluation used an Intel Core Ultra 7 265 with four CPU cores available to each five-run job. We used Python 3.14, PyTorch 2.15.0, NumPy 2.5.4 and py-tgb 2.3.0. Evaluation used g++ 15.2.0 with `-std=c++20 -O3 -march=native -ffp-contract=off`. See [the environment](../README.md#environment) and [full compiler flags](events.py).

| Task | Parameters in evaluation | In release | Active | Test questions per run | Five-run test minutes | Peak process GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tgbl-flight-v2 | 54,163 | 54,029 | 54,029 | 10,026,943 | 83.83 | 11.40 |
| thgl-forum | 45,253 | 45,220 | 45,220 | 3,563,653 | 99.64 | 9.59 |
| tgbl-review-v2 | 11,690,273 | 11,690,139 | 53,118 | 728,919 | 56.90 | 6.45 |
| thgl-myket | 44,711 | 44,678 | 44,678 | 8,044,915 | 81.99 | 25.50 |

Sizes count the selected predictor and its original anchor once per run, excluding integer buffers. We report the released predictor on the submission form. The evaluation process retained extra fitted heads unused by the selected score. For the short and full blend we removed 67 unused parameters from each of the two branches, 134 in total. Each branch dropped 33 context parameters, 33 residual parameters and one calibration parameter. For the residual and full blend we removed 33 for the context score. Review retains 11,637,021 frozen zero entries from its original identity-free predictor. The loader recreates them exactly. Times cover input preparation and prediction. Memory is the evaluation process's maximum resident set.
