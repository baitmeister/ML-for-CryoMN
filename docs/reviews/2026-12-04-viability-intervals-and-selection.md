# CryoMN viability intervals and late-campaign tuning

**Decision, 4 December 2026.** Keep the control-informed Gaussian process (GP) for production. Use its already-frozen next-batch interval when describing the outcome a lab should expect. The strongest additional tuning opportunity is the probability of intact patch formation used to allocate mechanical tests. The evidence supports a prospective comparison of that decision rule.

I checked the shared report against local commit `a43e19f0b5c637fb3f3d74fda5884844abb4aa96`, the exact revision it cited. Round 20 is the last completed round in the repository. Round 21 has a frozen proposal and pre-outcome forecasts. All proposed policy changes below are recommendations. [Shared report](https://chatgpt.com/share/6b128697-f8c4-83ea-a365-233e0df12373) · [Campaign status](../../results/multi_objective_v2/current_round_status.json)

## What reproduced

**Implementation update, 4 December 2026.** The P0 reporting correction is in place. Descriptions of the original headline and proposal SD below document the error before this update. The corrected primary interval covered 102/110 measured formulations with verified forecasts in R11–20. The 95 earlier formal cases retain their point forecasts and historical scoring bands. [Corrected campaign evaluation](../../results/multi_objective_v2/reports/prospective/prospective_evaluation_summary.txt) · [Round 21 lab forecasts](../../results/multi_objective_v2/rounds/ROUND_021/reports/tables/lab_viability_forecasts.csv)

Each case is one non-control formulation in one round. I matched all 205 formal viability means and replicate counts to the canonical observations. For R11–20, I joined the pre-outcome forecast for the recorded production strategy to each of the 110 cases. The forecast files match their manifests, training stops at the preceding round and the archived point predictions agree with the proposals. R1–2 are supplementary. [Evaluation policy](../../config_v2/evaluation.yaml) · [Observations](../../data/processed_v2/observations.csv) · [Formal evaluation table](../../results/multi_objective_v2/reports/prospective/tables/prospective_evaluation_table.csv)

| Rounds and viability interval | Covered | Mean width, pp | Mean interval score, pp | Point MAE, pp |
|---|---:|---:|---:|---:|
| R3–20, historical proposal | 152/205 (74.1%) | 57.65 | 176.22 | 19.87 |
| R3–10, earlier strategy, proposal | 61/95 (64.2%) | 66.86 | 229.65 | 27.27 |
| R11–20, control-informed GP, proposal | 91/110 (82.7%) | 49.70 | 130.08 | 13.49 |
| Same 110, adding batch variance alone | 99/110 (90.0%) | 59.62 | 103.96 | 13.49 |
| Same 110, adding residual variance alone | 97/110 (88.2%) | 63.26 | 98.77 | 13.49 |
| **Same 110, frozen next-batch interval** | **102/110 (92.7%)** | **71.04** | **92.30** | **13.49** |

“pp” means viability percentage points. The nominal level is 95%. The interval score is width plus 40 times the distance of an outcome outside the nearest bound. Lower is better. Across all 205 cases, 41 observations fell below the proposal interval and 12 above. Under the current GP, all eight misses of the next-batch interval were below its lower bound. The earlier and later cohorts differ in candidate mix, campaign history and model configuration, so their MAE difference alone cannot identify the cause of improvement. [Scoring rule](https://stat.uw.edu/research/tech-reports/strictly-proper-scoring-rules-prediction-and-estimation)

The low-uncertainty subgroup also reproduces. Only 2/18 historical proposal intervals with a predicted SD under 5 pp covered the observed viability. Among retest-priority recipes, proposal coverage was 10/23 across R3–20. On the 12 current-strategy retests, proposal coverage was 9/12 and next-batch coverage was 11/12.

**A measured example.** In R20, 812 mM propylene glycol + 242 mM raffinose had predicted viability of 54.25%. The proposal interval was 38.32–70.18%. The frozen next-batch interval was 24.57–83.92%. The four readouts averaged **26.71%**. The wider interval described a plausible batch outcome even though the point prediction overestimated viability by 27.54 pp. [R20 proposal](../../results/multi_objective_v2/rounds/ROUND_020/proposal/summary.txt) · [Frozen bounds](../../results/multi_objective_v2/rounds/ROUND_020/gp_comparison/predictions.csv) · [Measured outcome](../../results/multi_objective_v2/rounds/ROUND_020/reports/tables/prospective_evaluation_table.csv)

### Where the reporting issue occurs

The optimizer targets the **expected formulation response**. The ordinary GP prediction returns the uncertainty of that mean response. For a previously unseen batch, the model adds the fitted shared batch variance and the fitted residual variance to describe the observed formulation-round mean. The 110 published proposal SDs agree numerically with the pure formulation SD. The support cap in candidate scoring can modify a field subsequently labeled “raw”, although it made no numerical difference on those 110 cases. [Recorded objective](../../results/multi_objective_v2/gp_strategy_decision.json) · [Posterior and acquisition implementation](../../src/08_multi_objective/helper/batch_gp.py) · [Candidate scoring](../../src/08_multi_objective/helper/selection_scoring.py) · [Prediction labels](../../src/08_multi_objective/helper/prediction_labels.py)

The main campaign headline uses the proposal SD. The individual round reports already show both intervals, and the pooled full-mechanics table already reports proposal coverage of 73/88 and next-batch coverage of 81/88 for R13–20. R11–12 were in the hybrid phase. The comparison file's `latent_lower/upper` include the target batch term because the forecast call supplies a batch ID. Its `future_lower/upper` already contain both terms. Adding batch variance to either of those archived ranges would double count it. [Campaign headline](../../results/multi_objective_v2/reports/prospective/prospective_evaluation_summary.txt) · [R20 report](../../results/multi_objective_v2/rounds/ROUND_020/reports/prospective_evaluation_summary.txt) · [Pooled diagnostics](../../results/multi_objective_v2/reports/prospective/tables/interval_scores.csv) · [Forecast construction](../../src/08_multi_objective/helper/gp_comparison.py)

### How much of the error is a batch effect?

The R21 fit assigns SDs of **7.86 pp** to the shared round effect and **10.32 pp** to residual variation. The 36.7% and 63.3% shares describe those two fitted variance terms. A separate decomposition assigns 20.0% of the variation in the R11–20 prediction errors to differences between round-average errors. That quantity also reflects which recipes were tested. Identifying the biological share requires independently identified cell batches and preparations. [Fitted R21 model](../../results/multi_objective_v2/rounds/ROUND_021/gp_comparison/control.json) · [Training assumptions](../../results/multi_objective_v2/rounds/ROUND_021/gp_comparison/manifest.json)

Across 26 ordinary recipes with 35 successive cross-round repeat comparisons, the mean absolute difference was 17.49 pp. Pooled within-recipe, within-round readout SD was 5.93 pp. The canonical table contains 900 campaign viability readouts, all with nominal noise of 1 pp and empty structured preparation, specimen, readout, cell-batch and protocol IDs. The production GP fits total residual variation on formulation-round means. Treating the readout SD as an additional independent variance term would require a justified sampling model. [Observation records](../../data/processed_v2/observations.csv) · [Training aggregation](../../src/08_multi_objective/helper/gp_strategy.py) · [Residual fitting](../../src/08_multi_objective/helper/batch_gp.py)

The fixed 352 mM DMSO + 100 mM sucrose reference correlated weakly with round-average overprediction (Pearson −0.30, 11 rounds). In a retrospective R11–20 replay, shifting all 110 ordinary forecasts by the full reference deviation from its earlier-round mean worsened MAE from 13.49 to 15.23 pp. Conditioning the existing frozen model on the reference alone, after its result arrived, gave 13.16 pp MAE. On the report's 88 matched cases, conditioning on the reference **and** designated repeats improved MAE from 13.58 to 12.84 pp, retained 82/88 coverage and slightly worsened interval score from 86.03 to 87.23. This is a distinct, post-reference use case. [Reference history](../../results/multi_objective_v2/reports/prospective/tables/reference_monitoring.csv) · [Conditioning and held-out set](../../src/08_multi_objective/helper/gp_comparison.py)

## Should we add an empirical calibration rule?

I replayed each R14–20 forecast using only earlier completed rounds of the same production strategy to determine its calibration parameters, starting with R11–13. All rows below use the same 77 outcomes across seven test rounds. Bounds are shown on the original, unbounded scale.

| Rule | Covered | Mean width, pp | Mean interval score, pp |
|---|---:|---:|---:|
| Historical proposal interval | 65/77 | 51.45 | 143.08 |
| Frozen next-batch interval | 70/77 | 72.57 | 102.82 |
| Gaussian SD scaling | 73/77 | 77.05 | 102.73 |
| Normalized residual order statistic proposed in the handoff | 73/77 | 87.54 | 106.48 |
| Additive variance floor | 70/77 | 73.85 | 102.13 |
| Absolute residual order statistic | 71/77 | 73.75 | 96.76 |
| Asymmetric standardized residual quantiles | 73/77 | 74.58 | 93.52 |
| Earlier mean-error correction | 73/77 | 72.57 | 94.97 |

The report's 94.8% is reproducible. The three additional covered cases came from just R16 and R17. The symmetric normalized rule was wider and scored worse than the unadjusted future interval. Its multiplier for R21 is indeed 2.0691, about 5.6% above 1.96, but earlier replay multipliers went as high as 2.7375. The mean-error rule improved point MAE from 13.54 to 13.24 pp on these 77 cases. The asymmetric rule changed only the bounds. These methods were compared after the seven rounds were known. Adaptive selection and dependence within rounds also limit claims of guaranteed 95% coverage. [Frozen prediction archive](../../results/multi_objective_v2/rounds) · [Conformal inference and exchangeability](https://arxiv.org/abs/2202.13415)

For reproduction, take the signed residual as observed minus predicted and derive future SD as the frozen width divided by 3.92. The Gaussian scale is the root-mean-square prior standardized residual. The normalized rule takes the absolute standardized residual at the one-based order statistic `ceil(0.95 × (n + 1))` with a minimum multiplier of 1.96. The asymmetric rule uses signed standardized residuals at the outward-rounded 2.5th and 97.5th percentiles. The mean-error correction shifts the interval by the earlier mean signed residual. All operations use completed earlier rounds only.

One numerical detail matters for reproduction. In the separate R6–20 exercise (169 cases), I obtained the reported 324.11 pp width for direct normalized calibration by flooring the proposal SD at 1 pp in **both** the historical residuals and the target intervals. Using the stored SDs directly gives 333.43 pp. Both cover 162/169 and both produce excessively wide intervals.

**A GP-free improvement available immediately** is to display the intersection of the future interval with 0–100% viability. For R11–20, 35/110 intervals crossed a physical limit. Coverage stayed at 102/110, mean width fell from 71.04 to 68.91 pp and score from 92.30 to 90.17. This removes impossible displayed values. Retain the original Gaussian bounds and apply the same display convention to every method in a comparison.

## Is there a case for changing the GP?

The strongest challenger is the existing campaign-only GP with fitted residual noise (`campaign_noise`). The following predictions were frozen after each slate was selected and before the round's outcomes. The label `current` in the comparison archive denotes the older baseline. The incumbent since R11 is `control`.

| R11–20, same 110 cases | Control-informed incumbent | Campaign + fitted noise |
|---|---:|---:|
| Viability MAE | 13.49 pp | 13.16 pp |
| Mean overprediction | 5.43 pp | 2.36 pp |
| Future interval coverage | 102/110 | 104/110 |
| Future interval score | 92.30 | 88.30 |
| Mean within-round Spearman correlation, 10 rounds | 0.653 | 0.604 |
| Pooled Spearman correlation, 110 cases | 0.511 | 0.500 |
| Observed top-three places recovered, 3 per round | 24/30 | 23/30 |

The challenger lowered MAE in six of ten rounds. Resampling paired whole rounds gives an approximate 95% bootstrap range of −1.21 to +0.55 pp for challenger-minus-incumbent MAE (mean −0.33 pp). This is a sensitivity check across ten adaptively selected rounds. The earlier five-strategy comparison also reproduces, with R3–9 drawn from historical forward refits and R10 from a pre-outcome archive. A change in training data and a change in model settings occurred together. Measured outcomes cover the recipes sent to the lab under the incumbent policy. Keep freezing the challenger. Revisit model choice if independent new batches show a practically important improvement in shortlist or measured two-objective performance, or if a defect in the production point predictions is demonstrated. [Five-strategy archive](../../results/multi_objective_v2/rounds/ROUND_020/gp_comparison/predictions.csv) · [Earlier forward refits](../../docs/group10/audit/campaign_through_group10_20260917/all_campaign_predictions.csv)

## Prioritized plan

| Priority | Change | Acceptance check |
|---|---|---|
| **1. Correct reporting** | Reuse the existing future-band lookup for all eligible rounds with a matching production strategy. Add a strategy-era headline and show the expected recipe response and next-batch interval in a companion to the lab worksheet. Version the historical proposal interval, uncapped formulation SD, capped scoring SD and next-batch bounds explicitly. The frozen R21 archive can supply a read-only view. | Reproduce 152/205, 91/110 and 102/110 under their named definitions. Verify forecast and proposal hashes, preceding-round training cutoff, unique round/recipe match, mean agreement and reference exclusions. Flag missing or mismatched bounds. Preserve the existing public “unknown” status and historical receipts. The same inputs must reproduce the original acquisition scores, candidate IDs, ranks and backups. |
| **2. Test one residual calibration** | Use the frozen next-batch interval as baseline. Predeclare the earlier mean-error correction as a reporting-only challenger. Freeze its formula, training cutoff, point forecast and bounds on the next genuinely unseen round. Apply physical bounds equally for the displayed comparison. | Report each round and the cumulative covered count, width, interval score, MAE and which tail missed. Track the unadjusted forecasts alongside it. Reconsider promotion after independent new rounds confirm a useful gain. |
| **3. Test the intact-patch probability used for mechanics** | Label the worksheet's logistic-classifier probability and the optimizer's empirical combination probability. Freeze a second mechanical ranking using their 50:50 average, with the same recipes, GP, chemistry penalties, measured-intact gate and four-test budget. | Evaluate Brier score against each measured pass/fail and count nominated primaries that passed. Log actual backup promotions. Use measured incremental Pareto hypervolume per four tests for discovery value, keeping the same reference point and terminal-force definition. Track proposed substitutions with missing force as unknown. |
| **4. Improve the next measurements** | Fill the existing cell-batch, preparation, specimen, readout and protocol identifiers at collection. If several rounds remain and identifying batch sensitivity would change a decision, use a designated repeat slot for a chemically distinct anchor alongside the existing DMSO–sucrose reference. | Distinguish independent preparations and biological batches from images of one preparation. Compare anchor changes within the same batches. If the reference is available before other outcomes, timestamp any conditioned forecast separately. |
| **5. Test the marginal value of the fourth Instron slot** | Freeze a comparison that scores the fourth mechanical nomination with the first three supplied to the existing acquisition function as pending. Keep all other nominations, eligibility and promotion rules fixed. | Compare the set that would actually reach the instrument after the intact gate. If a future round produces a material disagreement, a predeclared single-slot comparison within the existing budget can provide outcome evidence. |

The reporting change belongs in the existing diagnostics, campaign summary and selection-output code. A regression fixture should exercise a known repeated recipe, an out-of-support cap, a control, a missing archive and a mismatched or duplicate row. Preserve the older `current` forecast's campaign-specific noise override if the forecast implementation is ever consolidated. The historical frozen models and archived intervals are sufficient for this reporting change. [Forecast matcher](../../src/08_multi_objective/helper/forecast_diagnostics.py) · [Campaign summary](../../src/08_multi_objective/helper/prospective_evaluation.py) · [Worksheet writer](../../src/08_multi_objective/helper/selection_reporting.py) · [Lab identifiers in ingestion](../../src/08_multi_objective/helper/feedback.py)

### Evidence for the two selection tests

**Intact-patch weighting.** On 88 non-control recipe-rounds in R13–20, 71 passed the intact gate. Both probability estimates were frozen before the outcome. The displayed classifier gave a lower Brier score in every round, **0.092 pooled versus 0.144** for the empirical probability used in mechanical ranking. Lower Brier means more accurate pass probabilities. For R21's fourth mechanical nomination, the 150 mM glucose + 17.1 mM creatine recipe, the operator sees **0.99** while the optimizer used **0.612**. On the same historical slates, a 50:50 blend would have increased initially passing primaries from 27/32 to 28/32. After backup promotion, the blend changed four recipe-rounds across four rounds. Three substitutions have no measured force, so the gain in two-objective yield is unknown. [Probability displayed](../../src/08_multi_objective/helper/selection_reporting.py) · [Probability used for ranking](../../src/08_multi_objective/helper/selection_scoring.py) · [R21 frozen worksheet](../../results/multi_objective_v2/rounds/ROUND_021/proposal/proposal.csv)

**Mechanical slot allocation.** R21 has four mechanical nominations. The three newly nominated ordinary recipes all contain glucose and creatine. Replaying the last pick with the first three accounted for changes it from **150 mM glucose + 17.1 mM creatine** (predicted 36.18% viability, 0.720 N/needle) to **78.4 mM ectoin + 1.056 M ethylene glycol + 3.19% HSA** (74.03%, 0.395 N/needle). Those are forecasts for competing trade-offs. Across R13–20, the same replay changed the fourth nomination in three rounds and the required four actual-intact recipes in **zero of eight**. This makes it a lower-priority experiment. The replay held the screened slate fixed, reproduced the archived singleton scores and used the existing feasibility weights and chemistry penalties. Extra discretionary tests were outside the four-test comparison. [Acquisition function](../../src/08_multi_objective/helper/gp_strategy.py) · [Mechanical ranking](../../src/08_multi_objective/helper/group10_selection.py) · [R21 recipe list](../../results/multi_objective_v2/rounds/ROUND_021/proposal/summary.txt)

### Round-by-round check of the production interval

These are all 11 eligible non-control formulations in each round. Cumulative scores weight each scored formulation-round equally.

| Round | Proposal covered | Next-batch covered | Proposal score | Next-batch score | Cumulative next-batch covered | Cumulative next-batch score |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 10/11 | 11/11 | 68.2 | 68.0 | 11/11 | 68.0 |
| 12 | 8/11 | 10/11 | 156.2 | 63.2 | 21/22 | 65.6 |
| 13 | 8/11 | 11/11 | 74.9 | 72.1 | 32/33 | 67.7 |
| 14 | 8/11 | 9/11 | 247.8 | 157.6 | 41/44 | 90.2 |
| 15 | 10/11 | 10/11 | 148.1 | 111.5 | 51/55 | 94.5 |
| 16 | 8/11 | 8/11 | 230.6 | 136.2 | 59/66 | 101.4 |
| 17 | 10/11 | 10/11 | 104.3 | 90.9 | 69/77 | 99.9 |
| 18 | 11/11 | 11/11 | 55.6 | 76.7 | 80/88 | 97.0 |
| 19 | 10/11 | 11/11 | 67.1 | 78.9 | 91/99 | 95.0 |
| 20 | 8/11 | 11/11 | 148.2 | 67.9 | 102/110 | 92.3 |
