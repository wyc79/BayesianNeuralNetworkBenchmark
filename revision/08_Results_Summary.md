# Results summary: what the data support, and what the paper should say

**Written 2026-10-13.** Companion to `07_STATUS.md` (which records what ran). This file reads the
results against the paper's intended claim and says which statements the evidence carries.

The intended claim, as stated: (1) uncertainty estimation from Bayesian models is worth having, and
(2) models must be validated across datasets (external validation), because that is where uncertainty
matters.

Sources: E3/E4/E7 (Kermany, 2026-09-28), E10 (Kermany -> RSNA, 2026-10-04), E11 (RSNA-trained,
RSNA-tested; read from Drive 2026-10-13, see section 6), E12 (RSNA -> Kermany, 2026-10-08). E3/E10/E12
numbers are copied from `07_STATUS.md`; E11 numbers from `final_rsna/pretrained_empirical/`.

---

## 0. Bottom line

**What the data support**

1. Correct inference is a precondition for any Bayesian backbone. With stored BatchNorm statistics,
   modes 2-3 collapse to one class and mode 4 loses 0.13-0.20 balanced accuracy on the same weights.
   Per-sample BN recalibration fixes it and needs no tuning (32-256 images, T 4-16, all equivalent).
   This is the paper's strongest, cleanest result.
2. In-domain, the level of Bayesianization does not reliably change discrimination. On original
   images, modes 1-3 tie mode 0 on F1 on both datasets (all CIs include 0). Mode 4 is +0.025 on Kermany
   (CLAHE arm) and -0.024 on RSNA (CLAHE arm; -0.018 original), both CIs excluding 0, one seed each:
   the sign flips between datasets. In-domain calibration gains (Kermany ECE 0.025-0.031 vs 0.054;
   RSNA 0.010-0.021 vs 0.039) mostly disappear once mode 0 gets temperature scaling (0.027; 0.016).
3. Under dataset shift, every model degrades (AUROC 0.98 -> 0.87-0.94; same 624 images: AUROC -0.05
   to -0.12). In-domain numbers overstate deployable performance for all ten configurations. This is
   the external-validation claim, and it holds in both transfer directions.
4. Predictive uncertainty is higher on errors for every model in every setting (in-domain and
   shifted, both datasets), rises under shift, and deferring the 20% most uncertain images raises
   accuracy 4-6 points for every model in all four evaluations. This supports uncertainty-gated triage.
5. Where the Bayesianization level does matter is calibration and operating point under shift.
   Head-only (mode 1) keeps the best or near-best ECE in both directions (0.077 and 0.061 on original
   images, vs 0.150 and 0.071 for mode 0) and keeps its predicted-positive rate near the true rate.
   Full Bayesian backbones (modes 2-4) look calibrated in-domain (fitted temperature ~1) and become
   overconfident under shift: they call 85-97% of Kermany images positive (specificity 0.11-0.46) and
   lose 0.13-0.27 balanced accuracy vs 0.04-0.12 for modes 0/1.

**What the data do not support, as the claim is currently phrased**

- "Bayesian uncertainty flags dataset shift" is too strong. Mode 0's own 1 - max-probability rises
  under shift and defers just as well. Mutual information (the Bayesian-only, epistemic signal) was
  no better than 1 - max prob. The supportable statement is: *predictive uncertainty* flags shift
  for every model; the Bayesian-specific epistemic term added nothing measurable here.
- "Full Bayesian models give better uncertainty" is contradicted under shift (point 5).
- "The fully Bayesian model beats the baseline" is not supported. The Kermany primary endpoint
  (mode 4 - mode 0, CLAHE, F1 +0.025, 95% CI +0.008 to +0.042) is met, but the pre-specified RSNA
  primary endpoint (same contrast) is -0.024 (CI -0.035 to -0.014), and mode 4 is the worst of the
  ten models on RSNA in both arms. One seed per model, so each CI covers test-set variance only (St1).
  On Kermany the gap also comes mostly from CLAHE lowering mode 0 (0.939 -> 0.920) rather than
  raising mode 4 (0.940 -> 0.945). Report both endpoints, in the same paragraph, as "no consistent
  effect of full Bayesianization on F1; sign depends on dataset".
- Mutual information (epistemic, Bayesian-only) does not beat 1 - max prob at 20% deferral. Over
  the 32 Bayesian model x evaluation cells: within 0.01 in 25, worse by more than 0.01 in 5, better
  by more than 0.01 in 2 (both RSNA-trained CLAHE models on Kermany, modes 2 and 4, +0.020 and
  +0.026). Two cells out of 32 are not a pattern; report MI as no better than max-prob overall.

**Recommended framing (one paragraph)**

Once inference under a weight posterior is done correctly, Bayesian and deterministic ResNet-50s are
indistinguishable in-domain on discrimination on two datasets (the fully Bayesian model is slightly
better on one and slightly worse on the other), and temperature scaling closes most of the in-domain
calibration gap. The differences appear under dataset shift. All models lose 0.05-0.12 AUROC on an
external hospital; predictive uncertainty rises for all of them and identifies the images most
likely to be wrong, so uncertainty-gated deferral recovers 4-6 accuracy points regardless of model.
Head-only Bayesianization retains calibration under shift at 25 ms/image; fully Bayesian backbones
become overconfident and over-call the positive class at ~3 s/image. We therefore argue for
uncertainty-aware external validation as a reporting requirement, and for head-only Bayesianization
(or a temperature-scaled deterministic model with deferral) as the practical option. The results do
not support fully Bayesian backbones for this task.

---

## 1. Evidence table

| # | claim | evidence | strength | how to word it |
|---|---|---|---|---|
| 1 | Stored BN statistics break Bayesian backbones; per-sample BN fixes it | E4: modes 2-3 bal. acc 0.50, mode 4 0.71-0.78 stored vs 0.90-0.91 corrected, same weights. Step 0: frac_pred_positive 1.000 on the broken path | **strong** (mechanism, reproduced on real data and synthetic) | state as fact; central figure |
| 2 | The fix needs no tuning | E1: 12 cells, accuracy 0.920-0.941, no trend in calib budget or T; cost driven by T only | moderate (one run per cell, no error bars) | "insensitive to calibration budget and MC samples within the ranges tested" |
| 3 | In-domain, modes 1-3 tie mode 0 on F1 (original images) | E3: F1 0.939-0.946, CIs include 0. E11: F1 0.909-0.916, CIs include 0 | moderate-strong (two datasets, 1 seed each) | "no evidence of a difference" |
| 4 | Primary endpoint: mode 4 > mode 0 on CLAHE arm | Kermany +0.025 (CI +0.008 to +0.042). RSNA -0.024 (CI -0.035 to -0.014); mode 4 original -0.018 (CI excludes 0) | **inconsistent** (sign flips between datasets; 1 seed each) | "met on Kermany, reversed on RSNA; no consistent effect" |
| 5 | In-domain calibration advantage of Bayesian modes | Kermany ECE 0.025-0.031 vs 0.054, after temp. scaling 0.022-0.028 vs 0.027. RSNA 0.010-0.021 vs 0.039, after 0.008-0.030 vs 0.016 | **weak after temperature scaling** (same pattern on both datasets) | "mostly closed by temperature scaling"; do not lead with it |
| 6 | External validation: all models degrade | E10: AUROC 0.98 -> 0.87-0.94. Same RSNA test split, transferred vs RSNA-trained: F1 -0.10 to -0.23, bal. acc -0.08 to -0.25, all CIs exclude 0. E12 same 624 Kermany images: AUROC -0.05 to -0.12 | **strong** (both directions, two matched comparisons) | state as fact; give per-view numbers |
| 7 | Uncertainty is higher on errors for every model | E3, E10, E11, E12: predictive entropy on errors 3-5x that on correct predictions, all 10 models, mode 0 included | strong | state as fact, including mode 0 |
| 8 | Deferral helps | top-20% deferral +4-6 points for every model in all four evaluations (e.g. E11 mode 0: 0.927 -> 0.976) | strong, but not Bayesian-specific | "for every model, including the deterministic baseline" |
| 9 | Epistemic (MI) beats max-prob | 32 cells at 20% deferral: within 0.01 in 25, worse in 5, better in 2 (E12 CLAHE modes 2, 4). In-domain mode 4 is worse on both datasets (E11: 0.945 vs 0.958) | **not supported** (negative result) | report plainly |
| 10 | Head-only keeps calibration under shift | E10 original: mode 1 ECE 0.077 (best), mode 3 0.085, mode 0 0.150. E12 original: mode 1 0.061 (best), mode 0 0.071, mode 3 0.090 | moderate (exploratory; consistent in both directions) | "retained calibration in both transfer directions"; label exploratory |
| 11 | Full backbones over-call positives under shift | E12: modes 2-4 pred. positive 0.85-0.97, spec 0.11-0.46; E10 same pattern except mode 3 original | moderate-strong (both directions; E12 has little prevalence shift, so this is not label shift alone) | state; it is a limitation of full Bayesianization |
| 12 | Full backbones degrade more under shift | E12 same 624: bal. acc -0.13 to -0.27 (modes 2-4) vs -0.04 to -0.12 (modes 0/1) | moderate | state |
| 13 | Mode 0 transfers best on AUROC | E10: 0.942 (mode 0 original) | moderate | state; ranking is preserved, outputs shift |
| 14 | Inference cost | 0.6 ms (mode 0), 25 ms (mode 1), ~3 s (modes 2-4), A100 | strong | state; the one axis where mode 1 wins outright |
| 15 | CLAHE helps | E3: -0.02 to -0.03 F1 for modes 0-3, none for mode 4. E11: +0.015 for mode 0, -0.011 for modes 1-2, none for 3-4. E10: hurts all but mode 1 | **not supported**; effect flips sign by dataset; old Conclusion (c) withdrawn | "no consistent effect; dataset-dependent" |
| 16 | Mode 3 is a sweet spot | E10 best bal. acc (0.847); E12 best AUROC (0.913) but bal. acc 6th of 10 | **inconsistent** | do not single out mode 3 |

---

## 2. Results section, in order, with the numbers to drop in

Replace the scaffold in `02_Revised_Sections.md` section 4. Suggested order puts the mechanism
first, the in-domain tie second, and the shift results (the paper's argument) last and longest.

### 4.1 Inference under a weight posterior (E4, Step 0, E1)
- Figure 2 (central): balanced accuracy, stored vs per-sample BN, modes 1-4, same weights.
  Carry `frac_pred_positive` as the diagnostic column.
- Text: modes 2-3 collapse to one class (bal. acc 0.50); mode 4 0.71-0.78 vs 0.90-0.91.
  Note that AUROC hides the collapse because it never looks at argmax.
- E1 sentence: accuracy 0.920-0.941 across calib_batches {1,2,4,8} x T {4,8,16}; chose 64 images, T=50.

### 4.2 In-domain performance (E3)
- Table 2: F1, AUROC, bal. acc, ECE (mass), ECE after temperature scaling, per configuration, with CIs.
- Table 3: paired differences vs mode 0.
- Text: Kermany primary endpoint met (+0.025, CI +0.008 to +0.042), one seed per model. Original-image
  arm: all CIs include 0. Say in the same paragraph that the CLAHE-arm gap comes from mode 0 losing
  0.019 under CLAHE while mode 4 is unchanged, and that the RSNA primary endpoint (4.5) reverses it.

### 4.3 Calibration and cost in-domain (E7, St5, St6)
- ECE before and after temperature scaling. Bayesian modes 0.025-0.031 vs mode 0 0.054 before;
  0.022-0.028 vs 0.027 after. State that temperature scaling closes most of the gap.
- Cost: 0.6 ms / 25 ms / ~3 s per image.
- This replaces the old 4.3 (prior sensitivity). The post-fix prior sweep (E6) was never run, and the
  pre-fix sweep was a no-op (C1/C2). Do not reuse the old prior-sweep numbers.

### 4.4 External validation, Kermany -> RSNA (E10)
- Table 4: AUROC (in-domain -> RSNA), bal. acc, sens/spec, ECE (in-domain -> RSNA), all 10 configs,
  plus per-view (AP / PA) AUROC.
- Text: all models drop (0.98 -> 0.87-0.94). Mode 0 original best AUROC (0.942). Models over-call
  pneumonia (RSNA 40% positive, Kermany 74%; most models flag 55-77%). ECE: mode 1 0.077, mode 3 0.085,
  mode 0 0.150 (original). CLAHE hurts under shift for all but mode 1.
- View shortcut: AP 74% positive, PA 16%; within-view AUROC lower (mode 0 original: 0.92 AP, 0.88 PA).
- With n = 14,863 nearly every CI excludes 0: interpret by effect size.

### 4.5 RSNA in-domain (E11) and external validation, RSNA -> Kermany (E12)
- E11 table (section 6 below): F1, AUROC, bal. acc, sens/spec, ECE before/after temperature scaling,
  per-view AUROC. n = 2,973, 40% positive.
- Text: RSNA primary endpoint (pre-specified 2026-10-05, mode 4 - mode 0, CLAHE, F1) = -0.024
  (CI -0.035 to -0.014). Mode 4 is the lowest of the ten on F1, AUROC and balanced accuracy in both
  arms. Modes 1-3 tie mode 0 on original images; on CLAHE modes 1, 2, 4 are 0.019-0.024 below mode 0
  (CIs exclude 0), mode 3 ties. ECE: modes 1-4 0.010-0.021 vs mode 0 0.039; after temperature
  scaling 0.008-0.030 vs 0.016. CLAHE: +0.015 F1 for mode 0, -0.011 for modes 1-2.
- Transferred vs RSNA-trained on the same RSNA test split: F1 -0.10 to -0.23, bal. acc -0.08 (mode 3)
  to -0.25 (mode 2 CLAHE); ECE 0.01-0.04 -> 0.08-0.29. Modes 1 and 3 (original) keep ECE at 0.08;
  mode 0 goes to 0.15.
- E12 table: AUROC, bal. acc, pred. positive, spec, ECE.
- Text: modes 2-4 call 85-97% positive (spec 0.11-0.46) even with RSNA-chosen Youden thresholds;
  modes 0/1 stay near the true rate. Fitted temperature ~1 for modes 2-4 on RSNA validation, so
  they are calibrated in-domain and overconfident only under shift. Little prevalence shift in this
  direction (74% vs 73%), so this is not label shift.
- Same 624 test images, transferred vs trained: AUROC -0.05 to -0.12 all models; bal. acc -0.04 to
  -0.12 (modes 0/1) vs -0.13 to -0.27 (modes 2-4).

### 4.6 Uncertainty and deferral under shift (E10, E12)
- Table or figure: uncertainty on correct vs incorrect, in-domain vs shifted, per model.
- Deferral curve: accuracy on retained cases vs fraction deferred, all 10 models, mode 0 on
  1 - max prob (C14: BALD is 0 by construction for mode 0).
- Text: uncertainty rises under shift for every model and is higher on errors. Deferring the 20%
  most uncertain raises accuracy 4-6 points for every model. Mutual information was no better than
  1 - max prob. Say this plainly; it is the honest answer to R2-2/R2-5.

### 4.7 CLAHE (E3, E10)
- Per-mode paired CLAHE effect. -0.02 to -0.03 F1 for modes 0-3 in-domain, none for mode 4; hurts
  under shift for all but mode 1, mostly through calibration. Withdraw old Conclusion (c).

### 4.8 Explainability
- Keep only if the integrated-gradients run exists post-fix. If not, drop the subsection.

---

## 3. Statements to remove or soften

| current or tempting statement | problem | replacement |
|---|---|---|
| "Bayesian uncertainty flags dataset shift" | mode 0 flags it too; MI no better than max-prob | "predictive uncertainty flags shift for every model" |
| "Bayesian models are better calibrated" | true only before temperature scaling in-domain; under shift true only for mode 1 (and mode 3 one way) | "head-only Bayesianization retained calibration under shift; full backbones did not" |
| "the fully Bayesian model outperforms the baseline" | primary endpoint only on CLAHE arm, 1 seed, driven by mode 0's CLAHE loss; under shift mode 4 is among the worst | "matches the baseline in-domain once inference is corrected; less robust under shift" |
| "five-level ladder" | modes 2-4 differ by < 0.25% of parameters (M9) | "two levels, head-only and backbone, with three backbone variants"; or add the depth ladder (E8, not run) |
| "all other components held constant" | per-mode BO (M10) | "each mode tuned independently under an identical protocol" |
| "k-fold" / "out-of-fold" | search is Monte Carlo CV (C11) | "repeated seeded random splits with a held-out scoring fold" |
| prior-sweep results | pre-fix sweep was a no-op (C1/C2); E6 not run | drop, or run E6 |
| mode 3 as the recommended level | inconsistent across directions (section 1, row 16) | recommend mode 1 on cost + calibration; do not rank modes 2-4 |
| CLAHE benefits both model types | contradicted by E3 and E10 | withdraw |

---

## 4. Rigor caveats that must appear in the text

1. **One seed per model (St1).** Every in-domain CI covers test-set variance only. Either run E5
   (modes 0, 1, 4; seeds 1, 2; cheap with the shrunk cache) or state it as a limitation in 4.2 and
   5.4. The two primary endpoints are +0.025 and -0.024 with one seed each; seed SD on CXR ResNets
   is 0.5-1.5 points. Running E5 on both datasets is the right call; without it, write "no consistent
   effect" and nothing stronger in either direction.
2. **Multiplicity (St2).** One pre-specified primary endpoint per dataset; everything else labelled
   exploratory, in the text and table captions.
3. **ECE (St3, St4).** Equal-mass bins; bootstrap conditions on the T=50 predictive, so ECE and NLL
   CIs are slightly narrow. Say so once.
4. **Kermany structure (St7).** Pediatric, single centre, several images per patient; the bootstrap
   resamples images, so E12 CIs are a bit narrow.
5. **RSNA view shortcut.** Report per-view results for E10 and E11.
6. **Prevalence shift.** Kermany 74% positive, RSNA 40%. Part of the specificity loss in E10 is
   label shift; E12 (little prevalence shift) shows the over-calling is not only that.
7. **Hyperparameters.** Search on CLAHE only; original arm uses CLAHE-tuned settings. RSNA reuses
   Kermany settings. Mode 1's search log was empty; check `checkpoint_1.pkl` before quoting its
   selected setting.
8. **Temperature and thresholds** are always fitted on the source domain. State it; it is what makes
   the shift comparison fair.

---

## 5. Owed before the Results section can be final

| item | why | cost |
|---|---|---|
| E5 seeds (modes 0, 1, 4) | primary endpoint rests on one run | 3 x 2 jobs, cheap |
| per-view tables for E10 | view shortcut | already in `rsna_by_view.json`; E11 per-view is in section 6 |
| E1 repeats for error bars (optional) | the T=4 line slopes the wrong way | ~30 min |
| decide on E8 (depth ladder) | only honest answer to M9 / R2-3; otherwise reword the ladder | 2-4 runs |
| explainability post-fix (or drop 4.8) | old figures came from pre-fix models | one eval pass |
| update `01_Response_to_Reviewers.md` R1-3, R2-6 | "we decline a second dataset" no longer holds | writing |

---

## 6. E11: RSNA-trained models on the RSNA test split (read 2026-10-13)

Source: `revision_2026/final_rsna/pretrained_empirical/test_results.json`, `test_contrasts.json`,
`test_by_view.json`, `transfer_vs_trained.json`. Seed 0, Kermany hyperparameters, 2,973 test images
(1,770 Normal / 1,203 Lung Opacity, 40% positive). Temperature, thresholds and BN calibration from
the RSNA validation set. Not yet in `07_STATUS.md`; copy this section there.

| model | F1 | AUROC | bal. acc | sens / spec | ECE (mass) | ECE after temp. | T | AUROC AP / PA |
|---|---|---|---|---|---|---|---|---|
| 0 original | 0.909 | 0.976 | 0.923 | 0.90 / 0.94 | 0.039 | 0.016 | 1.53 | 0.960 / 0.961 |
| 1 original | 0.916 | 0.975 | 0.929 | 0.92 / 0.94 | 0.021 | 0.011 | 1.26 | 0.968 / 0.944 |
| 2 original | 0.916 | **0.979** | **0.930** | 0.92 / 0.94 | 0.010 | 0.010 | 0.97 | 0.964 / 0.963 |
| 3 original | 0.911 | 0.975 | 0.924 | 0.89 / 0.96 | 0.019 | 0.020 | 1.02 | 0.961 / 0.954 |
| 4 original | 0.891 | 0.961 | 0.907 | 0.87 / 0.95 | 0.019 | 0.018 | 0.90 | 0.937 / 0.925 |
| 0 CLAHE | **0.924** | **0.979** | **0.936** | 0.92 / 0.96 | 0.029 | 0.015 | 1.57 | 0.967 / 0.960 |
| 1 CLAHE | 0.904 | 0.974 | 0.918 | 0.88 / 0.95 | 0.019 | 0.030 | 0.82 | 0.965 / 0.948 |
| 2 CLAHE | 0.906 | 0.976 | 0.921 | 0.91 / 0.94 | 0.012 | 0.015 | 1.03 | 0.961 / 0.956 |
| 3 CLAHE | 0.916 | 0.977 | 0.927 | 0.89 / 0.96 | **0.008** | **0.008** | 1.07 | 0.965 / 0.961 |
| 4 CLAHE | 0.900 | 0.973 | 0.914 | 0.88 / 0.95 | 0.017 | 0.016 | 0.90 | 0.953 / 0.954 |

Paired contrasts vs mode 0 (F1, 95% CI):

| contrast | original | CLAHE |
|---|---|---|
| mode 1 - mode 0 | +0.006 (-0.004, +0.016) | -0.020 (-0.031, -0.010) |
| mode 2 - mode 0 | +0.007 (-0.003, +0.016) | -0.019 (-0.028, -0.010) |
| mode 3 - mode 0 | +0.002 (-0.008, +0.012) | -0.008 (-0.018, +0.001) |
| **mode 4 - mode 0 (primary)** | -0.018 (-0.030, -0.007) | **-0.024 (-0.035, -0.014)** |

CLAHE - original, F1: mode 0 +0.015 (+0.006, +0.024); mode 1 -0.011 (-0.022, -0.001); mode 2 -0.011
(-0.019, -0.002); modes 3, 4 CIs include 0.

Deferral, accuracy at 20% deferred (1 - max prob): mode 0 0.927 -> 0.976; modes 1-3 0.930-0.932 ->
0.972-0.979; mode 4 0.914 -> 0.958. Mutual information at the same budget: 0.945-0.976, never better
than max-prob by more than 0.002, and 0.013 worse for mode 4 original.

Uncertainty on errors vs correct (predictive entropy): mode 0 0.36 vs 0.07; mode 1 0.38 vs 0.10;
modes 2-4 0.45-0.48 vs 0.16-0.21. The separation is present for every model.

Transferred (Kermany-trained) vs RSNA-trained, same 2,973 images, original arm:

| model | F1 trained -> transferred | bal. acc | AUROC | ECE |
|---|---|---|---|---|
| 0 | 0.909 -> 0.791 | 0.923 -> 0.821 | 0.976 -> 0.942 | 0.039 -> 0.151 |
| 1 | 0.916 -> 0.772 | 0.929 -> 0.801 | 0.975 -> 0.921 | 0.021 -> 0.079 |
| 2 | 0.916 -> 0.724 | 0.930 -> 0.745 | 0.979 -> 0.919 | 0.010 -> 0.194 |
| 3 | 0.911 -> 0.816 | 0.924 -> 0.846 | 0.975 -> 0.919 | 0.019 -> 0.083 |
| 4 | 0.891 -> 0.735 | 0.907 -> 0.760 | 0.961 -> 0.900 | 0.019 -> 0.132 |

All differences have CIs excluding 0. CLAHE arm is worse for every mode when transferred
(bal. acc 0.67-0.83, ECE 0.15-0.29).

What E11 adds to the story:
- Modes 1-3 reproduce the in-domain tie with mode 0 on a second dataset. Mode 4 does not: it is the
  worst model on RSNA, reversing the Kermany primary endpoint.
- In-domain ECE advantage of Bayesian modes before temperature scaling reproduces (0.010-0.021 vs
  0.039) and again mostly closes after it (vs 0.016). Mode 3 CLAHE at 0.008 is the only one clearly
  below the temperature-scaled baseline.
- The view shortcut does not inflate in-domain AUROC much here: within-view AUROC is 0.94-0.97,
  close to the pooled value.
- Deferral and error-vs-correct separation hold in-domain as well as under shift, for every model.
