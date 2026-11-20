# Manuscript changes (consolidated, 2026-11-18)

One list of what changes in the manuscript and why, merging the per-point tables in `10_Response_R1.md` and `11_Response_R2.md`. This is the source for the "Summary of changes" block at the front of the letter and for the section numbering both response files refer to. Supersedes the tables in `06_Paper_Change_Map.md` (July, pre-results) where they differ.

Status column: **done** = result exists in `revision_2026/final*/`; **E5** = needs the seed runs; **write** = text only; **make** = figure or table to build from existing JSON.

---

## Cover note to the editor (short, for the top of the letter)

Both reviewers recommended major revision. In addressing Reviewer 2's point 3 (whether the fully Bayesian model had been disadvantaged) we found a defect in our inference procedure: BatchNorm's stored statistics are invalid under a weight posterior, and every model with a stochastic backbone had been evaluated on a collapsed path. The submitted ordering of models, and the claim that partial-Bayesian models outperform the alternatives, were largely artefacts of this and are withdrawn. The revision corrects inference, adds a second dataset and cross-hospital evaluation in both directions, adds statistical inference and seed replication throughout, and rescopes the paper to what the corrected results support: head-only Bayesianisation matches a deterministic ResNet-50 on accuracy, is better calibrated without post hoc correction, keeps that calibration under cross-hospital shift, and costs little; a fully Bayesian backbone is no more accurate and is less robust. Every number in the submitted manuscript is replaced. We are content for the editor to treat the result as a new submission if that is the appropriate course.

---

## Revised structure

| # | Section | Status vs submitted |
|---|---|---|
| | Title | changed |
| | Abstract | rewritten |
| 1 | Introduction | rewritten, shortened |
| 2 | Related Work | new |
| 3.1 | Datasets (Kermany, RSNA) | rewritten; RSNA new |
| 3.2 | Preprocessing and augmentation | rewritten |
| 3.3 | Bayesian integration levels | rewritten |
| 3.4 | Prior and posterior specification | rewritten |
| 3.5 | Objective | rewritten, one equation |
| 3.6 | Hyperparameter selection | rewritten |
| 3.7 | Inference under a weight posterior | new |
| 3.8 | Evaluation and statistical inference | rewritten |
| 3.9 | Explainability | keep only if re-run on corrected models, else drop |
| 4.1 | Inference under a weight posterior (results) | new; central figure |
| 4.2 | In-domain performance, Kermany | rebuilt |
| 4.3 | Calibration and inference cost in-domain | new (replaces old prior-sensitivity section) |
| 4.4 | External validation, Kermany to RSNA | new |
| 4.5 | RSNA in-domain and external validation, RSNA to Kermany | new |
| 4.6 | Uncertainty and deferral | new (replaces the two-image analysis) |
| 4.7 | CLAHE (exploratory) | rewritten, shortened |
| 4.8 | Explainability | as 3.9 |
| 5.1 | What the integration level changes, and what it does not | rewritten |
| 5.2 | Inference, not optimisation, explains the submitted result | new |
| 5.3 | Clinical implications: operating points and triage | new |
| 5.4 | Limitations | rewritten, longer |
| 5.5 | Future work | rewritten |
| 6 | Conclusion | rewritten |

Note for the response files: `10_Response_R1.md` refers to "Section 3.7 (Evaluation and statistical inference)"; with the new 3.7 it becomes 3.8. Both files are patched to the numbering above.

---

## Section by section

| Section | Change | Driven by | Status |
|---|---|---|---|
| Title | Replace with a title about calibration and uncertainty under cross-hospital shift; no "outperforms". Suggested: "Partial Bayesian ResNets for chest X-ray classification: calibration and uncertainty under cross-hospital shift" | R1-1, R2-6 | write; decide |
| Abstract | Rescoped claim; two datasets; both transfer directions; head-only retains calibration under shift; full backbone no more accurate, less robust, 100x cost; uncertainty-gated deferral helps every model | R1-1, R1-3, R2-6 | write; E5 for seed SDs |
| 1 Introduction | Cut the Bayes' theorem exposition to one cited paragraph; cut Plaquenil material to a sentence in 5.5; new two-sentence gap statement (text in `10_` R1-1); state research question as: what does each level of Bayesian integration change in accuracy, calibration, robustness to a new hospital and cost | R2-m1, R1-1 | write |
| 2 Related Work | New. Four paragraphs from `09_Novelty_Check.md` "Text to lift": partial-Bayesian / last-layer literature (Kristiadi 2020, Daxberger 2021, Sharma 2023, Harrison 2024, Abboud 2024); Prabhudesai 2023 differentiated; cross-site CXR generalisation (Zech 2018, Pooch 2020, Yu 2022, Cohen 2020, Nazim-E-Alam 2026); Bayesian CXR under shift (Band 2021, Ovadia 2019, Bargagna 2023) | R1-1, R2-7 | write |
| 3.1 Datasets | Kermany: paediatric, single-centre, several images per patient, official 624-image test split; val folder returned to train; 200-image balanced validation set (fixed seed, shared by all models). RSNA: selection rationale; binarisation (Normal + Lung Opacity, 14,863, 40.4% positive, third class excluded); size-matched training sample (5,232, 74% positive, hyperparameters reused); stratified 2,973-image test split; `rsna_split.csv` committed | R1-3, R2-1, R2-6 | write |
| 3.2 Preprocessing and augmentation | CLAHE kept as an image arm. RandomPerspective removed; table of retained transforms with acquisition variable and source (table in `10_` R1-9); no flips; rotation +/-15 with the defending sentence; hyperparameters searched on CLAHE arm and reused for original arm | R1-9, R1-2 | write; confirm settings vs `model_fcns.py` |
| 3.3 Bayesian integration levels | Five variants defined by layer type; Table 1 with stochastic weight count and share of the 2-class network's 23.51M weights (0 / 4.1k / 23.45M / 23.46M / 23.51M; 0 / 0.02 / 99.8 / 99.8 / 100%); say plainly it is two levels (head, backbone) with three backbone variants, not a five-level ladder; drop "all other components held constant" | R2-3 | write; shares from `table1_lambda_eff.json` |
| 3.4 Prior and posterior specification | Prior mean = pretrained weights, prior scale = per-layer empirical SD of pretrained weights (MOPED mean; empirical-Bayes scale); posterior scale initialised from the same statistics, independently of the prior; BN scale prior mean 1; remove "consistent with the observed weight distributions" sentence and the 0.001591 figure; state that the submitted sweep could not vary the posterior | R1-8, R2-3 | write |
| 3.5 Objective | One equation: (1-p) NLL + p KL_sum/n, KL over all stochastic parameters, mean reduction; deterministic model is the p = 0 limit (NLL only); Eq. 5 removed; Table 1 column lambda_eff = pN/((1-p)n) per variant; "delta-posterior limit up to an additive constant" | R1-7 | write; lambda_eff from `table1_lambda_eff.json` |
| 3.6 Hyperparameter selection | GP Bayesian optimisation per variant, 20 candidates, identical space / budget / seed; 3 seeded random splits per candidate into train / early-stop / score; KL weight log-uniform 1e-4 to 0.3 for Bayesian variants, no KL dimension for mode 0; "repeated seeded random splits", never "k-fold"; table of selected hyperparameters loaded from the saved optimiser output | R2-1, R2-4, R1-7 | write; confirm FOLDS/ITERATIONS |
| 3.7 Inference under a weight posterior | New. Mechanism (BN statistics are a function of the weights); why training hides it; why no stored statistic repairs it; the fix (recalibrate per draw on 64 training images, T = 50, Maddox 2019); cost; applied in search and evaluation | R2-3 | write |
| 3.8 Evaluation and statistical inference | Metrics with 2,000-resample bootstrap CIs; paired bootstrap differences and p-values; one pre-specified primary endpoint per dataset (paired F1, mode 4 minus mode 0, CLAHE arm; dates), all else exploratory, no multiplicity correction; equal-mass ECE, Brier, NLL; temperature scaling fitted on validation; operating points on validation (Youden, sensitivity 0.95); deferral curves; inference cost; three seeds for modes 0/1/4 with mean and SD; cross-dataset protocol (threshold, temperature and BN calibration fixed at source) | R1-4/5/6/10, R2-1, R2-2, R2-4, R2-5 | write; E5 |
| 3.9 Explainability | Keep only if integrated gradients are re-run on corrected models; otherwise drop with 4.8 | (none) | decide |
| 4.1 Inference results | Figure 2 (central): balanced accuracy with stored vs per-sample BN, modes 1 to 4, same weights, predicted-positive fraction as diagnostic; modes 2-3 collapse to 0.50, mode 4 0.71-0.78 vs 0.90-0.91; E1 sentence (insensitive to budget 32-256 images and T 4-16) | R2-3 | make figure from `test_results.json` `stored_bn` |
| 4.2 In-domain, Kermany | Table 2: per configuration F1, AUROC, balanced accuracy, sens/spec/PPV/NPV, AUPRC, ECE, ECE after temperature, with CIs; mean (SD) over seeds for modes 0/1/4. Table 3: paired differences vs mode 0 with CIs, p, and within-seed differences. Text: primary endpoint +0.025 (CI +0.008 to +0.042) met; original arm all CIs include 0; CLAHE-arm gap comes from mode 0 losing 0.019 under CLAHE; RSNA reverses it (4.5) | R1-4/5/6, R2-4, R2-5 | E5; make tables |
| 4.3 Calibration and cost | ECE before / after temperature scaling: Bayesian 0.025-0.031 vs 0.054 before, 0.022-0.028 vs 0.027 after; fitted temperatures (Bayesian 1.0-1.5, baseline 1.5-2.0); cost 0.6 ms / 25 ms / ~3 s per image (A100) | R2-2, R2-5 | write; numbers exist |
| 4.4 External, Kermany to RSNA | Table 4: AUROC in-domain to RSNA (0.98 to 0.87-0.94), balanced accuracy, sens/spec at source threshold, ECE (mode 1 0.077, mode 0 0.150), predicted-positive fraction; per-view AUROC (supplement); n = 14,863 so interpret by effect size; mode 0 original best transferred AUROC 0.942 | R1-3, R2-5, R2-6 | make tables; `supp_table_by_view.md` |
| 4.5 RSNA in-domain and RSNA to Kermany | E11 table (`08_` section 6); RSNA primary endpoint -0.024 (CI -0.035 to -0.014); mode 4 lowest of ten; transferred vs trained on the same 2,973 images (F1 -0.10 to -0.23, both arms); E12 table: modes 2-4 call 85-97% positive, spec 0.11-0.46, with little prevalence shift; same 624 images AUROC -0.05 to -0.12; balanced accuracy loss 0.04-0.12 (modes 0/1) vs 0.13-0.27 (modes 2-4) | R1-3, R2-6 | make tables; E5 for seed SDs |
| 4.6 Uncertainty and deferral | Figure: predictive entropy on correct vs incorrect, all models, four evaluations (3-5x). Deferral curves, all models, 1 - max prob for mode 0; 20% deferral +4-6 points everywhere; MI no better than max-prob (25 / 5 / 2 of 32 cells). Reliability diagrams in supplement | R2-2, R2-5 | make figures from `test_results.json` |
| 4.7 CLAHE | Short paragraph: paired CLAHE effects per mode on both datasets (Kermany -0.019 mode 0, -0.034 mode 1, interaction -0.014 CI includes 0; RSNA +0.015 / -0.011); sign depends on dataset and direction; no consistent effect; mechanistic story withdrawn; per-mode contrasts to supplement | R1-2 | write; numbers exist |
| 4.8 Explainability | As 3.9 | | decide |
| 5.1 What the integration level changes | In-domain: no reliable change in discrimination, calibration gain mostly closed by temperature scaling. Under shift: all degrade; head-only keeps calibration and operating point; full backbone overconfident, over-calls positives, 100x cost. Do not single out mode 3. Position vs Ovadia 2019 (head-only under synthetic shift) and Izmailov 2021 | R1-1, R1-3, R2-3 | write |
| 5.2 Inference, not optimisation | Replace "may reflect incomplete convergence" with the measured mechanism; the reading of the last-layer literature (immune by construction) stated as hypothesis | R2-3, R2-7 | write |
| 5.3 Clinical implications | Operating point fixed at source fails under prevalence shift even when AUROC holds; uncertainty-gated deferral works for every model; what needs a Bayesian model (calibration that survives the move) and what does not (deferral itself) | R2-5 | write |
| 5.4 Limitations | One backbone; one training schedule; seeds only for modes 0/1/4; no depth-ordered variants (built, shares reported, not trained); no prior-scale sweep; Kermany paediatric single-centre, images not patients resampled; RSNA AP/PA composition and view shortcut; hyperparameters searched on CLAHE arm and on Kermany only; MC error not in intervals; GroupNorm control confounded and not reported; GPU runs not bit-identical; 624-image test set underpowered for differences of 0.015 | R1-3, R1-4/5, R1-8, R2-1, R2-2, R2-3, R2-4, R2-6 | write |
| 5.5 Future work | Depth ladder; DenseNet-121 replication; multiclass (OCT2017; Yu and Wang 2025); variational head-only vs post hoc last-layer Laplace; testing the BatchNorm reading of published last-layer comparisons | R2-3, R2-6, R2-7 | write |
| 6 Conclusion | Rewritten to the rescoped claim; conclusion (c) on CLAHE removed; no "biomedical image classification more broadly" | R1-2, R2-6 | write |
| Figures | Fig. 1b caption "Image processed by CLAHE"; Fig. 3 caption "integrated"; old Fig. (two-image prediction intervals) and Table S1 removed; new Fig. 2 (BN), Fig. (entropy correct vs incorrect), Fig. (deferral), supplementary reliability diagrams and training curves | R1-11, R2-2, R2-3, R2-m2 | make |
| Funding, keywords, language | Single funding statement (no external funding; fix the submission form too); keyword fix; typo list in `11_` R2-m2 | R1-11, R2-m2 | write; form |
| Code and Data Availability | GitHub URL, MIT licence, regression tests, notebooks, `rsna_split.csv`, cached predictions (repo or Zenodo DOI); both dataset URLs and licences | R1-12 | repo public; revoke Kaggle key first |

---

## Tables and figures to produce (from existing JSON unless marked)

| Item | Source | Needs |
|---|---|---|
| Table 1: variants, stochastic parameters and share, selected hyperparameters, lambda_eff | `table1_lambda_eff.json`, `gp_*.pkl` | run Table 1 cell |
| Table 2: Kermany in-domain metrics with CIs; mean (SD) over seeds | `final/.../test_results.json`, `seed_summary.json` | E5 |
| Table 3: paired differences vs mode 0; within-seed differences | `test_contrasts.json`, `seed_summary.json` | E5 |
| Table 4: Kermany to RSNA | `final/.../eval_rsna/` results | exists |
| Table 5: RSNA in-domain; Table 6: RSNA to Kermany | `final_rsna/...`, `eval_kermany/` | exists; E5 for SDs |
| Supp.: per-view AUROC (E10, E11) | `supp_table_by_view.md` | run by-view cell (RSNA) |
| Supp.: McNemar counts and error correlation | `mcnemar.json` | run cell |
| Supp.: CLAHE contrasts per mode, both datasets, both directions | `test_contrasts.json` x 4 | exists |
| Supp.: operating points (Youden, sens 0.95) per model and evaluation | `test_results.json` `operating_points` | exists |
| Supp.: confusion matrices | `test_results.json` `confusion` | exists |
| Supp.: ECE / Brier / NLL before and after temperature | `test_results.json` | exists |
| Fig. 2: stored vs per-sample BN | `test_results.json` `stored_bn` | make |
| Fig.: entropy correct vs incorrect, four evaluations | `test_results.json` `uncertainty` | make |
| Fig.: deferral curves | `test_results.json` `deferral` | make |
| Supp. fig.: reliability diagrams | `test_results.json` `reliability` | make |
| Supp. fig.: training curves | `saved_models/history_*.json` | make |
| Supp. Table S3: sensitivity sweep | `final/<tag>_post<scale>/` | only if E6 is run; E6 as coded varies the initial posterior sigma, not the prior (decision: not run) |

---

## References to add (merged from both response files; verify each before it goes in)

Methods and statistics: Maddox et al. 2019; Efron and Tibshirani 1993; Dietterich 1998; Nadeau and Bengio 2003; Miller 2024 (arXiv 2411.00640); Nixon et al. 2019; Kumar et al. 2019; Gruber and Buettner 2022; Guo et al. 2017; Gelman and Loken 2013; Varoquaux and Cheplygina 2022; Riley et al. 2024; Collins et al. 2024 (TRIPOD+AI); Zech, Forde and Littman 2019; Picard 2021; Bouthillier et al. 2021; Connor 1987 (McNemar sample size), if the sample-size sentence uses it.

Bayesian deep learning: Blundell et al. 2015; Graves 2011; Zhang et al. 2018; Osawa et al. 2019; Wenzel et al. 2020; Wilson and Izmailov 2020; Izmailov et al. 2021; Jospin et al. 2022; Krishnan et al. 2020 (MOPED); Li et al. 2018 (L2-SP); Shwartz-Ziv et al. 2022; Fortuin et al. 2022; Immer et al. 2021; Rossi et al. 2019; Rudner et al. 2024 (workshop); Kristiadi et al. 2020; Daxberger et al. 2021; Sharma et al. 2023; Harrison et al. 2024; Ovadia et al. 2019; Band et al. 2021; Goodfellow et al. 2016.

Chest X-ray and medical imaging: Prabhudesai et al. 2023; Abboud et al. 2024 (check camera-ready); Zech et al. 2018; Pooch et al. 2020; Yu et al. 2022; Cohen et al. 2020; Jabbour et al. 2020; Nazim-E-Alam 2026 (arXiv 2609.05140); Bargagna et al. 2023; Xin et al. 2022; Rollan-Martinez-Herrera et al. 2024; Farquhar 2026 (medRxiv); Yu and Wang 2025; Sutariya and Petersen 2026 (arXiv 2603.05157); Azhar et al. 2025; Singthongchai and Wangkhamhan 2025; Rahman et al. 2021; Elgendi et al. 2021; Nishio et al. 2020 (Sci. Rep. 10:17532); Garcea et al. 2023; Shorten and Khoshgoftaar 2019; Hryniewska et al. 2021; Huang et al. 2022; ACR-SPR-STR portable chest parameter; Jiu et al. 2025; Anand et al. 2024.

Do not cite unless verified: Ogawa et al. 2019; the 2025 Scientific Reports COVID Bayesian paper (PubMed 41392298); Aitchison 2021, Kapoor 2022, Nabarro 2022 venues.
