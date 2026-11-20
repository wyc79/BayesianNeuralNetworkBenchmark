# Response to Reviewer 2 (draft, 2026-11-18)

Manuscript 1876601, "Partial Bayesian Approach for Chest X-Ray Image Classification: Balancing Accuracy and Uncertainty", Frontiers in Artificial Intelligence.

How to read this file: same layout as `10_Response_R1.md`. Each point has the reviewer's comment, our response as it would go in the letter, the manuscript changes it requires, and a boxed **ACTION** list for us. Remove the ACTION boxes before submission. The opening paragraph of the letter (four changes that cut across both reviewers) is in `10_Response_R1.md` and is not repeated here. Numbers come from `08_Results_Summary.md` (E3, E4, E7, E10, E11, E12); anything marked **[E5]** is filled in from `seed_summary.json` after the seed runs. No em dashes.

The R2 comments below are quoted from `01_Response_to_Reviewers.md`, which abridged some of them with "...". Check each against the reviewer file in Drive (`Capstone/revision_2026/Response_to_reviewers/Reviewer_1.docx`, which may hold both reports; look for a Reviewer 2 file too) before the letter is final.

---

## Preface for the Reviewer 2 section of the letter

We thank Reviewer 2 for a review that changed the paper. The question in point 3, whether the fully Bayesian model had been placed at a disadvantage, led us to a defect in our inference procedure that invalidated the submitted comparison for every model with a stochastic backbone. We describe it under R2-3, and the corrected results, with a second dataset, cross-hospital evaluation and three training seeds **[E5]**, replace every number in the submitted manuscript. The claim that partial-Bayesian models outperform the alternatives on accuracy is withdrawn.

---

## R2-1. The validation set (32 images) is too small for model selection and hyperparameter tuning

**Comment.** *There are only 32 validation images... several models achieve validation accuracy of 1.0... Please consider a sensitivity analysis, repeated train-validation splits, cross-validation, or bootstrap-based uncertainty intervals on the test set.*

**Response.** We agree. A validation set that several models saturate cannot rank them, and in the revision no conclusion rests on it.

**Hyperparameter selection** no longer touches that set. Each model variant is tuned by Gaussian-process Bayesian optimisation (20 candidates per variant, identical search space, budget and seed) scored on repeated random splits of the training data: three seeded 80/10/10 splits per candidate, into a training part, an early-stopping part and a scoring part. The scoring part is held out from both training and checkpoint selection, so the score is not biased by the number of epochs a candidate had to select from, a bias that would otherwise be larger for the slower-converging Bayesian variants. We describe this as repeated seeded random splits, not as k-fold cross-validation, because the splits are independent draws.

**Checkpoint selection, temperature and operating point** use a balanced validation set of 200 images (100 per class) drawn from the training pool with a fixed seed, identical for every model, and never used for training. The 16 images of the original validation folder are returned to the training pool.

**Test-set uncertainty** is quantified by bootstrap: 2,000 resamples of the test set for every metric, and paired resamples for every comparison between models (R2-4).

**Training-run variance** is quantified by retraining the deterministic, head-only and fully Bayesian variants with three seeds on each dataset (R2-4). **[E5]**

**What we did not do.** We did not re-partition the test set into repeated train-test splits. We keep Kermany's official 624-image test split so that the numbers remain comparable with the published literature on that dataset, and we add a second test set (RSNA, 2,973 images) rather than resample the first. We say in Limitations that the 624-image split is adequate for confidence intervals but not for detecting differences of about 0.015 in F1 (see R1-5).

**Manuscript changes.** Section 3.6 (Hyperparameter selection) rewritten: search protocol, splits, scoring fold. Section 3.1 (Datasets): validation set of 200 images, its role. Section 3.8 (Evaluation): bootstrap and seeds. The sentence "validation accuracy of 1.0" and the 32-image set are gone.

> **ACTION**
> - Confirm from `code_bo_matched.ipynb` that the final search used FOLDS = 3, ITERATIONS = 20, 8 search epochs; adjust the numbers above if not.
> - Mode 1's search log was empty in one check (see `08_Results_Summary.md` section 4.7); read its selected setting from `checkpoint_1.pkl` / `gp_1.pkl` before quoting it in the hyperparameter table.

---

## R2-2. The uncertainty quantification analysis is insufficient (two images)

**Comment.** *The manuscript evaluates stochastic prediction variability using 1,000 forward passes on only one normal image and one pneumonia image. This is not sufficient... The authors should evaluate uncertainty across the full test set... expected calibration error, Brier score, negative log-likelihood, reliability diagrams, entropy or predictive variance summaries, and uncertainty stratified by correct versus incorrect predictions.*

**Response.** Accepted in full. The two-image analysis and the old Table 3 are removed. Every uncertainty result in the revision is computed on the full test set of each dataset, for every model, in-domain and under cross-hospital shift.

**What is reported.** Fifty Monte Carlo forward passes per image for the Bayesian variants (with BatchNorm statistics recomputed for each weight draw, see R2-3). From the predictive distribution: ECE with 15 equal-mass bins, Brier score and NLL, each with a bootstrap interval; reliability diagrams per model; predictive entropy, expected entropy (aleatoric), mutual information (epistemic) and positive-class predictive variance, each summarised over all, correct and incorrect predictions; and deferral curves (accuracy on retained images against fraction deferred) for each uncertainty score. ECE is also reported after temperature scaling fitted on the validation set, so that the Bayesian variants are compared with a calibrated deterministic baseline and not only with a raw one.

**What the analysis shows.** Three results, stated as they came out.

1. Predictive uncertainty is informative for every model. Predictive entropy on misclassified images is three to five times that on correct ones, for all ten configurations, in-domain and on the external dataset, in both transfer directions. Deferring the 20% most uncertain images to a reader raises accuracy by 4 to 6 points for every model, the deterministic baseline included (for example RSNA in-domain, mode 0: 0.927 to 0.976).
2. The epistemic term adds nothing measurable. Mutual information, which only the Bayesian variants have, deferred no better than 1 minus maximum probability: over 32 model-by-evaluation cells it was within 0.01 of max-probability in 25, worse by more than 0.01 in 5 and better in 2. The deterministic model's own confidence identifies shift and errors as well as the Bayesian decomposition does. We report this plainly; it is the honest answer to the question the reviewer asked.
3. Where Bayesian integration does change the uncertainty picture is calibration under shift. In-domain, Bayesian variants have lower ECE than the raw deterministic model (Kermany 0.025 to 0.031 against 0.054; RSNA 0.010 to 0.021 against 0.039), but temperature scaling closes most of that gap (0.027; 0.016). On the other hospital, the head-only variant keeps its calibration in both directions (ECE 0.077 and 0.061, against 0.150 and 0.071 for the deterministic model), while the fully Bayesian backbone becomes overconfident (0.142 and 0.161) and over-calls the positive class.

We thank the reviewer for the pointer to Yu and Wang (2025), which is now cited and shaped the metric set.

**Caveats we add.** The bootstrap conditions on the realised 50-sample predictive distribution, so Monte Carlo sampling error is not propagated; this is negligible for accuracy and small but non-zero for ECE, NLL and mutual information, and we say so. Mutual information is identically zero for the deterministic model, so deferral for that model uses 1 minus maximum probability, which is also the score we recommend in practice since it did as well for the Bayesian models.

**Manuscript changes.** Old Section 4.4 and Table 3 removed. New Section 4.6 (Uncertainty and deferral) with a figure of entropy on correct against incorrect predictions per model and setting, and the deferral curves. New supplementary table of ECE, Brier, NLL with intervals, before and after temperature scaling, for all ten configurations on both datasets. Reliability diagrams in the supplement.

> **ACTION**
> - Make the reliability-diagram and deferral figures from `test_results.json` (per-model `reliability` and `deferral` entries) for E3, E11 and the two external evaluations.
> - The 4 to 6 point deferral gain is from `08_Results_Summary.md`; confirm the exact range from the `deferral` entries before the letter is final.

---

## R2-3. The fully Bayesian model may be disadvantaged; add convergence diagnostics, sensitivity analyses, and intermediate architectures

**Comment.** *The current experimental setup may place the fully Bayesian model at a disadvantage... report training and validation curves, examine longer training schedules, evaluate sensitivity to the prior standard deviation, and consider KL annealing... It would also be useful to compare intermediate architectures, such as Bayesian final block, Bayesian final two blocks, or Bayesian classifier head plus penultimate layer.*

**Response.** The reviewer was right, and this comment was the most consequential in either report. The fully Bayesian model was disadvantaged, not by its training schedule, prior or optimiser, but by our inference procedure.

**The defect.** In a Bayesian convolutional layer the weights are resampled on every forward pass. BatchNorm's running statistics are estimates of activation mean and variance for one fixed set of weights. Under a weight posterior there is no such set, and the stored statistics describe no network that exists at inference. During training this is invisible, because BatchNorm normalises each batch with its own statistics and absorbs the weight noise. At inference, with the stored statistics in use, the model collapses toward a single class. Taking a trained model and changing only the BatchNorm path, weights fixed: stored statistics 0.500 validation accuracy (one class for every image), statistics from the current batch 0.863, statistics recomputed for each weight sample 0.800. Re-estimating the running statistics after training under sampled weights does not help (0.523), because the required statistics depend on the weight sample and no single stored vector can be that. On the final models the same decomposition holds on the test set: with stored statistics the two Bayesian-backbone variants with deterministic BatchNorm fall to balanced accuracy 0.50 and the fully Bayesian model to 0.71 to 0.78; with per-sample recalibration all three are at 0.90 to 0.91.

**The fix.** For every Bayesian variant, inference recomputes BatchNorm statistics for each weight draw from a small batch of training images (64 images, following Maddox et al., 2019), both in the hyperparameter search, which previously scored Bayesian-backbone candidates on the broken path, and at evaluation. The recalibration budget does not matter within the range tested (32 to 256 images, 4 to 16 draws). The cost is one calibration pass per draw, which is where the fully Bayesian model's inference cost comes from (about 3 s per image against 25 ms for the head-only model).

**Consequence for the paper.** The ordering in the submitted Table 2 (partial above deterministic above fully Bayesian) was mostly an artefact of this defect, since only models with a stochastic backbone are affected and the head-only model is immune by construction. We withdraw it. With corrected inference, the fully Bayesian model matches the deterministic baseline on Kermany (primary endpoint +0.025 F1 on the CLAHE arm) and falls below it on RSNA (-0.024), is less robust under cross-hospital shift, and costs about 100 times more at inference. The corrected comparison is the paper.

**The specific items the reviewer asked for.**

- *Training and validation curves.* Added as a supplementary figure for every final model (loss and validation metrics per epoch, from the saved training histories). They are part of the lesson: the fully Bayesian model's curves look healthy, which is why the defect was not visible from training.
- *Longer training schedules.* Every model trains for up to 100 epochs with the same plateau-based early stopping (patience 10 validated epochs, relative change below 1e-3), and the best-validation-loss checkpoint is kept. The submitted manuscript's statement that all models had an identical budget was not true of the submitted code, where a divergence guard stopped the fully Bayesian model earlier; the revision removes it. Training length was not the cause of the gap, and we say so with the measurement above rather than by assertion.
- *Sensitivity to the prior standard deviation.* The prior is changed (R1-8): mean at the pretrained weights, scale per layer at the pretrained weights' empirical standard deviation, with the variational posterior initialised from the same statistics. The sensitivity sweep in the submitted manuscript could not have measured anything, because the posterior scale was set independently of the prior and did not respond to it; that result is withdrawn. We did not run a new prior-scale sweep in this revision and list it as a limitation. The prior enters the objective only through the KL term, whose weight is tuned per variant, so the prior scale and the KL weight are partly interchangeable, and we report both (Table 1).
- *KL annealing.* Not implemented, for a reason we can now state quantitatively. The KL weight was a tuned hyperparameter for each Bayesian variant (log-uniform search over 1e-4 to 0.3) and the search selected small values in every case. Expressed as the multiplier on the dataset-scaled KL (Table 1, lambda_eff; see R1-7), the selected weights are about 6e-4 for the head-only variant, 2e-5 for the fully Bayesian and conv-only variants and 6e-7 for the conv-plus-linear variant [exact values from `table1_lambda_eff.json`], far below the untempered value of 1. The variational posterior scale moves by about 0.01% over training. The objective these models minimise is therefore already a cold, likelihood-dominated one; an annealing schedule that ramps the KL weight from 0 to the same small value would change the first few epochs and not the optimum. We also note that the question the reviewer was probing with this suggestion, whether the fully Bayesian model was under-trained, is answered by the inference defect above.
- *Intermediate architectures.* This request we have not met, and we say so directly. The reviewer asked for depth-ordered intermediates (final block, final two blocks, head plus penultimate layer). Our five variants vary coverage by layer type, and measured by parameter count they are two rungs: the head-only variant has about 4,000 stochastic weights (0.02% of the network's 23.5 million) and the three backbone variants have 23.45 to 23.51 million each (99.8% to 100%), differing from one another by less than 0.25 percentage points. The revision reports these shares in Table 1, no longer describes the design as a five-level ladder, and does not claim to answer how much Bayesian coverage is needed. We built the depth-ordered variant the reviewer describes (the last k residual blocks plus the head Bayesian; k = 1 is 19% of the weights, k = 2 is 38%, k = 3 is 64%) and report its parameter shares, but did not train it for this revision: the second dataset and the cross-dataset evaluations were, in our judgement, the more important additions for the same budget, and the decisive contrast for the revised claims is deterministic backbone against stochastic backbone, which the current variants capture. We name the depth ladder as the natural next study in Limitations.

**Manuscript changes.** New Section 3.7 (Inference under a weight posterior) with the mechanism and the fix. New Figure 2 (central): balanced accuracy with stored against per-sample BatchNorm statistics, same weights, modes 1 to 4, with the predicted-positive fraction as the diagnostic column. Table 1 gains stochastic parameter count and share, and lambda_eff. Supplementary figure of training curves. Limitations: single training schedule, no prior-scale sweep, no depth-ordered variants.

> **ACTION**
> - Decision 2026-11-18: option (b), written above. Note E6 as coded (`POST_SCALE`) varies the initial posterior sigma, not the prior; a prior-scale sweep is not coded (see `10_` R1-8 ACTION).
> - lambda_eff values: run the Table 1 cell; the orders of magnitude above are from the selected kl_portion values in `10_Response_R1.md` and N = 5,032. Replace with the exact numbers.
> - **Decision for you:** E8 (depth ladder, k = 1 and 2, mode-3 hyperparameters) is the one explicit reviewer request tomorrow's run does not cover. It would need a job-id scheme and worker support for `last_k_blocks` in `code_final.ipynb` (not written) plus 2 to 4 GPU-hours. The text above declines it with reasons; if you would rather run it, say so and the paragraph changes.
> - Training-curve figure from `history_*.json` in `saved_models/`.
> - Confirm the divergence-guard sentence against the submitted code (05_FINDINGS_REGISTER, training-budget item) before keeping it.

---

## R2-4. Table 2 reports single values; no standard errors, confidence intervals, bootstrap intervals, or repeated random seeds

**Comment.** *...The authors should repeat model training across multiple random seeds and report mean and standard deviation. They should also provide bootstrap confidence intervals for accuracy, F1, AUC, sensitivity, and specificity. Ideally, they should report paired bootstrap intervals for differences between models.*

**Response.** All three requests are implemented, and the reviewer's ordering of them is the right one. A bootstrap over the test set estimates sampling variance of the test set only; the variance from initialisation and data ordering is a separate component that only retraining can measure. An earlier draft of this response argued that the bootstrap could stand in for seeds; that argument was wrong and we withdraw it.

**Seeds.** The deterministic, head-only and fully Bayesian variants, which carry every claim in the paper, were each trained three times with different seeds on each dataset (seed controls head initialisation, data order and augmentation draws; the validation split, the test set and the Monte Carlo sampling seed at evaluation are fixed). Table 2 reports mean and standard deviation across seeds for F1, balanced accuracy and ECE next to the seed-0 bootstrap interval, and Table 3 reports each paired difference against the deterministic baseline computed within each seed, so that the sign of the primary endpoint can be checked across seeds. **[E5: fill from `seed_summary.json`: per-arm means and SDs; whether the Kermany primary endpoint (+0.025, CLAHE) and the RSNA primary endpoint (-0.024, CLAHE) keep their signs in all three seeds. If either flips, the text says "no consistent effect" and nothing stronger.]** Published seed standard deviations for pretrained chest-radiograph CNNs are 0.5 to 1.5 accuracy points (Zech, Forde and Littman, 2019), so a seed SD of that order would mean the two primary endpoints are within training noise of each other. The two remaining backbone variants (modes 2 and 3) were trained once and are reported with bootstrap intervals only, labelled as such.

**Bootstrap intervals.** 2,000-resample percentile 95% intervals on accuracy, balanced accuracy, F1, AUROC, AUPRC, sensitivity, specificity, PPV, NPV, ECE, Brier and NLL, for every configuration on both datasets.

**Paired intervals.** Every between-model comparison is a paired bootstrap difference on the shared test images with its interval and a two-sided bootstrap p-value. This is the instrument for the reviewer's implied question about Table 2: on original Kermany images the head-only model's F1 of 0.946 against 0.939 is a paired difference of +0.007 (95% CI -0.009 to +0.022), indistinguishable from zero; on RSNA +0.006 (-0.004 to +0.016). The submitted F1 values (0.9588 against 0.9442) came from the uncorrected pipeline and are superseded.

**Multiplicity.** One primary endpoint per dataset was pre-specified before the corresponding test results were computed (paired F1, fully Bayesian minus deterministic, CLAHE arm). Every other comparison is labelled exploratory and presented as an estimate with an interval, not as a test.

**The baseline's search.** We also corrected a bias against the deterministic model: in the submitted code one of its four search dimensions (the KL weight) had no effect on a deterministic model, so its search was less efficient than the Bayesian variants' at the same budget. Its search is re-run over the three live dimensions, with the same protocol as the other variants.

**Manuscript changes.** Table 2: per-configuration metrics with bootstrap intervals and, for modes 0, 1 and 4, mean and SD over three seeds. Table 3: paired differences against the deterministic baseline, with the within-seed differences for modes 1 and 4. Section 3.8: seeds, bootstrap, pairing, pre-specification. Limitations: modes 2 and 3 single-seed; GPU training is close to but not bit-identical across runs (cuDNN autotuning), so "three independent training runs" rather than "exactly reproducible".

> **ACTION**
> - **Run E5** (`code_final.ipynb` with `DATASET = "kermany"` then `"rsna"`; SEEDS and TRAIN_MODES are already set). Then fill the [E5] brackets here and in `10_Response_R1.md` R1-4/5/6 from `seed_summary.json`.
> - Fill Table 2 and Table 3 columns from `seed_summary.json` (`per_mode` and `paired_vs_ref`).
> - Add Zech, Forde and Littman 2019 (arXiv 1912.03606) and Picard 2021 to references (already listed under R1-4).

---

## R2-5. Accuracy and F1 are not sufficient for a medical imaging study

**Comment.** *The manuscript should report confusion matrices, sensitivity, specificity, ROC-AUC, PR-AUC, positive predictive value, and negative predictive value. The authors should also discuss threshold selection. A model intended for clinical decision support may require a threshold that prioritizes sensitivity or a triage workflow in which uncertain cases are escalated to clinicians.*

**Response.** Accepted in full, and the triage framing the reviewer suggests is now how the paper argues for uncertainty estimation.

**Metrics.** Every configuration on both datasets reports the confusion matrix, sensitivity, specificity, PPV, NPV, AUROC and AUPRC with bootstrap intervals, in-domain and on the external dataset. AUPRC is reported because both test sets are imbalanced (Kermany 390 pneumonia / 234 normal; RSNA 40% positive), and because the prevalence differs between them, which is what makes PPV and NPV move under shift even where AUROC does not.

**Threshold selection.** The submitted manuscript described threshold selection but the code applied 0.5 throughout; the revision selects operating points on the validation set and applies them to the test set: the Youden point, and the most specific threshold that keeps sensitivity at or above 0.95, which is the asymmetric clinical choice the reviewer describes (a missed pneumonia costs more than a false alarm). Both are chosen from sensitivity and specificity only, which do not depend on prevalence, so a threshold chosen on the balanced validation set transfers. Under cross-hospital shift the operating point is kept fixed at the source-site value, and this is where the deterministic and fully Bayesian models fail: trained on a 74%-positive dataset they call most images of the 40%-positive dataset positive, so specificity collapses (0.11 to 0.46 for the backbone variants in the reverse direction) even where AUROC stays above 0.9. We report the operating characteristics at both thresholds, in-domain and transferred, so the reader sees that a ranking that survives the move does not imply an operating point that does.

**Triage.** Deferral curves (accuracy on the retained images against the fraction escalated) for every model and uncertainty score. Escalating the 20% most uncertain images recovers 4 to 6 accuracy points for every model in every evaluation, in-domain and under shift. Two honest qualifications. First, this holds for the deterministic baseline using its own softmax confidence, so uncertainty-gated triage is an argument for reporting uncertainty, not specifically for Bayesian models. Second, the epistemic score that only Bayesian models provide (mutual information) did not escalate better than confidence (R2-2). What Bayesian integration does buy for triage is the calibration of the confidence being thresholded: the head-only model's stated confidence stays near its error rate on the new hospital, and the deterministic model's does not (ECE 0.077 against 0.150 in one direction, 0.061 against 0.071 in the other), and applying the deterministic model's in-domain temperature does not rescue it (ECE 0.099 on RSNA). A deferral threshold set in-domain therefore means something closer to the same thing after the move for the head-only model.

**Cheap baseline.** The strongest challenge to any calibration claim for a Bayesian model is temperature scaling, which costs one scalar. We added it as a baseline column for every model. In-domain it closes most of the Bayesian variants' ECE advantage (Kermany: deterministic 0.054 to 0.027 against Bayesian 0.022 to 0.028 after scaling); under shift it does not (above). We report both, including where the cheap method wins.

**Manuscript changes.** Table 2 and the external-validation tables gain sensitivity, specificity, PPV, NPV, AUROC, AUPRC with intervals; confusion matrices in the supplement. New Section 3.8 paragraph on operating-point selection. New Section 4.6 (Uncertainty and deferral) and a Discussion subsection on uncertainty-gated triage and what does and does not require a Bayesian model. Temperature-scaled ECE column throughout.

> **ACTION**
> - Operating-point tables from `test_results.json` (`operating_points`: youden, sens_0.95) for E3, E11, E10, E12.
> - Confusion matrices from `confusion` entries, supplement.
> - Deferral figure shared with R2-2.

---

## R2-6. One dataset and a binary task; the conclusion is too broad

**Comment.** *The conclusion states that partial-Bayesian models provide an effective approach for biomedical image classification more broadly. This claim is too broad for the evidence provided. Yu and Wang (2025) considers multiclass classification.*

**Response.** Agreed. The sentence is struck, and the claim it generalised from (that partial-Bayesian models outperform the alternatives) is withdrawn with it.

The revision widens the evidence on the axis the reviewer names and narrows the claim to match. A second dataset is added (RSNA Pneumonia Detection Challenge: adult, multi-site, radiologist-annotated, both AP and PA projections, 14,863 images in the two classes that correspond to Kermany's), the same five variants are trained on it with the same protocol and a size-matched training sample, and every model is evaluated on the dataset it was not trained on, in both directions, without retraining (R1-3). The conclusions are stated for binary chest radiograph classification on these two datasets, and the Abstract, Introduction and Conclusion say so.

Two limitations are stated that the reviewer's point implies. Kermany is paediatric, single-centre and has several images per patient, so its 624-image test set is small for a benchmark and the bootstrap over images slightly understates its uncertainty. The task is binary; multiclass chest radiograph or OCT classification (OCT2017 is from the same source repository, so the pipeline transfers) is named as the next step, with Yu and Wang (2025) as the comparison point for a multiclass Bayesian study.

**Manuscript changes.** Abstract, Introduction and Conclusion rescoped (shared with R1-1 and R1-3). Section 3.1 (Datasets): RSNA. Limitations: paediatric single-centre origin of Kermany, binary task, AP/PA composition of RSNA, single backbone.

> **ACTION**
> - RSNA binarisation sentence (Normal + Lung Opacity, 14,863, 40.4% positive; third class excluded), shared with R1-3.
> - Cite Yu and Wang 2025 (verify venue and title).

---

## R2-7. Cite last-layer Laplace approximation

**Comment.** *Last-layer Bayesian neural network approach has been proposed. Please reference last-layer Laplace Approximation (Kristiadi, Hein, and Hennig 2020; Daxberger et al. 2021).*

**Response.** Both are cited and discussed in the new Related Work section, together with the later results on partial stochasticity (Sharma et al., 2023; Harrison et al., 2024). We should have positioned the work against this literature from the start.

Our head-only variant is the variational counterpart of a last-layer Laplace approximation: a Bayesian treatment of the classifier head over a deterministic backbone. Kristiadi et al.'s result, that a Bayesian last layer is enough to bound a ReLU network's overconfidence away from the data, is theoretical support for the position our data take (head-only Bayesianisation retains calibration under shift; the fully Bayesian backbone does not). Our finding about BatchNorm (R2-3) adds a practical reading of that literature which we state carefully as a hypothesis: a last-layer method leaves the backbone deterministic and is therefore immune to the inference defect that penalises any variant with stochastic convolutions, so part of the empirical advantage last-layer methods show in published comparisons against deeper Bayesian baselines may reflect how those baselines were evaluated. Whether that is so is testable and we name it as future work.

The contribution remains distinct from the Laplace line: Laplace approximations are post hoc around a point estimate at one fixed level, whereas we train variational posteriors at several integration levels under one protocol and evaluate them under cross-hospital shift. A head-to-head of variational head-only against post-hoc last-layer Laplace on the same backbone is a natural follow-up.

**Manuscript changes.** Related Work (new Section 2): Kristiadi et al. 2020, Daxberger et al. 2021, Sharma et al. 2023, Harrison et al. 2024. Discussion: the BatchNorm reading, as hypothesis.

> **ACTION**
> - Add Kristiadi et al. 2020 (ICML), Daxberger et al. 2021 (NeurIPS, Laplace Redux), Sharma et al. 2023, Harrison et al. 2024 to references (also listed under R1-1).

---

## R2-m1. The Introduction contains extensive textbook-level material on Bayes' theorem

**Response.** Agreed and cut. The exposition of Bayes' theorem and general Bayesian modelling (original Equations 1 and 2 and the surrounding text) is reduced to one paragraph with references to standard sources. The "Future directions: Plaquenil toxicity" material is reduced to a sentence in Future Work. The space goes to Related Work, the inference section and the external-validation results.

## R2-m2. Typos and grammar

**Response.** Full language pass. Specifically: "Imaged processed by CLAHE" to "Image processed by CLAHE" (Figure 1b); "integreted" to "integrated" (Figure 3 caption); "interoperability" to "interpretability" (Conclusion; a substantive error); keyword "medical M image classification" to "medical image classification"; "publically" to "publicly"; "full-bayesian" to "fully Bayesian"; "out-performs" to "outperforms"; Abstract "classification improve performance" to "classification to improve performance".

---

## What we did not do (for the letter, one place)

| Not done | Why | Point |
|---|---|---|
| Depth-ordered intermediate variants | Built and measured (parameter shares reported), not trained; budget went to the second dataset and cross-dataset evaluation; named as next study | R2-3 |
| Prior-scale sweep | Prior scale and KL weight partly interchangeable; both reported; listed as limitation | R2-3, R1-8 |
| KL annealing | Selected KL weights are already far below the untempered value; posterior scale does not move; the under-training question is answered by the inference defect | R2-3 |
| Repeated test partitions | Official split kept for comparability; second test set added instead; bootstrap for test variance | R2-1 |
| Seeds for modes 2 and 3 | Claims rest on modes 0, 1, 4; stated as limitation | R2-4 |
| Monte Carlo error in intervals | Bootstrap conditions on T = 50; small for ECE, NLL, MI; stated | R2-2 |
| Second backbone | Reasons under R1-3 | R2-6 |

## Analyses this file depends on

| analysis | serves | source file after the run | status |
|---|---|---|---|
| E5 seeds (modes 0, 1, 4, both datasets) | R2-4, R2-1 | `seed_summary.json` per dataset | code ready, not run |
| lambda_eff table | R2-3 (KL annealing paragraph), R1-7 | `table1_lambda_eff.json` | code ready, not run |
| McNemar counts | R1-5 | `mcnemar.json` | code ready, not run |
| per-view AUROC table | R2-6, R1-3 | `supp_table_by_view.md` (RSNA run) | code ready, not run |
| training-curve figure | R2-3 | `history_*.json` (exists) | figure not made |
| reliability, deferral, operating-point tables | R2-2, R2-5 | `test_results.json` (exists) | figures and tables not made |
| E6 posterior-init-scale sweep (as coded; not a prior sweep) | R2-3, R1-8 | `final/<tag>_post<scale>/` | optional, off |
| E8 depth ladder | R2-3 | none | declined in text; decision for you |
