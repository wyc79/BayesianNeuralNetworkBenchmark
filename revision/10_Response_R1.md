# Response to Reviewer 1 (draft, 2026-10-14)

Manuscript 1876601, "Partial Bayesian Approach for Chest X-Ray Image Classification: Balancing Accuracy and Uncertainty", Frontiers in Artificial Intelligence.

Updated 2026-11-18: section numbers follow `12_Manuscript_Changes.md`; the analyses in the table at the end now have code in `code_final.ipynb` (see `07_STATUS.md`, "Run tomorrow"). Reviewer 2 is in `11_Response_R2.md`.

How to read this file: each point has the reviewer's comment, our response as it would go in the letter, the manuscript changes it requires, and a boxed **ACTION** list for us (analyses still to run, text still to write, citations still to verify). Remove the ACTION boxes before submission. Numbers come from `revision_2026/final/` and `final_rsna/`; citations come from `09_Novelty_Check.md` and `reports/Reviewer 1 response literature.md`. No em dashes.

---

## Opening paragraph for the letter

We thank Reviewer 1 for a careful and constructive review. The revision makes four changes that go beyond individual points, so we summarise them first.

1. **A second dataset and external validation in both directions.** We added the RSNA Pneumonia Detection Challenge dataset (adult, multi-site), trained the same five model variants on it with the same protocol, and tested every model on the other dataset without retraining. All results now rest on two in-domain evaluations and two cross-hospital evaluations.
2. **Statistical inference throughout.** Every metric carries a 95% bootstrap confidence interval; every model comparison is a paired bootstrap difference on the shared test set with its own interval and p-value; one primary endpoint was pre-specified per dataset and everything else is labelled exploratory.
3. **Corrected inference and objective for the Bayesian variants.** The revision recomputes BatchNorm statistics for each sampled weight vector at inference (following Maddox et al., 2019), computes the KL term over the whole network, and initialises the variational posterior from the pretrained weight scale. These changes are described in Methods and account for the differences between the submitted and revised result tables.
4. **Rescoped claims.** We no longer claim that partial-Bayesian models outperform non-Bayesian or fully Bayesian models on accuracy. The revised finding is that head-only Bayesianisation matches a deterministic ResNet-50 on accuracy, gives better-calibrated probabilities without post-hoc correction, keeps that calibration under cross-hospital shift, and does so at low inference cost, while a fully Bayesian backbone is no more accurate and is less robust under shift. The paper is reframed around uncertainty, calibration and external validation, which is what the Research Topic on Trustworthy AI asks for.

---

## R1-1. Novelty relative to Prabhudesai et al. (2023)

**Comment.** *The novelty claim, that partial-Bayesian models outperform both non-Bayesian and fully Bayesian counterparts, may not entirely be new. Prabhudesai et al. (2023) explored similar ideas and reached similar conclusions. The authors should sufficiently differentiate their work from this prior work other than just applying the idea to a specific chest X-ray dataset.*

**Response.** We agree that the submitted framing did not make clear how our study differs from previous work. We have expanded the Introduction and added a Related Work section that discusses Prabhudesai et al. (2023) and the broader partial-Bayesian literature, and we state the research gap directly.

Prabhudesai et al. (2023) proposed a gradient-sensitivity index to select a single Bayesian layer in a U-Net for brain-tumour segmentation, and evaluated the resulting model by how closely its uncertainty matched that of a fully Bayesian network. They did not report classification accuracy, calibration, behaviour under distribution shift, or inference cost. Our study asks a different question: for a chest X-ray classifier, what does each level of Bayesian integration, from the classification head to the full backbone, change in accuracy, calibration, robustness to a new hospital, and inference cost?

Two bodies of work surround this question without meeting. The first establishes, on natural-image benchmarks, that Bayesian treatment of a few layers is often enough: last-layer inference bounds overconfidence (Kristiadi et al., 2020), is the default in practical Laplace tooling (Daxberger et al., 2021), matches or beats fully stochastic networks across inference methods (Sharma et al., 2023), and outperforms full Bayes-by-backprop on calibration (Harrison et al., 2024). The one medical classification study in this line, Abboud et al. (2024) on ChestMNIST, compared sparse-partial and fully Bayesian ResNets in-domain only. The second body of work documents how chest X-ray classifiers fail across hospitals: discrimination falls (Zech et al., 2018; Pooch et al., 2020; Yu et al., 2022), and a threshold chosen at the source site can stop working at the target (Cohen et al., 2020; Nazim-E-Alam, 2026). These studies use deterministic networks and do not evaluate uncertainty. The Bayesian chest X-ray papers that do exist apply a single uncertainty method, typically Monte Carlo dropout in the head, and test it on a held-out split of the training distribution (for example Bargagna et al., 2023), and the benchmark that did test Bayesian methods under a real population shift did so for retinopathy, not chest radiographs, and did not vary the depth of Bayesian integration (Band et al., 2021). The only shift study to compare last-layer and full variational inference used synthetic image corruptions and found the last-layer variant no better than a deterministic network (Ovadia et al., 2019).

The gap is therefore specific: no study has compared levels of Bayesian integration in a chest X-ray classifier under a real cross-hospital shift, with calibration, uncertainty-based deferral, and inference cost measured alongside accuracy. That is the gap the revised study addresses. We compare five integration levels of a ResNet-50 on two chest X-ray datasets from different populations (paediatric single-centre and adult multi-site), evaluate every model on the other dataset in both directions without retraining, and report paired confidence intervals, calibration before and after temperature scaling, deferral curves, and per-image latency. We also withdraw the claim the reviewer quotes: the revision does not say partial-Bayesian models outperform the alternatives on accuracy. It reports that they match the deterministic baseline (paired F1 differences on original images: Kermany +0.007, 95% CI -0.009 to +0.022; RSNA +0.006, CI -0.004 to +0.016) and differ on calibration, robustness under shift, and cost, which is where the practical case for Bayesian integration lies.

**Gap statement for the Introduction (two sentences).** Work on partial Bayesianisation has shown on natural images that a Bayesian head is often sufficient, while work on chest X-ray generalisation has shown that deterministic classifiers lose discrimination and calibration across hospitals. No study has brought the two together by comparing levels of Bayesian integration in a chest X-ray classifier under real cross-hospital shift, with calibration, deferral and cost measured alongside accuracy.

**Manuscript changes.** New Section 2 (Related Work). Abstract, Introduction and Conclusion rewritten to the rescoped claim. Title changed to reflect uncertainty and external validation rather than accuracy.

> **ACTION**
> - Write Related Work using the four paragraphs in `09_Novelty_Check.md`, section "Text to lift".
> - Decide the new title. Suggestion: "Partial Bayesian ResNets for chest X-ray classification: calibration and uncertainty under cross-hospital shift".
> - Verify Abboud et al. 2024 camera-ready (MICCAI) for any ECE or shift results added after the arXiv preprint.
> - Add Nazim-E-Alam 2026 (arXiv 2609.05140, 4 Sep 2026; Guangzhou to Bangladesh and Vietnam, deterministic DenseNet-121, frozen-threshold sensitivity 6% and 0%) as concurrent work on operating-point failure; cite in R1-3 and Discussion too. Soften the novelty check's "no CXR paper reports threshold failure" line accordingly.
> - The 2025 Scientific Reports COVID bias-mitigation Bayesian paper (PubMed 41392298) could not be opened; check before citing. The June 2026 Scientific Reports ViT-BiLSTM Bayesian CXR paper (MC dropout head, pooled MIMIC+PadChest random split, no cross-dataset test, no integration levels) can be cited as single-method in-distribution work.

---

## R1-2. CLAHE helps non-Bayesian models but not partial-Bayesian ones: why?

**Comment.** *CLAHE is a widely used and well-established pre-processing technique for medical images. The authors should demonstrate why it helps non-Bayesian models but not partial-Bayesian ones.*

**Response.** This is a good point, and answering it changed our view of the CLAHE result. The submitted manuscript described an asymmetry, CLAHE helping the non-Bayesian model and not the partial-Bayesian one, from single point estimates on one dataset, without testing whether the difference between the two models' CLAHE effects was distinguishable from noise. In the revision we test it, on both datasets, with paired bootstrap confidence intervals, and the asymmetry is not supported.

On the Kermany test set, CLAHE lowered F1 for the non-Bayesian model (-0.019, 95% CI -0.035 to -0.005) and for the head-only Bayesian model (-0.034, CI -0.050 to -0.019). The interaction between CLAHE and Bayesian integration for these two models is -0.014 (CI -0.035 to +0.005, p = 0.17): the two models respond to CLAHE in the same direction and by amounts that cannot be told apart. On the RSNA test set the signs reverse. CLAHE raised F1 for the non-Bayesian model (+0.015, CI +0.006 to +0.024) and lowered it for the head-only model (-0.011, CI -0.022 to -0.001). When Kermany-trained models are tested on RSNA, CLAHE hurts the non-Bayesian model (-0.091) and helps the head-only model (+0.021). The direction of the CLAHE effect therefore depends on the dataset and on the transfer direction, not on whether the model is Bayesian, and we cannot attribute it to a property of Bayesian layers. We have withdrawn the mechanistic explanation rather than replace it with another.

The revision also explains where the submitted result came from. The submitted comparisons were made before the inference and objective corrections described in Methods (BatchNorm recalibration per weight sample, whole-network KL, posterior initialisation from the pretrained weight scale), on a single training run per configuration, with no interval. The revised numbers above come from the corrected pipeline, with the same hyperparameters for both image arms (the search was run on the CLAHE arm and reused for the original arm, which Methods now states).

This is consistent with the literature once the comparisons are controlled. The best-controlled study we found (Sutariya and Petersen, 2026: ImageNet-pretrained DenseNet-121, five seeds, trained on MIMIC-CXR and tested on CheXpert) reports CLAHE changing AUROC by +0.001 in-domain and -0.004 externally and concludes that it "had no notable effect". Azhar et al. (2025) report lower validation accuracy with CLAHE than without on 21,165 images. The widely cited gains (for example Rahman et al., 2021: +0.6 accuracy points for the best backbone, without a statistical test) lie within run-to-run noise. Singthongchai and Wangkhamhan (2025) show, with Friedman and Wilcoxon tests, that histogram standardisation helps on three chest X-ray datasets and not on a fourth, and attribute the difference to acquisition heterogeneity. A plausible reason for this dataset dependence is that pretrained CNNs exploit acquisition and processing cues (Zech et al., 2018; Jabbour et al., 2020), and CLAHE changes which of those cues are visible, so its effect depends on which cues differ between training and test images. We state this as a hypothesis, not a finding; no study has tested CLAHE with a Bayesian or uncertainty-aware chest X-ray model, and none reports calibration with and without it.

**Manuscript changes.** Conclusion (c), that CLAHE "can benefit both Bayesian and non-Bayesian models", is removed. Section 4.7 (CLAHE, exploratory) is a short paragraph reporting the paired CLAHE effects on both datasets as exploratory and stating that no consistent effect was found. Both image arms remain in the results tables; the narrative and the primary analyses use original images. Methods states that hyperparameters were searched on the CLAHE arm and reused for the original arm.

Note for us, not the letter: mode 4's CLAHE interaction on Kermany is +0.024 (CI +0.004 to +0.044) and its RSNA CLAHE effect is +0.009 (CI includes 0). One exploratory contrast among forty, not replicated; keep it in the supplementary table and do not build a story on it.

> **ACTION**
> - Move the per-mode CLAHE contrasts (both datasets, both transfer directions) to a supplementary table.
> - Remove the old Supplementary Table S1 (1,000-pass prediction intervals on two images) or replace it with the full-test-set uncertainty summary.
> - Add Sutariya and Petersen 2026 (arXiv 2603.05157), Azhar et al. 2025, Singthongchai and Wangkhamhan 2025 (J. Imaging 12(1):14), Zech et al. 2018, Jabbour et al. 2020 to references.

---

## R1-3. One dataset and one architecture do not constitute a systematic study

**Comment.** *Employing one dataset with one architecture does not constitute a systematic study. The authors could convince the reader more with multiple architectures and/or multiple datasets of why the partial Bayesian method works.*

**Response.** We added a second dataset and used it for external validation in both directions, which we believe addresses the substance of the comment. We did not add a second architecture, and we explain why below and state it as a limitation.

**Second dataset.** We selected the RSNA Pneumonia Detection Challenge dataset because it differs from Kermany on the axes that matter for generalisation: adult rather than paediatric patients, multiple sites, radiologist-annotated lung opacity labels, and both AP and PA projections. We used the two classes that correspond to Kermany's (Normal and Lung Opacity; 14,863 images, 40% positive). To isolate the effect of population from the effect of training-set size, the RSNA training sample was drawn to match the Kermany training pool exactly (5,232 images, 74% positive), and the Kermany-selected hyperparameters were reused. The RSNA test split is 2,973 images stratified by label and view.

Three evaluations follow: (i) the five variants trained and tested on RSNA; (ii) the Kermany-trained models tested on all 14,863 RSNA images without retraining; (iii) the RSNA-trained models tested on all 5,856 Kermany images without retraining. A pre-specified primary endpoint was set for RSNA before any RSNA-trained result was seen (paired F1 difference, fully Bayesian minus deterministic, CLAHE arm).

**What the second dataset showed.** The in-domain picture replicated: the head-only and backbone variants tie the deterministic baseline on RSNA (paired balanced-accuracy differences +0.006 and +0.000, CIs include zero) as on Kermany, and their ECE is lower (RSNA -0.018 and -0.020, CIs exclude zero). The fully Bayesian backbone did not replicate: it is below the baseline on RSNA (F1 -0.018 on original images, CI -0.030 to -0.007; primary endpoint -0.024, CI -0.035 to -0.014) where on Kermany it was above (primary endpoint +0.025). Under cross-hospital shift every model lost 8 to 21 accuracy points and 0.03 to 0.08 AUROC; on the same 2,973 RSNA images, Kermany-trained models scored F1 0.72 to 0.82 against 0.89 to 0.92 for RSNA-trained models (original arm). The head-only model kept its calibration in both transfer directions (ECE 0.077 and 0.061 against 0.150 and 0.071 for the baseline); the fully Bayesian backbone became overconfident (0.142 and 0.161). We note that no previous study has paired these two datasets in either direction (the nearest are Xin et al., 2022, and Rollan-Martinez-Herrera et al., 2024, one direction each, AUC only).

**Architecture.** We kept ResNet-50 for three reasons. First, the cross-dataset design already multiplies the training budget by two and the evaluation budget by four, and a second architecture would have doubled it again. Second, the mechanism finding on BatchNorm statistics follows from how BatchNorm works, not from ResNet-50 specifically, so it transfers to any BatchNorm backbone. Third, the partial-stochasticity principle has already been shown across architectures and inference methods by Sharma et al. (2023). We state the single-architecture design as a limitation and name a BatchNorm-based DenseNet-121 as the natural replication.

**Manuscript changes.** New Methods subsection on the RSNA dataset, split and pre-specified endpoint. New Results subsections for RSNA in-domain and for both external evaluations. Limitations paragraph on single architecture, paediatric origin of Kermany, and the AP/PA composition of RSNA.

> **ACTION**
> - State the RSNA binarisation explicitly (Normal + Lung Opacity subset, n = 14,863, 40.4% positive; "No Lung Opacity / Not Normal" excluded). Farquhar (2026, medRxiv) reports AP 38.3% / PA 9.3% positive on the full three-class set; our 74% / 16% are on the subset.
> - Report per-view AUROC for RSNA (E10 and E11) in a supplementary table; it is already in `rsna_by_view.json` and `test_by_view.json`.
> - Optional, if time allows: one DenseNet-121 run of modes 0 and 1 on Kermany to show architecture transfer. Not required to answer the point.

---

## R1-4, R1-5, R1-6, R1-10. No confidence intervals, no significance tests; is F1 0.9588 vs 0.9442 meaningful on 624 images?

**Comments.** *(4) No uncertainty or variation on accuracy and F1. (5) No significance tests or CIs; are the differences meaningful given 624 test images? (6) "Better classification performance" stated as fact without a test. (10) Results are thin; add statistical rigour such as intersection over union or significance tests.*

**Response.** We accept all four points. The submitted manuscript asserted a ranking that its evidence could not support, and the reviewer's arithmetic was correct: a difference of 0.0146 in F1 on 624 images is about nine net images and sits inside the sampling interval.

**What the revision reports.** For every model, dataset and metric: a percentile bootstrap 95% confidence interval (2,000 resamples of the test set; Efron and Tibshirani, 1993). For every comparison between models: a paired bootstrap difference on the shared test set, with its interval and a two-sided bootstrap p-value. Pairing is the appropriate design for two models scored on the same images, because it removes the shared per-image difficulty from the variance of the difference (Dietterich, 1998; Nadeau and Bengio, 2003; Miller, 2024). We also report balanced accuracy, AUROC, AUPRC, sensitivity and specificity, and for calibration ECE with equal-mass bins (Nixon et al., 2019; Kumar et al., 2019), Brier score and NLL (Gruber and Buettner, 2022).

**Pre-specified endpoints and multiplicity.** With ten configurations, a dozen metrics, CLAHE contrasts and two datasets, the number of intervals is in the hundreds, and a rule of "claim it if the interval excludes zero" would produce spurious findings (Gelman and Loken, 2013; Varoquaux and Cheplygina, 2022). We therefore pre-specified one primary endpoint per dataset, recorded before the corresponding test results were computed, and label every other comparison exploratory in the text and table captions. No multiplicity correction is applied to the exploratory comparisons; they are presented as estimates with intervals, not as tests.

**The reviewer's specific question.** The submitted F1 values were produced before the inference and objective corrections described in Methods and are superseded. In the revision, on original Kermany images, the head-only model's F1 is 0.946 against 0.939 for the deterministic model; the paired difference is +0.007 (95% CI -0.009 to +0.022, p = 0.38). It is not distinguishable from zero. On RSNA the corresponding difference is +0.006 (CI -0.004 to +0.016, p = 0.22). The manuscript now says so. At n = 624 the standard error of a proportion near 0.95 is roughly 0.009, so a 95% half-width of about 0.017 is expected, and resolving a true difference of 0.015 at 80% power would need on the order of 1,000 to 1,700 paired test images depending on the error correlation between models (McNemar-test sample-size approximation from the observed discordance rate, Connor, 1987; [McNemar: replace with the n from `mcnemar.json`]; Riley et al., 2024, reach a similar order for an external validation example). The 624-image Kermany test set is therefore adequate for confidence intervals but not for detecting differences of this size, and the RSNA test split (2,973 images) was sized with that in mind.

**The primary endpoints.** Kermany: fully Bayesian minus deterministic, CLAHE arm, F1 +0.025 (CI +0.008 to +0.042). RSNA: same contrast, -0.024 (CI -0.035 to -0.014). The two intervals have opposite signs. We report both and conclude that full Bayesianisation has no consistent effect on F1 across datasets; we do not claim superiority in either direction.

**Training-run variance.** The bootstrap resamples test images and therefore captures test-set sampling variance only; it does not capture variance from initialisation and data ordering. Retraining a pretrained DenseNet-121 fifty times with only the batch order changed moved AUC by 0.018 to 0.082 on a 792-image test set (Zech, Forde and Littman, 2019), and fifty ImageNet seeds of a pretrained ResNet-50 span 0.44 accuracy points (Picard, 2021). To measure this component we retrained the deterministic, head-only and fully Bayesian variants with two additional seeds on each dataset and report the across-seed standard deviation alongside the bootstrap interval, and the paired differences within each seed. **[E5: fill from `seed_summary.json`: SDs for F1, balanced accuracy and ECE per arm; whether the two primary endpoints keep their sign in all three seeds.]** The two remaining backbone variants were trained once and are reported with bootstrap intervals only; we say so in Limitations.

**Intersection over union.** IoU is a segmentation and detection metric and does not apply to image-level classification. We have replaced the two-image attribution figure with the calibration, uncertainty and deferral analyses described under R2-2 and R2-5, which are the quantitative counterparts the reviewer is asking for.

**Manuscript changes.** Section 3.8 (Evaluation and statistical inference; numbering per `12_Manuscript_Changes.md`) rewritten. Tables 2 and 3 replaced: per-configuration metrics with CIs; paired differences versus the deterministic baseline. Primary endpoints stated in Methods. Limitations paragraph: seeds for modes 0, 1 and 4 only; modes 2 and 3 trained once.

> **ACTION**
> - **Run E5** (seeds 1 and 2; modes 0, 1, 4; both datasets; original arm at least). This is the one analysis the literature says we cannot write around. With the shrunk cache each run is about 1 GPU-hour. Report mean and SD across three seeds for F1, balanced accuracy, ECE.
> - Compute and report the per-image error correlation between mode 0 and mode 1 from McNemar discordant counts, so the sample-size sentence uses the observed value.
> - Verify Efron and Tibshirani 1993 citation details; verify TRIPOD+AI item numbers (10, 12e, 23a) against Collins et al., BMJ 2024;385:e078378.
> - Add Dietterich 1998, Nadeau and Bengio 2003, Miller 2024 (arXiv 2411.00640), Nixon et al. 2019, Kumar et al. 2019, Gruber and Buettner 2022, Zech/Forde/Littman 2019 (arXiv 1912.03606), Picard 2021, Bouthillier et al. 2021 (MLSys), Varoquaux and Cheplygina 2022, Riley et al. 2024 to references.

---

## R1-7. The KL loss differs between Bayesian and non-Bayesian models but both use the same combined loss. Are they comparable?

**Comment.** *Explain why the KL loss definition differs between Bayesian and non-Bayesian models (Equations 5 and 6), yet both use the same combined loss formula (Equation 3). Are these loss functions truly comparable across models? The comparisons could be potentially misleading.*

**Response.** The reviewer is right that Equations 5 and 6 are different quantities and that presenting them under one formula was misleading. The revision replaces Equation 3 with a single objective in which the deterministic model is the limiting case, and reports the effective KL weight of each Bayesian variant.

**The deterministic "KL" was the NLL.** For a one-hot target, KL(y_true || y_pred) = -log y_pred,y, which is exactly the cross-entropy (Goodfellow et al., 2016, Section 5.5). Equation 5 therefore added a rescaled copy of Equation 4, and the weight p had no effect on the deterministic model. We verified this numerically (agreement to 1e-12). The revised Methods states that the deterministic objective is the NLL alone and drops Equation 5.

**The Bayesian objective.** For the Bayesian variants the objective is the standard variational bound (Blundell et al., 2015): NLL plus a KL divergence from the variational posterior to the prior over the stochastic parameters. Two details are now stated precisely. First, the KL is computed over all stochastic parameters of the network with a mean reduction; the submitted implementation evaluated it over the output layer only, which is corrected. Second, the KL carries a weight that was selected per variant by the same hyperparameter search as the learning rate and optimiser. Down-weighting the KL relative to the likelihood is standard practice for variational and sampling-based BNNs and is known to improve predictive performance (Zhang et al., 2018; Osawa et al., 2019; Wenzel et al., 2020; Wilson and Izmailov, 2020), and tuning the weight on validation data is how Sharma et al. (2023) and Ovadia et al. (2019) treat it. Because library implementations scale the KL differently (torchbnn divides by the number of stochastic parameters), we report for each variant the effective multiplier on the dataset-scaled KL, lambda_eff = p N / ((1 - p) n), where N is the training-set size and n the number of stochastic parameters, so that the values can be compared with the tempering literature.

**Why the objectives are comparable.** Classical training is the delta-posterior corner of the same objective: with a point-mass posterior the KL term reduces to the log prior up to a constant, so a uniform prior gives maximum likelihood and a Gaussian prior gives weight decay (Graves, 2011, Section 5.1; Wilson and Izmailov, 2020, Section 3.1; Jospin et al., 2022). The five variants therefore minimise the same data term and differ only in which parameters carry a posterior and how strongly that posterior is pulled toward the prior. The comparison is between nested models, not between different losses.

**Manuscript changes.** Section 3.5 (Loss function) rewritten with one equation; Equation 5 removed; a table of selected hyperparameters now includes lambda_eff per variant. Table 1 column "portion of KL loss" for the deterministic model removed.

> **ACTION**
> - Compute lambda_eff per mode: p from the selected hyperparameters (mode 1: 4.8e-4; modes 2 and 4: 0.093; mode 3: 2.7e-3), N = training images actually used (5,232 minus the 200 validation images), n = stochastic parameter count (mode 1: ~4.1k; mode 2: 23.45M; mode 3: 23.46M; mode 4: 23.51M; use `bayes_param_count`). Put in Table 1.
> - Write "delta-posterior limit up to an additive constant", not "exact equality" (KL from a point mass to a Gaussian is infinite without the discretisation constant).
> - Add Graves 2011, Zhang et al. 2018, Wenzel et al. 2020, Wilson and Izmailov 2020, Goodfellow et al. 2016 to references. Keep Blundell 2015 for the bound; do not cite it for the MAP limit.

---

## R1-8. Justify the prior specification (prior mu = 0, prior sigma = 0.1)

**Comment.** *Give a justification for the prior specification (prior mu = 0, prior sigma = 0.1). The choice of prior may meaningfully affect Bayesian inference.*

**Response.** The reviewer's question led us to re-examine the prior, and the revision changes it.

**Correction to the submitted text.** The submitted Methods stated that sigma = 0.1 "is consistent with the observed weight distributions of the corresponding pretrained layers". That statement was wrong and is withdrawn. The pooled standard deviation of ResNet-50's pretrained convolutional weights is approximately 0.031, and the figure of 0.001591 quoted in the submitted Methods was itself an error. A zero-mean prior of scale 0.1 was therefore neither centred on nor scaled to the pretrained weights.

**Revised prior.** For transfer learning the appropriate reference point is the pretrained solution, not the origin (Li et al., 2018, L2-SP; Krishnan et al., 2020, MOPED; Shwartz-Ziv et al., 2022; Rudner et al., 2024). The revision therefore sets, for every stochastic layer, the prior mean equal to the pretrained weights and the prior scale to the empirical standard deviation of that layer's pretrained weights. The prior mean follows MOPED exactly; the per-layer scale is an empirical-Bayes extension of it, in the spirit of Fortuin et al. (2022), who show that isotropic Gaussian priors are "often non-optimal" and that good priors are "highly task- and architecture-dependent", and of Immer et al. (2021), who tune a separate Gaussian prior precision per layer. The variational posterior scale is initialised per layer from the same weight statistics (MOPED, Equation 9), independently of the prior, because initialising variational parameters poorly makes stochastic VI for CNNs converge to trivial solutions (Rossi et al., 2019). BatchNorm scale parameters, where stochastic, keep a prior mean of 1.

**Prior sensitivity.** We did not run a prior-scale sweep in this revision and list it as a limitation; the prior enters the objective only through the KL term, whose weight is tuned per variant, so the scale and the KL weight are partly interchangeable, and we report both (Table 1, lambda_eff).

We keep the prior scale and the KL weight as separate choices and do not claim that the prior scale removes the need for tempering (Wenzel et al., 2020, show it does not).

**Manuscript changes.** Section 3.4 (Prior specification) rewritten; the "consistent with observed weight distributions" sentence and the 0.001591 figure removed; the new recipe stated with citations.

> **ACTION**
> - Decision 2026-11-18: option (b), written above. If you want a sweep instead: note that E6 as coded (`POST_SCALE` in `code_final.ipynb`) scales the INITIAL POSTERIOR sigma, not the prior; a prior-scale sweep needs a `PRIOR_SCALE` that multiplies the per-layer empirical prior sigma (not written). Either sweep is 3 scales x 2 modes x 1 dataset, about 6 GPU-hours; the letter sentence must name the quantity actually varied.
> - Cite MOPED correctly: prior = N(w_pretrained, 1), and delta x |w| is the posterior initialisation, not the prior scale. Do not write "MOPED prior scale".
> - Rudner et al. 2024 is an ICML workshop paper; cite as such.
> - Add Krishnan et al. 2020 (AAAI), Shwartz-Ziv et al. 2022 (NeurIPS), Fortuin et al. 2022 (ICLR), Immer et al. 2021 (ICML), Li et al. 2018 (ICML), Rossi et al. 2019 (ICML), Rudner et al. 2024 to references.

---

## R1-9. Data augmentations listed without justification; RandomPerspective may not be clinically realistic

**Comment.** *The data augmentation operations (GaussianBlur, RandomPerspective, RandomAffine) are listed without justification for why these specific operations were chosen for chest X-ray images. Some augmentations, particularly RandomPerspective, may not be clinically realistic for radiographic images.*

**Response.** We agree. RandomPerspective has been removed, and every retained transform is now tied to an acquisition variable and a source.

A projective warp models a change of camera viewpoint. A radiograph is a transmission image: structures at different depths have different magnifications and the distortion runs radially from the central ray, so optical perspective models do not apply (Huang et al., 2022), and a four-corner homography produces images that do not occur in practice, which is the same standard radiologists apply to shear (Elgendi et al., 2021). We did not use horizontal flips at any stage, because of cardiac laterality and lobar pathology (Hryniewska et al., 2021; Elgendi et al., 2021).

The retained set follows the principle that an augmentation must preserve the label (Shorten and Khoshgoftaar, 2019) and should mimic variation the model will meet at deployment (Garcea et al., 2023), with magnitudes reduced from the submitted version:

| Transform | Setting | Acquisition variable | Source |
|---|---|---|---|
| RandomResizedCrop | scale 0.85-1.0, ratio 0.95-1.05 | source-to-detector distance, field-of-view cropping; isotropic scaling only | Elgendi et al. 2021 (equal x/y scaling "possible"; anisotropic "not recommended") |
| RandomAffine rotation | +/-15 degrees | in-plane patient tilt and cassette alignment | Nishio et al. 2020 (+/-15 degrees, accuracy 78.7 to 82.6 on pretrained VGG16) |
| RandomAffine translation | 0.1 | off-centre positioning | Elgendi et al. 2021 ("acceptable" because lungs are not always centred) |
| ColorJitter | brightness 0.2, contrast 0.2 | exposure (kVp, mAs) and detector gain; ACR portable chest parameter allows 70-100 kVp | Hryniewska et al. 2021 ("only in a limited manner") |
| GaussianBlur | sigma 0.1-0.5, p = 0.25 | focal blur and patient motion; ACR limits exposure time to 100 ms for this reason | Shorten and Khoshgoftaar 2019 |
| Additive Gaussian noise | sigma 0.03, p = 0.3 | detector electronic noise; first-order stand-in for quantum mottle | Jiu et al. 2025; Anand et al. 2024 |

We note that geometric augmentation is not uniformly beneficial for chest radiographs: Elgendi et al. (2021) found that recipes containing flips, shear or +/-90 degree rotation lowered performance across 17 networks, and they recommend restricting rotation to a small range. Our set contains none of the transforms they flag. The +/-15 degree range is wider than the -5 to 5 degrees Elgendi's radiologists describe as typical; we kept it because it is the range at which Nishio et al. measured a gain on pretrained networks, and because in-plane rotation of the image is a different degree of freedom from the axial patient rotation that positioning criteria assess.

**Manuscript changes.** Section 3.2 (Preprocessing and augmentation) rewritten with the table above.

> **ACTION**
> - Decision 2026-11-18: keep +/-15 (sentence above); changing it means retraining all final models. Alternative sentence if ever tightened: "We reduced the range to +/-10 degrees, the best-performing augmented recipe in Elgendi et al." If E5 is run anyway, one extra mode-0 run at +/-5 and +/-10 on Kermany would give a sensitivity row cheaply.
> - Confirm the exact settings in `model_fcns.py` match the table (crop scale, jitter, blur sigma, noise sigma and probabilities).
> - Nishio et al. 2020 is Scientific Reports (10:17532), not PLOS ONE. Ogawa et al. 2019 (blur limited accuracy) was only seen via a trade-press summary; do not cite unless verified.
> - Add Elgendi et al. 2021 (Front. Med. 8:629134), Nishio et al. 2020, Garcea et al. 2023 (Comput. Biol. Med. 152:106391), Shorten and Khoshgoftaar 2019 (J. Big Data 6:60), Hryniewska et al. 2021 (Pattern Recognition), Huang et al. 2022 (arXiv 2202.06366), ACR-SPR-STR portable chest parameter, Jiu et al. 2025, Anand et al. 2024 to references.

---

## R1-11. Typo in Figure 3 caption; contradiction in the funding statement

**Response.** Both corrected. "integreted" is now "integrated". The funding section now carries a single statement: the research received no external funding. The contradictory sentence appeared in the journal's submission form rather than in the manuscript body and has been corrected there.

> **ACTION**
> - Fix the Frontiers submission form funding field, not only the PDF.
> - Also fix: "interoperability" to "interpretability" (Conclusion), "publically", "full-bayesian", "out-performs", "Imaged processed" (Fig. 1b), keyword "medical M image classification".

---

## R1-12. Reproducibility: no code is shared or linked

**Response.** All code is now public at https://github.com/wyc79/BayesianNeuralNetworkBenchmark under an MIT licence, and a Code Availability statement is added. The repository contains the model construction, training and evaluation code (`codes/model_fcns.py`) with a regression test suite, the Colab notebooks for hyperparameter search, final training and both external evaluations, the committed RSNA split file (`codes/rsna_split.csv`) so the exact training and test images can be reconstructed from the public RSNA release, and the cached per-image predictions from which every number in the paper is computed. Selected hyperparameters are loaded from the saved optimiser output rather than transcribed.

> **ACTION**
> - **Make the repository public before resubmission.** It is currently private.
> - **Before making it public, revoke the Kaggle API key committed in `code_select_resnet.ipynb`.** It is in git history, so revoking it is the only safe option; rewriting history is optional after that.
> - Upload the cached predictions (`eval/*.npz`, `eval_rsna/`, `eval_kermany/`) and result JSONs to the repo or to a Zenodo record and cite the DOI.
> - Add a Code Availability statement and a Data Availability statement naming both datasets with their URLs and the RSNA licence.

---

## Summary of manuscript changes driven by Reviewer 1

| Section | Change |
|---|---|
| Title, Abstract | rescoped to calibration and uncertainty under cross-hospital shift; no superiority claim |
| 2 Related Work | new; Prabhudesai et al. differentiated; partial-Bayesian, calibration-under-shift and cross-site CXR literature |
| 3.1 Datasets | RSNA added: selection rationale, binarisation, size-matched training sample, stratified test split |
| 3.2 Augmentation | RandomPerspective removed; table of retained transforms with acquisition rationale and sources |
| 3.4 Prior | pretrained-centred prior with per-layer empirical scale; posterior initialisation; withdrawn sentence removed |
| 3.5 Loss | one objective; Eq. 5 removed; KL over the whole network; lambda_eff per variant |
| 3.8 Evaluation | bootstrap CIs, paired differences, pre-specified endpoints, equal-mass ECE, Brier, NLL, temperature scaling baseline, deferral curves, inference cost |
| 4 Results | restructured: inference under a weight posterior; in-domain (both datasets); calibration and cost; external validation (both directions); uncertainty and deferral; CLAHE (exploratory) |
| 5 Discussion | positioning against Ovadia et al. 2019 (head-only under shift) and Izmailov et al. 2021 (full Bayesian under shift); Limitations: seeds for modes 0/1/4 only, one architecture, paediatric Kermany, AP/PA composition, 624-image test set |
| 6 Conclusion | rewritten; conclusion (c) on CLAHE removed |
| Back matter | funding statement single; typos; Code and Data Availability |

## Analyses still owed, in priority order

| # | analysis | why | cost | status |
|---|---|---|---|---|
| 1 | E5: seeds 1 and 2 for modes 0, 1, 4 on both datasets | R1-4/5/6; the one gap the literature does not let us write around | ~12 runs per dataset, ~1 GPU-hour each | code ready (2026-11-18: `code_final.ipynb` SEEDS/TRAIN_MODES set, `seed_summary` cell); not run |
| 2 | lambda_eff table | R1-7 | minutes | code ready (`effective_kl_weight`, Table 1 cell); not run |
| 3 | McNemar discordant counts, mode 0 vs mode 1, both datasets | R1-5 sample-size sentence | minutes, from cached predictions | code ready (`mcnemar_discordant`, cell); not run |
| 4 | E6: posterior-init-scale sweep as coded (`POST_SCALE` 0.5x, 2x) for modes 1 and 4 on Kermany; a true prior-scale sweep is not coded | R1-8, R2-3 | ~6 GPU-hours | off (2026-11-18 decision: option (b), limitation) |
| 5 | per-view AUROC tables for RSNA | R1-3, R2 | from existing JSON | code ready (by-view cell, RSNA run); not run |
| 6 | make repo public; revoke Kaggle key; upload predictions | R1-12 | hours | not done |
| 7 | rotation sensitivity (+/-5, +/-10) for mode 0 on Kermany | R1-9, optional | 2 runs | optional |
| 8 | DenseNet-121 modes 0 and 1 on Kermany | R1-3, optional | 2 runs | optional |

## Citations to verify before they go in

Efron and Tibshirani 1993 (edition, publisher); TRIPOD+AI item numbers against the BMJ paper; Nishio 2020 volume and page; Ogawa 2019 (do not cite unless verified); MOPED delta values (figure-only); venues for Aitchison 2021, Kapoor 2022, Nabarro 2022 if cited; Abboud 2024 camera-ready; Rudner 2024 workshop name; the ACR parameter's exact title and year.
