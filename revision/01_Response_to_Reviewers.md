# Response to Reviewers — Manuscript 1876601

**Title:** Partial Bayesian Approach for Chest X-Ray Image Classification: Balancing Accuracy and Uncertainty
**Journal:** Frontiers in Artificial Intelligence — Medicine and Public Health

> # ⛔ DO NOT SEND YET — code is fixed, experiments are not run
>
> **Status (2026-07-11).** The audit is complete and the code defects it found are now **fixed and
> regression-tested** (`codes/model_fcns.py`, `codes/test_model_fcns.py`; 17/17 checks pass, and the six new
> tests were confirmed to FAIL against the pre-fix code). **No experiment has been re-run yet.**
>
> **What that means for this letter.** Every response below that describes a *method* is now true of the
> released code and can be sent as written. Every response that would report a *number* is marked
> `[[PENDING]]` and must not be sent until the corrected grid has been run. Sending a number we have not
> measured is the exact failure mode this audit exists to correct.
>
> **The headline is withdrawn.** "Partial-Bayesian outperforms both" is substantially an artifact of
> invalid inference (BatchNorm running statistics under a weight posterior). Measured, mode 3, 3 seeds,
> same weights: **0.500** with stored BN statistics, **0.863** with batch statistics, **0.800** with
> per-sample statistics. The decomposition is ~71% artifact / ~29% real.
>
> **Talk to the editor before resubmitting.** See the cover note. We are not returning a defended
> revision; we are returning a withdrawal plus a different and better paper, and springing that in a
> response letter would be worse than flagging it.

> **DRAFTING NOTES — REMOVE BEFORE SUBMISSION**
> - `[[PENDING]]` marks a claim awaiting the corrected results run. Do not submit with any of these left.
> - `§X` references must be updated to final page/line numbers.

---

## Cover note to the Editor

Reviewer 2 asked whether our fully Bayesian model had been placed at a disadvantage (major points 1 and 3). Reviewer 1 asked us to justify our prior specification (point 8). We pursued both questions, and they led somewhere we did not expect: **to a defect that invalidates this paper's central claim.** We are writing to report it plainly rather than to defend the submission.

**The finding.** In a Bayesian convolutional layer the weights are resampled on every forward pass. BatchNorm's running statistics — the activation mean and variance it accumulates during training and applies at inference — are a *function of the weights*. When the weights are drawn from a posterior rather than fixed, there is no single correct value for those statistics, and the stored ones describe no network that actually exists. During training this is invisible, because BatchNorm renormalises using each batch's own statistics and so silently absorbs the weight noise. At inference, with the stored statistics in use, the model collapses.

**The measurement.** Taking a trained model and changing *only* the BatchNorm path, with the weights held fixed (three seeds):

| BatchNorm statistics | validation accuracy |
|---|---|
| stored running statistics (standard inference) | **0.500** — predicts one class for every image, at high confidence |
| computed from the current batch | **0.863** |
| recomputed per weight sample | **0.800** |

The model was not bad. Our inference procedure was.

**Why this overturns the paper's conclusion.** The effect requires a *stochastic backbone*. Our partial-Bayesian model — a Bayesian classifier head over a deterministic ResNet-50 backbone — is immune to it by construction: BatchNorm sees a stable activation distribution and its statistics remain valid. Our fully Bayesian model is not. **The ordering we reported (partial-Bayesian > non-Bayesian > fully Bayesian) is therefore substantially an artefact of this defect rather than a property of Bayesian inference, and we are withdrawing that claim.** A reduced version of the ordering may survive re-measurement — roughly 29% of the apparent penalty is real — and we make no prediction either way.

Reviewer 2's suspicion in major point 3 was correct, and more so than the manuscript could have revealed: the fully Bayesian model *was* disadvantaged, structurally, by our implementation. Our explanation at the time — that it "may need more epochs" — was wrong. No training budget repairs an invalid inference path.

**What we propose.** We believe the corrected paper is more useful than the one we submitted. The confound is not specific to us. It applies to any Bayesian treatment of convolutional layers in a BatchNorm architecture (ResNet, VGG-BN, EfficientNet); it is invisible in training curves; and it produces precisely the result most often reported in this literature — that fully Bayesian CNNs underperform. We therefore propose to restructure the paper around the diagnosis: characterise the mechanism; show that no *stored* statistic can repair it (recalibrating the running statistics under the posterior does not work, because the required statistics are sample-conditional); show that conditioning them on each weight sample restores most of the loss; and re-run the full comparison under corrected inference. We make no prediction about which model will then win, and we will report whatever we find.

Two further implementation defects surfaced in the same audit and are reported under R1-7 and R1-8. Two of Reviewer 2's requests we had previously proposed to defer — multi-seed replication and a second dataset. We now **commit to multi-seed** (see R2-4, where we also withdraw the argument we had drafted against it) and we still **decline the second dataset**, with reasons, under R1-3 and R2-6.

We recognise this is an unusual reply to a major-revision decision, and we are content for the editor to treat the resulting manuscript as a new submission if that is the appropriate course.

---

# Reviewer 1

### R1-1. Novelty relative to Prabhudesai et al. (2023)

**Comment.** *The novelty claim, that partial-Bayesian models outperform both non-Bayesian and fully Bayesian counterparts may not entirely be new. Prabhudesai et al. (2023) explored similar ideas and reached similar conclusions. The authors should sufficiently differentiate their work from this prior work other than just applying the idea to a specific chest X-ray dataset.*

**Response.** We accept that our original framing did not distinguish the two papers, and we have added a Related Work subsection that does so on the substance rather than on the dataset.

Prabhudesai et al. address a different question. Their task is brain-tumour **segmentation** with a 7.8M-parameter U-Net on BraTS MRI. Their contribution is a gradient-based sensitivity index that **selects which single layer to Bayesianize**, and their success criterion is **fidelity of the resulting uncertainty to a full BNN's**, measured by a normalised KL divergence on the posterior push-forward. They do not claim a partial model achieves better predictive accuracy than a full BNN; their target is cheap uncertainty approximation. Notably, they explicitly argue that last-layer-only Bayesianization "does not necessarily offer the best uncertainty representation."

**The audit has, however, changed what our own contribution is, and it now separates the two papers more sharply than our original answer did.** We no longer claim that partial-Bayesian models outperform fully Bayesian ones — so we are no longer making a claim that overlaps with theirs at all. Our contribution is now a **negative methodological result**: that the standard inference path for a Bayesian convolutional network in a BatchNorm architecture is invalid, that it manufactures precisely the "fully Bayesian models underperform" finding this literature reports, and that it can be repaired. That is a claim about *how these comparisons are run*, not about which architecture wins, and it is not made anywhere in Prabhudesai et al. — nor, as far as we can find, elsewhere.

We note in passing that this result is relevant to their work too: any partial-Bayesianization scheme that makes convolutional layers stochastic in a BatchNorm backbone inherits the same inference problem.

---

### R1-2. Why does CLAHE help non-Bayesian but not partial-Bayesian models?

**Comment.** *CLAHE is a widely used and well-established pre-processing technique. The authors should demonstrate why it helps non-Bayesian models but not partial-Bayesian ones.*

**Response.** This question exposed a weakness in our original reporting, and our answer is probably not the one the reviewer expected: **we should not have asserted the asymmetry in the first place.**

In the original manuscript we narrated an asymmetry (CLAHE improved the non-Bayesian model, 0.9279 → 0.9375; and degraded the partial-Bayesian model, 0.9473 → 0.9314) **without ever testing whether that asymmetry was distinguishable from noise on a 624-image test set.** We offered a mechanism for an effect we had not established. That was the error, and offering a better mechanism would repeat it.

The revision reports the CLAHE × integration-level interaction with paired bootstrap confidence intervals across all modes. `[[PENDING: report the outcome. If the intervals for the CLAHE effect overlap zero, state that the original asymmetry is not supported and withdraw the mechanistic story entirely. If a real effect survives, then — and only then — explain it.]]`

This correction propagates: Conclusion (c) of the original manuscript asserted that CLAHE "can benefit both Bayesian and non-Bayesian models," which **contradicted our own Table 2** (where CLAHE degraded the partial-Bayesian model) and our own Discussion, which said so explicitly. That conclusion is struck regardless of how the interval analysis comes out.

---

### R1-3. One dataset and one architecture do not constitute a systematic study

**Comment.** *The authors identify a lack of systematic comparison across Bayesian integration levels, which is understandable, but employing one dataset with one architecture does not constitute a systematic study.*

**Response.** The reviewer is right, and we have chosen to fix the claim rather than to overstate what one more dataset would buy.

Our original text claimed a gap ("no systematic comparison across Bayesian integration levels") and then did not fill it: we ran two endpoints and one intermediate point and called it a spectrum. We have narrowed the word "systematic" to what we can defend. It now means *systematic across Bayesian integration levels on a controlled task*, not *systematic across imaging domains*. The Abstract, Introduction, and Conclusion are rewritten accordingly, and the generalising claim about "biomedical image classification" is removed (see R2-6).

**We have not added a second dataset or a second architecture**, and we want to be direct about why. A second dataset would broaden a comparison whose *inference procedure was invalid*; it would have replicated the artifact, not tested it. Correcting the comparison on one dataset is worth more than repeating a broken one on two. We note that the mechanism we now report is architecture-general by construction — it follows from BatchNorm's definition, not from ResNet-50 — so the finding does not depend on the single-architecture limitation in the way the original claim did. External validation on an independent cohort (e.g. RSNA Pneumonia) and multiclass extension (e.g. OCT2017, per Yu & Wang 2025) are named as the specific next steps, and **replicating the BatchNorm decomposition on a second BatchNorm architecture is the single most valuable of them.**

---

### R1-4, R1-5, R1-6, R1-10. Statistical reporting: no variation, no confidence intervals, no significance tests

**Comments.** *(R1-4)* No uncertainty or variation on accuracy and F1. *(R1-5)* No significance tests, no confidence intervals; is F1 = 0.9588 vs 0.9442 meaningful on 624 images? *(R1-6)* "Better classification performance" is stated as a factual finding without a test. *(R1-10)* Results are thin; add statistical rigour.

**Response.** Accepted in full. These four points identify the same defect, and it was the correct criticism to make: we asserted a ranking that our evidence could not support. The audit has since shown the ranking was not merely unsupported but substantially artifactual — so the reviewers' statistical scepticism was, in the end, better calibrated than our confidence.

The revision reports, for every model and every metric:

- **Percentile bootstrap 95% confidence intervals** (2,000 resamples) on accuracy, F1, AUROC, AUPRC, sensitivity, and specificity.
- **Paired bootstrap intervals with p-values** on the *difference* between each Bayesian mode and the frequentist baseline. The paired design conditions on the shared test set and is the appropriate instrument for exactly the comparison the reviewer questions.
- **Multi-seed replication** (3 seeds) with mean and standard deviation — see R2-4, where we explain why we no longer regard the bootstrap as a substitute for it.

Most importantly, we have changed the standard of evidence: **no comparative claim survives in the revision unless its paired bootstrap interval excludes zero**, and where a difference is not distinguishable from noise, the manuscript says so. `[[PENDING: this may well include the original headline difference of 0.9588 vs 0.9442, which on 624 images we would not expect to be significant. If it is not, the paper says it is not.]]`

**One further disclosure the reviewers did not ask for.** We ran roughly ten configurations × eleven metrics, plus CLAHE contrasts, with a stated decision rule ("claim it if the interval excludes zero"). That is over a hundred intervals and **no multiplicity control**, which at α = 0.05 would be expected to produce several spurious "findings". The revision **pre-specifies a single primary endpoint** and labels everything else exploratory.

---

### R1-7. The KL loss is defined differently for Bayesian and non-Bayesian models, yet both use the same combined loss. Are these comparable?

**Comment.** *Explain why the KL loss definition differs between Bayesian and non-Bayesian models (Equations 5 and 6), yet both use the same combined loss formula (Equation 3). Are these loss functions truly comparable across models? The comparisons could be potentially misleading.*

**Response.** This is a sharp observation and it found a real defect. The reviewer is correct that the two terms are different quantities. **They were also, as implemented, not the quantities the manuscript said they were.** Three things were wrong, and all three are now fixed in the released code.

**(1) The deterministic "KL" was not doing anything.** For the deterministic model we used `nn.KLDivLoss` between the predicted log-probabilities and a one-hot target. For a one-hot target this is **algebraically identical to the negative log-likelihood**:

  KL(y_true ‖ y_pred) = Σ_c y_true,c · (log y_true,c − log y_pred,c) = −log y_pred,y = NLL

(the terms with y_true,c = 0 contribute zero). We verified this numerically against our implementation; the two agree to within 1e-12. So the deterministic objective

  (1 − λ)·NLL + λ·KL(y_true ‖ y_pred) ≡ (1 − λ)·NLL + λ·NLL ≡ NLL

collapses to plain negative log-likelihood, and **λ has no effect whatsoever on the deterministic model.** The code now says so explicitly: the deterministic branch is plain NLL, and the vacuous KL term has been deleted rather than left in to look meaningful.

**(2) The Bayesian KL covered one layer, not the network.** `loss_fcn_train` computed the KL with `last_layer_only=True`, which returned an **unnormalised sum** over a single layer's ~4,000 parameters — approximately 4,000× oversized relative to a per-parameter mean, and covering ~0.02% of the network. **The implemented objective was therefore not an ELBO**, and λ did not mean the same thing across modes, because *which* layer is "last" depends on module iteration order. The KL is now computed over the **whole network with a mean reduction**, which is the scaled ELBO the manuscript claimed. (Regression test: `t_kl_full_scope_mean`.)

**(3) The consequence for the comparison — and it cuts against us.** Because λ was inert for the deterministic model, the "portion of KL loss" reported for the non-Bayesian model in our Table 1 (0.4500) was a search over a dimension with **no effect**. One of four Bayesian-optimisation search dimensions was dead **for the baseline alone**, so at a fixed 20-iteration budget the baseline's search over its three live dimensions was less efficient than the Bayesian models' search over four. The plausible consequence is a **slightly under-tuned frequentist baseline — a bias in favour of our own original conclusion.** The search space now omits λ for mode 0, and the baseline's hyperparameters are re-selected over its three live dimensions. `[[PENDING: report. If the baseline improves, say so plainly; it weakens our original headline and strengthens the paper's credibility.]]`

With these corrected, the objectives *are* comparable on exactly the grounds the reviewer was probing: all models minimise the same data-fit term, and Bayesianization adds a weight-space KL regulariser that the deterministic model does not have because it has no weight posterior. §Methods is rewritten to present a single unified objective whose KL term is vacuous in the deterministic limit, rather than two differently-defined losses glued together.

---

### R1-8. Justify the prior specification (prior μ = 0, prior σ = 0.1)

**Comment.** *Give a justification for the prior specification (prior mu = 0, prior sigma = 0.1). The choice of the prior may meaningfully affect Bayesian inference.*

**Response.** We cannot justify it, and pursuing the reviewer's question uncovered a defect that made the question moot in a way we did not anticipate.

**The manuscript's stated justification is factually false and we withdraw it.** The submitted text says the prior "is consistent with the observed weight distributions of the corresponding pretrained layers." It is not. The pooled standard deviation of ResNet-50's pretrained convolutional weights is approximately **0.031**; we set σ = 0.1. The figure of **0.001591 quoted in our own Methods is itself an error** — it is off by roughly 20× — and it must be corrected wherever it appears.

**But the prior was never the operative quantity, because the posterior was never initialised from it.** The library we use (`torchbnn`) initialises the *variational posterior* scale from the *prior* scale — `weight_log_sigma.data.fill_(prior_log_sigma)` in `reset_parameters`. Our model construction passed a placeholder `prior_sigma = 0.1`, then adjusted **only the prior** afterwards. Nothing ever reassigned the posterior. The result: **the posterior standard deviation was 0.1 for every Bayesian layer, in every configuration, regardless of the prior we thought we had set.** We verified it directly — across four Bayesian modes and three prior settings, **eight distinct prior values produced exactly one distinct posterior value.**

The prior sensitivity analysis we had planned would therefore have measured nothing. We are grateful to have found this before reporting it, and we note that a single assertion would have caught it; the code now carries that assertion as a regression test (`t_posterior_sigma_init`). The revision initialises the posterior scale per layer from that layer's own weight scale, independently of the prior, and the sensitivity analysis now sweeps the quantity that actually enters the forward pass.

**Two things we are careful *not* to claim.** First, correcting this defect improves training substantially (validation accuracy 0.560 → 0.863 under corrected inference, three seeds) — but it is **not** why the fully Bayesian model failed. That cause is BatchNorm; see R2-3. Second, the intuitive story a reader will reach for — *a too-wide prior drags the pretrained weights toward zero and destroys transfer learning* — is **wrong, and we do not offer it.** Our KL was computed over a single layer (see R1-7), so it never acted on the convolutional weights at all. We mention this explicitly because it is the plausible-sounding explanation, and we spent time on it before measurement killed it.

---

### R1-9. Justify the data augmentations; RandomPerspective may not be clinically realistic

**Comment.** *The data augmentation operations (GaussianBlur, RandomPerspective, RandomAffine) are listed without justification. Some augmentations, particularly RandomPerspective, may not be clinically realistic for radiographic images.*

**Response.** Agreed, and **RandomPerspective has been removed.** The reviewer's reasoning is correct: a projective warp implies a change of camera viewpoint, which has no physical analogue in a standardised PA chest radiograph and asks the model to be invariant to a transformation it will never encounter. We also judged our original magnitudes (RandomAffine ±30°, translate 0.25) implausibly large for a positioning protocol.

The revised pipeline retains only transformations with a physical justification in radiography, at reduced magnitudes. Each is now motivated in §Methods:

| Augmentation | Radiographic justification |
|---|---|
| RandomResizedCrop (scale 0.85–1.0, ratio 0.95–1.05) | Variation in patient–detector distance and field-of-view cropping |
| RandomAffine (±15°, translate 0.1) | Patient rotation and off-centre positioning within the protocol's tolerance |
| ColorJitter (brightness 0.2, contrast 0.2) | Exposure (kVp/mAs) and detector-gain variation across machines and sites |
| GaussianBlur (σ 0.1–0.5, p = 0.25) | Focal blur and patient motion during acquisition |
| Additive Gaussian noise (σ = 0.03, p = 0.3) | Quantum mottle and detector electronic noise, pronounced in low-dose acquisitions |

We removed RandomPerspective entirely rather than reducing its magnitude, because no magnitude of it corresponds to a real acquisition variation.

---

### R1-11. Typographical error in Figure 3's caption; contradiction in the funding statement

**Response.** Both corrected. "integreted" → "integrated" in the Figure 3 caption. The funding statement has been reconciled to a single accurate declaration; the contradictory sentences ("no external funding" *and* "financial support was received") appear in the Frontiers-formatted submission rather than in the preprint, and are fixed there.

---

### R1-12. Reproducibility — no code is shared or linked

**Response.** Accepted without reservation. All code is public:

**https://github.com/wyc79/BayesianNeuralNetworkBenchmark**

The repository contains all model construction, training, and evaluation logic in a single module (`codes/model_fcns.py`) with regression tests (`codes/test_model_fcns.py`), plus notebooks runnable in Colab: hyperparameter search (`code_select_resnet.ipynb`), final training and full-test-set evaluation (`code_final.ipynb`), the KL-portion sensitivity diagnostic (`code_kl_sensitivity.ipynb`), and the **specification diagnostic that produced the findings in this letter** (`code_posterior_init.ipynb`). Selected hyperparameters are loaded programmatically from the saved optimiser results rather than transcribed by hand, and raw per-pass test predictions are cached so every number in the paper can be re-derived without retraining. A Code Availability statement has been added.

We note that the defects reported in R1-7 and R1-8 were found *because* we prepared the code for release, and that the released tests now assert against each of them specifically. We would rather publish that history than a clean-looking repository.

---

# Reviewer 2 — Major

### R2-1. The validation set (32 images) is too small for model selection and hyperparameter tuning

**Comment.** *There are only 32 validation images… several models achieve validation accuracy of 1.0… Please consider a sensitivity analysis, repeated train–validation splits, cross-validation, or bootstrap-based uncertainty intervals on the test set.*

**Response.** Accepted. The reviewer's observation that several models reached a validation accuracy of exactly 1.0 is the tell: a set that can be saturated cannot discriminate. We have restructured so that the validation set is no longer load-bearing for any conclusion — **and the audit found that the selection procedure had a more serious problem than the set's size.**

1. **Model selection does not use that set.** Hyperparameter selection is Gaussian-process Bayesian optimisation over **repeated random 90/10 splits of the training data** (`select_hyper`), scoring on held-out F1 averaged across splits. We are careful with the terminology: this is **Monte Carlo cross-validation, not k-fold** — the splits are independent draws and their validation sets are not disjoint — and we do not describe it as "k-fold" or "out-of-fold" in a paper whose code is public.
2. **Two further defects in that procedure, both now fixed.** (a) The splits were **unseeded**, so every optimisation candidate was scored on *different data* and the surrogate was partly fitting split noise. The splits are now seeded per fold and identical across candidates. (b) The score was F1 at the best-validation-loss epoch **on the same split used for early stopping** — an optimistically biased estimate of a candidate's quality, and one whose bias grows with the number of epochs the run had to select from, so it was **larger for the slow-converging Bayesian modes**. Since the mode is this paper's independent variable, that is a confound and not merely noise. Each fold is now split three ways — train / early-stop / **score** — and the selected checkpoint is scored on a fold that nothing has optimised against.
3. **A third, and worse: the score itself was degenerate for modes 2/3/4.** `validate()` — which the optimiser scores on *and* which checkpoint selection uses — called `model.eval()`, i.e. the invalid BatchNorm path (R2-3). **For every model with a Bayesian backbone, the optimiser was scoring at the chance floor and selecting checkpoints on a broken metric.** This is why mode 4's search returned a learning rate of 0.0917 with Adagrad: it was not selecting a hyperparameter, it was wandering a flat landscape. `validate()` now uses per-sample BatchNorm statistics.
4. **The validation set is rebuilt and enlarged.** The original 16 held-out images return to the training pool, and a **balanced 100-image validation set (50 per class)** is resampled from the training data with a fixed seed, identical across every model, used only for checkpoint selection.
5. **Test-set inference is bootstrapped.** Every reported metric carries a 2,000-resample bootstrap 95% CI, and every between-model comparison carries a paired bootstrap interval.

**What we have not done.** We have not run fully repeated train–validation–test splits (i.e. re-partitioning the test set). We use the dataset's official test split so that our numbers remain comparable with the published literature on it, and we quantify test-set uncertainty by bootstrap instead. If the reviewer regards repeated test partitions as necessary, we will run them.

---

### R2-2. The uncertainty quantification analysis is insufficient (two images)

**Comment.** *The manuscript evaluates stochastic prediction variability using 1,000 forward passes on only one normal image and one pneumonia image. This is not sufficient… The authors should evaluate uncertainty across the full test set… expected calibration error, Brier score, negative log-likelihood, reliability diagrams, entropy or predictive variance summaries, and uncertainty stratified by correct versus incorrect predictions.*

**Response.** Accepted in full. This was the weakest part of the manuscript: the paper's central claim was about uncertainty, and its uncertainty evidence was an anecdote about two images. The original Table 3 is **deleted**.

The revision performs Monte Carlo inference with 50 stochastic forward passes over **every one of the 624 test images**, for every model, and reports:

- **Calibration:** expected calibration error, Brier score, negative log-likelihood, and **reliability diagrams** for each integration level.
- **Uncertainty decomposition:** predictive entropy (total), expected entropy (**aleatoric**), and mutual information / BALD (**epistemic**), plus positive-class predictive variance.
- **Stratification:** each of the above over **all**, **correct**, and **incorrect** predictions — the analysis that actually tests whether the model knows when it does not know.

We thank the reviewer for the pointer to Yu & Wang (2025), which we now cite and which shaped the metric set.

**Three caveats we add ourselves, because they affect how these numbers should be read:**

- **ECE with 15 equal-width bins on 624 samples at ~95% accuracy is close to uninformative** — nearly all the mass lands in the top one or two bins. We report **equal-mass (adaptive) binning** with per-bin counts shown, so the reader can see what the estimate rests on.
- **Monte Carlo sampling error is not propagated by the bootstrap**, which conditions on the realised T = 50 predictions. Negligible for accuracy; **not** negligible for ECE, NLL, or BALD (a difference of two entropy estimates, biased at finite T). We report this as a limitation.
- **BALD is identically zero for the deterministic model by construction**, so any epistemic-uncertainty comparison against it is rigged in the Bayesian models' favour. The deferral analysis therefore uses **max-probability confidence** for mode 0, which is the fair deterministic competitor.

---

### R2-3. The fully Bayesian model may be disadvantaged; add convergence diagnostics, sensitivity analyses, and intermediate architectures

**Comment.** *The current experimental setup may place the fully Bayesian model at a disadvantage… report training and validation curves, examine longer training schedules, evaluate sensitivity to the prior standard deviation, and consider KL annealing… It would also be useful to compare intermediate architectures, such as Bayesian final block, Bayesian final two blocks, or Bayesian classifier head plus penultimate layer.*

**Response.** The reviewer was right, and this comment turned out to be the most important one in either report. The fully Bayesian model **was** disadvantaged — not by its training schedule, its prior, or its optimisation, but by our **inference procedure**, which was invalid for any model with a stochastic backbone.

**The mechanism.** In a Bayesian convolutional layer the weights are resampled on every forward pass. BatchNorm's running statistics are an estimate of the activation mean and variance *for a fixed network*. Under a weight posterior there is no fixed network, so the statistics accumulated during training describe nothing that exists at inference. Crucially, this is **invisible during training**: BatchNorm in training mode normalises using each batch's own statistics and therefore silently absorbs the weight noise. Only at inference, when the stored statistics are used, does the model collapse — into a confident single-class predictor.

**The measurement.** Taking a trained model and changing *only* the BatchNorm path, weights held fixed (mode 3, three seeds):

| BatchNorm statistics at inference | validation accuracy |
|---|---|
| stored running statistics (**what we did**) | **0.500** (predicts one class for every image; sensitivity 1.00 / specificity 0.00) |
| computed from the current batch | **0.863** |
| recomputed per weight sample (**the fix**) | **0.800** |

**No stored statistic can repair it.** We tried the two natural repairs and both fail, and *why* they fail is the point:

- Pinning BatchNorm to its pretrained ImageNet statistics: **0.500** (no recovery).
- Re-estimating the running statistics after training, under sampled weights: **0.523** (no recovery).

Recalibration estimates 𝔼_w[activation] — the statistics *marginalised over the posterior*. But each Monte Carlo pass draws a specific **w**ₜ whose activations have their own mean and variance, and normalising that sample by the mixture's statistics is simply the wrong normaliser. **BatchNorm needs stats(w**ₜ**) — a function of the weight sample — and a single stored vector cannot be that, for any value of it.** This is structural, not a tuning problem. Conditioning the statistics on each weight draw (freeze the sample, recalibrate for it, then evaluate) recovers **0.800**, closing 82% of the gap, on every seed. It costs one calibration pass per Monte Carlo sample.

**The decomposition.** Against the deterministic baseline (0.920): the apparent penalty of −0.42 is **−0.30 inference artifact (≈71%) + −0.12 real (≈29%)**. Bayesianizing a convolutional backbone *does* cost something on this task. The catastrophic collapse we reported does not.

**Why this is decisive for the paper.** The effect requires a stochastic backbone. Our partial-Bayesian model — a Bayesian head over a *deterministic* ResNet-50 — is immune by construction. Our fully Bayesian model is not. **This accounts for the bulk of the performance ordering in our Table 2**, across every prior setting and both CLAHE arms. Our stated explanation at the time ("may need more epochs") was wrong: no training budget repairs an invalid inference path.

**On the specific items requested:**

- *Convergence diagnostics / training curves:* added — and they are part of the lesson. The fully Bayesian model's training curves look **healthy**, which is exactly why the defect went undetected for so long. A reader should not trust a training curve to reveal this class of bug.
- *Longer training schedules:* not the issue, and we say so with evidence rather than assertion. We also disclose a related defect the reviewer did not see: our claim of an "identical training budget" was **false** — a plateau stop and a divergence stop meant modes trained for different lengths, and the divergence guard preferentially terminated the very model we were trying to rehabilitate.
- *Prior-σ sensitivity:* the sweep we had built **could not have worked** (see R1-8: eight priors, one posterior). It is rebuilt and now varies the posterior initialisation, which is the quantity that enters the forward pass.
- *KL annealing:* not implemented. Once the posterior initialisation is corrected, the KL weight has **no measurable effect on the posterior scale** (σ is invariant across `kl_portion` ∈ [1e-4, 0.1]), because the prior and posterior scales now coincide at initialisation and the KL gradient on σ is ≈ 0. We therefore do not believe annealing addresses the failure the reviewer was probing. `[[PENDING: confirm against the corrected grid. The KL still anchors the posterior MEAN to the pretrained weights — a real regulariser whose effect on clean accuracy we have not yet measured, and we should not claim λ is inert until we have.]]`
- *Intermediate architectures:* **this request we have not met, and we want to be plain about it.** The reviewer asked for **depth-ordered** intermediates (final block, final two blocks, head plus penultimate). Our modes vary coverage by **layer type**, not by depth. Worse — and we disclose this ourselves — **by parameter count our "five-level ladder" is really two rungs**: mode 1 has ~4,000 probabilistic parameters while modes 2, 3, and 4 all have ~23 million, differing from each other by less than 1%. There is a 4,000× gap between the first rung and the second, and then three rungs stacked on top of one another. **The design therefore cannot answer "how much Bayesian coverage is needed", and we no longer claim that it can.**

  We have chosen not to add depth-ordered variants for this revision, for a reason we state rather than hide: **it is no longer this paper's question.** The finding is now about *inference* under a stochastic backbone, and for that the decisive contrast is stochastic-backbone versus deterministic-backbone — which the layer-type axis captures exactly, and cleanly (mode 1 immune; modes 2/3/4 affected, and affected identically, which is itself evidence that *coverage magnitude* is not the operative variable). A depth-ordered ladder would be the right design for the *original* question, and we name it as the natural next study.

**What we cannot yet tell the reviewer.** With inference corrected, the comparison between Bayesian integration levels must be re-run from scratch. **We do not know which model will win, and we decline to guess.** `[[PENDING: report the re-run, whatever it says.]]`

---

### R2-4. Table 2 reports single values; no standard errors, confidence intervals, bootstrap intervals, or repeated random seeds

**Comment.** *…The authors should repeat model training across multiple random seeds and report mean and standard deviation. They should also provide bootstrap confidence intervals for accuracy, F1, AUC, sensitivity, and specificity. Ideally, they should report paired bootstrap intervals for differences between models.*

**Response.** All three requests are now implemented. **An earlier draft of this letter argued that the bootstrap could substitute for seed replication. That argument was wrong, and we withdraw it rather than let it stand.**

**Why it was wrong.** The two procedures estimate different variance components, and they are orthogonal. A paired bootstrap's estimand is Δ(θ̂₀, θ̂₁) — the gap between **two specific trained checkpoints**, over the patient population. But every claim in this paper is about a **mode**, i.e. a training *procedure*, whose estimand is 𝔼_seed[Δ] with variance Var_test + Var_train. **The bootstrap estimates Var_test only.** No amount of resampling the test set reveals training variance. With a seed SD comparable to our test standard error (published seed SDs for chest-radiograph ResNets are ~0.5–1.5 percentage points), nominal 95% intervals would have roughly 83% coverage. We would have been reporting intervals that were too narrow, and defending it with an argument that does not hold.

**And the audit makes it worse.** Our conclusion is now a **negative result about the fully Bayesian model** — that its apparent penalty is largely artifactual. A negative result cannot rest on a single training run. Seed replication is not a nicety here; it is load-bearing.

**Implemented:**

- **Multi-seed replication:** 3 seeds, reported as mean ± SD.
- **Bootstrap CIs:** 2,000-resample percentile 95% intervals on accuracy, F1, AUROC, AUPRC, sensitivity, specificity, and the calibration metrics.
- **Paired bootstrap intervals with p-values** on every between-model difference — the reviewer's "ideally" request, and the right instrument for whether 0.9588 vs 0.9442 on 624 shared images is real.

We also disclose a selection bias the reviewer did not see, because it favoured us: the frequentist baseline was **plausibly under-tuned**, since one of its four hyperparameter-search dimensions was provably inert (R1-7) and its scoring criterion was estimated from fewer validation passes than its Bayesian competitors'. Its search is re-run over three live dimensions. `[[PENDING: report the corrected baseline. If it improves, our original headline weakens — say so.]]`

---

### R2-5. Accuracy and F1 are not sufficient for a medical imaging study

**Comment.** *The manuscript should report confusion matrices, sensitivity, specificity, ROC-AUC, PR-AUC, positive predictive value, and negative predictive value. The authors should also discuss threshold selection. A model intended for clinical decision support may require a threshold that prioritizes sensitivity or a triage workflow in which uncertain cases are escalated to clinicians.*

**Response.** Accepted in full, and this reframing improved the paper's connection to the section's remit.

All requested metrics are reported, with bootstrap confidence intervals, for every model: **confusion matrix, sensitivity, specificity, PPV, NPV, ROC-AUC, and PR-AUC**. PR-AUC is reported alongside ROC-AUC because the test set is imbalanced (390 pneumonia / 234 normal), where ROC-AUC alone is optimistic.

On threshold selection and triage, we have added a Discussion subsection. Pneumonia screening is not symmetric: a false negative discharges a patient with a treatable infection; a false positive costs a review. We therefore **report operating characteristics across thresholds** rather than a single 0.5-threshold number — and we note that the submitted manuscript promised this while the code in fact hardcoded 0.5, which is now fixed.

The reviewer's triage suggestion is precisely where a Bayesian model earns its cost. Because the Bayesian variants decompose predictive uncertainty into aleatoric and **epistemic** components, the epistemic (BALD) score gives a principled escalation criterion that a deterministic softmax confidence cannot: cases on which the *model itself* is uncertain — as opposed to cases that are intrinsically ambiguous — can be routed to a clinician. `[[PENDING: report the deferral analysis — accuracy on retained cases as a function of the fraction escalated. Mode 0 must use max-probability confidence, not BALD, which is identically zero for it.]]`

**One gap we name ourselves, because it is the strongest challenge to our clinical argument and neither reviewer raised it.** We have **no cheap-uncertainty baseline.** The standard near-free competitors — **temperature scaling** (Guo et al. 2017, which we now cite), MC dropout, and deep ensembles — are absent. Temperature scaling costs a single scalar fit and essentially zero compute. **If a temperature-scaled deterministic ResNet-50 matches our partial-Bayesian model's calibration — entirely possible on a binary task at ~95% accuracy — then partial Bayesianization buys nothing on calibration and the clinical argument for it collapses.** We are adding temperature scaling as a baseline column. `[[PENDING: report it, including if it wins.]]`

---

### R2-6. One dataset and a binary task; the conclusion is too broad

**Comment.** *The conclusion states that partial-Bayesian models provide an effective approach for biomedical image classification more broadly. This claim is too broad for the evidence provided. Yu and Wang (2025) considers multiclass classification.*

**Response.** Accepted. The claim is struck — and so, now, is the claim it was generalising from.

The revised Abstract, Introduction, and Conclusion scope the contribution to what the evidence supports. We make no claim about biomedical image classification in general. "Systematic" now refers to the Bayesian-coverage axis, not to imaging domains.

We add a limitation neither reviewer raised, which sharpens the reviewer's point: **Kermany is paediatric (ages 1–5), single-centre (Guangzhou), and its official 624-image test split is small with documented label-quality issues.** That is the concrete reason the claim must stay narrow, and it is now stated as such rather than implied.

Multiclass extension is named as a specific next step, with Yu & Wang (2025) cited as the natural comparison and OCT2017 identified as the concrete candidate (same source repository, so the pipeline transfers immediately).

---

### R2-7. Cite last-layer Laplace approximation

**Comment.** *Last-layer Bayesian neural network approach has been proposed. Please reference last-layer Laplace Approximation (Kristiadi, Hein, and Hennig 2020; Daxberger et al. 2021).*

**Response.** Both are now cited and positioned in Related Work. We should have engaged this literature from the start.

The connection is closer than a citation: our mode 1 (Bayesian classifier head over a deterministic backbone) is the **variational analogue of last-layer Laplace**, and Kristiadi et al.'s central result — that being Bayesian about *just the last layer* suffices to fix a ReLU network's overconfidence — is a theoretical result in support of the partial-Bayesian position.

**The audit gives this a sharper reading, and we now make it.** Kristiadi et al. show last-layer Bayesianization is *sufficient*. We can now explain why, in the empirical literature, it also so often appears to *dominate*: **a last-layer model leaves the backbone deterministic and is therefore immune, by construction, to the BatchNorm inference artifact that penalises every deeper alternative.** Part of last-layer Bayesianization's empirical advantage in published comparisons may be an artifact of how its competitors are evaluated. That is a claim about the literature, and we state it carefully — but it is the natural consequence of our finding, and it is testable.

Our contribution remains distinct from that line of work: Laplace approaches are **post-hoc** approximations around a MAP estimate at a fixed level, whereas we train variational posteriors at several coverage levels under a common budget. A head-to-head of variational last-layer against post-hoc last-layer Laplace on the same backbone is a natural, cheap follow-up, and we name it.

---

# Reviewer 2 — Minor

### R2-m1. The Introduction contains extensive textbook-level material on Bayes' theorem

**Response.** Agreed and cut. The exposition of Bayes' theorem and general Bayesian modelling (original Equations 1–2 and surrounding prose) is reduced to a short paragraph with citations to standard references. We have also cut the speculative "Future directions: Plaquenil toxicity" material — roughly a page devoted to a project not undertaken here — down to a brief mention in Future Work. The recovered space goes to the Related Work positioning (R1-1, R2-7), the new §Methods subsection on inference under a stochastic backbone (R2-3), the calibration and clinical results (R2-2, R2-5), and a substantive Limitations section. The Introduction now moves directly to the research gap.

### R2-m2. Typos and grammar

**Response.** Full language pass. Specifically corrected: Figure 2(b) "Imaged processed by CLAHE" → "Image processed by CLAHE"; Figure 3 caption "integreted" → "integrated"; the Conclusion's "interoperability" → "**interpretability**" (a substantive error, not merely typographical); the keyword list "medical M image classification" → "medical image classification"; "publically" → "publicly"; "full-bayesian" → "fully Bayesian"; "out-performs" → "outperforms"; and the Abstract's "classification improve performance" → "classification to improve performance".

---

## What we have NOT done — collected in one place

We would rather the editor and reviewers find these here than discover them later.

| Not done | Why | Reviewer pt |
|---|---|---|
| **Second dataset / second architecture** | A second dataset would have replicated an invalid comparison, not tested it. The mechanism we report follows from BatchNorm's definition and is architecture-general. Named as the top next step. | R1-3, R2-6 |
| **Depth-ordered intermediate architectures** | Explicitly requested (R2-3) and **not delivered**. Our ladder varies coverage by layer type, and by parameter count is really two rungs (~4k vs ~23M). It is the right design for the paper's *original* question, which is no longer the paper's question. Stated as a limitation, not defended as equivalent. | R2-3 |
| **A valid GroupNorm control** | We ran one; it is **confounded and we do not report it as evidence.** Swapping BatchNorm → GroupNorm in a BatchNorm-pretrained ResNet-50 costs 0.225 on the *deterministic* model alone, so the GroupNorm baseline never reaches parity and the control cannot separate "GroupNorm can't compensate" from "the GroupNorm backbone was already weak." A valid version needs GroupNorm trained to parity first. Stated as a limitation. | — |
| **Repeated test-set partitions** | We use the official test split for comparability with the published literature, and quantify test uncertainty by bootstrap. Will run if required. | R2-1 |
| **MC sampling error propagated into the CIs** | The bootstrap conditions on the realised T = 50 predictions. Negligible for accuracy; not for ECE / NLL / BALD. Stated as a limitation. | R2-2 |
| **KL annealing** | Not implemented; we argue it does not address the failure the reviewer was probing, but that argument is `[[PENDING]]` confirmation against the corrected grid. | R2-3 |

---

## Summary of changes

| Change | Driven by |
|---|---|
| ⭐ **Headline withdrawn.** Contribution restructured around the BatchNorm inference artifact and its ~71/29 decomposition | R2-3 (audit) |
| ⭐ **Corrected inference:** per-sample BatchNorm statistics in `mc_predict` **and** `validate` (the latter is what BO and checkpoint selection score on) | R2-1, R2-3 |
| **Posterior scale initialised explicitly**, per layer, independently of the prior — the prior sweep was previously a no-op | R1-8, R2-3 |
| **KL corrected** to a full-network mean (was a single-layer unnormalised sum, ~4000× oversized); vacuous deterministic KL branch deleted | R1-7 |
| **Hyperparameter search fixed:** one search seed for all modes; seeded splits; candidates scored on a **held-out third fold** not used for early stopping; λ dropped for mode 0 (provably inert); baseline re-searched | R1-7, R2-1, R2-4 |
| **Hyperparameters matched across modes** (one search, then a per-mode λ sweep) — per-mode search made the manuscript's "all other components held constant" claim false | R1-3, R2-3, R2-4 |
| **Multi-seed replication (3 seeds)** — reversing our earlier proposal to defer it, and withdrawing the bootstrap-substitution argument | R2-4 |
| Two-image UQ demo → **full-test-set** calibration + uncertainty decomposition, with ECE binning, MC-error, and BALD caveats | R2-2 |
| Bootstrap + paired-bootstrap on every comparative claim; primary endpoint pre-specified, rest labelled exploratory | R1-4/5/6/10, R2-4 |
| Full clinical metric suite; operating characteristics across thresholds (was hardcoded 0.5); triage/deferral analysis | R2-5 |
| **Temperature-scaling baseline added** — the cheap-UQ competitor whose absence was the biggest hole in the clinical argument | R2-5 (self) |
| RandomPerspective removed; all augmentations given radiographic justification | R1-9 |
| Claims rescoped; CLAHE conclusion (c) struck (it contradicted our own Table 2); Kermany's paediatric/single-centre scope stated | R1-2, R1-3, R2-6 |
| Related Work added: Prabhudesai, last-layer Laplace, Yu & Wang — with last-layer's *immunity* to the artifact as a new reading | R1-1, R2-7 |
| Bayes' theorem exposition and Plaquenil section cut | R2-m1 |
| Code released **with regression tests asserting against each defect found**; typos, captions, funding fixed | R1-11, R1-12, R2-m2 |
| **Corrected:** conv weight sd 0.001591 → ≈0.031; the prior "consistent with observed weight distributions" sentence withdrawn as false | R1-8 |
