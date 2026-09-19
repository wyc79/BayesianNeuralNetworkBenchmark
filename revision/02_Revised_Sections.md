# Revised Manuscript Sections — Manuscript 1876601

> # ⛔ THE THESIS OF THIS DRAFT IS RETRACTED — do not draft from it without reading this
>
> **This banner is itself one generation stale, and the draft below is built on a mechanism that has since
> been disproved.** It nominates **prior misspecification** — and this banner previously nominated
> **posterior initialisation** — as the paper's invariant contribution. **Both are wrong as the headline
> mechanism.**
>
> **The measured cause of the fully Bayesian collapse is BatchNorm.** Its running statistics are a
> *function of the weights*; a Bayesian conv layer resamples its weights every forward pass, so under a
> weight posterior no stored value is correct. Training hides this entirely; `eval()` collapses the model
> into a confident single-class predictor. Measured (mode 3, 3 seeds, **same weights**, only the BN path
> changed): **0.500** stored / **0.863** batch / **0.800** per-sample. Decomposition: **~71% artifact,
> ~29% real.**
>
> **Sections that must be REWRITTEN, not edited** (they argue the retracted thesis):
> - **Abstract** — frames the failure as "optimisation or prior misspecification".
> - **Introduction, contribution 2** — "a diagnosis of prior misspecification as a substantial cause".
> - **§3.4 Prior specification** — the "KL pulls 23M weights toward the origin" story; also cites the conv
>   weight sd as **0.0016**, which is wrong by ~20× (real: ≈0.031).
> - **§5.2** — the heading itself: "Prior misspecification, not Bayesian inference, explains the fully
>   Bayesian failure."
> - **§6 Conclusion guidance** — "state the prior-misspecification finding, which holds regardless of which
>   model wins." It does not hold. The BatchNorm artifact is the invariant finding.
>
> **Sections that need factual corrections:**
> - **§3.5** — "This is a scaled evidence lower bound." Not as submitted (`last_layer_only=True`, an
>   unnormalised single-layer sum). **It is true of the code now**, after the fix.
> - **§3.6** — "out-of-fold F1 across a k-fold cross-validated split." False: repeated random 90/10
>   subsampling (Monte Carlo CV).
> - **§3.7** — omits the per-sample BatchNorm procedure, which is now the paper's central method.
> - **§5.4 Limitations** — still carries the bootstrap-instead-of-seeds defence (**withdrawn as unsound**;
>   multi-seed is now committed) and omits the GroupNorm limitation.
> - **§3.3 "five-level ladder"** — really two rungs by parameter count (~4k vs ~23M ± <1%). **Author
>   decision: depth-ordered variants will NOT be added**; this is handled as a stated limitation.
>
> **Sections that STAND as written:** Related Work, §3.1 validation-set rebuild, §3.2 augmentations,
> §4.6 CLAHE withdrawal, and the "no comparative claim unless the interval excludes zero" standard.
>
> **Current sources of truth:** `05_FINDINGS_REGISTER.md` (canonical findings),
> `01_Response_to_Reviewers.md` (the response), `06_Paper_Change_Map.md` (where to change what).

---

## Proposed title

Retain the current title — it survives rescoping, because "balancing accuracy and uncertainty" is exactly what the five-level ladder measures:

> **Partial Bayesian Approach for Chest X-Ray Image Classification: Balancing Accuracy and Uncertainty**

If the results invert (i.e. a correctly specified fully Bayesian model becomes competitive), switch to:

> **How Much Bayesian Is Enough? Bayesian Integration Depth, Calibration, and the Cost of a Misspecified Prior in Chest X-Ray Classification**

---

## Abstract (rewritten)

**Objective.** Bayesian neural networks promise calibrated uncertainty for medical image classification, but making an entire network Bayesian is expensive and, in practice, often performs poorly. It is not established how much of a network must be Bayesian to obtain the benefit, and reports that fully Bayesian models underperform are difficult to interpret because they may reflect optimisation or prior misspecification rather than a property of Bayesian inference. We therefore ask a controlled question: holding architecture, data, and training budget fixed, how do predictive performance, calibration, and computational cost vary as a function of the *degree* of Bayesian integration?

**Materials and Methods.** We construct five variants of a ResNet-50 differing only in how much of the network is Bayesian: (0) fully deterministic; (1) Bayesian classifier head; (2) Bayesian convolutional layers; (3) Bayesian convolutional and linear layers; (4) fully Bayesian, including normalisation layers. All variants share initialisation from ImageNet, a weighted sampler for class imbalance, cross-validated Bayesian hyperparameter optimisation, and an identical training budget, and each is trained with and without CLAHE preprocessing. Variational posteriors use an empirically grounded **pretrained prior** — the prior mean of each layer is its pretrained weight and the prior scale is set per layer to the empirical standard deviation of those weights — and we report a sensitivity analysis over the prior scale. Models are evaluated on the full 624-image test set with 50 stochastic forward passes per image. We report accuracy, F1, ROC-AUC, PR-AUC, sensitivity, specificity, PPV, and NPV; calibration (expected calibration error, Brier score, negative log-likelihood, reliability diagrams); and a decomposition of predictive uncertainty into aleatoric and epistemic components, stratified by correct and incorrect predictions. All metrics carry 2,000-resample bootstrap 95% confidence intervals, and all between-model comparisons carry paired bootstrap intervals.

**Results.** `[[Report the ladder: performance, calibration, and cost as a function of Bayesian depth, with intervals. State explicitly which pairwise differences are, and are not, distinguishable from zero.]]` The prior sensitivity analysis shows that `[[report]]`: with the zero-centred, fixed-scale prior used in prior work — approximately sixty times wider than the empirical weight scale — the fully Bayesian model diverges, whereas under a pretrained prior `[[report]]`.

**Discussion.** `[[Frame around whichever finding holds. The invariant contribution: the apparent failure of fully Bayesian networks in transfer-learning settings is substantially an artefact of prior misspecification, and the accuracy–calibration–cost trade-off across Bayesian depth is measurable rather than assumed.]]` Because the Bayesian variants separate epistemic from aleatoric uncertainty, they support an uncertainty-gated triage workflow in which cases the model is uncertain about are escalated to a clinician — a capability a deterministic network cannot provide.

**Conclusion.** `[[Scope strictly to the evidence: a single binary chest-radiograph task with one backbone. No claim about biomedical image classification in general.]]`

**Keywords:** Bayesian neural network, uncertainty quantification, calibration, medical image classification, chest radiography, variational inference

> **Fix from the old abstract:** keywords read "Bayesian Neural Network, medical M image classification" — the stray "M" and the missing UQ/calibration terms both removed.

---

## 1. Introduction (rewritten — replaces the textbook Bayes exposition)

> **What changed and why.** R2-m1 asked us to cut the textbook material and refocus on the gap. The original Introduction spent roughly a page deriving Bayes' theorem (Eqs. 1–2) before reaching its own research question. That derivation is removed; readers of this journal do not need it. The section below moves to the gap in four paragraphs.

Deep neural networks are now routinely proposed for medical image classification, but a deterministic network reports a softmax score, not a belief. Such scores are known to be poorly calibrated and confidently wrong on inputs unlike the training data [Guo et al. 2017] — a failure mode that matters more in clinical decision support than in most applications, because a confidently wrong classifier is worse than an abstaining one. Bayesian neural networks address this directly: by placing distributions over weights and marginalising over them, they yield a predictive distribution rather than a point estimate, and that distribution can be decomposed into uncertainty intrinsic to the input (aleatoric) and uncertainty arising from the model's own ignorance (epistemic) [Blundell et al. 2015; Jospin et al. 2022].

The obstacle is cost. Making every weight of a modern backbone probabilistic doubles the parameter count, requires sampling at inference, and — as we show here — is fragile to specification choices that a deterministic network is indifferent to. This has motivated **partially Bayesian** networks, in which only part of the network is made probabilistic. The theoretical case is encouraging: Kristiadi et al. (2020) prove that being Bayesian about *only the last layer* is sufficient to mitigate the asymptotic overconfidence of a ReLU network, and last-layer Laplace approximations exploit this to deliver calibrated uncertainty at almost no cost [Daxberger et al. 2021]. In medical imaging specifically, Prabhudesai et al. (2023) show that a partially Bayesian U-Net can approximate a fully Bayesian model's uncertainty in brain-tumour segmentation at a fraction of the compute, using a sensitivity analysis to choose *which single layer* to Bayesianize.

What none of this literature establishes is **how much** Bayesian coverage is needed, or what is given up at each level. The existing comparisons are between endpoints — a deterministic network and a fully Bayesian one [Shridhar et al. 2019] — or they fix a level *a priori* (the last layer) and optimise within it. The intermediate range is unmapped, and the frequent report that fully Bayesian models simply perform worse is difficult to interpret, because it is confounded with training budget and with prior specification. If a fully Bayesian model fails, we do not currently know whether we have learned something about Bayesian inference or something about the experimenter's choice of prior.

This paper closes that gap on a controlled task. We construct five variants of a single ResNet-50 backbone that differ **only** in how much of the network is Bayesian, hold data, initialisation, hyperparameter-selection procedure, and training budget fixed across them, and measure performance, calibration, uncertainty quality, and cost at each level. We further show that the prior specification — which is typically reported in a single sentence, if at all — accounts for a large part of the apparent failure of fully Bayesian models in transfer-learning settings, and we replace the conventional zero-centred prior with one grounded in the pretrained weights. Our claims are scoped to this task and this backbone; we do not claim generality across imaging domains, and we identify multi-dataset and multiclass validation as the necessary next step.

**Contributions.**
1. A controlled comparison across five levels of Bayesian integration under a matched budget, reporting accuracy, calibration, uncertainty decomposition, clinical operating characteristics, and cost — with bootstrap and paired-bootstrap inference on every comparison.
2. A diagnosis of prior misspecification as a substantial cause of fully Bayesian failure under transfer learning, with a corrected pretrained prior and a sensitivity analysis quantifying the effect.
3. An uncertainty-gated triage analysis showing what the epistemic component buys in a clinical workflow, which a deterministic network cannot provide.
4. Full public release of code, hyperparameter search results, and cached predictions.

---

## 2. Related Work (NEW — this section did not exist)

> **Why it's new.** R1-1 and R2-7 both reduce to the same failure: the original manuscript did not situate itself. This section does. It is the single most important addition for the novelty objection.

**Partially Bayesian networks.** The closest work is Prabhudesai et al. (2023), who also argue that Bayesianizing part of a network captures much of the benefit at a fraction of the cost. The resemblance is at the level of the slogan; the questions differ. Their task is brain-tumour **segmentation** with a 7.8M-parameter U-Net on multimodal MRI. Their contribution is a gradient-based sensitivity index that **selects which single layer** to Bayesianize, and their criterion of success is the **fidelity of the resulting uncertainty to that of a fully Bayesian model**, measured by a normalised KL divergence on the posterior push-forward. They do not claim that a partial model achieves superior predictive accuracy; accuracy is not their objective. Notably, they conclude that last-layer-only Bayesianization "does not necessarily offer the best uncertainty representation" — a finding about UQ fidelity in segmentation, which is compatible with, and orthogonal to, what we report about accuracy and calibration in classification.

Our question is the complementary one. Where Prabhudesai et al. ask *which layer*, we ask *how much* — treating Bayesian coverage as an ordered variable and measuring the accuracy–calibration–cost trade-off along it. Where their objective is approximation of a full BNN, ours is the trade-off itself, which requires that the fully Bayesian endpoint be a *fair* baseline rather than a strawman. That requirement is what led us to the prior-specification analysis in §3.4, and it is the respect in which our study differs most substantively from theirs: they treat the full BNN as the target to be approximated; we treat it as a competitor to be trained properly.

**Last-layer Bayesian methods.** Kristiadi, Hein and Hennig (2020) establish that a ReLU network's asymptotic overconfidence is fixed by being Bayesian about the last layer alone, and Daxberger et al. (2021) turn this into a practical post-hoc tool via the Laplace approximation. This is a theoretical warrant for the partial-Bayesian thesis, and our mode 1 — a variational Bayesian classifier head over a deterministic backbone — is the variational analogue of their construction. We differ in two respects. First, the Laplace line of work is **post-hoc**: it approximates a posterior around an already-trained MAP estimate, whereas we train variational posteriors from the start, so the backbone is optimised in the presence of the weight distribution rather than after it. Second, and centrally, they fix the level of coverage *a priori* at the last layer; we vary it across five levels and measure what the choice costs. A head-to-head comparison of variational last-layer against post-hoc last-layer Laplace on an identical backbone is a natural follow-up and we do not attempt it here.

**Bayesian versus deterministic comparisons.** Prior comparative studies [Shridhar et al. 2018, 2019] evaluate a fully Bayesian convolutional network against a deterministic one on natural-image benchmarks and report broadly comparable accuracy, with the Bayesian model requiring longer training. These studies compare *endpoints* and report *accuracy*; they do not vary coverage, do not evaluate calibration, and do not interrogate the prior. Yu and Wang (2025) compare Bayesian neural networks against classical machine learning for multiclass COVID-19 image classification and provide the uncertainty-evaluation protocol — expected calibration error, Brier score, negative log-likelihood, reliability diagrams, and stratification of uncertainty by prediction correctness — that we adopt. Their setting is multiclass; ours is binary, and extending the depth ladder to a multiclass task is the most immediate extension of this work.

**Preprocessing.** CLAHE is standard for radiographic contrast enhancement and has been reported to improve deterministic classifier performance [Umri et al. 2020; Omarova et al. 2022]. Whether it interacts with Bayesian integration has not, to our knowledge, been tested, and we test it here as a factor crossed with every level of the ladder — while noting in §5 that our own earlier claim of an interaction did not survive interval estimation. `[[Confirm against results.]]`

---

## 3. Materials and Methods

### 3.1 Dataset

Chest radiographs from the Kermany pediatric pneumonia dataset [Kermany et al. 2018], comprising normal and pneumonia classes. **Change from the original submission (R2-1):** the dataset's supplied validation split contains only 16 images, and our original remedy — moving a further 16 images from training — produced a 32-image validation set on which several models attained an accuracy of exactly 1.0. A set that can be saturated cannot discriminate between models, and the reviewer was right to object.

We therefore return the original 16 held-out images to the training pool and **resample a balanced validation set of 100 images (50 per class) from the training data with a fixed seed**, identical across every model. Final splits: `[[N]]` training, 100 validation, 624 test (234 normal, 390 pneumonia). Class imbalance in training is handled with a weighted random sampler, so each batch is approximately balanced.

Critically, the validation set is used **only** for checkpoint selection (best validation loss). It plays no role in hyperparameter selection, which uses cross-validation (§3.5), and no role in model ranking, which is performed on the test set with bootstrap confidence intervals (§3.7). No conclusion in this paper rests on the validation set.

### 3.2 Preprocessing and augmentation

Images are optionally preprocessed with CLAHE (OpenCV, clip limit 3.0, 8 × 8 tiles), then resized and normalised following the torchvision ImageNet convention.

**Change from the original submission (R1-9).** Reviewer 1 correctly objected that `RandomPerspective` is not clinically realistic for radiographs. We agree — a projective warp implies a change of camera viewpoint, which has no physical analogue in a standardised posteroanterior chest radiograph, and asks the model to be invariant to a transformation it will never encounter. **It has been removed**, not merely reduced, because no magnitude of it corresponds to a real acquisition variation. We also judged our original magnitudes (affine ±30°, translation 0.25) implausibly large for a positioning protocol and have reduced them.

Every retained augmentation now has a stated radiographic justification:

| Augmentation | Setting | Physical justification |
|---|---|---|
| RandomResizedCrop | scale 0.85–1.0, ratio 0.95–1.05 | Patient–detector distance and field-of-view cropping |
| RandomAffine | ±15°, translate 0.1 | Patient rotation and off-centre positioning within protocol tolerance |
| ColorJitter | brightness 0.2, contrast 0.2 | Exposure (kVp/mAs) and detector-gain variation across machines and sites |
| GaussianBlur | σ 0.1–0.5, p = 0.25 | Focal blur and patient motion during acquisition |
| Additive Gaussian noise | σ = 0.03, p = 0.3 | Quantum mottle and detector electronic noise, pronounced at low dose |

Validation and test images are resized, centre-cropped, and normalised, but never augmented.

### 3.3 Bayesian integration levels

All five variants share the ResNet-50 backbone and ImageNet initialisation, and differ **only** in which layer types carry weight distributions. Bayesian layers use mean-field Gaussian variational posteriors (`torchbnn`), with weights sampled at each forward pass and the variational parameters updated by stochastic backpropagation [Blundell et al. 2015].

| Mode | Bayesian | Deterministic | Approx. probabilistic parameters |
|---|---|---|---|
| 0 | — (deterministic baseline) | all | 0 |
| 1 | classifier head (final FC) | Conv, BatchNorm | `[[~4k]]` |
| 2 | Conv layers | Linear, BatchNorm | `[[~23M]]` |
| 3 | Conv + Linear | BatchNorm | `[[~23M]]` |
| 4 | Conv + Linear + BatchNorm | — | `[[~23M]]` |

Modes 1–3 are the intermediate cases absent from prior endpoint-to-endpoint comparisons. `[[If depth-ordered variants (final block, final two blocks) are added per R2-3, extend this table and state so here.]]`

### 3.4 Prior specification — and why the conventional choice fails

> **This subsection is new and is the paper's most consequential methodological change (R1-8, R2-1, R2-3).**

Our original submission set the prior to `N(0, 0.1)` for every Bayesian layer. That specification is indefensible, and we set out why plainly, because the failure is instructive and we expect it is common.

The pretrained ResNet-50 weights we initialise from have an empirical standard deviation of approximately **0.0016** (convolutional layers; the linear layer is comparable) — a figure our own original manuscript reported, two sentences before setting σ = 0.1. The prior was therefore roughly **sixty times wider** than the weight scale it purported to describe, and it was **centred at zero** while the weights were initialised from ImageNet. The KL term `KL(q(w) ‖ N(0, 0.1))` consequently penalises the pretrained weights for being nonzero and pulls them toward the origin: it does not regularise the transfer-learned solution, it dismantles it.

Because the KL is summed over probabilistic parameters, the damage scales with Bayesian coverage. This predicts precisely the pattern we originally observed and misdiagnosed: mode 1 (a few thousand probabilistic parameters) was essentially unaffected, while the fully Bayesian model (≈23M) recorded validation losses of **69.4 and 87.2**. We attributed this to insufficient training epochs. That was wrong; a loss of 69 is a diverged objective, and no epoch budget repairs it.

The revision uses a **pretrained prior**:

- **Prior mean.** For each backbone layer, the prior mean is that layer's pretrained ImageNet weight. The KL term then measures deviation *from the transferred solution*, which is what a transfer-learning prior should express. The freshly initialised two-class head, having no pretrained counterpart, retains a zero-mean prior.
- **Prior scale.** The prior standard deviation is set **per layer** to the empirical standard deviation of that layer's pretrained weights, placing the prior on the scale of the quantity it describes. BatchNorm parameters take a separate, looser scale (σ = 1.0), as they are not weight-like.

We report a **sensitivity analysis** over the prior scale — per-layer empirical, He/fan-in (σ = √(2/fan_in)), and the original fixed σ = 0.1 — with all hyperparameters held fixed at values selected under a single optimisation run, so that the comparison isolates the prior. `[[Report. Expectation: σ = 0.1 accounts for most of the fully Bayesian model's original collapse.]]`

### 3.5 Loss function

> **Rewritten in response to R1-7, which asked whether the deterministic and Bayesian objectives are comparable. They are — and more straightforwardly than our original presentation implied.**

All models minimise a single objective,

$$\mathcal{L} = (1-\lambda)\,\mathrm{NLL}(y, \hat{y}) + \lambda\,\mathrm{KL}\big(q(w)\,\|\,p(w)\big)$$

where NLL is the negative log-likelihood of the true label, KL is the divergence between the variational weight posterior and the prior, and λ weights the two. This is a scaled evidence lower bound.

For the deterministic model there is no weight posterior, so the KL term is vacuous and the objective reduces to the negative log-likelihood alone. Our original manuscript instead reported a Kullback–Leibler divergence between the predicted and the one-hot target *label* distributions for the deterministic model, which invited the reviewer's reasonable question about comparability. We note for completeness that for a one-hot target this quantity is **algebraically identical to the negative log-likelihood**,

$$\mathrm{KL}(y_{\text{true}} \,\|\, y_{\text{pred}}) = \sum_c y_{\text{true},c}\big(\log y_{\text{true},c} - \log y_{\text{pred},c}\big) = -\log y_{\text{pred},y} = \mathrm{NLL},$$

(the y_true,c = 0 terms contributing nothing), so the deterministic objective collapses to `(1−λ)·NLL + λ·NLL ≡ NLL` and λ has no effect on it whatsoever. We verified this against our implementation numerically (agreement to 1e-12).

Two consequences, both of which favour the comparison's validity. First, **all models minimise the same data-fit term**, and Bayesian integration adds a weight-space regulariser that the deterministic model cannot have — so the objectives are comparable in exactly the sense the reviewer asked about. Second, **the "portion of KL loss" hyperparameter reported for the deterministic model in our original Table 1 (λ = 0.45) was a search over an inert dimension**; the deterministic model was trained with plain negative log-likelihood regardless of its value. This did not bias any result, but it should not have been reported as though it were meaningful, and we flag it here rather than leave it for a reader of our released code to discover.

### 3.6 Hyperparameter selection

Gaussian-process Bayesian optimisation (`scikit-optimize`) over optimiser, batch size, learning rate, and KL portion λ, run **once per mode**, scoring on out-of-fold F1 across a **k-fold cross-validated split of the training set** — not on the small validation set (R2-1). Selected hyperparameters are loaded programmatically from the saved optimiser results rather than transcribed by hand.

The prior scale is deliberately **excluded** from the search and held fixed, so that the prior sensitivity analysis (§3.4) isolates the prior rather than confounding it with the hyperparameters selected under each setting.

### 3.7 Evaluation and statistical inference

> **Wholly rewritten in response to R1-4/5/6/10, R2-2, R2-4, R2-5. This replaces an evaluation consisting of two accuracy numbers and a two-image uncertainty anecdote.**

**Inference.** Monte Carlo prediction with **50 stochastic forward passes over every one of the 624 test images** (a single deterministic pass for mode 0). Raw per-pass predictions are cached, so every reported number is re-derivable without retraining.

**Performance.** Accuracy, F1, ROC-AUC, and PR-AUC. PR-AUC is reported alongside ROC-AUC because the test set is imbalanced (390 pneumonia / 234 normal), where ROC-AUC alone is optimistic.

**Calibration.** Expected calibration error (15 bins), Brier score, negative log-likelihood, and reliability diagrams.

**Clinical operating characteristics.** Confusion matrix, sensitivity, specificity, PPV, and NPV, reported across thresholds rather than at 0.5 alone (R2-5).

**Uncertainty.** Predictive entropy (total), expected entropy (**aleatoric**), and mutual information / BALD (**epistemic**), plus positive-class predictive variance — each reported over **all, correct, and incorrect** predictions. The correct-versus-incorrect stratification is the analysis that actually tests the claim the paper wants to make: that the model knows when it does not know.

**Statistical inference.** Every metric carries a **2,000-resample percentile bootstrap 95% confidence interval**. Every between-model comparison carries a **paired bootstrap interval on the difference, with a p-value**, conditioning on the shared test set.

**Standard of evidence.** We state this explicitly because our original submission did not meet it: **no comparative claim is made in this paper unless its paired bootstrap interval excludes zero.** Where models are not distinguishable, we report that they are not distinguishable.

### 3.8 Explainability

Integrated gradients (`captum`), as before. `[[Retain the IG figure, but the caption's causal claim must be softened: the original text argued that IG attributions "are consistent with" the accuracy ranking, which is a post-hoc narrative over an untested difference. Report the attributions; do not use them as evidence for the ranking.]]`

---

## 4. Results (scaffold — placeholders keyed to pipeline artifacts)

> Each subsection below names the artifact that fills it, so numbers drop in without restructuring.

### 4.1 Performance across Bayesian integration levels
*Source: `test_res_uq.txt` → `metrics`, `ci`*

**Table 2 (replaces the old Table 2).** For each of the 10 configurations (5 modes × CLAHE), report with bootstrap 95% CIs: accuracy, F1, ROC-AUC, PR-AUC, sensitivity, specificity, PPV, NPV, training time, and probabilistic parameter count.

**Table 3 (new).** Paired bootstrap differences versus the mode-0 baseline: point difference, 95% CI, p-value, for accuracy / F1 / AUROC. `[[This table is the direct answer to R1-5 and R2-4 and is where the honest verdict on 0.9588-vs-0.9442 gets recorded.]]`

`[[Narrate the ladder. State plainly which pairwise differences are, and are not, distinguishable from zero. If the original headline difference is not significant, say so in the first paragraph rather than burying it.]]`

### 4.2 Calibration
*Source: `test_res_uq.txt` → ECE / Brier / NLL; `reliability` bins*

**Table 4 (new).** ECE, Brier, NLL with CIs per configuration.
**Figure (new).** Reliability diagrams across the ladder.

`[[The key question: does calibration improve monotonically with Bayesian coverage even where accuracy does not? If so, this is the paper's cleanest result and should be foregrounded — it is the accuracy/calibration dissociation that justifies partial Bayesianization on grounds other than accuracy.]]`

### 4.3 The prior sensitivity analysis
*Source: `test_res_uq_pretrained_{empirical,fan_in,0.1}.txt`; `history_*.json`*

**Table 5 (new).** Performance and calibration for each mode under each prior scale.
**Figure (new).** Training/validation curves, mode 4, under σ = 0.1 versus the empirical prior — showing divergence versus convergence.

`[[This is the section that answers R2-3 and rehabilitates the fully Bayesian baseline. If mode 4 recovers under the corrected prior, this becomes a central result of the paper and the framing shifts accordingly.]]`

### 4.4 Uncertainty decomposition and correct-versus-incorrect stratification
*Source: `test_res_uq.txt` → `uncertainty` (all / correct / incorrect)*

**Table 6 (replaces the deleted two-image Table 3).** Predictive entropy, aleatoric, epistemic (BALD) — mean over all / correct / incorrect predictions, per configuration.

`[[The claim to test: is epistemic uncertainty reliably higher on misclassified cases? That separation is the entire practical argument for a Bayesian model here. If it is absent, say so.]]`

### 4.5 Uncertainty-gated triage
*Source: derived from cached `preds_*.npz`*

**Figure (new).** Accuracy on retained cases as a function of the fraction of highest-epistemic-uncertainty cases escalated to a clinician (a risk–coverage / deferral curve), per mode.

`[[This is the analysis that makes this a Medicine and Public Health paper rather than a methods note, and it directly answers R2-5's triage suggestion. If the Bayesian modes show a steeper deferral curve than mode 0's softmax-confidence baseline, that is the operational payoff of Bayesianization and should be stated as such.]]`

### 4.6 CLAHE
*Source: paired bootstrap, CLAHE vs original, within each mode*

`[[Report the CLAHE effect per mode with paired intervals. Our expectation is that the original asymmetry — CLAHE helping mode 0 and hurting mode 1 — will not survive interval estimation. If it does not, say so and withdraw the mechanistic story; do not narrate an effect we cannot establish. This is also where the old Conclusion (c) gets corrected.]]`

### 4.7 Explainability
Integrated-gradients attributions across the ladder. Report; do not use as evidence for the performance ranking.

---

## 5. Discussion

### 5.1 What the Bayesian-depth axis buys
`[[Frame on the results. The invariant point: coverage, accuracy, and calibration do not move together, and the level of Bayesian integration is a design parameter with a measurable cost curve rather than a binary choice.]]`

### 5.2 Prior misspecification, not Bayesian inference, explains the fully Bayesian failure
This is the finding we would most want other practitioners to take away, and it is a self-correction. Reports that fully Bayesian networks underperform in transfer-learning settings should be read with the prior specification in view. A zero-centred prior at a scale unrelated to the pretrained weights imposes a penalty proportional to the number of probabilistic parameters and pulling directly against the transferred solution — so it will disproportionately damage precisely the fully Bayesian configuration, producing an artefact that looks exactly like "full Bayesianization does not work." We made this error ourselves, in the submitted version of this paper, and it inverted `[[or: substantially distorted]]` our conclusion. `[[Report the magnitude of the correction.]]`

### 5.3 Clinical implications: thresholds and triage
Pneumonia screening is not symmetric: a false negative discharges a patient with a treatable infection, while a false positive costs a review. A single 0.5-threshold accuracy figure is therefore the wrong summary, and we report operating characteristics instead. The more substantive point is that Bayesian variants make an *abstention* policy possible. Because predictive uncertainty decomposes into aleatoric and epistemic components, the epistemic term identifies cases on which the **model** is uncertain — as distinct from cases that are intrinsically ambiguous — and provides a principled escalation criterion that a deterministic softmax score cannot supply. `[[Tie to the deferral curve in §4.5.]]`

### 5.4 Limitations

We state these plainly, and in order of severity.

**Single training run per configuration.** We report bootstrap confidence intervals over the test set, but we do **not** report variability across random seeds. These quantify different things: the bootstrap estimates how much a measured difference would change on a different sample of patients — the quantity that governs whether our findings generalise to new cases — while seed replication would estimate how much the fitted model itself would change on a re-run. We have therefore restricted every comparative claim in this paper to those whose paired bootstrap interval excludes zero, so that no conclusion depends on the precise ordering of models that are statistically indistinguishable. We nonetheless regard multi-seed replication as the stronger design and as the first thing a follow-up should do. Readers should treat our point estimates as single draws from a training distribution whose spread we have not measured.

**One dataset, one architecture, one binary task.** All results are from the Kermany pediatric chest-radiograph dataset with a ResNet-50 backbone. We make no claim about biomedical image classification in general; the claim is about the Bayesian-depth axis on this task. Whether the ordering we observe survives a change of institution (e.g. RSNA Pneumonia, adult patients, different scanners), of modality, of architecture, or of task cardinality is untested. Multiclass extension — e.g. to OCT2017, which is drawn from the same source repository and would transfer with minimal pipeline change — is the most immediate next step and would connect directly to Yu and Wang (2025).

**Layer-type rather than depth-ordered coverage.** Our ladder varies Bayesian coverage by layer type. A complementary decomposition — Bayesianizing progressively deeper contiguous blocks from the output backward — would answer a different and equally reasonable question about *where* in the network probabilistic treatment pays off. `[[Delete this paragraph if the depth-ordered variants are added per R2-3.]]`

**Mean-field variational inference.** All Bayesian variants use mean-field Gaussian posteriors, which cannot represent correlations between weights and are known to underestimate posterior variance. Richer posteriors, or post-hoc alternatives such as last-layer Laplace [Daxberger et al. 2021], may change the calibration results quantitatively.

### 5.5 Future work
Multi-seed replication; external validation on an independent cohort (RSNA Pneumonia); multiclass extension (OCT2017); depth-ordered coverage variants; and a head-to-head comparison of variational last-layer against post-hoc last-layer Laplace on an identical backbone.

`[[The Plaquenil-toxicity material — approximately a page of the original manuscript — is cut to at most a two-sentence mention here, if retained at all. It describes a project not undertaken in this paper, and R2-m1's objection to unfocused material applies to it at least as much as to the Bayes' theorem exposition.]]`

---

## 6. Conclusion (rewritten)

`[[Write to the results. Constraints, regardless of outcome:]]`

- **Strike** the original claim that a partial-Bayesian model "can improve the model's performance and interoperability" — both because the generalising scope is unsupported (R1-3, R2-6) and because "interoperability" is a typo for **interpretability**.
- **Strike** original Conclusion (c) — "image preprocessing techniques such as CLAHE can benefit both Bayesian and non-Bayesian models" — which contradicts the paper's own Table 2, where CLAHE degraded the partial-Bayesian model. Replace with whatever the interval analysis in §4.6 supports.
- **Do not** restate "partial beats both" unless the paired bootstrap intervals support it under the corrected prior.
- **Do** state the prior-misspecification finding, which holds regardless of which model wins and is the most transferable thing the paper has to say.
- **Scope** every sentence to a single binary chest-radiograph task with a single backbone.

---

## Front matter fixes

| Item | Action |
|---|---|
| Funding | **Reconcile the contradiction (R1-11).** The manuscript currently states both "this research did not receive any external funding" and that "financial support was received." This contradiction is not visible in the preprint PDF supplied (which carries only an Acknowledgments section), so it lives in the Frontiers-formatted submission and must be fixed **there**. Only one statement can be true; state it. |
| Code availability | **Add a statement.** "All code, hyperparameter search results, and cached test predictions are available at https://github.com/wyc79/BayesianNeuralNetworkBenchmark." (R1-12) |
| Figure 1(b) caption | "Imaged processed by CLAHE" → "**Image** processed by CLAHE" (R2-m2) |
| Figure 3 caption | "integreted" → "**integrated**" (R1-11) |
| Keywords | "Bayesian Neural Network, medical M image classification" → "Bayesian neural network, uncertainty quantification, calibration, medical image classification, chest radiography, variational inference" |
| Throughout | "publically" → "publicly"; "full-bayesian" → "fully Bayesian"; "out-performs" → "outperforms"; Abstract "classification improve performance" → "classification **to** improve performance"; Conclusion "interoperability" → "**interpretability**" |

---

## New references to add

- Kristiadi, A., Hein, M., & Hennig, P. (2020). Being Bayesian, Even Just a Bit, Fixes Overconfidence in ReLU Networks. *ICML 2020*.
- Daxberger, E., Kristiadi, A., Immer, A., Eschenhagen, R., Bauer, M., & Hennig, P. (2021). Laplace Redux — Effortless Bayesian Deep Learning. *NeurIPS 2021*.
- Prabhudesai, S., Hauth, J., Guo, D., Rao, A., Banovic, N., & Huan, X. (2023). Lowering the computational barrier: Partially Bayesian neural networks for transparency in medical imaging AI. *Frontiers in Computer Science*, 5, 1071174.
- Yu, C.-H., & Wang, S. (2025). A Comparative Study of Bayesian Neural Networks and Machine Learning Based on COVID-19 Image Classification. *Statistics and Data Science in Imaging*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*. — *for the overconfidence claim in the Introduction.*
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation. *ICML 2016*. — *optional; the standard cheap-UQ baseline a reviewer may ask why you did not compare against.*
- Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011). Bayesian Active Learning for Classification and Preference Learning. — *the BALD / mutual-information criterion used in §3.7.*
