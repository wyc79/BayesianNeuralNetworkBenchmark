# Findings — measured, and what to do about them

**Supersedes the earlier version of this file entirely.** That version blamed the fully Bayesian
collapse on prior misspecification (the KL "dragging 23M weights toward zero"). **That was wrong**, as
were three other mechanisms proposed along the way. All were killed by experiment. This file records
only what the diagnostic notebook (`codes/code_posterior_init.ipynb`) actually measured.

Everything below is from mode 3, 3 seeds, on the Kermany training subset.

---

## Summary of the finding

> **Most — but not all — of the apparent penalty for Bayesianizing a convolutional backbone is an
> inference artifact.**
>
> BatchNorm's running statistics are a *function of the weights*. Under a weight posterior there is no
> single correct value for them, so the statistics stored during training describe no network that
> exists at inference. During training this is invisible: BatchNorm renormalises using each batch's own
> statistics and silently absorbs the weight noise. At inference the model collapses into a confident
> single-class predictor.
>
> **The decomposition (mode 3 vs mode 0, measured):**
>
> | | accuracy |
> |---|---|
> | mode 0 (deterministic backbone) | **0.920** |
> | mode 3 (Bayesian backbone), **stored BN statistics** — what we did | **0.500** |
> | mode 3, **per-sample BN statistics** — corrected inference | **0.800** |
>
> ```
>   apparent penalty   0.920 -> 0.500   = -0.42
>   = real penalty     0.920 -> 0.800   = -0.12   (29%)
>   + inference bug    0.800 -> 0.500   = -0.30   (71%)
> ```
>
> **~71% of the reported penalty is a bug. ~29% is real.** Bayesianizing the backbone does cost
> something — but the catastrophic collapse we reported (and that the literature commonly reports) is
> substantially an artifact of invalid inference.
>
> **Last-layer Bayesianization is immune by construction** — it leaves the backbone deterministic, so
> BatchNorm's statistics stay valid. That is why it appears to win by a wide margin when the true
> margin is small. **The submitted headline overstates the effect by roughly 3.5x and must be
> withdrawn**, even though a reduced version of the ordering may survive re-measurement.

### What the GroupNorm control did and did NOT show

We ran GroupNorm (which has no running statistics) as a control, expecting the gap to vanish by
construction. **It did not** — `gn_mode3` also collapsed to 0.500.

**But the control is confounded and does not license the opposite conclusion either.** Swapping
BatchNorm for GroupNorm in a **BatchNorm-pretrained** ResNet-50 costs 0.225 on the deterministic model
alone (`bn_mode0` 0.920 -> `gn_mode0` 0.695) under a short fine-tuning schedule. The GroupNorm baseline
never recovers, so `gn_mode3 = 0.500` cannot separate "GroupNorm cannot compensate for weight noise"
from "the GroupNorm backbone was already weak and the noise pushed it under."

**Consequence: do not claim BatchNorm is the *whole* mechanism.** The defensible claim is the
decomposition above, which does not depend on the GroupNorm result at all. A valid control would
require training GroupNorm to parity with BatchNorm on mode 0 first (full data, longer schedule); we
have chosen not to run it, and this is stated as a limitation.

> **This file covers the headline mechanism only.** The complete list of everything found in the audit —
> 19 code defects, 10 manuscript errors, 8 statistical issues, 5 retracted hypotheses, 7 harness bugs,
> 6 open questions — is in **`05_FINDINGS_REGISTER.md`**. Several items there are not repeated here.

## The evidence

### 1. The posterior sigma is never initialized (`S1`)

`torchbnn.reset_parameters` ties the posterior scale to the prior:

```python
# torchbnn/modules/conv.py:84, linear.py:55
self.weight_log_sigma.data.fill_(self.prior_log_sigma)
```

`build_net` constructs every Bayesian layer with a placeholder `prior_sigma = 0.1` (`model_fcns.py:53`,
commented *"overwritten below"* — **it is not**). `set_empirical_prior_sigma` writes `m.prior_sigma` and
`m.prior_log_sigma` only. **Grep the repo: `weight_log_sigma` is never assigned anywhere.**

Measured, across 4 modes × 3 prior arms:

```
distinct PRIOR sigmas     : 8
distinct POSTERIOR sigmas : 1     -> 0.1, always
```

### 2. Therefore the prior-sigma sweep is a no-op (`S2`)

`empirical`, `fan_in` and `0.1` are **identical in the forward pass**. The sweep cannot test its own
hypothesis. **This invalidates the pending results run on its own, independently of everything else.**

### 3. The KL covers one layer and is an unnormalized sum (`S3`)

`loss_fcn_train` calls `kl_to_pretrained(..., last_layer_only=True)`, and that branch returns `last` —
a **sum** over one layer's ~4096 parameters — not `kl_sum / n`. The KL is therefore ~4000× oversized
and covers a single layer. The implemented objective is **not** an ELBO, and `kl_portion` does not mean
the same thing across modes (which layer is "last" depends on module iteration order).

### 4. `kl_portion` is inert for mode 0 (`S4`)

`nn.KLDivLoss(log_softmax(pred), one_hot) == nn.NLLLoss(pred, y)` exactly (verified to 1e-12), so the
deterministic objective collapses to `(1−λ)·NLL + λ·NLL ≡ NLL`. λ has no effect on mode 0.

### 5. Fixing the posterior init + KL scope makes the model *learn*

Judged on BN=batch accuracy — the only uncontaminated read, since BN=running is pinned at the
degenerate floor for every arm:

| arm | val acc (BN=batch) |
|---|---|
| `baseline` (current code) | **0.560** ± 0.062 |
| `both` (posterior init + mean-reduced KL) | **0.863** ± 0.005 |

### 6. BatchNorm then destroys it at inference

Same weights. Only the BatchNorm path changes:

| arm | BN=running | BN=batch | gap |
|---|---|---|---|
| `both` | **0.500** ± 0.000 | **0.863** ± 0.005 | **+0.363** |

Under running statistics the model predicts **one class for every image** (`pred_pos` = 0.00 or 1.00;
sensitivity 1.00 / specificity 0.00, or the reverse) at NLL 7–14 — confidently, uniformly wrong.

### 7. No *stored* statistic can fix it — but a *sample-conditioned* one can

| BN treatment | val acc |
|---|---|
| shared running stats (standard eval) | **0.500** |
| `bn_freeze` — pinned to pretrained ImageNet stats | 0.500 |
| `bn_recal` — running stats re-estimated under sampled weights | 0.523 |
| **per-sample stats** (freeze `weight_eps`, recalibrate per draw, then eval) | **0.800** |
| batch statistics (ceiling) | 0.863 |

**Why recalibration fails and per-sample succeeds.** Recalibration estimates
$\mathbb{E}_w[\text{activation}]$ — the statistics *marginalized over the posterior*. But each MC pass
draws a specific $w_t$ whose activations have their own mean and variance. Normalizing sample $t$ by
the *mixture's* statistics is the wrong normalizer. BatchNorm needs $\mathrm{stats}(w_t)$ — a **function
of the weight sample** — and a single stored vector cannot be that, for any value of it. This is
structural, not a tuning problem.

Per-sample conditioning closes **82% of the gap** (0.300 of 0.363), on every seed, with only `T=8` and
a single calibration pass. The residual is plausibly BN estimation noise; sweep `calib_batches` and `T`
to confirm.

### 8. Mode 1 is immune — and that is the whole story

Mode 1's backbone is deterministic, so BatchNorm sees a stable activation distribution and its running
statistics are valid. Modes 2/3/4 sample the backbone, and BatchNorm breaks. **This accounts for the bulk of the submitted Table 2** — every prior setting, both CLAHE arms, every
hyperparameter. It does not account for all of it: a real ~0.12 penalty for a Bayesian backbone
remains after inference is corrected.

---

## Mechanisms proposed and RETRACTED (recorded so they are not resurrected)

| claim | why it died |
|---|---|
| "The KL drags 23M pretrained weights toward zero" | `last_layer_only=True` — the KL never touched them |
| "Weight noise destroys transfer learning (SNR 1:60)" | corr(sampled, pretrained) = **0.30**, not ~0. And **mode 1 is the most corrupted per weight (corr 0.126) yet trains fine.** Per-weight SNR is not the discriminator |
| "The data is 0.005% of the loss, so the model cannot learn" | **Adam is scale-invariant per parameter.** Conv layers receive only the NLL gradient, which Adam rescales to a full step regardless of the loss magnitude |
| "Bayesian BatchNorm (σ=1.0 on γ) is the cause" | Mode 3 has **deterministic** BN and fails identically. It is the *running statistics*, not Bayesian γ |

---

## What to do, in order

**Nothing downstream is meaningful until step 1 is done.**

### 1. Fix the inference path — FIRST

```python
def validate(model, val_loader, device, ...):
    model.eval()          # <- BatchNorm uses RUNNING stats. The broken path.
```

`validate()` is what **BO scores on** *and* what **checkpoint selection uses**. For modes 2/3/4 it has
been scoring at the **chance floor all along**. Every checkpoint ever selected for those modes was
selected on a broken metric, and BO optimized against a flat landscape — which is why mode 4 came back
with `lr = 0.0917` and Adagrad. It was not finding a hyperparameter; it was wandering.

Fix `validate()` and `mc_predict()` to use per-sample BN statistics (freeze `weight_eps` → recalibrate →
evaluate → average over draws). **Until this is done, every number the pipeline produces for modes 2/3/4
is the BatchNorm floor.**

### 2. Fix the specification

- **Posterior init**: add `set_posterior_sigma()` — initialize `weight_log_sigma` per layer from that
  layer's own weight scale, independently of the prior. Give BatchNorm its **own small** σ (≈0.01);
  `std(γ)` across channels (~0.5) measures channel variation, not uncertainty about each γ, and γ is
  centred near 1.0.
- **KL scope**: `kl_to_pretrained(model, reduction="mean", last_layer_only=False)`.
- Fix the misleading `# overwritten below` comment on `model_fcns.py:53`.

### 3. Redo the Bayesian optimization — but not before 1 and 2

The old hyperparameters are unusable: they were selected against a mis-scaled KL, on a chance-level
score, with a different search seed per mode.

| dimension | what to do |
|---|---|
| `kl_portion`, **mode 0** | **Drop it.** Provably inert (S4). It burned 1 of 4 search dimensions on the *baseline only*, so at a fixed budget the baseline got a less efficient search than its competitors — a bias **toward our own original headline**. Search 3-D. |
| `kl_portion`, **modes 1–4** | **Keep, but log-uniform and re-ranged.** The mean-reduced KL is ~4000× different in scale, so the old `Real[0,1] uniform` range is meaningless. Note: we measured that σ is invariant to `kl_portion`, but the KL *also* anchors μ to the pretrained weights — a real regularizer whose effect on clean accuracy is **not yet measured**. Do not drop it on current evidence. |
| `posterior_init_scale` | **Do not search.** Fix at 1.0 and sweep it *separately* — that sweep becomes the prior/posterior sensitivity analysis R2 asked for, and unlike the current one it would actually vary something. |

**Three further bugs in `select_hyper`:**

1. `search_seed = random_state + bayesian` (`:995`) — each mode gets a **different** search seed, so
   hyperparameter-search luck is confounded with the paper's independent variable. Use one seed.
2. `random_split` is **unseeded** (`:946-967`) — every BO candidate is scored on different data, so the
   GP surrogate is partly fitting split noise. Seed it.
3. The score is F1 at the best-validation-loss epoch **on the same split used for early stopping** —
   optimistically biased, and the bias differs by mode (more epochs to select from = more bias).

Also: it is **repeated random 90/10 subsampling (Monte Carlo CV)**, not k-fold. Do not call it "k-fold"
or "out-of-fold" in a paper whose code is public.

### 4. Then retrain the grid, and expect the headline to change

With the inference path fixed, modes 2/3/4 may become competitive. **"Partial beats full" should be
treated as refuted until re-measured.** Draft headline-agnostic.

---

## What this does to the paper

The contribution is no longer "partial-Bayesian performs best." It is:

> **A specification-and-architecture confound that can manufacture the finding that fully Bayesian CNNs
> underperform.** Sampling convolutional weights invalidates BatchNorm's running statistics; the model
> trains normally and then collapses at inference, in proportion to how much of the backbone is
> Bayesian. Last-layer Bayesianization is immune because it leaves the backbone deterministic. We
> diagnose the mechanism, show that no stored statistic can repair it, and show that conditioning the
> statistics on each weight sample restores performance.

This is architecture-general (ResNet, VGG-BN, EfficientNet — any BatchNorm backbone), it is measured
across seeds, it explains the submitted results mechanistically, and it is a direct answer to
**R2 major #1 and #3** ("was the fully Bayesian model disadvantaged?" — *yes, structurally*).

It also means **the submitted conclusion must be withdrawn.** That is the honest outcome, and it is a
better paper than the one under review.

### Remaining open questions worth one run each

1. Does per-sample BN close the last 0.06 with more calibration data (`calib_batches`, `T`)?
2. **GroupNorm control** — swap BN for GroupNorm (no running statistics) and the problem should vanish
   by construction. This is the cleanest possible confirmation and it is a strong figure.
3. Does the effect scale monotonically with Bayesian *conv* coverage (modes 1 → 2 → 3 → 4)?
4. Does `kl_portion` affect clean (BN-corrected) accuracy at all, once μ-anchoring is the only thing it
   controls?
