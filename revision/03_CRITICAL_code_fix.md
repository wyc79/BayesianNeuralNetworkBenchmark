# CRITICAL — Read before the results run finishes

Two defects in `codes/model_fcns.py` mean the current experiment does not measure what the revision claims it measures. Both are verified against the source, not inferred.

---

## Defect 1 — The variational posterior is initialised to σ = 0.1 and never corrected

**torchbnn ties the posterior scale to the prior scale at construction.** From the installed package source:

```python
# torchbnn/modules/linear.py:55  and  torchbnn/modules/conv.py:84
self.weight_log_sigma.data.fill_(self.prior_log_sigma)
```

**`build_net` always constructs with a placeholder σ of 0.1** (`model_fcns.py:53`):

```python
str_prior = isinstance(prior_sigma, str)
ps = 0.1 if str_prior else prior_sigma   # placeholder std; overwritten below
```

**The comment is wrong — it is never overwritten.** `set_empirical_prior_sigma` (`:202`) and `set_fan_in_prior_sigma` (`:223`) write only `m.prior_sigma` and `m.prior_log_sigma`. Grep the repository: **`weight_log_sigma` is never assigned anywhere.** It is only read — in `kl_to_pretrained` (`:269`), in `_has_pretrained_prior` (`:653`), and in the `post_sigma` diagnostic (`:1280`).

### Consequence

`to_bnn*` copies the pretrained weights into `weight_mu`, whose empirical scale is **≈ 0.0016**. The posterior σ remains at **0.1**. Every forward pass therefore samples

```
w ~ N(0.0016-scale mean, 0.1)     →     signal-to-noise ≈ 1 : 60
```

For modes 2/3/4 (~23M probabilistic weights) the forward pass at epoch 0 is **noise**. For mode 4, `bn_prior_sigma = 1.0` additionally puts σ = 1.0 noise on BatchNorm γ (init 1.0) and β (init 0.0).

Mode 1 escapes because its only Bayesian layer is the **freshly initialised** 2-class head (init scale 1/√2048 ≈ 0.022, ~4k parameters) sitting on a **deterministic** backbone — noisy, but recoverable, and the features feeding it are clean.

**This reproduces the observed pattern exactly**: modes 0/1 train fine; mode 4 records validation loss 69.4 / 87.2. It is not slow convergence, and it is not the prior mean.

### This invalidates the planned prior sweep

The three arms — `"empirical"`, `"fan_in"`, `0.1` — **all pass through `ps = 0.1` and therefore initialise the posterior identically.** The only thing that differs between them is the prior target in the KL of a single layer (see Defect 2). For modes 2/3/4 the sweep is close to a no-op. It will very likely return a null result, from which one would wrongly conclude that the prior does not matter — having never varied the quantity that actually does the damage.

---

## Defect 2 — The KL is computed over one layer, not the network

`model_fcns.py:315-331`:

```python
bkl = bnn.modules.loss.BKLLoss(reduction="mean", last_layer_only=True)
if bayes:
    if _has_pretrained_prior(model):
        kl = kl_to_pretrained(model, last_layer_only=True)   # ← one layer
    else:
        kl = bkl(model)                                       # ← one layer
    loss = (1 - kl_portion) * nll(pred, y) + kl_portion * kl
```

`kl_to_pretrained`'s own docstring (`:257`) confirms it: *"last_layer_only here returns the last Bayesian layer's weight+bias KL."*

### Consequences

1. **The objective is not an ELBO.** It is `(1−λ)·NLL + λ·KL(one layer)`. The manuscript's Equation 3 and the response letter's "standard scaled ELBO" claim are both false as implemented.
2. **λ is not comparable across modes.** *Which* layer is "last" depends on module iteration order and differs by mode, so the same λ means something different in each — and mode is the paper's independent variable.
3. **The conv/linear posteriors receive no KL gradient at all.** Their σ is driven only by the NLL, which monotonically shrinks it (sampling noise hurts the fit). **Expect posterior collapse: σ → 0, mutual information / BALD → 0.** The Bayesian models would then be deterministic networks at 50× the inference cost — and §4.4 (uncertainty decomposition) and §4.5 (triage) would have nothing to report. This is the single biggest threat to the paper's clinical argument.

---

## Diagnostic — run this first (minutes, not hours)

Do not fix blind. `_kl_sweep_worker` already logs `post_sigma` (`:1279-1282`). Check the posterior scale at init and after training, for mode 4:

```python
import torch, numpy as np
from model_fcns import build_net

for tag in ["empirical", "fan_in", 0.1]:
    net, _ = build_net(bayesian=4, pretrained_prior=True, prior_sigma=tag)
    mu    = torch.cat([m.weight_mu.detach().flatten()
                       for m in net.modules() if hasattr(m, "weight_mu")])
    sigma = torch.cat([m.weight_log_sigma.detach().exp().flatten()
                       for m in net.modules() if hasattr(m, "weight_log_sigma")])
    print(f"prior_sigma={tag!r:12}  |mu| median={mu.abs().median():.5f}   "
          f"posterior sigma median={sigma.median():.5f}   SNR={mu.abs().median()/sigma.median():.4f}")
```

**Prediction, if the diagnosis is right:** posterior σ ≈ 0.1 in **all three** arms, SNR ≈ 0.016 in all three. That single line of output proves both that the bug is real and that the sweep is a no-op — before you spend GPU-hours on it.

---

## The fix

### Fix 1 (required) — initialise the posterior independently of the prior

Add to `model_fcns.py`:

```python
def set_posterior_sigma(net, scale=1.0, floor=1e-6):
    """Initialise the variational posterior sigma per layer, independently of the prior.

    torchbnn's reset_parameters does `weight_log_sigma.fill_(prior_log_sigma)`, so the
    posterior scale is silently inherited from the prior at construction. On a pretrained
    backbone (weight scale ~1e-3) with a naive prior sigma of 0.1, that means the forward
    pass samples ~60x more noise than signal and transfer learning is destroyed -- in
    proportion to how many layers are Bayesian. This decouples the two: the posterior starts
    at `scale` x the layer's own weight scale, so the network begins near the pretrained
    solution and *learns* how uncertain to be.
    """
    for m in net.modules():
        if hasattr(m, "weight_log_sigma"):
            s = max(m.weight_mu.detach().std().item() * scale, floor)
            m.weight_log_sigma.data.fill_(math.log(s))
            if hasattr(m, "bias_log_sigma") and m.bias_log_sigma is not None:
                m.bias_log_sigma.data.fill_(math.log(s))
    return net
```

and call it in `build_net`, **after** the prior setters:

```python
    if str_prior and bayesian in (1, 2, 3, 4):
        if prior_sigma == "empirical":
            net = set_empirical_prior_sigma(net)
        elif prior_sigma == "fan_in":
            net = set_fan_in_prior_sigma(net)
        else:
            raise ValueError(...)
    net = set_posterior_sigma(net, scale=posterior_init_scale)   # ← ADD (new kwarg, default 1.0)
    return net, weights
```

Also fix the misleading comment on line 53 (`# placeholder std; overwritten below` → it is not).

> **Note on the reload path.** `weight_log_sigma` **is** a Parameter and therefore *is* in `state_dict`, so trained checkpoints reload correctly. But `prior_sigma` is a plain attribute and is **not** — which is why `load_net` must be passed the same `prior_sigma` argument. Keep that invariant.

### Fix 2 (required for the ELBO claim) — make the KL cover the network

```python
kl = kl_to_pretrained(model, reduction="mean", last_layer_only=False)
```

`reduction="mean"` divides by the parameter count, so the term stays on a comparable scale across modes — which is what makes λ mean the same thing in every mode.

**This invalidates the existing Bayesian-optimisation runs**, because λ now controls a different quantity. `code_select_resnet.ipynb` must be re-run. That is the real cost of this fix, and it is unavoidable: the alternative is publishing an objective the paper misdescribes, alongside the code that shows it.

### Fix 3 (recommended) — make the ladder a real ladder

Per the parameter counts, modes 2/3/4 are all ≈23M and differ by <1% (Linear ≈4k, BatchNorm ≈53k). The "five-level ladder" has **two rungs**: ~0.02% and ~100%. It cannot answer "how much Bayesian coverage is needed," and Reviewer 2 asked for depth-ordered intermediates precisely because they *interpolate*. Add:

```python
def to_bnn_last_k_blocks(net, k, ...):
    """Bayesianize only the final k residual blocks (layer4, layer4+layer3, ...),
    giving a genuinely graded coverage axis between the head and the full network."""
```

Run k ∈ {1, 2}. This is what turns "we did something adjacent to what R2 asked" into "we did what R2 asked."

---

## Revised understanding of what the paper is about

The invariant contribution is **not** "we picked a bad prior" — that is a hyperparameter footnote, and it is also not what happened. It is:

> **Specification, not Bayes, determines whether a Bayesian ResNet trains.** The specification that matters is the *variational posterior's initial scale relative to the pretrained weight scale* — a quantity that popular libraries silently tie to the prior. A default that looks innocuous (σ = 0.1) puts 60× more noise than signal on a pretrained backbone and destroys transfer learning in proportion to Bayesian coverage. This is a plausible and largely unexamined confound in published comparisons reporting that fully Bayesian networks underperform.

That claim is true regardless of which mode ultimately wins, it is demonstrable with a diagnostic you have already written, it is more transferable than an observation about prior scale, and it is a direct, mechanistic answer to R2-3's suspicion that the fully Bayesian model was disadvantaged. **It should be the paper's load-bearing contribution, and the model ranking should be the thing you hedge — not the reverse.**

---

## Also flagged (verified, lower severity)

| # | Finding | Where |
|---|---|---|
| 1 | **The manuscript states a falsehood.** "The priors … were initialized with prior mu=0 and prior sigma=0.1. **This initialization is consistent with the observed weight distributions of the corresponding pretrained layers.**" It is not: σ = 0.1 versus an observed weight sd of 0.0016. R1-8 asked for justification, and the justification given is factually wrong. This must be corrected regardless of everything else. | `BayesianFrontier.pdf` §Model Structures |
| 2 | **`select_hyper` is not k-fold CV.** It does repeated random 90/10 `random_split` per iteration — Monte Carlo CV, unseeded, no disjointness. Do not call it "k-fold" or "out-of-fold" in a paper with public code. Worse: the BO score is the F1 at the best-val-loss epoch **on the same split used for early stopping**, so it is optimistically biased; and because the split is unseeded, each BO candidate is scored on different data, so the GP surrogate is partly fitting split noise. | `:946-967` |
| 3 | **Each mode gets a different BO seed** (`search_seed = random_state + bayesian`), so hyperparameter-search luck is confounded with the paper's independent variable. This is a training-run variance source sitting directly on the main axis — and it is an argument *for* running seeds, not against. | `:995` |
| 4 | **`kl_portion` is inert for mode 0** (verified: KLDivLoss with a one-hot target ≡ NLL). This is correct as previously reported. But the response letter's rider "this did not bias the results" is **not supported**: one of four BO search dimensions was dead for the baseline only, so at a fixed 25-iteration budget the baseline's search was less efficient than its competitors'. Plausible direction: an **under-tuned frequentist baseline** — i.e. bias *toward* the paper's original headline. Re-run mode 0's search over the three live dimensions; it is one cheap BO run and it converts a liability into a credibility asset. | `:315-331`, `:995` |
| 5 | **No cheap-UQ baseline.** Neither reviewer caught this, and it is the biggest hole in the paper. If a **temperature-scaled** deterministic ResNet-50 matches mode 1's ECE — entirely possible on a binary task at ~95% accuracy — then partial Bayesianization buys nothing on calibration and the clinical argument collapses. Temperature scaling costs one scalar fit and ~zero compute. Add it as a baseline column. MC dropout and deep ensembles are the other standard competitors. | new |
| 6 | **Mode 0 has BALD ≡ 0 by construction** (`mc_predict` forces T=1), so any epistemic-uncertainty comparison against it is rigged. The deferral curve in §4.5 must use max-probability confidence for mode 0. State it in the caption. | `:675` |
| 7 | **ECE with 15 equal-width bins on 624 samples at ~95% accuracy** is dominated by one or two bins and is badly biased and high-variance — and you are bootstrapping it and comparing it across ten models. Use adaptive/equal-mass binning and report bin counts. | `:709-716` |
| 8 | **"Identical training budget" is false.** `_train_final_worker` uses `epochs=100` with plateau **and divergence** early-stopping, so modes train for different lengths — and the divergence guard preferentially terminates the model you are trying to rehabilitate. BO also evaluates at 20 epochs while final training runs to 100. Either fix the protocol or fix the language. | `:1126`, `:918` |
| 9 | **Thresholds discussed but never selected.** Every clinical metric is computed at a hardcoded `threshold=0.5`, while §5.3 promises operating-point selection under an asymmetric clinical loss. Select an operating point on validation (e.g. sensitivity ≥ 0.95) and report test metrics there, or drop the claim. | `:776` |
| 10 | **No multiplicity control.** With ~10 configurations × ~11 metrics plus CLAHE contrasts and the prior sweep, you will build 100+ intervals under a stated rule ("claim it if the interval excludes zero") that will then promote ~5 spurious findings. Pre-register one primary endpoint; label the rest exploratory. | §3.7 |
| 11 | **Unexplained magic number**: `to_bnn` sets BatchNorm `prior_mu = 1.25`. BN γ initialises at 1.0. Nothing explains 1.25. | `:103` |
| 12 | **Doc/code drift**: README says 50 epochs (code: 100) and 3-fold (code: 4). The early-stopping comment claims the KL makes fully-Bayesian val loss "orders larger," but `validate()` computes NLL only — no KL. | README, `:422-424` |
