# Plan — code fix, experiments, and the R&R

**Manuscript 1876601** · written 2026-07-11 · supersedes all earlier planning.

The audit found that the paper's central claim is an artifact. This plan gets from here to a
resubmission that is defensible. It has four phases, and **the phases are strictly ordered** — running
experiments before the inference fix reproduces exactly the failure that produced the submitted paper.

---

## Phase 0 — What we know (do not re-litigate)

| | finding | status |
|---|---|---|
| **S1** | Posterior σ never initialised: `torchbnn` ties `weight_log_sigma` to `prior_log_sigma`, `build_net` passes a placeholder 0.1, nothing reassigns it. Measured: **8 distinct priors → 1 posterior**. | Solid |
| **S2** | ⇒ the prior-σ sweep is a **no-op**. | Solid |
| **S3** | KL is computed `last_layer_only=True` and returns an **unnormalised sum** over one layer (~4k params), not `kl_sum/n`. Objective is not an ELBO; λ is not comparable across modes. | Solid |
| **S4** | `kl_portion` is **inert for mode 0** (`KLDivLoss(one-hot) ≡ NLL`). | Solid |
| **S5** | Fixing S1+S3 takes the model from **0.56 → 0.86** (BN-corrected). | Measured, 3 seeds |
| **S6** | BatchNorm's stored statistics are invalid under a weight posterior. Same weights: **0.500** (stored) vs **0.863** (batch) vs **0.800** (per-sample). No *stored* statistic can fix it — the required statistics are sample-conditional. | Measured, 3 seeds |
| **S7** | **Decomposition:** apparent penalty −0.42 = real −0.12 (29%) + inference bug −0.30 (71%). | Measured |
| **S8** | GroupNorm control **failed but is confounded** (swapping BN→GN costs 0.225 on mode 0 alone). Do not claim BN is the *whole* mechanism. Recorded as a limitation. | Inconclusive — skipped by decision |

**The headline claim of the submitted paper ("partial-Bayesian outperforms both") is withdrawn.** A
reduced version of the ordering may survive re-measurement; we do not pre-commit either way.

---

> Phase 0 lists only the headline findings. **The full register (19 code defects, 10 manuscript errors,
> 8 statistical issues, 5 retractions, 7 harness bugs, 6 open questions) is `05_FINDINGS_REGISTER.md`,
> and it is the canonical list.** Items C10, C14–C17, C19, M1–M10, St1–St8 are NOT in this plan and
> still need owners.

## Phase 1 — Code fixes (`model_fcns.py`)

**Nothing downstream is meaningful until 1.3 is done.** BO scores on `validate()`; checkpoint selection
uses `validate()`; `validate()` calls `model.eval()`, which is the broken path. For modes 2/3/4 both
have been operating at the chance floor. That is why BO returned `lr = 0.0917` for mode 4 — it was
wandering a flat landscape, not selecting a hyperparameter.

### 1.1 Posterior initialisation (new function)

```python
def set_posterior_sigma(net, scale=1.0, bn_sigma=0.01, floor=1e-8):
    """Initialise weight_log_sigma per layer from that layer's OWN weight scale, independently of the
    prior. torchbnn's reset_parameters does weight_log_sigma.fill_(prior_log_sigma), so the posterior
    scale is silently inherited from the prior at construction and never reassigned.

    BatchNorm gets an explicit SMALL sigma. std(gamma) across channels (~0.5) measures channel
    variation, not uncertainty about each gamma, and gamma is centred near 1.0."""
    for m in net.modules():
        if not hasattr(m, "weight_log_sigma"):
            continue
        is_bn = m.__class__.__name__.endswith("BatchNorm2d")
        s = bn_sigma if is_bn else max(m.weight_mu.detach().std().item() * scale, floor)
        m.weight_log_sigma.data.fill_(math.log(s))
        if getattr(m, "bias_log_sigma", None) is not None:
            m.bias_log_sigma.data.fill_(math.log(s))
    return net
```

Call it in `build_net` **after** the prior setters. Add a `posterior_init_scale=1.0` kwarg.
Fix the lying comment on line 53 (`# placeholder std; overwritten below` — it is not).

### 1.2 KL scope

```python
kl = kl_to_pretrained(model, reduction="mean", last_layer_only=False)
```

And drop the deterministic `KLDivLoss` branch entirely — it is provably identical to `NLLLoss`, so
mode 0 is trained with plain NLL and λ has no effect. Say so in the code comment.

### 1.3 ⭐ The inference fix — `mc_predict` and `validate`

**This is the critical path.** Both must use per-sample BatchNorm statistics for any model with a
stochastic backbone (modes 2/3/4):

```python
@torch.no_grad()
def mc_predict(model, loader, device, mc_samples=50, calib_loader=None, calib_batches=4):
    """For a Bayesian BACKBONE, BatchNorm's running statistics are invalid: they are a function of the
    weights, and the weights are resampled every forward pass. Freeze one weight draw, recalibrate BN
    for THAT draw, predict, repeat, average. Deterministic / last-layer-only models take the old path.
    """
    needs_bn_fix = _has_bayes_backbone(model)          # any BayesConv2d present
    probs = []
    for t in range(mc_samples):
        if needs_bn_fix:
            for m in model.modules():
                if hasattr(m, "freeze"): m.freeze()    # pin weight_eps -> one fixed draw
            for m in model.modules():
                if _is_bn(m):
                    m.reset_running_stats(); m.momentum = None
            model.train()
            for i, (x, _y) in enumerate(calib_loader):
                if i >= calib_batches: break           # ~256 images is enough
                model(x.to(device))
        model.eval()
        probs.append(_forward_all(model, loader, device))
    for m in model.modules():
        if hasattr(m, "unfreeze"): m.unfreeze()
    return np.stack(probs)                             # [T, N, C]
```

`validate()` needs the same treatment, or checkpoint selection and BO both score at the floor.

**Cost:** one calibration pass (~4 batches) per MC sample. Sweep `calib_batches ∈ {1,2,4,8}` once and
report the cheapest setting that saturates — *"BN recalibration needs only ~256 images per weight
sample"* is a practical detail that makes the fix adoptable.

### 1.4 `select_hyper` — three bugs

| bug | fix |
|---|---|
| `search_seed = random_state + bayesian` (`:995`) — each mode gets a **different** search seed, confounding search luck with the paper's independent variable | one seed for all modes |
| `random_split` is **unseeded** (`:946`) — every BO candidate is scored on different data; the GP surrogate partly fits split noise | seed it |
| score = F1 at the best-val-loss epoch **on the same split used for early stopping** — optimistically biased, and the bias differs by mode | score on a held-out fold not used for early stopping |

Also: it is **repeated random 90/10 subsampling (Monte Carlo CV)**, not k-fold. Do not write "k-fold"
or "out-of-fold" in a paper whose code is public.

### 1.5 Optional — `to_bnn_last_k_blocks(net, k)`

R2 explicitly asked for depth-ordered intermediates ("final block, final two blocks, head + penultimate").
Our modes vary coverage by **layer type**, not depth — and by parameter count the "five-level ladder" is
really **two rungs** (mode 1 ≈ 4k params; modes 2/3/4 all ≈ 23M, differing by <1%). Recommended: add it
for k ∈ {1, 2}. It is the difference between answering R2-3 and doing something adjacent to it.

---

## Phase 2 — Experiments, in order

**Do not start until Phase 1.3 is merged and unit-tested.**

| # | experiment | why | cost |
|---|---|---|---|
| **E1** | **BN calibration budget**: sweep `calib_batches ∈ {1,2,4,8}`, `T ∈ {8,16,50}` on mode 3 | Fixes the cost of the inference fix; also tests whether the residual 0.06 gap closes | ~30 min |
| **E2** | **Re-run BO** — see below | The old hyperparameters were selected against a mis-scaled KL, on a chance-level score, with a different seed per mode | see below |
| **E3** | **Final grid**: 5 modes × 2 CLAHE, corrected inference | The actual comparison | ~10 runs |
| **E4** | ⭐ **The central figure**: for each Bayesian mode, accuracy under (a) naive stored BN stats, (b) per-sample stats, against the mode-0 reference | **This is the paper.** It is the decomposition, and the direct answer to R2 major #3 | free — falls out of E3 |
| **E5** | **Multi-seed**: 3 seeds × modes {0, 1, 4} | R2 major #4's explicit ask. We previously planned to defer it; it is now affordable and, more importantly, our conclusion is a *negative* result about mode 4, which cannot rest on one run | 9 runs |
| **E6** | **Posterior-σ sensitivity**: sweep `posterior_init_scale`, holding hyperparameters fixed | R1-8 / R2-3's requested sensitivity analysis — and unlike the current sweep, it would actually vary something | 3–4 runs |
| **E7** | Calibration / UQ / clinical metrics on the full test set | R1-4/5/6/10, R2-2, R2-5. Machinery already exists (`summarize_predictions`) | free — post-hoc |
| **E8** | *(optional)* depth-ordered variants, k ∈ {1,2} | R2-3 | 2–4 runs |
| ~~E9~~ | ~~GroupNorm control~~ | **Skipped by decision.** Confounded (BN→GN costs 0.225 on mode 0 alone); a valid version needs GN trained to parity first. Recorded as a limitation | — |

### E2 — how to redo the Bayesian optimisation

BO is ~16× the cost of a training run per mode (20 iters × 4 folds × 20 epochs). Five modes is a lot.
**Recommended: matched hyperparameters.**

Run BO **once** (on mode 0 and mode 3), fix optimiser / batch / learning rate across all modes, and
sweep only `kl_portion` per mode (1-D, cheap). This is:

- **cheaper** — one BO plus five 1-D sweeps, instead of five BOs;
- **better controlled** — it removes the search-seed confound entirely;
- **more consistent with the paper's own stated design** — the manuscript claims "the degree of Bayesian
  parameterization was varied while all other model components were held constant," and per-mode BO
  *violates that claim*.

Search-space changes either way:

| dimension | action |
|---|---|
| `kl_portion`, **mode 0** | **Drop it.** Provably inert (S4). It burned 1 of 4 dimensions on the *baseline only*, so at a fixed budget the baseline got a less efficient search than its competitors — a bias **toward our own original headline**. Re-run mode 0 over 3 live dimensions and report the result honestly. |
| `kl_portion`, **modes 1–4** | Keep, but **log-uniform and re-ranged**. The mean-reduced KL is ~4000× different in scale; `Real[0,1] uniform` is meaningless now. Note: σ is invariant to `kl_portion`, but the KL *also* anchors μ to the pretrained weights — a real regulariser whose effect on clean accuracy is **not yet measured**. Do not drop it on evidence we do not have. |
| `posterior_init_scale` | **Do not search.** Fix at 1.0 and sweep separately (E6). |

---

## Phase 3 — The paper

### The contribution changes

**Withdrawn:** "A partial-Bayesian model achieves the best classification performance."

**Replaced with:**

> **A large fraction of the reported penalty for Bayesianizing a convolutional backbone is an inference
> artifact, not a property of Bayesian inference.** BatchNorm's running statistics are a function of the
> weights; under a weight posterior no stored value is correct, and the model — which trains normally —
> collapses at inference into a confident single-class predictor. We quantify the decomposition (~71%
> artifact, ~29% real on our task), show that no *stored* statistic repairs it because the required
> statistics are sample-conditional, and give a corrected inference procedure that recovers most of the
> loss. Last-layer Bayesianization is immune by construction, which is why it appears to win by a wide
> margin when the true margin is small.

This is architecture-general (any BatchNorm backbone: ResNet, VGG-BN, EfficientNet), it is invisible in
training curves, and it plausibly contaminates other published comparisons — which is what makes it
worth a paper rather than an erratum.

### Sections

| section | action |
|---|---|
| Title | Change. The current one promises a result we are withdrawing. |
| Abstract | Rewrite around the artifact + decomposition. Headline-agnostic on the ordering. |
| Introduction | Keep the shortened version (R2-m1); re-point the gap at the inference question. |
| Related Work | **Keep as drafted** (Prabhudesai, last-layer Laplace, Yu & Wang). Unaffected — and R1-1/R2-7 are still fully answered. Note Kristiadi et al. now cuts *our* way: last-layer is provably sufficient for calibration, and we can now explain *why* it also appears to dominate empirically. |
| Methods | Rewrite §3.4 (posterior/prior spec) and §3.5 (loss). **Add a new subsection: inference under a stochastic backbone.** That subsection is the paper. |
| Results | Rebuild around E4. Keep the calibration / clinical / bootstrap machinery — all of it survives. |
| Discussion | Lead with the confound. Limitations: GroupNorm control not run (and why); single dataset; layer-type not depth-ordered coverage; mean-field VI. |
| Conclusion | Withdraw (a), (b), (c) of the original. Strike the CLAHE claim (it contradicted the paper's own Table 2 regardless). |

### What survives from the drafted revision package

`00_Traceability_Matrix.md` and `02_Revised_Sections.md` still carry the old framing in places, but
**most of the work stands**: Related Work, augmentation justification (R1-9), validation-set rebuild
(R2-1), bootstrap/paired-bootstrap inference (R1-4/5/6/10, R2-4), clinical metrics + triage (R2-5),
calibration (R2-2), typos/funding/code (R1-11/12, R2-m2). Those responses do not depend on which model
wins.

---

## Phase 4 — The R&R itself

### Talk to the editor first

We are not returning a revision — we are returning a **withdrawal of the central claim plus a different
paper.** That is not what a major-revision decision anticipates, and springing it in a response letter
is worse than flagging it.

**Recommended:** email the editor before resubmitting. State plainly: the reviewers' scepticism led us
to an implementation defect that invalidates our headline result; we have diagnosed it; we believe the
corrected finding is more valuable than the original; we can resubmit as a revision or as a new
submission, whichever they prefer. **Let them choose.** The cover note in `01_Response_to_Reviewers.md`
is already written this way.

This is also strategically the right move. Reviewer 2 raised precisely this suspicion (major #3). Coming
back with *"you were right, here is the mechanism, here is the measurement, here is the fix"* is a far
stronger position than a defended revision — and it is the honest one.

### What we still do not do, and say so

- **Second dataset / multiclass** — deferred (R1-3, R2-6). Claims rescoped accordingly.
- **GroupNorm control** — not run; confounded as attempted. Stated as a limitation.
- **Depth-ordered coverage** — decide (Phase 1.5).

### Critical path

```
1.3 inference fix  ──►  E1 calib budget  ──►  E2 BO  ──►  E3 grid  ──►  E4 central figure
       │                                                                      │
       └── 1.1, 1.2, 1.4 (parallel)                          E5 seeds, E6 σ-sweep, E7 UQ
                                                                              │
                                                          Phase 3 rewrite ────┘
                                                                              │
                                                              email editor ───┴──► resubmit
```

**Nothing before 1.3.** Everything else is downstream of a working inference path.

---

## Immediate next actions

1. Merge Phase 1.1–1.4 into `model_fcns.py`; add unit tests to `test_model_fcns.py` — in particular a
   regression test that **posterior σ actually changes when `prior_sigma` changes** (this bug would have
   been caught by one assertion).
2. Run E1 (calibration budget) — ~30 min, fixes the cost of the fix.
3. Email the editor.
4. Then E2.
