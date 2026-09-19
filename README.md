# BayesianNeuralNetworkBenchmark

Benchmarking **partial Bayesianization** of a ResNet-50 for chest X-ray
pneumonia classification: how much Bayesian coverage (none → classifier head →
features → all layers) trades off predictive performance against calibration and
uncertainty quantification.

| Notebook | Purpose | Open |
|----------|---------|------|
| `codes/code_select_resnet.ipynb` | Bayesian-optimization hyperparameter search, one search per mode | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wyc79/BayesianNeuralNetworkBenchmark/blob/main/codes/code_select_resnet.ipynb) |
| `codes/code_final.ipynb` | Final training + full-test-set post-hoc evaluation (UQ, calibration, clinical metrics, bootstrap CIs) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wyc79/BayesianNeuralNetworkBenchmark/blob/main/codes/code_final.ipynb) |
| `codes/code_kl_sensitivity.ipynb` | KL-portion sensitivity diagnostic: sweep `kl_portion` at fixed lr/opt/batch to see where the posterior collapses (low KL) vs diverges (high KL) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wyc79/BayesianNeuralNetworkBenchmark/blob/main/codes/code_kl_sensitivity.ipynb) |

All model, training, and evaluation logic lives in `codes/model_fcns.py`; the
notebooks orchestrate it. `codes/test_model_fcns.py` holds unit tests.

## Bayesian integration levels (modes)

Models are ordered by increasing Bayesian coverage (the `bayesian`/`mode`
argument to `build_net`):

| mode | What is Bayesian | What stays deterministic |
|------|------------------|--------------------------|
| 0 | nothing (frequentist baseline) | everything |
| 1 | classifier head (final FC) only | Conv, BatchNorm |
| 2 | Conv layers only | Linear, BatchNorm |
| 3 | Conv + Linear | BatchNorm |
| 4 | fully Bayesian (Conv + Linear + BatchNorm) | — |

Each model is trained both with and without **CLAHE** preprocessing, giving the
full (mode × CLAHE) grid.

### Prior configuration

All Bayesian runs use a **pretrained prior**: each backbone layer's prior mean is
its ImageNet pretrained weight (the freshly-initialized 2-class head gets a
zero-mean `N(0, σ)` prior instead). The prior std σ is set **per layer** rather
than as one global value. Options (`prior_sigma` in `build_net` / `select_hyper`
/ `train`):

- `"empirical"` (default) — σ = the empirical std of that layer's pretrained
  weights (matches the actual weight scale).
- `"fan_in"` — He scale, σ = √(2 / fan_in), where *fan-in* is the number of
  inputs to a unit (`in_features` for Linear, `in_channels·kh·kw` for Conv).
- a float (e.g. `0.1`) — one global σ for every layer (the original fixed-prior
  setting).

BatchNorm priors use a separate, looser std (`bn_prior_sigma`, default `1.0`) and
their own prior mean (`bn_prior_mu`, default `1.0` — BatchNorm's γ initialises at
1.0; pass `1.25` to reproduce the originally submitted runs).

### Posterior configuration

The variational **posterior** scale is a separate quantity from the prior and is
set explicitly by `set_posterior_sigma`: per layer, from that layer's own weight
scale (`posterior_init_scale`, default `1.0`), with BatchNorm given its own small
σ (`bn_posterior_sigma`, default `0.01`).

> This is not cosmetic. `torchbnn`'s `reset_parameters` does
> `weight_log_sigma.fill_(prior_log_sigma)`, so the posterior scale was silently
> inherited from the construction-time prior placeholder and never reassigned —
> eight distinct prior settings produced exactly one posterior. Any prior sweep run
> before this fix measured nothing.

### Inference under a stochastic backbone

BatchNorm's running statistics are a **function of the weights**, and a Bayesian
conv layer resamples its weights on every forward pass — so under a weight
posterior the stored statistics describe no network that exists at inference. The
model trains normally and then collapses at `eval()` into a confident single-class
predictor. `mc_predict` and `validate` therefore take a `calib_loader` (training
data) for modes 2/3/4: each Monte-Carlo draw is frozen, BatchNorm is recalibrated
**for that draw**, and only then is the model evaluated. Modes 0/1 keep a
deterministic backbone, so their statistics stay valid and they take the ordinary
path.

## Workflow

### 1. Hyperparameter selection — `code_select_resnet.ipynb`

Runs `select_hyper` once per mode (0–4). Uses `scikit-optimize` Gaussian-process
Bayesian optimization to pick **optimizer, batch size, learning rate, and (Bayesian
modes only) KL-loss portion**. Candidates are scored on **repeated random 90/10
subsampling** of the training set — Monte Carlo cross-validation, *not* k-fold: the
4 "folds" are independent random splits and their validation sets are not disjoint.
The splits are seeded, so every candidate is scored on the same data. Writes, per
mode, to `param/pretrained_empirical/`:

- `gp_{mode}.pkl` — the full skopt result (loaded directly by the training
  notebook, so no hyperparameters are hand-transcribed).
- `param_{mode}.txt` — human-readable summary of the selected values.

> Notes:
> - `kl_portion` is searched for **Bayesian modes only**. Mode 0 has no weight
>   posterior, so the KL term is vacuous and the objective is plain NLL — λ provably
>   does nothing. Searching it anyway spent 1 of 4 dimensions on a dead axis *for the
>   baseline alone*, biasing the comparison toward the Bayesian models.
> - All modes share **one search seed**. It used to be `random_state + mode`, which
>   made search luck vary with the paper's independent variable.
> - `prior_sigma` / `bn_prior_sigma` / `posterior_init_scale` are **not** searched —
>   they are held fixed so the search is comparable across modes. Vary them only in
>   the separate sensitivity analyses.

### 2. Final training + evaluation — `code_final.ipynb`

- Loads the selected hyperparameters straight from `gp_{mode}.pkl`.
- Trains one model per (mode, CLAHE) for up to 100 epochs (early stopping on a
  val-loss plateau, plus a divergence guard), keeping the
  best-validation-loss checkpoint. A **balanced validation set** of
  `VAL_PER_CLASS` (50) images per class is sampled from train with a fixed seed,
  so every model sees the same split. Per-epoch training/validation curves are
  saved to `history_{mode}_{clahe}.json`. Checkpoints go to
  `saved_models/pretrained_empirical/`.
- **Post-hoc evaluation on the full test set.** `mc_predict` runs 50 stochastic
  forward passes (1 for the frequentist model) over every test image; raw
  predictions are cached to `eval_cache/pretrained_empirical/preds_*.npz` so
  re-running only re-summarizes. `summarize_predictions` then computes:
  - **Performance:** accuracy, F1, AUROC, AUPRC.
  - **Calibration:** ECE, Brier score, NLL, and reliability-diagram bins.
  - **Clinical:** confusion matrix, sensitivity, specificity, PPV, NPV (at a
    configurable threshold).
  - **Uncertainty:** predictive entropy (total), expected entropy (aleatoric),
    mutual information / BALD (epistemic), and positive-class variance — each
    reported over all / correct / incorrect predictions.
  - **Statistical rigor:** percentile **bootstrap 95% CIs** (2000 resamples) for
    every metric, plus **paired bootstrap** differences (with p-values) between
    each Bayesian mode and the frequentist baseline.
  - Results written to `test_res_uq.txt`.

### Prior-sigma sensitivity sweep

Run BO **once** (`code_select_resnet`, under `BO_PRIOR_SIGMA="empirical"`), then
in `code_final` set `TRAIN_PRIOR` to each value in turn (`"empirical"`,
`"fan_in"`, `0.1`, ...) and re-run training + evaluation. Hyperparameters are
held fixed (loaded from the single BO run) so the comparison isolates the prior.
Each `TRAIN_PRIOR` writes to its own tree — `saved_models/pretrained_{tag}/`,
`eval_cache/pretrained_{tag}/`, `train_res_pretrained_{tag}.json`,
`test_res_uq_pretrained_{tag}.txt` — so runs never overwrite each other.

### 3. Plotting (separate notebook)

Reliability diagrams, training/validation curves, and correct-vs-incorrect
uncertainty distributions are plotted in a dedicated notebook from the cached
`history_*.json` and `preds_*.npz` artifacts (no retraining needed).

## Data

Kaggle [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia),
reorganized under `chest_xray_modified_2/{train,val,test}/` as an
`ImageFolder` layout. The original held-out `val/` images are returned to
`train/` (a balanced validation set is resampled from train at training time).

## Reproducing

1. Open `code_select_resnet.ipynb` in Colab, set `wd`, run all → produces
   `param/pretrained_empirical/gp_{0..4}.pkl`.
2. Open `code_final.ipynb`, set the same `wd`, run all → trains the (mode ×
   CLAHE) grid and writes `test_res_uq.txt` plus cached predictions.
3. Run the plotting notebook for figures.

Key knobs: `MODES`, `CLAHE_OPTS`, `VAL_PER_CLASS`, and the prior settings
(`prior_sigma`, `bn_prior_sigma`) at the top of `code_final.ipynb`.
