# Status — where the work actually stands

**Written 2026-09-21, after a two-month pause.** Companion to `04_PLAN.md`: the plan says what to do,
this file says what is done. Update it whenever a phase item lands or an experiment runs.

The short version: **Phase 1 is merged and verified. E3 (final Kermany grid) and the RSNA external test have run (updated 2026-10-05). Next: train on RSNA.**

**Update 2026-11-18.** E3, E10, E11, E12 are all done. Both response letters are drafted (`10_Response_R1.md`,
`11_Response_R2.md`), the consolidated manuscript change list is `12_Manuscript_Changes.md`, and the code for
every remaining analysis is in `code_final.ipynb` (41/41 tests pass). What is left is one GPU day (E5) and writing.

## Run tomorrow (2026-11-18): E5 and the reviewer analyses

**Before opening Colab: `git add codes/ revision/ && git commit && git push`.** The notebook pulls
`model_fcns.py` from GitHub (cell 2) and its stale-copy guard now requires `effective_kl_weight`,
`mcnemar_discordant` and `seed_summary`; an unpushed repo stops the run with that message.

1. `code_final.ipynb`, `DATASET = "kermany"`, run all cells. Already set: `SEEDS = [0, 1, 2]`,
   `TRAIN_MODES = [0, 1, 4]`, `E6` off. Trains 12 jobs (seed 0 is skipped as done), in this order:
   original arm seed 1 (modes 0, 1, 4), original seed 2, CLAHE modes 0 and 4 (seeds 1, 2), CLAHE mode 1
   (seeds 1, 2). About 1 GPU-hour each; mode 4 is the slow one. Resumable: if time runs out, stop after
   any job and the summary uses what exists. The first 6 jobs (original arm) are the ones the letter
   cannot do without; the next 4 (CLAHE 0 and 4) cover the Kermany primary endpoint.
2. Same notebook, `DATASET = "rsna"`, run all cells. Same 12 jobs on RSNA.
3. The new cells after the paired contrasts write, per dataset, into `FINAL_ROOT`:
   `seed_summary.json` (R1-4/5/6, R2-4), `mcnemar.json` (R1-5), `table1_lambda_eff.json` (R1-7), and for
   RSNA `supp_table_by_view.md` (R1-3, R2-6). They run on whatever models exist, so they also work on a
   partial E5.
4. Then fill the **[E5]** brackets in `11_Response_R2.md` R2-4 and the E5 sentence in `10_Response_R1.md`
   R1-4/5/6 from `seed_summary.json`; lambda_eff values into R1-7 and R2-3; McNemar correlation into the
   R1-5 sample-size sentence. Letter number to confirm: the deferral gain ("4 to 6 points", from
   `08_Results_Summary.md`) against the `deferral` entries in `test_results.json`.

**Decisions for you** (each has a default already written into the drafts):
- **E6 sensitivity sweep:** off; R1-8 and R2-3 use option (b) (limitation). Note that E6 as coded (`POST_SCALE`)
  varies the INITIAL POSTERIOR sigma, not the prior sigma; a prior-scale sweep would need a new `PRIOR_SCALE`
  knob (not written). Either is about 6 GPU-hours on Kermany; the letter must name the quantity varied.
- **Rotation range:** kept at +/-15 with the defending sentence (R1-9). Changing it means retraining everything.
- **E8 depth ladder (R2-3's "intermediate architectures"):** declined in the R2 draft with reasons. This is the
  one explicit reviewer request tomorrow's run does not cover. Running it needs worker support for
  `last_k_blocks` in `code_final.ipynb` (not written) plus 2 to 4 GPU-hours.
- **Explainability (3.9 / 4.8):** keep only if integrated gradients are re-run on corrected models; else drop.
- **Repo public + revoke the Kaggle API key in `code_select_resnet.ipynb` history** before resubmission (R1-12).

Independent review 2026-11-18 (fresh agent, read-only): 15 findings, all applied (E6 mis-described as a prior sweep;
parameter shares used the 1000-class denominator; by-view cell ran before its producer; unresolved brackets; MC-seed
wording; section numbers). Code added 2026-11-18 (`codes/model_fcns.py`, tests in `test_model_fcns.py`, 41/41 on CPU): `effective_kl_weight`
(R1-7), `mcnemar_discordant` (R1-5), `seed_summary` (E5). `code_final.ipynb`: SEEDS/TRAIN_MODES for E5, job
ordering, four analysis cells, stale guard extended; every new cell dry-run on synthetic predictions.

---

## Phase 1 — code fixes: DONE except 1.5

| item | state | evidence |
|---|---|---|
| **1.1** `set_posterior_sigma`, called in `build_net` after the prior setters | **merged** | `model_fcns.py:93, 275`; test `posterior sigma initialised from weight scale (C1)` |
| **1.2** KL is full-network `reduction="mean"`, dead `KLDivLoss` branch dropped | **merged** | `:402`; tests `KL is full-network mean (C3/C4)`, `mode-0 loss is pure NLL (C5)` |
| **1.3** ⭐ per-sample BN in `mc_predict` **and** `validate` | **merged** | `:431, 879`; tests `mc_predict per-sample BN + state restore`, `validate per-sample BN + state restore` |
| **1.4** `select_hyper`: one search seed, seeded splits, held-out scoring fold | **merged** | `seeded_split`, `fold_split`; tests for both. Mode 0 now searches 3 live dimensions |
| **1.5** `to_bnn_last_k_blocks(net, k)` | **merged 2026-09-21** | `:223`, with `_residual_blocks` and `bayes_param_count`. Exposed as `build_net(last_k_blocks=k)`. Test `depth-ordered ladder: last-k blocks nested + monotone` |

### Verification, 2026-09-21

`test_model_fcns.py` on CPU with synthetic data: **21/21 pass**.

The two regression tests were checked against mutations to confirm they are not vacuous:

- removing the `set_posterior_sigma` call reproduces the original bug exactly. The test fails with
  `got -2.3025851`, which is `log(0.1)`: the placeholder posterior sigma that invalidated the whole
  prior sweep. **One assertion would have caught C1.**
- restoring `last_layer_only=True` makes the KL 205.3 where the full-network mean is 0.555. Test fails.

Also fixed since the register was written, and now stale in `05_FINDINGS_REGISTER.md`:

- **C10** BN `prior_mu` is 1.0, not 1.25. Test `BN prior_mu defaults to 1.0 (C10)` passes. Mark RESOLVED.
- **C19** README doc drift is gone: it says 100 epochs and describes the search correctly as Monte Carlo
  cross-validation, not k-fold. Mark RESOLVED.

**Caveat that matters:** all of this is verified on synthetic 64x64 data on CPU. Nothing has touched a
real X-ray.

### Phase 1.5 — the depth ladder, measured

`to_bnn_last_k_blocks(net, k)` makes the last k residual blocks Bayesian, plus the head, and leaves
everything earlier deterministic. `k=0` reproduces mode 1 exactly, so the ladder is nested: each rung is
a strict superset of the one below. BatchNorm affine stays deterministic by default (mode-3 semantics),
so depth is the only thing that varies. Note this does **not** make BN safe: any `k >= 1` puts a
stochastic conv upstream of BN, so `_has_bayes_backbone` fires and inference still needs the per-sample
path.

Probabilistic parameters as a share of ResNet-50's 25,557,032 weights:

| layer-type ladder | share | | depth ladder | share |
|---|---|---|---|---|
| mode 0 | 0.00% | | k=0 (head) | 0.02% |
| mode 1 | 0.02% | | k=1 | 17.45% |
| mode 2 | 91.77% | | k=2 | 34.89% |
| mode 3 | 91.79% | | k=3 | 58.48% |
| mode 4 | 92.00% | | k=4 | 62.84% |
| | | | k=8 | 80.28% |
| | | | k=16 | 91.75% |

**This is M9 as a measurement rather than an assertion.** The submitted paper's "five-level ladder" is
0 / 0.02 / 91.77 / 91.79 / 92.00: two rungs, then three stacked on top of each other within 0.23
percentage points. The depth ladder interpolates the gap the modes jump over.

**Honest limitation:** the depth ladder is coarse at the bottom. `k=1` is already 17.45%, because
layer4's blocks are the widest in the network, so between the head (0.02%) and one block (17.45%) there
is still nothing. If a reviewer wants resolution below 17%, that needs sub-block granularity (last k
*layers* rather than last k *blocks*), which this function does not do.

---

## Phase 2 — experiments

| # | experiment | state |
|---|---|---|
| **Step 0** | mode-3 sanity run on real data | **PASSED 2026-09-21** (see below) |
| **E1** | calibration budget, `calib_batches` x `T` | **RUN 2026-09-21** (see below) |
| **E2** | BO on endpoints (modes 0 and 4), then match or per-mode | **DONE 2026-09-26**, per-mode, all 5 modes searched (see below) |
| **E3** | final grid, 5 modes x 2 CLAHE | **DONE 2026-09-28** (see "E3 results" below) |
| **E4** | ⭐ central figure: stored vs per-sample BN per mode | **DONE 2026-09-28**, from the E3 models (see below) |
| **E5** | multi-seed, 3 seeds x modes 0/1/4 | not run |
| **E6** | posterior-sigma sweep | not run |
| **E7** | calibration / UQ / clinical on the full test set | **DONE 2026-09-28**, from the E3 models (see below) |
| **E8** | depth-ordered variants, k in {1,2} | unblocked (1.5 merged), not run |
| ~~E9~~ | GroupNorm control | skipped by decision |
| **E10** | RSNA external test: E3 models on RSNA, no retraining (R1-3) | **DONE 2026-10-04** (see below) |
| **E11** | train the same grid on RSNA (R1-3, reviewer 1's "another dataset") | planned (see Next action) |
| **E12** | reverse external test: E11 (RSNA-trained) models on Kermany, no retraining | **DONE 2026-10-08** (see below) |

The notebook scaffolding for Step 0 through E2 exists in `code_bo_matched.ipynb`. It has never been
executed.

**Gate:** Step 0 is one mode-3 model on real data. Val accuracy at ~0.50 with `pred_pos` pinned at 0.00
or 1.00 means the inference fix is not reaching that path: stop, do not run BO. Well above 0.50 means
corrected inference works end to end and E1 can start.

---

## Step 0 and E1 — measured 2026-09-21 (A100)

### Step 0: the gate passed, and the mechanism reproduces on real X-rays

Mode 3, 8 epochs, ~141 s/epoch. `val_acc` climbed 0.833 -> 0.901, no divergence. Then, same weights:

| inference path | accuracy | frac_pred_positive |
|---|---|---|
| corrected (per-sample BN) | **0.9426** | 0.686 |
| stored BN statistics | 0.7170 | **1.000** |

**Read the 0.717 carefully.** `frac_pred_positive = 1.000` means the broken path labels EVERY image
pneumonia. The collapse is total, exactly as S6 describes. The accuracy is 0.717 only because that is
the prevalence of the positive class in this split (375 of 523 images = 71.70%).

This reconciles with July's 0.500: same total collapse, measured on a balanced 50/50 set where
all-positive scores 0.500. **It is not a milder collapse.** Consequences for E4:

- Accuracy alone understates the artifact by an amount that depends on the split: it reads 0.226 here,
  ~0.44 on a balanced set, ~0.32 on the official 624-image test set (62.5% positive). Report balanced
  accuracy or F1 alongside, and carry `frac_pred_positive` as the diagnostic -- "1.000" is unambiguous
  where an accuracy delta is not.
- **AUROC may hide the collapse entirely**, since it is threshold-free and never looks at argmax. Say so
  before a reviewer asks "why not just report AUROC".

### E1: there is no knee, and that is the result

12 configurations, `calib_batches` in {1,2,4,8} x `T` in {4,8,16}. Accuracy spans 0.9197 to 0.9407.

**The entire grid spans 10 images out of 523.** The three T curves disagree about the direction, and
the steepest trend belongs to T=4, the noisiest cell, sloping the wrong way. Accuracy has already
saturated at 32 calibration images. NLL agrees: 0.178-0.214, no pattern.

Cost is driven by T, not calibration: T=4 -> T=16 triples runtime, while 32 -> 256 calibration images
adds ~8%. (The 204 s at T=4/cb=1 is first-call warm-up; the same cell runs in 87 s later.)

**Decision: `CALIB_BATCHES = 2`** (64 images). The data supports 1 through 8 equally; 2 matches
`validate()`'s default so BO and evaluation stay consistent.

**Claimable:** BN recalibration needs only ~32-64 images per weight sample, and the correction is
insensitive to both the calibration budget (32-256 images) and MC samples (4-16). A fix that needs no
tuning is far more adoptable than one that needs a schedule. The figure needs repeats for error bars
before it goes in the paper, or a reviewer will ask why the T=4 line slopes down.

**O1 answered:** more calibration data does not close a residual gap. There is no visible gap -- this
run reaches 0.93-0.94, not 0.80.

**St3 is biting, now.** ECE ranges 0.0408 to 0.0658 and worsens monotonically with calibration data for
both T=4 and T=8, and rises with T at nearly every budget. That is backwards from theory: averaging more
MC samples should soften overconfidence, not worsen it. But 15 equal-width bins on 523 samples at ~93%
accuracy puts almost all mass in one or two bins, so the estimator is not trustworthy enough to act on.
**Implement equal-mass binning, then re-read this table.** Do not choose a budget on ECE now.

**Also note:** T=4/cb=1 is the best cell on accuracy, NLL and ECE simultaneously, and it is the noisiest
configuration in the grid. That is a lucky draw. Do not quote it.

### Measured cost, for planning

141 s/epoch for a Bayesian backbone on an A100. E2 as configured (`ITERATIONS=30`, `FOLDS=3`, 20 epochs
per fold, hardcoded in `select_hyper`) is **30 x 3 x 20 x 141 s = ~70 hours for mode 4 alone**. Mode 0 is
cheaper (no weight sampling, `val_iter=1`) but still substantial. **Decide the budget before
launching.** E1 cannot reduce this:
validation is a small slice of each epoch, and the cost is the training forward passes.

---

## E2: first attempt (v1) and the resume bug, 2026-09-22

**What happened.** Sessions died after ~3 h, not 24 h. v1 finished 2 evaluations for mode 0 and 1 for
mode 4. Measured cost per evaluation (3 folds x 20 epochs): mode 0 ~1.6 h, mode 4 ~2.4 h.

**The resume replayed finished work.** On restart, `select_hyper` handed skopt the finished points and
let it redraw the random initial design, from the same seed, from the start. Mode 0 re-ran point 1
(SGD, b32, lr 2.110e-03) right after resuming. Reproduced exactly against the Colab logs. Worst case:
a session that finishes only one evaluation re-runs point 1 forever. Mode 4, at 2.4 h per evaluation
and ~3 h sessions, was headed there.

**Fixed** in `model_fcns._resumable_bo`, 2026-09-22:

- The initial design is drawn once; a restart skips points already scored. Tested: a search killed
  after every evaluation visits exactly the same points as one never interrupted.
- Finished folds of an interrupted evaluation are kept (`fold_cache_{mode}.json`), so a death
  mid-evaluation loses at most one fold (~47 min for mode 4), not the whole evaluation.
- Checkpoint writes are atomic.
- Also fixed: the Step 5 `kl_portion` sweep scored modes 2/3/4 with stored BN statistics (no
  `calib_loader`), i.e. it would have picked `kl_portion` from a collapsed predictor.

Tests 25/25, including 4 new; each new test fails when its bug is put back.

**Restarted as v2** (`params/clahe_pretrained_empirical_v2/`): `ITERATIONS=20`, `LR_BOUNDS=(1e-6, 1e-1)`
(was 1e-10: v1 spent 1.6 GPU-hours on lr=4.5e-9, F1 0.46). v1 is kept as a record; do not mix it in.

**For the Methods section**, two things changed and must be described as they now are:

- Acquisition function is **expected improvement**, not skopt's default `gp_hedge`, whose adaptive
  state cannot survive a restart (a search that depends on when Colab disconnects is not reproducible).
- The 10-point initial design is **identical for modes 0 and 4** on optimizer / batch / lr. Before,
  only the first point was shared (C12 was only partly true).

**Decided 2026-09-22: shrunk image cache, from Step 2 on.** The last session was not an A100
(2 CPUs, ~15 GB GPU), and the cache held full-resolution PNGs, decoded on every training step only to
be cropped to 224. Measured per image (decode + train augmentation, 1 CPU): **62 ms full resolution vs
4.3 ms shrunk (~14x)**. 62 ms on 1 core is ~31 ms on Colab's 2, which matches the 23-33 ms per image
seen in the v1 logs, so decoding, not the GPU, was what set epoch time.

- CLAHE still runs at full resolution; only then is the image shrunk to a 256-px short side (aspect
  kept, never upscaled). Shrinking first would change the CLAHE output itself.
- What the model sees differs by ~1 gray level on average (p99 4, max 8, on synthetic X-ray-like
  images), smaller than the noise training adds on purpose (Gaussian std ~1.8 levels,
  brightness/contrast jitter up to ~25). Tested: `t_shrunk_cache_matches_full_resolution`.
- Built once, archived to Drive as one tar (`clahe_cache/clahe_clip3_tile8x8_s256/train.tar`),
  unpacked to the runtime's local disk each session (`fcns.ensure_local_cache`).
- Step 0 and Step 1 were measured on the full-resolution cache; every run from Step 2 on uses the
  shrunk one. **`code_final` must use the same cache** (`ensure_local_cache`, `short_side=256`)
  when it is rewritten, or the final grid would not match the search that tuned it.
- For the Methods section: images are CLAHE-processed at native resolution, then downsampled to a
  256-pixel short side before augmentation.

---

## E2 results: endpoints searched, design decided (2026-09-24)

v2 search, 20 settings x 3 folds per mode. Scores are F1 on held-out scoring folds from the training
data, not the test set, and each "best" is the best of 20, so it is optimistic.

| | best F1 | best setting | settings >= 0.98 | settings < 0.90 |
|---|---|---|---|---|
| mode 0 | **0.9901** | SGD, batch 8, lr 0.1 | 10 of 20 | 3 |
| mode 4 | **0.9764** | Adagrad, batch 16, lr 8.9e-3, kl 0.093 | 0 of 20 | 6 |

- **Mode 4 needs a higher learning rate.** Below lr 1e-4, mode 0 still scores 0.95-0.98; mode 4
  scores 0.43-0.91. Reportable: Bayesian backbones need different optimisation.
- **`kl_portion` barely moves accuracy (hint for O4).** Mode 4's five best settings span kl
  0.0002-0.3 and all score 0.965-0.976. Not proof: lr and optimizer vary at the same time.
- **Fold-to-fold noise:** SD ~0.003 (mode 0), ~0.005 (mode 4).

**Decision: per-mode.** The Step 3 rule says the endpoints disagree (different optimizer; lr >10x
apart). The direct check agrees: mode 0 at mode 4's best setting scores 0.9845 vs 0.9901 at its own
best, on the same folds (lower on 2 of 3), about 40% of the gap between the two modes. Matching would
handicap the baseline, which our own replies to R1-7 and R2-4 promise we no longer do. No reviewer
asked for matched settings; R2-3 asks only that mode 4 not be handicapped, which per-mode also meets.

- Modes 1, 2, 3 get the same search (Step 4b, same worker, seed, folds, budget, lr bounds).
- Step 5 (`kl_portion` sweep) is dropped: each search already tunes `kl_portion`.
- **Manuscript:** strike "the degree of Bayesian parameterization was varied while all other model
  components were held constant" (M10). Say each mode was tuned independently under an identical
  protocol and budget, and report the selected settings.
- Minor: one mode-4 fold (SGD, batch 64, lr 0.1) logged a NaN score_loss with normal accuracy. It does
  not affect the search (scored on F1); watch for it in final evaluation.

---

## E2 results: all five modes, 2026-09-26

Same protocol for every mode: 20 settings x 3 folds, F1 on the held-out scoring folds, best of 20
(so optimistic). Fold-to-fold SD ~0.003-0.005.

| | best F1 | selected setting | found at |
|---|---|---|---|
| mode 0 | 0.9901 | SGD, batch 8, lr 0.1 | (2026-09-24) |
| mode 1 | **not seen** | SGD, batch 64, lr 0.020, kl 4.8e-4 | shared start point #6 |
| mode 2 | 0.9818 | Adagrad, batch 16, lr 8.9e-3, kl 0.093 | shared start point #7 |
| mode 3 | 0.9802 | Adam, batch 16, lr 5.5e-4, kl 2.7e-3 | guided point #15 |
| mode 4 | 0.9764 | Adagrad, batch 16, lr 8.9e-3, kl 0.093 | shared start point #7 |

- **Mode 1's log was empty**, so its scores are not checked yet. Read them from `checkpoint_1.pkl`
  (the status cell in `code_bo_matched` prints them).
- **Mode 0 vs the Bayesian backbones: ~0.01.** 2-3x the fold noise, likely real.
- **Modes 2, 3, 4 differ by 0.002-0.005: inside the noise.** Do not rank them from the search.
  E3/E5 decide.
- **One setting fits all Bayesian backbones.** Start point #7 is best for modes 2 and 4 and
  scores 0.9779 for mode 3. The choice is robust, not a lucky draw.
- **The guided half added little** (mode 2: nothing beat the 10 start points; mode 3: +0.002).
  The good region is easy to find: adaptive optimizers, lr ~5e-4 to 1e-2. 20 evaluations were
  enough.
- **Failures:** lr < ~1e-4 does not learn in 20 epochs (F1 0.3-0.6). Adam/RMSprop at lr >= 0.04
  diverge (F1 0).
- **NaN score_loss again** (mode 2 #10 fold 2, mode 3 #5 folds 2-3), normal accuracy. Cause:
  float16 evaluation, logits past 65504 -> inf -> NaN. Fixed 2026-09-26, see below.
- **Cost:** 0.4-0.5 h per evaluation with the shrunk cache (was ~2.4 h for mode 4).

---

## code_final rewritten, 2026-09-26

The notebook dated from 2026-07-09, before every audit fix. As it was, it would have trained on
the pre-audit hyperparameters and possibly reused pre-audit models and predictions. Changes:

- **Inputs:** `revision_2026/params/clahe_pretrained_empirical_v2/`, read with `unpack_gp`
  (the old unpacking crashed on mode 0's 3-D search space).
- **Original-image arm uses the CLAHE-tuned settings** (decided 2026-09-26). The search ran on
  CLAHE only; a second search would cost ~40 GPU-hours. **Methods must say so.**
- **Outputs:** all under `revision_2026/final/<prior>/`. The old `saved_models/` and `eval_cache/`
  would have been reused silently (job skip, warm start, cached predictions).
- **Same image cache as the search:** 256-px shrunk cache on local disk, both CLAHE arms, train
  and test.
- **Seeds:** `set_seed`; job ids `<mode>_<CLAHE|original>[_s<seed>]`. E3 is seed 0 of E5, so E5
  only adds seeds 1 and 2.
- **Validation set:** 100 images per class (was 50), fixed seed 79, the same for every model. It
  now also fits the temperature and picks the operating point.
- **Evaluation:** corrected inference with BN calibration (64 images per draw, the E1 setting),
  T=50. For modes 2-4 the same weights also go through stored BN statistics (E4). Reports
  `balanced_accuracy` and `frac_pred_positive` next to accuracy, temperature-scaled metrics,
  operating points, deferral curves, inference cost, and paired contrasts: each mode vs mode 0,
  the CLAHE effect per mode, and the CLAHE x mode interaction (R1-2). All exploratory unless
  pre-specified as the primary endpoint.
- **Resources:** worker count and parallel jobs sized from the runtime (was hardcoded 12 / 3).
- **Evaluation runs in bfloat16 (or float32), never float16** (`_eval_autocast`). Training is
  unchanged (float16 + GradScaler), as tuned. Step 0 / E1 were measured in float16; the change
  only removes overflow.

Tests: 38/38 on CPU (10 new). Each new test fails when its bug is put back. The whole notebook
was also run end to end on synthetic data (tiny images, 1 epoch, all 10 jobs).

**Primary endpoint, pre-specified 2026-09-26 before any test result:** paired test-set F1
difference, mode 4 - mode 0, CLAHE arm. Every other comparison is exploratory. The contrast
cell prints it first.

For the Methods section: final models train up to 100 epochs with plateau early stopping; the
best-validation-loss checkpoint is kept. GPU runs are close but not bit-identical (cuDNN
autotuning stays on).

---

## E3 / E4 / E7 results: Kermany, 2026-09-28

Seed 0, 5 modes x 2 CLAHE, 624 test images. Files: `revision_2026/final/pretrained_empirical/`
(`test_results.json`, `test_contrasts.json`, `train_res.json`).

| model | F1 | AUROC | bal. acc | ECE (mass) | ECE after temp. scaling |
|---|---|---|---|---|---|
| 0 original | 0.939 | 0.983 | 0.897 | 0.054 | 0.027 |
| 1 original | 0.946 | 0.979 | 0.912 | 0.028 | 0.022 |
| 2 original | 0.940 | 0.986 | 0.899 | 0.031 | 0.023 |
| 3 original | 0.943 | 0.981 | 0.907 | 0.029 | 0.028 |
| 4 original | 0.940 | 0.979 | 0.900 | 0.025 | 0.024 |
| 0 CLAHE | 0.920 | 0.984 | 0.856 | 0.088 | 0.058 |
| 1 CLAHE | 0.912 | 0.974 | 0.841 | 0.095 | 0.075 |
| 2 CLAHE | 0.920 | 0.980 | 0.860 | 0.045 | 0.033 |
| 3 CLAHE | 0.922 | 0.982 | 0.865 | 0.061 | 0.047 |
| 4 CLAHE | **0.945** | 0.981 | **0.910** | 0.027 | 0.027 |

- **Primary endpoint met:** F1 mode 4 - mode 0, CLAHE = **+0.025** (95% CI +0.008 to +0.042).
  The fully Bayesian model no longer fails once BN inference is fixed.
- **Original images: every mode ties with mode 0 on F1** (all CIs include 0).
- **Calibration:** Bayesian backbones beat mode 0 on ECE (about -0.025 on original images, CIs exclude 0).
  **But temperature scaling takes mode 0 from 0.054 to 0.027**, which closes most of the gap (St5).
- **E4, stored BN statistics on the same weights:** modes 2-3 collapse to one class (balanced acc 0.50),
  mode 4 drops to 0.71-0.78 (vs 0.90-0.91 corrected). This is the central figure.
- **CLAHE lowers F1 by 0.02-0.03 for modes 0-3**; no effect on mode 4.
- **Cost (St6), A100:** mode 0 0.6 ms/image, mode 1 25 ms, modes 2-4 about 3 s (50 draws + BN calibration).

---

## E10 results: RSNA external test, no retraining, 2026-10-04

`code_external_rsna.ipynb`. All 14,863 RSNA images (8,851 Normal / 6,012 Lung Opacity; "No Lung
Opacity / Not Normal" excluded). BN calibration, temperature and thresholds from Kermany only. Files:
`rsna_test_results.json`, `rsna_test_contrasts.json`, `rsna_by_view.json`. All contrasts exploratory.

| model | AUROC Kermany -> RSNA | RSNA bal. acc | RSNA sens / spec | ECE Kermany -> RSNA |
|---|---|---|---|---|
| 0 original | 0.983 -> **0.942** | 0.821 | 0.95 / 0.69 | 0.054 -> 0.150 |
| 1 original | 0.979 -> 0.921 | 0.804 | 0.94 / 0.66 | 0.028 -> **0.077** |
| 2 original | 0.986 -> 0.916 | 0.738 | 0.96 / 0.52 | 0.031 -> 0.204 |
| 3 original | 0.981 -> 0.919 | **0.847** | 0.87 / 0.82 | 0.029 -> 0.085 |
| 4 original | 0.979 -> 0.894 | 0.753 | 0.93 / 0.58 | 0.025 -> 0.142 |
| 0 CLAHE | 0.984 -> 0.928 | 0.710 | 0.98 / 0.44 | 0.088 -> 0.294 |
| 1 CLAHE | 0.974 -> 0.930 | 0.826 | 0.94 / 0.72 | 0.095 -> 0.155 |
| 2 CLAHE | 0.980 -> 0.897 | 0.672 | 0.97 / 0.37 | 0.045 -> 0.271 |
| 3 CLAHE | 0.982 -> 0.906 | 0.737 | 0.96 / 0.52 | 0.061 -> 0.207 |
| 4 CLAHE | 0.981 -> 0.868 | 0.709 | 0.95 / 0.47 | 0.027 -> 0.213 |

- **Every model drops** (AUROC about 0.98 -> 0.87-0.94). Mode 0 original transfers best on AUROC.
- **Models over-call pneumonia:** RSNA is 40% positive, Kermany 74%. Most models flag 55-77% as positive,
  so sensitivity stays high and specificity falls.
- **Modes 1 and 3 keep the best calibration** (original: ECE 0.08-0.09 vs 0.15 for mode 0).
- **Uncertainty rises on RSNA for every model, mode 0 included**, and is higher on errors. Deferring the
  20% most uncertain raises accuracy 3-5 points for all models; mutual information is no better than
  1 - max prob.
- **CLAHE hurts on RSNA** for every mode except mode 1, mostly through calibration.
- **View shortcut:** AP is 74% positive, PA 16%. Within one view AUROC is lower (mode 0 original:
  0.94 overall, 0.92 AP, 0.88 PA). Report per-view numbers.
- With n = 14,863 almost every CI excludes 0: judge by effect size.

---

## E12 results: RSNA-trained models on Kermany, 2026-10-08

`code_external_kermany.ipynb`. All 5,856 Kermany images (73% positive). BN calibration, temperature and
thresholds from RSNA only. Files in `final_rsna/pretrained_empirical/`: `kermany_test_results.json`,
`kermany_test_contrasts.json`, `mode3_check.json`, `kermany_trained_vs_transferred.json`. All exploratory.

| model | AUROC | bal. acc | pred. positive | spec | ECE (mass) |
|---|---|---|---|---|---|
| 0 original | 0.895 | 0.793 | 0.73 | 0.70 | 0.071 |
| 1 original | 0.887 | 0.798 | 0.58 | 0.86 | 0.061 |
| 2 original | 0.910 | 0.555 | 0.97 | 0.11 | 0.193 |
| 3 original | **0.913** | 0.682 | 0.88 | 0.39 | 0.090 |
| 4 original | 0.840 | 0.567 | 0.96 | 0.14 | 0.161 |
| 0 CLAHE | 0.908 | **0.826** | 0.66 | 0.82 | 0.053 |
| 1 CLAHE | 0.912 | 0.792 | 0.48 | 0.95 | 0.086 |
| 2 CLAHE | 0.879 | 0.643 | 0.89 | 0.32 | 0.078 |
| 3 CLAHE | 0.858 | 0.615 | 0.92 | 0.25 | 0.122 |
| 4 CLAHE | 0.903 | 0.715 | 0.85 | 0.46 | **0.026** |

- **Mode 3 is not best both ways.** E10: mode 3 original best balanced accuracy. E12: best AUROC
  (vs mode 0 +0.018, CI excludes 0) but balanced accuracy 6th of 10 (vs mode 0 -0.111).
- **Bayesian backbones (modes 2-4) over-call pneumonia on Kermany:** 85-97% predicted positive, specificity
  0.11-0.46. Modes 0/1 stay near the true rate. AUROC is similar, so ranking survives; the outputs shift.
  RSNA-chosen Youden thresholds do not fix it. Same pattern in E10, where mode 3 original was the exception.
- **Temperature fitted on RSNA val is ~1 for modes 2-4:** they look calibrated in-domain and become
  overconfident only under shift.
- **Same 624 test images, RSNA-trained vs Kermany-trained:** AUROC drops 0.05-0.12 for every model;
  balanced accuracy drops 0.04-0.12 for modes 0/1, 0.13-0.27 for modes 2-4.

---

## Owed before the final grid, not after

These are all evaluation-side. Running E3 or E7 without them means running them twice.

| id | what | state |
|---|---|---|
| **St5** | ⭐ temperature-scaling baseline | **done 2026-09-26** (`fit_temperature`, `apply_temperature`; fitted on validation). Was absent. If a temperature-scaled mode 0 matches mode 1's ECE, the clinical argument collapses, and a reviewer will ask |
| **St6** | inference cost: latency, FLOPs, memory | **done 2026-09-26** (`inference_cost`, includes per-draw BN calibration). Was absent. This is the one axis where mode 1 wins outright |
| **St3** | equal-mass ECE binning | **done 2026-09-26** (`m_ece_mass`, reported as `ece_mass`; `ece` kept). Was absent. `m_ece` is 15 equal-width bins on 624 samples at ~95% accuracy, so nearly all mass lands in one bin |
| **C16** | operating-point selection under asymmetric clinical loss | **done 2026-09-26** (`select_threshold`: Youden and sensitivity >= 0.95, chosen on validation). Was partial. `threshold` is a parameter but defaults to 0.5 and nothing selects it. The manuscript's promise to report operating characteristics is currently false |
| **C14** | mode-0 deferral on max-probability confidence | **done 2026-09-26** (`deferral_curve` on 1 - max prob, entropy, and BALD for Bayesian modes only). Was absent. No deferral curve exists. `mc_predict` forces T=1 for a deterministic model, so BALD is 0 by construction and any epistemic comparison against mode 0 is rigged |

---

## Phase 4 — the editor

**Not contacted. By decision: results first, then email.** This reverses the ordering in `04_PLAN.md`,
which put the email before E2.

---

## Next action

1. Check mode 1's search scores (`checkpoint_1.pkl`).
2. ~~Run `code_final`~~ done 2026-09-28. ~~RSNA external test~~ done 2026-10-04.
3. **E11, train on RSNA** (decided 2026-10-05):
   - **Split done 2026-10-05:** `codes/split_rsna.py` (tests: `test_split_rsna.py`, 9/9) wrote
     `codes/rsna_split.csv`, seed 79. Same two classes as Kermany ("No Lung Opacity / Not Normal"
     not used). Test = 20% of every label x view stratum: **2,973** (1,770 NORMAL / 1,203 PNEUMONIA,
     RSNA's own 40% positive). Train = random sample matching the Kermany train pool exactly:
     **1,349 NORMAL + 3,883 PNEUMONIA = 5,232** (same size and same 74% positive);
     `balanced_val_split` then holds out 100 per class. Remaining 6,658 images unused.
     On Colab: `split_rsna.py labels.csv rsna_split.csv --materialize <unpacked rsna_test> <dst>`.
   - **View shortcut is strong in the training sample:** PNEUMONIA is 78% AP, NORMAL 19% AP. Report
     per-view results for E11 as for E10.
   - **Done 2026-10-05:** one `DATASET = "kermany" | "rsna"` switch in `code_final` (default
     "kermany": E3 paths unchanged). New cells: RSNA prep (validates the committed `codes/rsna_split.csv`
     against `labels.csv` with `validate_split`, which is the source of truth; unpacks only the 8,205
     used images; builds `/content/rsna_split/{train,test}` as symlinks, atomically), view check,
     transferred-vs-trained. Code review + dry-run on placeholder files passed 2026-10-05
     (`test_split_rsna.py` 12/12; Kermany paths unchanged). RSNA gets **its own cache folders**
     (`ensure_local_cache` keys on the split name only, so an RSNA `train` would overwrite Kermany's
     cache archive) and **its own `FINAL_ROOT`** (the worker skips jobs with an existing `trainres_*`
     and warm-starts from `best_*`, so a shared folder would return Kermany models):
     `clahe_cache_rsna/`, `/content/cxr_cache_rsna`, `revision_2026/final_rsna/`. Asserted in the notebook.
   - Reuse the Kermany hyperparameters (state in Methods).
   - **RSNA primary endpoint, pre-specified 2026-10-05 before any RSNA-trained result:** the same
     contrast as Kermany, paired test-set F1 difference, mode 4 - mode 0, CLAHE arm. All else exploratory.
   - **To run:** commit + push `split_rsna.py`, `rsna_split.csv`, `code_final.ipynb` (Colab pulls them
     from GitHub); set `DATASET = "rsna"`; run all cells. About 59 GPU-hours of jobs, as for E3.
   - Compare transferred vs RSNA-trained models on the RSNA test split only (filter the E10 predictions
     by file name, no rerun). E10 on all 14,863 images stays the main external-validation result.
   - Training size **decided 2026-10-05: size-matched to Kermany** (only the population differs, and
     the Kermany-tuned hyperparameters stay valid). Full pool optional later, modes 0/1 only.
   - Optional: "No Lung Opacity / Not Normal" as a hard-negative probe at evaluation only
     (needs `prep_rsna.py` to convert those images; no training).
4. **E12, RSNA-trained models on Kermany** (added 2026-10-07; run after E11): `code_external_kermany.ipynb`.
   Checks if the E10 findings (mode 3 best balanced accuracy, modes 1/3 best calibration) hold in
   the reverse direction.
   - Test set: all 5,856 Kermany images (train + test), as E10 used all RSNA. None was seen by the
     RSNA-trained models. `KERMANY_EVAL_SPLITS = ("test",)` gives the 624 only.
   - BN calibration, temperature and thresholds from RSNA train/val only (E11's validation set).
   - Little prevalence shift this way: RSNA train sample is 74% positive, Kermany 73% (all) / 62.5% (test).
   - Kermany has several images per patient; the bootstrap resamples images, so CIs are a bit narrow.
   - Outputs in `final_rsna/.../`: `kermany_test_results.json`, `kermany_test_contrasts.json`,
     `mode3_check.json` (E3/E10/E11/E12 ranking of all 10 models + paired mode 3 vs each mode on
     both external sets), `kermany_trained_vs_transferred.json` (same 624 test images).
   - Dry run on synthetic data (CPU, tiny images, fake checkpoints) passed 2026-10-07.
   - All contrasts exploratory.
5. E5: **set in the notebook 2026-11-18** (`SEEDS = [0, 1, 2]`, `TRAIN_MODES = [0, 1, 4]`); see "Run tomorrow" at the top.
6. Response letters: done in `10_Response_R1.md` and `11_Response_R2.md` (2026-11-18); `01_Response_to_Reviewers.md` is superseded where they differ.
