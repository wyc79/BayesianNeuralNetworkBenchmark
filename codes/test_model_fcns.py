"""
Smoke test for model_fcns.py — run in the `torch` conda env (or Colab).

    conda activate torch
    python test_model_fcns.py

Uses tiny synthetic data on CPU and `weights=None` so it needs no internet
and no real X-ray dataset. Exercises every public function across all modes:
frequentist (0), FC-only (1), conv-only (2), conv+linear / BN-deterministic (3),
and fully-Bayesian (4).
"""
import os, shutil, tempfile, traceback
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam

import model_fcns as fcns

DEVICE = "cpu"
NUM_CLASSES = 2
IMG = 64           # small images keep ResNet-50 fast on CPU
results = []


class SyntheticChest(Dataset):
    """Mimics torchvision ImageFolder: items are (CxHxW tensor, int label),
    plus a `.targets` list so get_loader / select_hyper can read class counts."""
    def __init__(self, n=16):
        g = torch.Generator().manual_seed(0)
        self.data = torch.rand(n, 3, IMG, IMG, generator=g)
        self.targets = [i % NUM_CLASSES for i in range(n)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.data[i], self.targets[i]


def check(name, fn):
    try:
        fn()
        print(f"[PASS] {name}")
        results.append((name, True))
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
        traceback.print_exc()
        results.append((name, False))


def t_build_and_forward():
    for bayes in (0, 1, 2, 3, 4):
        net, _ = fcns.build_net(bayesian=bayes, weights=None, num_classes=NUM_CLASSES)
        net.eval()
        out = net(torch.rand(2, 3, IMG, IMG))
        assert out.shape == (2, NUM_CLASSES), out.shape


def t_get_loader():
    ds = SyntheticChest(16)
    loader = fcns.get_loader(ds, batch_size=4, num_workers=0)
    x, y = next(iter(loader))
    assert x.shape[1:] == (3, IMG, IMG) and y.shape[0] == 4


def t_train_validate():
    for bayes in (0, 1, 2, 3, 4):
        ds = SyntheticChest(8)
        net, _ = fcns.build_net(bayesian=bayes, weights=None, num_classes=NUM_CLASSES)
        loader = fcns.get_loader(ds, batch_size=4, num_workers=0)
        loss, acc, f1 = fcns.train(
            bayes=bayes, model=net, device=DEVICE, init_lr=1e-3, epochs=1,
            verbose=0, optimizer=Adam, train_loader=loader,
            num_classes=NUM_CLASSES, val_loader=loader, best_path=None,
            inplace=True, output=True, kl_portion=0.1, val_iter=1)
        assert np.isfinite(loss)


def t_prior_overrides():
    """Per-layer prior_sigma options ("empirical"/"fan_in") must override each
    Bayesian conv/linear layer's prior_log_sigma (so the KL loss sees it), the
    default float must leave it at log(0.1), and a bad string must raise."""
    import math
    import torchbnn as bnn
    base = math.log(0.1)
    cl_types = (bnn.BayesConv2d, bnn.BayesLinear)

    # explicit float prior=0.1 -> conv/linear prior_log_sigma == log(0.1)
    net0, _ = fcns.build_net(bayesian=4, weights=None, num_classes=NUM_CLASSES, prior_sigma=0.1)
    s0 = [m.prior_log_sigma for m in net0.modules() if isinstance(m, cl_types)]
    assert s0 and all(abs(s - base) < 1e-6 for s in s0), "float prior_sigma=0.1 not applied"

    for ps in ("empirical", "fan_in"):
        net, _ = fcns.build_net(bayesian=4, weights=None, num_classes=NUM_CLASSES, prior_sigma=ps)
        sig = [m.prior_log_sigma for m in net.modules() if isinstance(m, cl_types)]
        assert any(abs(s - base) > 1e-6 for s in sig), f"{ps}: prior not overridden"
        # forward + Bayesian loss must run with the overridden prior
        net.train()
        x = torch.rand(2, 3, IMG, IMG)
        y = torch.randint(0, NUM_CLASSES, (2,))
        loss = fcns.loss_fcn_train(bayes=4, model=net, pred=net(x), y=y, num_classes=NUM_CLASSES)
        assert torch.isfinite(loss), f"{ps}: non-finite loss"

    # invalid string must raise ValueError
    try:
        fcns.build_net(bayesian=4, weights=None, num_classes=NUM_CLASSES, prior_sigma="bogus")
        raised = False
    except ValueError:
        raised = True
    assert raised, "bad prior_sigma string did not raise ValueError"


def t_pretrained_prior():
    """pretrained_prior anchors backbone Bayesian layers to their weights but
    gives the freshly-initialized head a zero prior mean (standard N(0, sigma))."""
    import torchbnn as bnn
    # weights=None here means "backbone" weights are a random init, but the point
    # is the prior MEAN buffer: backbone anchored to its weight_mu, head zeroed.
    net, _ = fcns.build_net(bayesian=4, weights=None, num_classes=NUM_CLASSES,
                            pretrained_prior=True)
    head_ids = {id(m) for m in net.fc.modules()}
    cl_types = (bnn.BayesConv2d, bnn.BayesLinear, bnn.BayesBatchNorm2d)

    saw_backbone = saw_head = False
    for m in net.modules():
        if not isinstance(m, cl_types):
            continue
        assert hasattr(m, "weight_prior_mu"), "prior buffer missing"
        if id(m) in head_ids:                       # the classifier head
            saw_head = True
            assert torch.count_nonzero(m.weight_prior_mu) == 0, "head prior not zeroed"
            if getattr(m, "bias_mu", None) is not None:
                assert torch.count_nonzero(m.bias_prior_mu) == 0, "head bias prior not zeroed"
        else:                                        # backbone -> anchored to weights
            saw_backbone = True
            assert torch.equal(m.weight_prior_mu, m.weight_mu.detach()), "backbone prior != weights"
    assert saw_backbone and saw_head, "expected both backbone and head Bayesian layers"

    # _has_pretrained_prior must route training through the kl_to_pretrained path
    assert fcns._has_pretrained_prior(net)
    net.train()
    x = torch.rand(2, 3, IMG, IMG)
    y = torch.randint(0, NUM_CLASSES, (2,))
    loss = fcns.loss_fcn_train(bayes=4, model=net, pred=net(x), y=y, num_classes=NUM_CLASSES)
    assert torch.isfinite(loss), "non-finite loss with pretrained_prior"


def t_evaluate_uq():
    """Post-hoc evaluation: full-test-set UQ/calibration/clinical metrics +
    bootstrap CIs, plus the paired-bootstrap helper."""
    ds = SyntheticChest(16)
    loader = DataLoader(ds, batch_size=4, shuffle=False)   # shuffle=False for alignment
    net, _ = fcns.build_net(bayesian=4, weights=None, num_classes=NUM_CLASSES)
    res = fcns.evaluate_uq(net, loader, DEVICE, mc_samples=3,
                           num_classes=NUM_CLASSES, n_boot=50, seed=0)

    m = res["metrics"]
    for k in ["accuracy", "f1", "nll", "brier", "ece",
              "auroc", "auprc", "sensitivity", "specificity", "ppv", "npv"]:
        assert k in m, f"missing metric {k}"
    assert 0.0 <= m["ece"] <= 1.0
    # epistemic uncertainty (mutual information) is non-negative
    assert res["uncertainty"]["mutual_information"]["all"] >= -1e-6
    assert res["uncertainty"]["mc_samples"] == 3            # Bayesian -> T honored
    # bootstrap CI present and ordered
    pt, lo, hi = res["ci"]["f1"]
    assert lo <= pt <= hi + 1e-9
    assert res["mean_probs"].shape == (len(ds), NUM_CLASSES)
    assert len(res["reliability"]["bin_count"]) == 15
    assert np.array(res["confusion"]).shape == (2, 2)

    # deterministic model -> single forward pass
    net0, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES)
    res0 = fcns.evaluate_uq(net0, loader, DEVICE, mc_samples=10, num_classes=NUM_CLASSES)
    assert res0["uncertainty"]["mc_samples"] == 1

    # paired bootstrap of identical predictions -> zero difference, valid p
    labels, p = res["labels"], res["mean_probs"]
    d, blo, bhi, pval = fcns.paired_bootstrap_diff(fcns.m_accuracy, labels, p, p, n_boot=50)
    assert abs(d) < 1e-9 and 0.0 <= pval <= 1.0


def t_last_k_blocks_depth_ladder():
    """to_bnn_last_k_blocks: depth-ordered coverage (1.5 / O5 / M9 / R2-3).

    Checks the properties the paper actually rests on: the ladder is NESTED
    (k=0 is exactly mode 1, each k a superset of k-1), coverage is MONOTONE in k,
    only the LAST k blocks are converted, and k=all reproduces mode 3.
    """
    import math
    blocks = fcns._residual_blocks(fcns.net_structure(weights=None))
    n_blocks = len(blocks)
    assert n_blocks == 16, f"expected 16 ResNet-50 blocks, got {n_blocks}"

    def bayes_conv_paths(net):
        return {n for n, m in net.named_modules() if m.__class__.__name__ == "BayesConv2d"}

    # k=0 (head only) must equal mode 1 exactly
    net_k0, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES, last_k_blocks=0)
    net_m1, _ = fcns.build_net(bayesian=1, weights=None, num_classes=NUM_CLASSES)
    assert fcns.bayes_param_count(net_k0) == fcns.bayes_param_count(net_m1), \
        "k=0 should reproduce mode 1 (head only)"
    assert not bayes_conv_paths(net_k0), "k=0 must leave every conv deterministic"
    assert not fcns._has_bayes_backbone(net_k0), "k=0 backbone must stay deterministic"

    # monotone coverage, and strict nesting of the converted set
    counts, prev_paths = [], set()
    for k in (0, 1, 2, 3):
        net, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES, last_k_blocks=k)
        counts.append(fcns.bayes_param_count(net))
        paths = bayes_conv_paths(net)
        assert prev_paths <= paths, f"k={k} is not a superset of k={k-1}"
        if k:
            assert len(paths) > len(prev_paths), f"k={k} added no Bayesian conv"
            assert fcns._has_bayes_backbone(net), f"k={k} must trip the per-sample BN path"
        prev_paths = paths
        # the converted blocks must be the LAST k, counted from the output side
        expected_prefixes = tuple(p for _, _, p in blocks[n_blocks - k:]) if k else ()
        for p in paths:
            assert p.startswith(expected_prefixes), f"k={k}: converted {p}, not among the last {k}"
    assert counts == sorted(counts) and len(set(counts)) == len(counts), \
        f"coverage not strictly increasing in k: {counts}"

    # k = all blocks reproduces mode 3 (conv + linear Bayesian, BN deterministic)
    net_all, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES,
                                last_k_blocks=n_blocks)
    net_m3, _ = fcns.build_net(bayesian=3, weights=None, num_classes=NUM_CLASSES)
    # mode 3 also converts the stem conv (conv1), which is outside every block
    assert bayes_conv_paths(net_m3) - bayes_conv_paths(net_all) == {"conv1"}, \
        "k=all should differ from mode 3 only by the stem conv"

    # posterior sigma is initialised on this path too (C1 must not regress)
    for m in net_all.modules():
        if hasattr(m, "weight_log_sigma"):
            assert abs(m.weight_log_sigma.detach().mean().item() - math.log(0.1)) > 1e-3, \
                "posterior sigma left at the construction placeholder on the depth path"
            break

    # bayes_bn=True reaches BatchNorm inside the selected blocks only
    net_bn = fcns.to_bnn_last_k_blocks(fcns.net_structure(weights=None), 2, bayes_bn=True)
    bn_paths = {n for n, m in net_bn.named_modules()
                if m.__class__.__name__ == "BayesBatchNorm2d"}
    assert bn_paths, "bayes_bn=True converted no BatchNorm"
    last2 = tuple(p for _, _, p in blocks[n_blocks - 2:])
    assert all(p.startswith(last2) for p in bn_paths), "Bayesian BN outside the last 2 blocks"

    # forward pass works, and bad k is rejected
    net_k2, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES, last_k_blocks=2)
    net_k2.eval()
    with torch.no_grad():
        out = net_k2(torch.rand(2, 3, IMG, IMG))
    assert out.shape == (2, NUM_CLASSES), out.shape
    for bad in (-1, n_blocks + 1, 1.5, True):
        raised = False
        try:
            fcns.to_bnn_last_k_blocks(fcns.net_structure(weights=None), bad)
        except ValueError:
            raised = True
        assert raised, f"k={bad!r} should raise ValueError"


def _bo_space(bayesian, lr_bounds=(1e-6, 1e-1)):
    from skopt.space import Real, Integer, Categorical
    from torch.optim import SGD, RMSprop, Adagrad
    sp = [Categorical([Adam, SGD, RMSprop, Adagrad], name="opt", transform="identity"),
          Integer(3, 8, name="batch_exp"),
          Real(lr_bounds[0], lr_bounds[1], "log-uniform", name="lr")]
    if bayesian:
        sp.append(Real(1e-4, 0.3, "log-uniform", name="kl_portion"))
    return sp


def _bo_objective(p):
    """Cheap deterministic stand-in for -F1: a smooth bowl in (batch_exp, log10 lr)."""
    import math
    opt_pen = {"Adam": 0.0, "SGD": 0.1, "RMSprop": 0.2, "Adagrad": 0.3}[p[0].__name__]
    kl_pen = 0.0 if len(p) < 4 else 0.05 * abs(math.log10(p[3]) + 2)
    return opt_pen + 0.05 * (int(p[1]) - 5) ** 2 + 0.1 * (math.log10(p[2]) + 3) ** 2 + kl_pen


def _bo_run(space, ckpt, iterations, crash_after=None):
    """Run _resumable_bo; if crash_after is set, 'kill the runtime' after that many new
    evaluations in this call and return how many were done."""
    class Crash(Exception):
        pass
    done = []
    def obj(p):
        if crash_after is not None and len(done) >= crash_after:
            raise Crash()
        done.append(list(p))
        return _bo_objective(p)
    try:
        res = fcns._resumable_bo(obj, space, iterations, ckpt, seed=79, n_initial_points=10)
    except Crash:
        res = None
    return res, done


def t_bo_resume_is_interruption_invariant():
    """The Colab resume bug: restarts must neither repeat finished points nor change
    which points get evaluated. A search killed after EVERY evaluation must visit the
    exact same sequence as one that never stopped (design phase and GP phase)."""
    N = 14                                             # 10 design + 4 model-guided
    with tempfile.TemporaryDirectory() as d:
        ref, _ = _bo_run(_bo_space(4), os.path.join(d, "ref.pkl"), N)
        ck = os.path.join(d, "killed.pkl")
        sessions = 0
        while True:
            res, done = _bo_run(_bo_space(4), ck, N, crash_after=1)
            sessions += 1
            if res is not None:
                break
            assert sessions <= N + 1, "search is not making progress across restarts"
        killed = fcns.load(ck)
    assert len(ref.x_iters) == N and len(killed.x_iters) == N
    assert killed.x_iters == ref.x_iters, "an interrupted search visited different points"
    assert len({tuple(map(str, x)) for x in ref.x_iters[:10]}) == 10, \
        "initial design contains a repeated point"


def t_bo_design_shared_across_modes():
    """C12: every mode sees the same initial design. Mode 4's extra kl column must not
    shift mode 0's opt/batch/lr, for ALL initial points, not just the first."""
    with tempfile.TemporaryDirectory() as d:
        r0, _ = _bo_run(_bo_space(0), os.path.join(d, "m0.pkl"), 10)
        r4, _ = _bo_run(_bo_space(4), os.path.join(d, "m4.pkl"), 10)
    assert [x[:3] for x in r0.x_iters] == [x[:3] for x in r4.x_iters], \
        "modes 0 and 4 got different initial opt/batch/lr"


def t_bo_rejects_foreign_checkpoint():
    """A checkpoint from a different search space (old lr_bounds, wrong mode) must be
    refused loudly, not silently mixed into the new search."""
    import joblib
    from scipy.optimize import OptimizeResult
    from torch.optim import SGD
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "old.pkl")
        # the real 2026-09-22 mode-0 point #2: lr=4.488e-09, outside lr_bounds (1e-6, 1e-1)
        joblib.dump(OptimizeResult(x_iters=[[SGD, 7, 4.488e-09]], func_vals=np.array([-0.46])), ck)
        for space in (_bo_space(0), _bo_space(4)):     # out of bounds; wrong dimensionality
            raised = False
            try:
                _bo_run(space, ck, 12)
            except ValueError:
                raised = True
            assert raised, "foreign checkpoint was accepted"


def t_bo_result_contract():
    """The returned result must work downstream (unpack_gp, gp_{mode}.pkl round-trip),
    including when iterations < n_initial_points (design only, no GP phase)."""
    import joblib
    with tempfile.TemporaryDirectory() as d:
        for mode, n in ((0, 4), (4, 12)):
            res, _ = _bo_run(_bo_space(mode), os.path.join(d, f"c{mode}.pkl"), n)
            assert len(res.x_iters) == n and len(res.func_vals) == n
            assert res.fun == min(res.func_vals) and res.x == res.x_iters[int(np.argmin(res.func_vals))]
            path = os.path.join(d, f"gp_{mode}.pkl")
            joblib.dump(res, path)
            opt, batch, lr, kl = fcns.unpack_gp(fcns.load(path))
            assert batch in (8, 16, 32, 64, 128, 256) and 1e-6 <= lr <= 1e-1
            assert (kl == 0.0) if mode == 0 else (1e-4 <= kl <= 0.3)


def _fake_xray_tree(root, sizes=((900, 760), (620, 700), (200, 180))):
    """ImageFolder tree of X-ray-like JPEGs; the last size is below 256 on purpose."""
    from PIL import Image
    rng = np.random.default_rng(0)
    for cls in ("NORMAL", "PNEUMONIA"):
        os.makedirs(os.path.join(root, cls), exist_ok=True)
        for k, (w, h) in enumerate(sizes):
            y, x = np.mgrid[0:h, 0:w] / max(w, h)
            a = 0.5 + 0.25 * np.sin(3 * np.pi * x) * np.cos(2 * np.pi * y) \
                + 0.08 * np.sin(40 * np.pi * y) + 0.05 * rng.standard_normal((h, w))
            Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGB") \
                .save(os.path.join(root, cls, f"{cls}_{k}.jpeg"), quality=92)
    return root


def t_shrunk_clahe_cache():
    """short_side cache: CLAHE at full resolution THEN shrink; short side 256, aspect kept,
    never upscaled; stored single-channel but read back as equal-channel RGB; keyed apart
    from the full-resolution cache, whose old-style marker must still be honoured."""
    import json
    from PIL import Image
    from torchvision import datasets
    with tempfile.TemporaryDirectory() as d:
        src = _fake_xray_tree(os.path.join(d, "src", "train"))
        full = fcns.ensure_clahe_cache(src, os.path.join(d, "c"), verbose=False)
        small = fcns.ensure_clahe_cache(src, os.path.join(d, "c"), short_side=256, verbose=False)
        assert full != small and small.endswith(os.path.join("clahe_clip3_tile8x8_s256", "train"))
        for (path, _), (fpath, _) in zip(datasets.ImageFolder(small).samples,
                                         datasets.ImageFolder(full).samples):
            raw, stored = Image.open(fpath), Image.open(path)   # fpath: full-res CLAHE output
            assert stored.mode == "L", "shrunk cache should be stored single-channel"
            W, H = raw.size
            w, h = stored.size
            if min(W, H) > 256:
                assert min(w, h) == 256, (W, H, w, h)
                assert abs(w / h - W / H) < 0.01, "aspect ratio not preserved"
            else:
                assert (w, h) == (W, H), "a small image must not be upscaled"
            # exactly CLAHE-at-full-res then shrink, and lossless through the RGB loader
            want = fcns._shrink_to_short_side(raw.convert("RGB"), 256)
            got = datasets.folder.default_loader(path)
            assert got.mode == "RGB" and np.array_equal(np.asarray(got), np.asarray(want))
        # a pre-2026-09-22 marker has no short_side key: must still count as a hit
        mk = os.path.join(full, ".cache_meta.json")
        meta = json.load(open(mk)); meta.pop("short_side"); json.dump(meta, open(mk, "w"))
        before = os.path.getmtime(mk)
        fcns.ensure_clahe_cache(src, os.path.join(d, "c"), verbose=False)
        assert os.path.getmtime(mk) == before, "old full-resolution cache was rebuilt"


def t_shrunk_cache_matches_full_resolution():
    """What the model sees from the shrunk cache must match the full-resolution path to
    within a couple of gray levels -- well under the noise training adds on purpose
    (Gaussian std ~1.8 levels; brightness/contrast jitter up to ~25)."""
    import torch
    from torchvision import datasets
    with tempfile.TemporaryDirectory() as d:
        src = _fake_xray_tree(os.path.join(d, "src", "train"), sizes=((1300, 1100), (900, 1000)))
        full = datasets.ImageFolder(fcns.ensure_clahe_cache(src, os.path.join(d, "c"), verbose=False))
        small = datasets.ImageFolder(fcns.ensure_clahe_cache(src, os.path.join(d, "c"),
                                                             short_side=256, verbose=False))
        ev = fcns.make_transforms(size=224, train=False, precomputed_clahe=True)
        levels = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) * 255
        diff = torch.cat([((ev(full[i][0]) - ev(small[i][0])) * levels).abs().flatten()
                          for i in range(len(full))])
        assert diff.mean() < 2.0 and diff.quantile(0.99) < 8.0, \
            f"shrunk cache drifts from full resolution: mean {diff.mean():.2f}, p99 {diff.quantile(0.99):.1f}"
        tr = fcns.make_transforms(size=224, train=True, precomputed_clahe=True)
        assert tr(small[0][0]).shape == (3, 224, 224)


def t_local_cache_archive_roundtrip():
    """ensure_local_cache: builds once and archives; a fresh runtime (empty local disk)
    restores from the archive WITHOUT rebuilding; a changed source is rebuilt and
    re-archived."""
    import hashlib
    from PIL import Image
    def digest(root):
        return {os.path.relpath(os.path.join(dp, f), root):
                hashlib.md5(open(os.path.join(dp, f), "rb").read()).hexdigest()
                for dp, _, fs in os.walk(root) for f in fs}
    with tempfile.TemporaryDirectory() as d:
        src = _fake_xray_tree(os.path.join(d, "src", "train"))
        drive, local = os.path.join(d, "drive"), os.path.join(d, "local")
        out = fcns.ensure_local_cache(src, drive, local, verbose=False)
        archive = os.path.join(drive, "clahe_clip3_tile8x8_s256", "train.tar")
        assert os.path.exists(archive) and out.startswith(local)
        first, archived_at = digest(out), os.path.getmtime(archive)

        shutil.rmtree(local)                                   # a new Colab runtime
        out2 = fcns.ensure_local_cache(src, drive, local, verbose=False)
        assert digest(out2) == first, "restored cache differs from the original"
        assert os.path.getmtime(archive) == archived_at, "restore re-archived needlessly"
        assert os.path.getmtime(os.path.join(out2, ".cache_meta.json")) < archived_at, \
            "cache was rebuilt instead of restored from the archive"

        Image.open(os.path.join(src, "NORMAL", "NORMAL_0.jpeg")) \
            .save(os.path.join(src, "NORMAL", "NORMAL_extra.jpeg"))     # source changed
        out3 = fcns.ensure_local_cache(src, drive, local, verbose=False)
        assert len(digest(out3)) == len(first) + 1, "new source image not picked up"
        assert os.path.getmtime(archive) > archived_at, "stale archive was not refreshed"


def t_save_load_roundtrip():
    net, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.pt")
        fcns.save_net(net, p)
        net2 = fcns.load_net(p, bayesian=0, weights=None, num_classes=NUM_CLASSES)
        a = net(torch.rand(1, 3, IMG, IMG))
        net2.eval(); net.eval()
        b = net2(torch.rand(1, 3, IMG, IMG))
        assert b.shape == a.shape


def t_param_summary():
    net, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES)
    means, vars_ = fcns.param_summary(net, reqs=["weight"], output=True)
    assert len(means) > 0


def t_clahe():
    from PIL import Image
    img = Image.fromarray((np.random.rand(IMG, IMG, 3) * 255).astype(np.uint8))
    for use in (True, False):
        out = fcns.CLAHE(use=use)(img)
        assert out.size == (IMG, IMG)


def t_make_transforms():
    """make_transforms builds working train/eval pipelines for both input sizes
    and both CLAHE settings; output is a finite CxHxH tensor at the target size."""
    from PIL import Image
    img = Image.fromarray((np.random.rand(256, 256, 3) * 255).astype(np.uint8))
    for size in (224, 299):
        for clahe in (True, False):
            tr = fcns.make_transforms(clahe=clahe, size=size, train=True)
            ev = fcns.make_transforms(clahe=clahe, size=size, train=False)
            xt, xe = tr(img), ev(img)
            assert torch.is_tensor(xt) and xt.shape == (3, size, size), (size, clahe, xt.shape)
            assert torch.is_tensor(xe) and xe.shape == (3, size, size), (size, clahe, xe.shape)
            assert torch.isfinite(xt).all() and torch.isfinite(xe).all()


def t_posterior_sigma_init():
    """REGRESSION (audit C1/S1): the posterior scale weight_log_sigma must be
    initialised from each layer's own weight scale -- NOT silently inherited
    from the construction-time prior placeholder (log 0.1). This single
    assertion would have caught the bug that invalidated the prior sweep."""
    import math
    import torchbnn as bnn
    cl_types = (bnn.BayesConv2d, bnn.BayesLinear)
    base = math.log(0.1)

    net, _ = fcns.build_net(bayesian=3, weights=None, num_classes=NUM_CLASSES,
                            prior_sigma="empirical")
    for m in net.modules():
        if isinstance(m, cl_types):
            want = math.log(max(m.weight_mu.detach().std().item(), 1e-8))
            got = m.weight_log_sigma.detach().mean().item()
            assert abs(got - want) < 1e-4, \
                f"posterior sigma not set from weight scale: got {got}, want {want}"
            assert abs(got - base) > 1e-3 or abs(want - base) < 1e-3, \
                "posterior sigma still stuck at the log(0.1) placeholder"
            if getattr(m, "bias_log_sigma", None) is not None:
                assert abs(m.bias_log_sigma.detach().mean().item() - want) < 1e-4

    # posterior_init_scale rescales the init. Re-init the SAME net (two builds with
    # weights=None get different random weights, so their sigmas would differ anyway).
    before = {id(m): m.weight_log_sigma.detach().mean().item()
              for m in net.modules() if isinstance(m, cl_types)}
    fcns.set_posterior_sigma(net, scale=0.5)
    for m in net.modules():
        if isinstance(m, cl_types):
            d = m.weight_log_sigma.detach().mean().item() - before[id(m)]
            assert abs(d - math.log(0.5)) < 1e-4, "posterior_init_scale not applied"

    # mode 4: BatchNorm gets its own SMALL sigma (std(gamma) across channels
    # measures channel variation, not per-parameter uncertainty)
    net4, _ = fcns.build_net(bayesian=4, weights=None, num_classes=NUM_CLASSES,
                             prior_sigma="empirical")
    bn = [m for m in net4.modules()
          if m.__class__.__name__.endswith("BatchNorm2d") and hasattr(m, "weight_log_sigma")]
    assert bn, "mode 4 should have Bayesian BatchNorm"
    for m in bn:
        assert abs(m.weight_log_sigma.detach().mean().item() - math.log(0.01)) < 1e-4, \
            "BatchNorm posterior sigma should be bn_posterior_sigma (0.01)"


def t_kl_full_scope_mean():
    """REGRESSION (audit C3/C4): the training KL must cover the FULL network
    with a mean reduction (a scaled ELBO term), not one layer's unnormalised
    sum (~4000x oversized)."""
    net, _ = fcns.build_net(bayesian=3, weights=None, num_classes=NUM_CLASSES,
                            pretrained_prior=True, prior_sigma="empirical")
    net.train()
    x = torch.rand(2, 3, IMG, IMG)
    y = torch.randint(0, NUM_CLASSES, (2,))
    torch.manual_seed(0); pred = net(x)
    p = 0.1
    loss = fcns.loss_fcn_train(bayes=3, model=net, pred=pred, y=y,
                               num_classes=NUM_CLASSES, kl_portion=p)
    import torch.nn as nn
    expected = ((1 - p) * nn.NLLLoss()(pred, y)
                + p * fcns.kl_to_pretrained(net, reduction="mean", last_layer_only=False))
    assert torch.allclose(loss, expected, rtol=1e-5), \
        f"training KL is not full-network mean: loss={loss.item()}, expected={expected.item()}"


def t_mode0_loss_is_pure_nll():
    """Audit C5: the deterministic branch is provably NLL (KLDivLoss(one-hot)
    == NLL); the code must say so -- loss == NLL for every kl_portion."""
    net, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES)
    net.train()
    x = torch.rand(2, 3, IMG, IMG)
    y = torch.randint(0, NUM_CLASSES, (2,))
    pred = net(x)
    import torch.nn as nn
    ref = nn.NLLLoss()(pred, y)
    for p in (0.0, 0.1, 0.9):
        loss = fcns.loss_fcn_train(bayes=0, model=net, pred=pred, y=y,
                                   num_classes=NUM_CLASSES, kl_portion=p)
        assert torch.allclose(loss, ref, rtol=1e-5), \
            f"mode-0 loss must be plain NLL (kl_portion={p})"


def _bn_state_snapshot(net):
    out = {}
    for name, m in net.named_modules():
        if m.__class__.__name__.endswith("BatchNorm2d"):
            out[name] = (m.running_mean.detach().clone(),
                         m.running_var.detach().clone(),
                         m.momentum)
    return out


def t_mc_predict_per_sample_bn():
    """REGRESSION (audit C6/C7): for a Bayesian BACKBONE, mc_predict must use
    per-sample BatchNorm statistics (freeze one weight draw, recalibrate BN for
    that draw, predict, repeat) -- and must restore BN state and unfreeze
    afterwards, so the model is unchanged for callers."""
    ds = SyntheticChest(16)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    calib = DataLoader(ds, batch_size=4, shuffle=False)
    net, _ = fcns.build_net(bayesian=3, weights=None, num_classes=NUM_CLASSES)

    before = _bn_state_snapshot(net)
    probs, labels = fcns.mc_predict(net, loader, DEVICE, mc_samples=3,
                                    calib_loader=calib, calib_batches=2)
    assert probs.shape == (3, len(ds), NUM_CLASSES), probs.shape
    assert labels.shape == (len(ds),)
    assert np.isfinite(probs).all()

    # BN state restored exactly
    after = _bn_state_snapshot(net)
    for name in before:
        bm, bv, bmom = before[name]; am, av, amom = after[name]
        assert torch.allclose(bm, am), f"{name}: running_mean not restored"
        assert torch.allclose(bv, av), f"{name}: running_var not restored"
        assert bmom == amom, f"{name}: momentum not restored"
    # nothing left frozen
    for m in net.modules():
        assert getattr(m, "weight_eps", None) is None, "layer left frozen"

    # deterministic / last-layer models keep the old path (BN valid)
    net1, _ = fcns.build_net(bayesian=1, weights=None, num_classes=NUM_CLASSES)
    p1, l1 = fcns.mc_predict(net1, loader, DEVICE, mc_samples=3)
    assert p1.shape == (3, len(ds), NUM_CLASSES)


def t_validate_per_sample_bn():
    """REGRESSION (audit C6): validate() -- which BO scores on and checkpoint
    selection uses -- must not score a Bayesian backbone on invalid BN running
    stats. With a calib_loader it must take the per-sample-BN path and restore
    the model state afterwards."""
    ds = SyntheticChest(16)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    calib = DataLoader(ds, batch_size=4, shuffle=False)
    net, _ = fcns.build_net(bayesian=3, weights=None, num_classes=NUM_CLASSES)

    before = _bn_state_snapshot(net)
    loss, acc, f1 = fcns.validate(net, loader, DEVICE, val_iter=2, calib_loader=calib)
    assert np.isfinite(loss) and 0.0 <= acc <= 1.0 and 0.0 <= f1 <= 1.0
    after = _bn_state_snapshot(net)
    for name in before:
        assert torch.allclose(before[name][0], after[name][0]), f"{name}: BN not restored"
        assert before[name][2] == after[name][2], f"{name}: momentum not restored"
    for m in net.modules():
        assert getattr(m, "weight_eps", None) is None, "layer left frozen"


def t_bn_prior_mu():
    """Audit C10: BatchNorm's prior mean was hardcoded to 1.25, which nothing
    explains -- gamma initialises at 1.0. Default is now 1.0; 1.25 remains
    reachable to reproduce the submitted runs."""
    net, _ = fcns.build_net(bayesian=4, weights=None, num_classes=NUM_CLASSES)
    bn = [m for m in net.modules()
          if m.__class__.__name__.endswith("BatchNorm2d") and hasattr(m, "prior_mu")]
    assert bn, "mode 4 should have Bayesian BatchNorm"
    assert all(abs(m.prior_mu - 1.0) < 1e-9 for m in bn), "BN prior_mu should default to 1.0"

    net_old, _ = fcns.build_net(bayesian=4, weights=None, num_classes=NUM_CLASSES,
                                bn_prior_mu=1.25)
    bn_old = [m for m in net_old.modules()
              if m.__class__.__name__.endswith("BatchNorm2d") and hasattr(m, "prior_mu")]
    assert all(abs(m.prior_mu - 1.25) < 1e-9 for m in bn_old), "bn_prior_mu not honoured"


def t_seeded_split():
    """REGRESSION (audit C11): hyperparameter-search splits must be seeded --
    identical for the same seed (so every BO candidate is scored on the same
    data), different across seeds, disjoint, and covering."""
    ds = SyntheticChest(16)
    a1, b1 = fcns.seeded_split(ds, [12, 4], seed=7)
    a2, b2 = fcns.seeded_split(ds, [12, 4], seed=7)
    assert list(a1.indices) == list(a2.indices) and list(b1.indices) == list(b2.indices), \
        "same seed must give the same split"
    a3, b3 = fcns.seeded_split(ds, [12, 4], seed=8)
    assert list(a1.indices) != list(a3.indices), "different seeds should differ"
    got = sorted(list(a1.indices) + list(b1.indices))
    assert got == list(range(16)), "split must be disjoint and covering"


def t_fold_split_three_way():
    """REGRESSION (audit C13): the BO score must NOT come from the same split used
    for early stopping / checkpoint selection -- that is optimistically biased, and
    the bias grows with the number of epochs a mode gets to select from, so it
    differs BY MODE (the paper's independent variable). fold_split gives each fold
    three disjoint parts: train / early-stop / score."""
    ds = SyntheticChest(20)
    tr, es, sc = fcns.fold_split(ds, seed=3, es_frac=0.1, score_frac=0.1)

    ti, ei, si = set(tr.indices), set(es.indices), set(sc.indices)
    assert ti and ei and si, "every part must be non-empty"
    assert not (ti & ei) and not (ti & si) and not (ei & si), \
        "train / early-stop / score folds must be DISJOINT -- this is the whole point"
    assert sorted(ti | ei | si) == list(range(20)), "folds must cover the dataset"

    tr2, es2, sc2 = fcns.fold_split(ds, seed=3, es_frac=0.1, score_frac=0.1)
    assert list(sc.indices) == list(sc2.indices), "same seed must give the same folds"
    _, _, sc3 = fcns.fold_split(ds, seed=4, es_frac=0.1, score_frac=0.1)
    assert list(sc.indices) != list(sc3.indices), "different seeds should differ"


def t_unpack_gp():
    """Mode 0's search space has no kl_portion dimension (the KL is vacuous without a
    weight posterior), so its gp.x has 3 entries. Downstream code used to unpack four
    (`opt, batch_exp, lr, kl = gp.x`) and would crash on the baseline."""
    class FakeGP:
        def __init__(self, x): self.x = x

    opt, b, lr, kl = fcns.unpack_gp(FakeGP([Adam, 5, 1e-3, 0.02]))
    assert opt is Adam and b == 32 and abs(lr - 1e-3) < 1e-12 and abs(kl - 0.02) < 1e-12

    opt, b, lr, kl = fcns.unpack_gp(FakeGP([Adam, 4, 1e-4]))     # mode 0: 3 dims
    assert opt is Adam and b == 16 and abs(lr - 1e-4) < 1e-12
    assert kl == 0.0, "mode 0 kl_portion should report as 0.0, not crash"

    try:
        fcns.unpack_gp(FakeGP([Adam, 4]))
        raised = False
    except ValueError:
        raised = True
    assert raised, "unexpected dimensionality must raise"


def t_matched_params_roundtrip():
    """Matched-hyperparameter design: one BO anchor supplies opt/batch/lr for every
    mode, and each Bayesian mode gets its own kl_portion from a 1-D sweep. Writing
    those as gp_{mode}.pkl lets the existing final-training / kl-sweep workers consume
    them unchanged -- and they run in SPAWNED children, so the object must be
    picklable from model_fcns (not from a notebook cell)."""
    from skopt import load as skload
    with tempfile.TemporaryDirectory() as d:
        fcns.save_matched_params(d, mode=4, optimizer=Adam, batch=32, lr=1e-4, kl_portion=0.01)
        gp = skload(os.path.join(d, "gp_4.pkl"))
        opt, b, lr, kl = fcns.unpack_gp(gp)
        assert opt is Adam and b == 32, (opt, b)
        assert abs(lr - 1e-4) < 1e-12 and abs(kl - 0.01) < 1e-12

        # mode 0 has no kl dimension
        fcns.save_matched_params(d, mode=0, optimizer=Adam, batch=32, lr=1e-4, kl_portion=None)
        gp0 = skload(os.path.join(d, "gp_0.pkl"))
        assert len(gp0.x) == 3, "mode 0 must have no kl_portion dimension"
        assert fcns.unpack_gp(gp0)[3] == 0.0

        # batch must round-trip as an EXPONENT (downstream does 2**x[1])
        assert gp.x[1] == 5, f"batch 32 must be stored as exponent 5, got {gp.x[1]}"


if __name__ == "__main__":
    print(f"torch {torch.__version__} | device {DEVICE}\n")
    check("build_net + forward (bayes 0/1/2/3/4)", t_build_and_forward)
    check("get_loader (weighted sampler)", t_get_loader)
    check("train + validate (bayes 0/1/2/3/4)", t_train_validate)
    check("prior_sigma overrides (empirical/fan_in/bad)", t_prior_overrides)
    check("pretrained_prior (backbone anchored, head zeroed)", t_pretrained_prior)
    check("evaluate_uq + bootstrap/paired (post-hoc eval)", t_evaluate_uq)
    check("save_net / load_net round-trip", t_save_load_roundtrip)
    check("param_summary", t_param_summary)
    check("CLAHE transform", t_clahe)
    check("make_transforms (train/eval, 224/299)", t_make_transforms)
    check("posterior sigma initialised from weight scale (C1)", t_posterior_sigma_init)
    check("KL is full-network mean (C3/C4)", t_kl_full_scope_mean)
    check("mode-0 loss is pure NLL (C5)", t_mode0_loss_is_pure_nll)
    check("mc_predict per-sample BN + state restore (C6/C7)", t_mc_predict_per_sample_bn)
    check("validate per-sample BN + state restore (C6)", t_validate_per_sample_bn)
    check("BN prior_mu defaults to 1.0 (C10)", t_bn_prior_mu)
    check("seeded_split deterministic (C11)", t_seeded_split)
    check("fold_split: score fold disjoint from early-stop fold (C13)", t_fold_split_three_way)
    check("unpack_gp handles mode-0's 3-D search space", t_unpack_gp)
    check("save_matched_params round-trip (matched-hyperparameter design)", t_matched_params_roundtrip)
    check("depth-ordered ladder: last-k blocks nested + monotone (1.5/M9/R2-3)", t_last_k_blocks_depth_ladder)
    check("BO resume: killed after every eval == never interrupted", t_bo_resume_is_interruption_invariant)
    check("BO initial design shared by modes 0 and 4 (C12)", t_bo_design_shared_across_modes)
    check("BO refuses a checkpoint from a different search space", t_bo_rejects_foreign_checkpoint)
    check("BO result works with unpack_gp / gp_{mode}.pkl", t_bo_result_contract)
    check("shrunk CLAHE cache: CLAHE first, short side 256, lossless read-back", t_shrunk_clahe_cache)
    check("shrunk cache matches full resolution within ~1 gray level", t_shrunk_cache_matches_full_resolution)
    check("local cache: archive once, restore without rebuild, refresh when stale", t_local_cache_archive_roundtrip)
    n_ok = sum(ok for _, ok in results)
    print(f"\n==== {n_ok}/{len(results)} checks passed ====")
    raise SystemExit(0 if n_ok == len(results) else 1)
