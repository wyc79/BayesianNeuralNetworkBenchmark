"""
Smoke test for model_fcns.py: run in the `torch` conda env (or Colab).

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


# --------------------------------------------------------------------------------------
# 2026-09-26: code_final readiness -- eval precision, seed, final worker, owed metrics
# --------------------------------------------------------------------------------------
def t_eval_autocast_never_float16():
    """REGRESSION (NaN score_loss in the v2 search: mode 2 #10, mode 3 #5). Evaluation
    forward passes must never run in float16, whose 65504 ceiling lets a sampled weight draw
    overflow a logit to inf -> NaN. bfloat16 where the GPU has it, else float32."""
    from unittest import mock
    with mock.patch("torch.cuda.is_available", return_value=True), \
         mock.patch("torch.cuda.is_bf16_supported", return_value=True):
        c = fcns._eval_autocast("cuda:0")
        assert c._enabled and c.fast_dtype == torch.bfloat16, (c._enabled, c.fast_dtype)
    with mock.patch("torch.cuda.is_available", return_value=True), \
         mock.patch("torch.cuda.is_bf16_supported", return_value=False):
        c = fcns._eval_autocast("cuda")
        assert not c._enabled, "no bf16 -> must fall back to float32, not float16"
    assert not fcns._eval_autocast("cpu")._enabled

    class Huge(torch.nn.Module):          # logits far past float16's range
        def forward(self, x):
            z = torch.stack([x.mean((1, 2, 3)) * 0 + 1e5, x.mean((1, 2, 3)) * 0], 1)
            return torch.log_softmax(z, 1)
    loader = DataLoader(SyntheticChest(8), batch_size=4, shuffle=False)
    loss, acc, f1 = fcns.validate(Huge(), loader, DEVICE)
    assert np.isfinite(loss), loss


def t_ece_equal_mass():
    """St3: equal-mass ECE. With confidence piled near 1 (as at ~95% accuracy), equal-width
    bins put nearly everything in one bin; equal-mass bins each hold ~N/15 samples."""
    rng = np.random.default_rng(0)
    n = 600
    conf = np.clip(0.9 + 0.1 * rng.random(n), 0.5, 1.0)
    labels = (rng.random(n) < conf).astype(int)          # calibrated: P(correct) = conf
    p = np.stack([1 - conf, conf], 1)
    assert fcns.m_ece_mass(labels, p) < 0.05
    # overconfident by 0.2 on every sample -> ECE ~0.2 under both schemes
    labels_bad = (rng.random(n) < conf - 0.2).astype(int)
    assert abs(fcns.m_ece_mass(labels_bad, p) - 0.2) < 0.05
    # hand computation on a tiny case: 4 samples, 2 bins of 2
    p4 = np.array([[0.4, 0.6], [0.3, 0.7], [0.2, 0.8], [0.1, 0.9]]); l4 = np.array([1, 0, 1, 1])
    want = 0.5 * abs(0.5 - 0.65) + 0.5 * abs(1.0 - 0.85)
    assert abs(fcns.m_ece_mass(l4, p4, n_bins=2) - want) < 1e-12
    res = fcns.summarize_predictions(p[None], labels, n_boot=20)
    for k in ("ece_mass", "balanced_accuracy", "frac_pred_positive"):
        assert k in res["metrics"], k
    assert "ece_mass" in res["ci"]


def t_balanced_accuracy_exposes_collapse():
    """E4 diagnostic: an all-positive predictor scores 0.5 balanced accuracy and 1.0
    frac_pred_positive at ANY prevalence, where plain accuracy reads the prevalence."""
    for prev in (0.5, 0.625, 0.717):
        n = 1000; labels = (np.arange(n) < prev * n).astype(int)
        p = np.tile([0.1, 0.9], (n, 1))
        assert abs(fcns.m_accuracy(labels, p) - prev) < 1e-3
        assert fcns.m_balanced_accuracy(labels, p) == 0.5
        assert fcns.m_frac_pred_positive(labels, p) == 1.0


def t_temperature_scaling():
    """St5: fit_temperature recovers a known temperature; T=1 is the identity."""
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, size=(4000, 2))
    true = np.exp(z / 2.5); true /= true.sum(1, keepdims=True)
    labels = (rng.random(4000) < true[:, 1]).astype(int)
    p = np.exp(z); p /= p.sum(1, keepdims=True)             # overconfident by T=2.5
    T = fcns.fit_temperature(labels, p)
    assert abs(T - 2.5) < 0.25, T
    assert np.allclose(fcns.apply_temperature(p, 1.0), p, atol=1e-9)
    assert fcns.m_nll(labels, fcns.apply_temperature(p, T)) < fcns.m_nll(labels, p)
    # argmax, hence accuracy, is unchanged by temperature
    assert (fcns.apply_temperature(p, T).argmax(1) == p.argmax(1)).all()


def t_select_threshold():
    """C16: the sensitivity-constrained threshold meets the constraint on the data it was
    chosen on, and is the most specific such threshold."""
    rng = np.random.default_rng(1)
    labels = np.r_[np.zeros(200, int), np.ones(200, int)]
    s = np.clip(np.r_[rng.normal(0.3, 0.15, 200), rng.normal(0.7, 0.15, 200)], 0, 1)
    p = np.stack([1 - s, s], 1)
    th = fcns.select_threshold(labels, p, target_sensitivity=0.95)
    t = th["sens_0.95"]
    assert fcns.m_sensitivity(labels, p, t) >= 0.95
    higher = np.unique(s[s > t])
    if len(higher):
        assert fcns.m_sensitivity(labels, p, higher.min()) < 0.95, "not the most specific"
    assert 0.3 < th["youden"] < 0.7


def t_deferral_curve():
    """C14: deferring the truly uncertain cases raises accuracy on the rest; fraction 0 is
    the full set; mode 0 (T=1) has zero mutual information, so it must be compared on
    1 - max prob or entropy, which uncertainty_scores provides for every model."""
    rng = np.random.default_rng(2)
    n = 400; labels = rng.integers(0, 2, n)
    conf = rng.uniform(0.5, 1.0, n)
    correct = rng.random(n) < conf
    pred = np.where(correct, labels, 1 - labels)
    p = np.where(pred[:, None] == 1, np.stack([1 - conf, conf], 1), np.stack([conf, 1 - conf], 1))
    sc = fcns.uncertainty_scores(p[None])
    assert np.allclose(sc["mutual_information"], 0.0, atol=1e-9), "BALD must be 0 for T=1"
    cur = fcns.deferral_curve(labels, p, sc["one_minus_max_prob"])
    assert cur["n_kept"][0] == n and abs(cur["accuracy"][0] - fcns.m_accuracy(labels, p)) < 1e-12
    assert cur["accuracy"][-1] > cur["accuracy"][0] + 0.05
    rand = fcns.deferral_curve(labels, p, rng.random(n))
    assert cur["aurc"] < rand["aurc"]


def t_paired_bootstrap_contrast():
    """R1-2: weights (1,-1) reproduce paired_bootstrap_diff exactly; an interaction of
    identical arms is exactly zero."""
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, 200)
    pa = rng.dirichlet([1, 1], 200); pb = rng.dirichlet([1, 1], 200)
    d1 = fcns.paired_bootstrap_diff(fcns.m_f1, labels, pa, pb, n_boot=200, seed=5)
    d2 = fcns.paired_bootstrap_contrast(fcns.m_f1, labels, [pa, pb], [1, -1], n_boot=200, seed=5)
    assert np.allclose(d1, d2), (d1, d2)
    pt, lo, hi, pv = fcns.paired_bootstrap_contrast(
        fcns.m_f1, labels, [pa, pb, pa, pb], [1, -1, -1, 1], n_boot=100)
    assert abs(pt) < 1e-12 and abs(lo) < 1e-12 and abs(hi) < 1e-12


def t_final_job_ids_and_val_split():
    """E3 is seed 0 of E5: '3_CLAHE' and '3_CLAHE_s0' are the same job; seeds get their own
    tag. The validation split is fixed (seed 79) whatever the global RNG state."""
    assert fcns.parse_final_job("3_CLAHE") == (3, True, 0, "3_CLAHE")
    assert fcns.parse_final_job("3_CLAHE_s0") == (3, True, 0, "3_CLAHE")
    assert fcns.parse_final_job("0_original_s2") == (0, False, 2, "0_original_s2")
    for bad in ("3", "3_clahe", "3_CLAHE_2", "x_CLAHE"):
        try:
            fcns.parse_final_job(bad); raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass
    targets = [0] * 30 + [1] * 70
    torch.manual_seed(1); np.random.seed(1)
    tr1, va1 = fcns.balanced_val_split(targets, 10)
    torch.manual_seed(2); np.random.seed(2)
    tr2, va2 = fcns.balanced_val_split(targets, 10)
    assert va1 == va2 and tr1 == tr2
    assert not set(tr1) & set(va1) and len(tr1) + len(va1) == 100
    assert sorted(np.bincount(np.asarray(targets)[va1])) == [10, 10]


def _final_worker_run(root, src, params, job, **kw):
    from unittest import mock
    real_build = fcns.build_net
    def build_offline(*a, **k):             # no internet in tests: skip ImageNet weights
        k["weights"] = None
        return real_build(*a, **k)
    with mock.patch.object(fcns, "build_net", build_offline):
        fcns._train_final_worker(
            job, 0, None, param_dirs={True: params, False: params},
            saved_dir=os.path.join(root, "saved"), data_root=src,
            clahe_cache_root=os.path.join(root, "cache"), val_per_class=2,
            epochs=1, patience=None, size=64, device="cpu", cache_short_side=256, **kw)


def t_train_final_worker_seed_and_cache():
    """The final-training worker: reads v2-style params (mode 0's 3-D gp too), trains from
    the SHRUNK cache the search used, and is reproducible from its seed -- two runs of the
    same job give identical weights, a different seed gives different weights."""
    import json
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "data")
        _fake_xray_tree(os.path.join(src, "train"), sizes=((300, 280),) * 6)
        params = os.path.join(d, "params")
        fcns.save_matched_params(params, mode=0, optimizer=Adam, batch=8, lr=1e-3)
        fcns.save_matched_params(params, mode=3, optimizer=Adam, batch=8, lr=1e-3, kl_portion=0.01)
        runs = {}
        for name, job in (("a", "3_CLAHE"), ("b", "3_CLAHE"), ("c", "3_CLAHE_s1"), ("m0", "0_original")):
            root = os.path.join(d, name)
            _final_worker_run(root, src, params, job)
            tag = fcns.parse_final_job(job)[3]
            res = json.load(open(os.path.join(root, "saved", f"trainres_{tag}.json")))
            assert res["seed"] == fcns.parse_final_job(job)[2]
            runs[name] = torch.load(os.path.join(root, "saved", f"best_{tag}"), weights_only=False)
            assert os.path.isdir(os.path.join(root, "cache", "clahe_clip3_tile8x8_s256" if "CLAHE" in job
                                              else "gray_clip3_tile8x8_s256", "train")), "not the shrunk cache"
        sd = lambda r: r.state_dict() if hasattr(r, "state_dict") else r
        a, b, c = sd(runs["a"]), sd(runs["b"]), sd(runs["c"])
        assert all(torch.equal(a[k], b[k]) for k in a), "same seed, different weights"
        assert any(not torch.equal(a[k], c[k]) for k in a if a[k].is_floating_point()), \
            "different seeds gave identical weights"


def t_inference_cost():
    """St6: cost of one full prediction -- T passes plus, for a Bayesian backbone, the
    per-draw BN recalibration."""
    ds = SyntheticChest(8)
    x = torch.stack([ds[i][0] for i in range(4)])
    calib = DataLoader(ds, batch_size=4, shuffle=False)
    net0, _ = fcns.build_net(bayesian=0, weights=None, num_classes=NUM_CLASSES)
    c0 = fcns.inference_cost(net0, x, DEVICE, mc_samples=50, repeats=1)
    assert c0["forward_passes"] == 1 and c0["calib_images_per_draw"] == 0
    assert c0["gflops_per_forward_per_image"] > 0 and c0["ms_per_image"] > 0
    net3, _ = fcns.build_net(bayesian=3, weights=None, num_classes=NUM_CLASSES)
    c3 = fcns.inference_cost(net3, x, DEVICE, mc_samples=3, calib_loader=calib,
                             calib_batches=2, repeats=1)
    assert c3["forward_passes"] == 3 and c3["calib_images_per_draw"] == 8
    net1, _ = fcns.build_net(bayesian=1, weights=None, num_classes=NUM_CLASSES)
    c1 = fcns.inference_cost(net1, x, DEVICE, mc_samples=3, calib_loader=calib, repeats=1)
    assert c1["calib_images_per_draw"] == 0, "mode 1 has a deterministic backbone: no calibration"


def t_effective_kl_weight():
    """R1-7: lambda_eff = p N / ((1 - p) n) is the multiplier on the dataset-scaled KL
    (KL_sum / N) once (1-p) NLL + p KL_sum/n is divided by (1-p). Mode 0 has no posterior
    and gets 0."""
    assert fcns.effective_kl_weight(0.5, 1000, 1000) == 1.0
    assert fcns.effective_kl_weight(0.0, 5032, 0) == 0.0          # mode 0
    assert fcns.effective_kl_weight(0.1, 5032, 0) == 0.0          # no stochastic parameters
    p, N, n, nll, kl_sum = 0.093, 5032, 23_510_000, 0.37, 8.1e5
    lam = fcns.effective_kl_weight(p, N, n)
    objective = (1 - p) * nll + p * kl_sum / n
    assert np.isclose(objective, (1 - p) * (nll + lam * kl_sum / N))
    for bad in (1.0, -0.1):
        try:
            fcns.effective_kl_weight(bad, N, n); raise AssertionError(f"accepted p={bad}")
        except ValueError:
            pass


def t_mcnemar_discordant():
    """R1-5: discordant counts between two models on the same images, the McNemar statistic,
    and the per-image error correlation that the sample-size sentence uses."""
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    pred_a = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 0])   # wrong on images 2, 6, 9
    pred_b = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 1])   # wrong on images 1, 2, 7
    r = fcns.mcnemar_discordant(labels, pred_a, pred_b)
    assert r["n"] == 10 and r["errors_a"] == 3 and r["errors_b"] == 3
    assert r["both_wrong"] == 1                        # image 2
    assert r["only_a_wrong"] == 2 and r["only_b_wrong"] == 2   # b = c = 2
    assert r["discordant"] == 4
    assert np.isclose(r["mcnemar_chi2"], 0.0)          # b == c -> no asymmetry
    assert np.isclose(r["p_exact"], 1.0)
    # error correlation: phi between the two 0/1 error indicators
    ea, eb = (pred_a != labels).astype(float), (pred_b != labels).astype(float)
    assert np.isclose(r["error_correlation"], np.corrcoef(ea, eb)[0, 1])
    # probabilities are accepted in place of hard predictions (threshold 0.5)
    pa = np.stack([1 - pred_a, pred_a], 1).astype(float)
    pb = np.stack([1 - pred_b, pred_b], 1).astype(float)
    assert fcns.mcnemar_discordant(labels, pa, pb) == r
    # a 1-D vector of P(class 1) is thresholded, not truncated to zeros
    assert fcns.mcnemar_discordant(labels, pa[:, 1] * 0.9 + 0.05, pb[:, 1] * 0.9 + 0.05) == r
    # identical models: nothing discordant, correlation 1, exact p = 1
    same = fcns.mcnemar_discordant(labels, pred_a, pred_a)
    assert same["discordant"] == 0 and same["error_correlation"] == 1.0 and same["p_exact"] == 1.0
    # one-sided asymmetry: a wrong on 6 extra images, b on none -> small p
    la = np.zeros(40, int); pa1 = np.r_[np.ones(6, int), np.zeros(34, int)]; pb1 = np.zeros(40, int)
    asym = fcns.mcnemar_discordant(la, pa1, pb1)
    assert asym["only_a_wrong"] == 6 and asym["only_b_wrong"] == 0
    assert np.isclose(asym["p_exact"], 2 * 0.5 ** 6)   # two-sided exact binomial


def t_seed_summary():
    """E5 (R1-4/5/6, R2-4): mean and SD across training seeds per mode, and the paired
    difference vs mode 0 computed WITHIN each seed, with a sign-agreement flag."""
    labels = np.array([0] * 5 + [1] * 5)
    def probs(wrong):           # perfect predictions except the listed images
        p = np.stack([1 - labels, labels], 1).astype(float)
        p[wrong] = 1 - p[wrong]
        return p
    by_mode_seed = {0: {0: probs([0, 1]), 1: probs([0, 1, 2]), 2: probs([0])},
                    1: {0: probs([0]), 1: probs([0, 1]), 2: probs([])},
                    4: {0: probs([0, 1, 2]), 1: probs([0]), 2: probs([0, 1, 2, 3])}}
    s = fcns.seed_summary(labels, by_mode_seed, {"accuracy": fcns.m_accuracy}, ref_mode=0)
    acc0 = s["per_mode"][0]["accuracy"]
    assert acc0["values"] == [0.8, 0.7, 0.9] and acc0["n_seeds"] == 3
    assert np.isclose(acc0["mean"], 0.8) and np.isclose(acc0["sd"], np.std([0.8, 0.7, 0.9], ddof=1))
    d1 = s["paired_vs_ref"][1]["accuracy"]
    assert d1["per_seed"] == {0: 0.1, 1: 0.1, 2: 0.1} or np.allclose(list(d1["per_seed"].values()), 0.1)
    assert d1["sign_agreement"] is True and np.isclose(d1["mean"], 0.1)
    d4 = s["paired_vs_ref"][4]["accuracy"]
    assert np.allclose([d4["per_seed"][k] for k in (0, 1, 2)], [-0.1, 0.2, -0.3])
    assert d4["sign_agreement"] is False
    assert 0 not in s["paired_vs_ref"]                      # reference is not compared to itself
    # a mode with one seed: SD undefined, pairing only over shared seeds
    one = fcns.seed_summary(labels, {0: by_mode_seed[0], 1: {1: probs([])}},
                            {"accuracy": fcns.m_accuracy})
    assert one["per_mode"][1]["accuracy"]["n_seeds"] == 1 and np.isnan(one["per_mode"][1]["accuracy"]["sd"])
    assert list(one["paired_vs_ref"][1]["accuracy"]["per_seed"]) == [1]
    assert np.isclose(one["paired_vs_ref"][1]["accuracy"]["per_seed"][1], 0.3)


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
    check("eval forward passes never float16 (NaN score_loss)", t_eval_autocast_never_float16)
    check("equal-mass ECE (St3)", t_ece_equal_mass)
    check("balanced accuracy / frac_pred_positive expose collapse (E4)", t_balanced_accuracy_exposes_collapse)
    check("temperature scaling recovers T (St5)", t_temperature_scaling)
    check("operating point under a sensitivity constraint (C16)", t_select_threshold)
    check("deferral curve, BALD = 0 for mode 0 (C14)", t_deferral_curve)
    check("paired bootstrap contrast / CLAHE x mode interaction (R1-2)", t_paired_bootstrap_contrast)
    check("final job ids + fixed validation split", t_final_job_ids_and_val_split)
    check("final worker: seed-reproducible, shrunk cache, v2 params", t_train_final_worker_seed_and_cache)
    check("inference cost incl. per-draw BN calibration (St6)", t_inference_cost)
    check("effective KL weight lambda_eff (R1-7)", t_effective_kl_weight)
    check("McNemar discordant counts + error correlation (R1-5)", t_mcnemar_discordant)
    check("seed summary: across-seed mean/SD + within-seed paired diffs (E5)", t_seed_summary)
    n_ok = sum(ok for _, ok in results)
    print(f"\n==== {n_ok}/{len(results)} checks passed ====")
    raise SystemExit(0 if n_ok == len(results) else 1)
