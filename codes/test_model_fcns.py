"""
Smoke test for model_fcns.py — run in the `torch` conda env (or Colab).

    conda activate torch
    python test_model_fcns.py

Uses tiny synthetic data on CPU and `weights=None` so it needs no internet
and no real X-ray dataset. Exercises every public function across all modes:
frequentist (0), FC-only (1), conv-only (2), conv+linear / BN-deterministic (3),
and fully-Bayesian (4).
"""
import os, tempfile, traceback
import numpy as np
import torch
from torch.utils.data import Dataset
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


if __name__ == "__main__":
    print(f"torch {torch.__version__} | device {DEVICE}\n")
    check("build_net + forward (bayes 0/1/2/3/4)", t_build_and_forward)
    check("get_loader (weighted sampler)", t_get_loader)
    check("train + validate (bayes 0/1/2/3/4)", t_train_validate)
    check("prior_sigma overrides (empirical/fan_in/bad)", t_prior_overrides)
    check("pretrained_prior (backbone anchored, head zeroed)", t_pretrained_prior)
    check("save_net / load_net round-trip", t_save_load_roundtrip)
    check("param_summary", t_param_summary)
    check("CLAHE transform", t_clahe)
    n_ok = sum(ok for _, ok in results)
    print(f"\n==== {n_ok}/{len(results)} checks passed ====")
    raise SystemExit(0 if n_ok == len(results) else 1)
