"""
Smoke test for model_fcns.py — run in the `bayesian` conda env (or Colab).

    conda activate bayesian
    python test_model_fcns.py

Uses tiny synthetic data on CPU and `weights=None` so it needs no internet
and no real X-ray dataset. Exercises every public function for the
frequentist (0), fully-Bayesian (1), and partially-Bayesian (2) models.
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
    for bayes in (0, 1, 2):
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
    for bayes in (0, 1, 2):
        ds = SyntheticChest(8)
        net, _ = fcns.build_net(bayesian=bayes, weights=None, num_classes=NUM_CLASSES)
        loader = fcns.get_loader(ds, batch_size=4, num_workers=0)
        loss, acc, f1 = fcns.train(
            bayes=bayes, model=net, device=DEVICE, init_lr=1e-3, epochs=1,
            verbose=0, optimizer=Adam, train_loader=loader,
            num_classes=NUM_CLASSES, val_loader=loader, best_path=None,
            inplace=True, output=True, kl_portion=0.1, val_iter=1)
        assert np.isfinite(loss)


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
    check("build_net + forward (bayes 0/1/2)", t_build_and_forward)
    check("get_loader (weighted sampler)", t_get_loader)
    check("train + validate (bayes 0/1/2)", t_train_validate)
    check("save_net / load_net round-trip", t_save_load_roundtrip)
    check("param_summary", t_param_summary)
    check("CLAHE transform", t_clahe)
    n_ok = sum(ok for _, ok in results)
    print(f"\n==== {n_ok}/{len(results)} checks passed ====")
    raise SystemExit(0 if n_ok == len(results) else 1)
