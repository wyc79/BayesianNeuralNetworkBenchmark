"""Tests for split_rsna.py. No data needed: synthetic labels with RSNA's class x view counts.

    python test_split_rsna.py
"""
import os, tempfile, traceback
import numpy as np
import pandas as pd
import split_rsna as S

results = []


def check(name):
    def deco(fn):
        try:
            fn(); results.append((name, True, ""))
        except Exception:
            results.append((name, False, traceback.format_exc()))
        return fn
    return deco


def fake_labels(seed=0):
    """Same (label, view) counts as the real labels.csv."""
    counts = {("NORMAL", "AP"): 1637, ("NORMAL", "PA"): 7214,
              ("PNEUMONIA", "AP"): 4664, ("PNEUMONIA", "PA"): 1348}
    rows = [(f"p{lbl[0]}{v}{i:05d}", lbl, v) for (lbl, v), n in counts.items() for i in range(n)]
    df = pd.DataFrame(rows, columns=["patientId", "label", "ViewPosition"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


@check("train counts match Kermany exactly")
def _():
    df = S.make_split(fake_labels())
    tr = df[df.split == "train"]["label"].value_counts().to_dict()
    assert tr == S.KERMANY_TRAIN, tr


@check("test is 20% of every (label, view) stratum")
def _():
    df = S.make_split(fake_labels())
    for (lbl, v), g in df.groupby(["label", "ViewPosition"]):
        assert (g.split == "test").sum() == round(len(g) * 0.2), (lbl, v)


@check("splits are disjoint and every image is assigned once")
def _():
    df = S.make_split(fake_labels())
    assert df.patientId.is_unique and set(df.split) == {"train", "test", "unused"}
    assert len(df) == 14863


@check("deterministic, and independent of input row order")
def _():
    a = S.make_split(fake_labels(0)).set_index("patientId").split
    b = S.make_split(fake_labels(1)).set_index("patientId").split
    assert a.sort_index().equals(b.sort_index())


@check("a different seed gives a different split")
def _():
    a = S.make_split(fake_labels(), seed=79).set_index("patientId").split.sort_index()
    b = S.make_split(fake_labels(), seed=80).set_index("patientId").split.sort_index()
    assert not a.equals(b)


@check("train view mix follows the remaining pool within each class")
def _():
    df = S.make_split(fake_labels())
    tr = df[df.split == "train"]
    pool = df[df.split != "test"]
    for lbl in S.CLASSES:
        p = (pool[pool.label == lbl].ViewPosition == "AP").mean()
        t = (tr[tr.label == lbl].ViewPosition == "AP").mean()
        assert abs(p - t) < 1e-3, (lbl, p, t)


@check("duplicate patientId is refused")
def _():
    df = fake_labels()
    df = pd.concat([df, df.iloc[:1]])
    try:
        S.make_split(df); raise AssertionError("no error")
    except ValueError:
        pass


@check("too few images for the Kermany counts is refused")
def _():
    df = fake_labels()
    df = df[~((df.label == "PNEUMONIA") & (df.index % 2 == 0))]
    try:
        S.make_split(df); raise AssertionError("no error")
    except ValueError:
        pass


def _src_tree(df, root):
    for r in df.itertuples():
        os.makedirs(os.path.join(root, r.label), exist_ok=True)
        open(os.path.join(root, r.label, f"{r.patientId}.png"), "w").close()


@check("materialize builds the ImageFolder layout and refuses an existing target")
def _():
    df = S.make_split(fake_labels())
    with tempfile.TemporaryDirectory() as t:
        src, dst = os.path.join(t, "src"), os.path.join(t, "dst")
        _src_tree(df, src)
        n = S.materialize(df, src, dst)
        assert n == (df.split != "unused").sum()
        for sp in ("train", "test"):
            for lbl in S.CLASSES:
                got = len(os.listdir(os.path.join(dst, sp, lbl)))
                assert got == ((df.split == sp) & (df.label == lbl)).sum()
        try:
            S.materialize(df, src, dst); raise AssertionError("no error")
        except FileExistsError:
            pass


@check("materialize with a missing source image leaves no partial target")
def _():
    df = S.make_split(fake_labels())
    with tempfile.TemporaryDirectory() as t:
        src, dst = os.path.join(t, "src"), os.path.join(t, "dst")
        _src_tree(df, src)
        r = df[df.split == "test"].iloc[-1]
        os.remove(os.path.join(src, r.label, f"{r.patientId}.png"))
        try:
            S.materialize(df, src, dst); raise AssertionError("no error")
        except FileNotFoundError:
            pass
        assert not os.path.exists(dst) and not os.path.exists(dst + ".building")


@check("validate_split accepts the split make_split produced")
def _():
    lab = fake_labels()
    assert S.validate_split(S.make_split(lab), lab)


def _expect_invalid(df, lab):
    try:
        S.validate_split(df, lab); raise AssertionError("accepted a bad split")
    except ValueError:
        pass


@check("validate_split rejects a flipped label, a moved image, and a missing patient")
def _():
    lab = fake_labels()
    good = S.make_split(lab)
    bad = good.copy(); bad.loc[0, "label"] = "PNEUMONIA" if bad.loc[0, "label"] == "NORMAL" else "NORMAL"
    _expect_invalid(bad, lab)
    bad = good.copy(); bad.loc[bad.index[bad.split == "train"][0], "split"] = "test"
    _expect_invalid(bad, lab)
    _expect_invalid(good.iloc[1:], lab)


if __name__ == "__main__":
    for name, ok, err in results:
        print(("PASS " if ok else "FAIL ") + name)
        if err:
            print(err)
    n_ok = sum(ok for _, ok, _ in results)
    print(f"{n_ok}/{len(results)} passed")
    raise SystemExit(0 if n_ok == len(results) else 1)
