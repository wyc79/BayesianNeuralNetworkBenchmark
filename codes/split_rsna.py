"""Split the RSNA Pneumonia images (built by prep_rsna.py) for training on RSNA (E11).

Design (decided 2026-10-05, see revision/07_STATUS.md):
  - Same two classes as Kermany and E10: NORMAL ("Normal") vs PNEUMONIA ("Lung Opacity").
    "No Lung Opacity / Not Normal" is not used (prep_rsna.py already drops it).
  - test : 20% of every (label, view) stratum, so the test set keeps RSNA's own class and
           AP/PA mix. One image per patient, so the split is patient-disjoint by construction.
  - train: a random sample of the remaining images that matches the Kermany training pool
           exactly (1,349 NORMAL + 3,883 PNEUMONIA = 5,232). Within each class the AP/PA mix
           follows the remaining pool. The notebook's balanced_val_split then holds out
           100 per class for validation, as on Kermany.
  - unused: everything else (kept in the file so the split is fully auditable).
  - One fixed seed (79, the repo's split seed): the same call always gives the same split.

    python split_rsna.py LABELS_CSV OUT_CSV
    python split_rsna.py LABELS_CSV OUT_CSV --materialize SRC DST
        SRC = the unpacked prep_rsna output (SRC/{NORMAL,PNEUMONIA}/<patientId>.png)
        DST gets DST/train/... and DST/test/... (ImageFolder layout, symlinks by default)
"""
import argparse, os, shutil, sys
import numpy as np
import pandas as pd

SEED = 79
TEST_FRAC = 0.20
KERMANY_TRAIN = {"NORMAL": 1349, "PNEUMONIA": 3883}   # Kermany train pool after val returned
CLASSES = ("NORMAL", "PNEUMONIA")


def _alloc(sizes, total):
    """Split `total` across strata proportionally to `sizes` (largest remainder, exact sum)."""
    sizes = np.asarray(sizes, dtype=float)
    raw = sizes / sizes.sum() * total
    out = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - out))[: total - out.sum()]:
        out[i] += 1
    return out


def make_split(labels, seed=SEED, test_frac=TEST_FRAC, train_counts=KERMANY_TRAIN):
    """labels: DataFrame with patientId, label, ViewPosition. Returns it with a `split` column."""
    df = labels[["patientId", "label", "ViewPosition"]].copy()
    if not df["patientId"].is_unique:
        raise ValueError("patientId is not unique: one image per patient is assumed")
    if set(df["label"]) - set(CLASSES):
        raise ValueError(f"unexpected labels: {set(df['label']) - set(CLASSES)}")
    df = df.sort_values("patientId").reset_index(drop=True)   # order-independent input
    rng = np.random.default_rng(seed)
    df["split"] = "unused"

    # 1. test: test_frac of every (label, view) stratum
    for _, idx in sorted(df.groupby(["label", "ViewPosition"]).groups.items()):
        idx = np.asarray(sorted(idx))
        n = int(round(len(idx) * test_frac))
        df.loc[rng.choice(idx, n, replace=False), "split"] = "test"

    # 2. train: exact per-class counts from the rest, view mix proportional to the pool
    for lbl in CLASSES:
        pool = df[(df["label"] == lbl) & (df["split"] == "unused")]
        want = train_counts[lbl]
        if want > len(pool):
            raise ValueError(f"{lbl}: need {want} training images, only {len(pool)} left")
        groups = sorted(pool.groupby("ViewPosition").groups.items())
        for (_, idx), n in zip(groups, _alloc([len(i) for _, i in groups], want)):
            df.loc[rng.choice(np.asarray(sorted(idx)), n, replace=False), "split"] = "train"
    return df


def validate_split(split_df, labels, train_counts=KERMANY_TRAIN, test_frac=TEST_FRAC):
    """Check a stored split against labels.csv without regenerating it.

    The committed rsna_split.csv is the source of truth. Regenerating it on another machine is
    not guaranteed to give the same rows (numpy's Generator sampling is not promised to be
    identical across numpy versions), so the notebook validates the committed file instead:
    same patients and labels as labels.csv, exact Kermany train counts, 20% test per stratum."""
    s = split_df.set_index("patientId")
    lab = labels.set_index("patientId")
    if not s.index.is_unique:
        raise ValueError("split: duplicate patientId")
    if set(s.index) != set(lab.index):
        raise ValueError("split and labels.csv have different patients")
    lab = lab.loc[s.index]
    for col in ("label", "ViewPosition"):
        if not (s[col].astype(str).values == lab[col].astype(str).values).all():
            raise ValueError(f"split and labels.csv disagree on {col}")
    if set(s["split"]) - {"train", "test", "unused"}:
        raise ValueError(f"unknown split values: {set(s['split'])}")
    got = s[s["split"] == "train"]["label"].value_counts().to_dict()
    if got != dict(train_counts):
        raise ValueError(f"train counts {got} != {dict(train_counts)}")
    for key, g in s.groupby(["label", "ViewPosition"]):
        if (g["split"] == "test").sum() != int(round(len(g) * test_frac)):
            raise ValueError(f"test count wrong for stratum {key}")
    return True


def materialize(split_df, src, dst, link=True):
    """Build dst/{train,test}/{NORMAL,PNEUMONIA}/<patientId>.png from the prep_rsna images.

    Symlinks by default (fast, no extra disk); ensure_local_cache reads through them. Builds
    into a temporary folder and renames it at the end, so an interrupted run never leaves a
    partial dst. Refuses an existing dst so a stale or different split is never mixed in."""
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} already exists; delete it to rebuild the split")
    tmp = dst.rstrip(os.sep) + ".building"
    shutil.rmtree(tmp, ignore_errors=True)
    n = 0
    for row in split_df[split_df["split"] != "unused"].itertuples():
        s = os.path.join(src, row.label, f"{row.patientId}.png")
        if not os.path.exists(s):
            shutil.rmtree(tmp, ignore_errors=True)
            raise FileNotFoundError(s)
        d = os.path.join(tmp, row.split, row.label, f"{row.patientId}.png")
        os.makedirs(os.path.dirname(d), exist_ok=True)
        os.symlink(os.path.abspath(s), d) if link else shutil.copy(s, d)
        n += 1
    os.rename(tmp, dst)
    return n


def summary(df):
    return pd.crosstab([df["split"], df["label"]], df["ViewPosition"], margins=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels"); ap.add_argument("out")
    ap.add_argument("--materialize", nargs=2, metavar=("SRC", "DST"))
    ap.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    a = ap.parse_args()
    df = make_split(pd.read_csv(a.labels))
    df.to_csv(a.out, index=False)
    print(summary(df).to_string())
    if a.materialize:
        print("materialized", materialize(df, *a.materialize, link=not a.copy), "images")


if __name__ == "__main__":
    sys.exit(main())
