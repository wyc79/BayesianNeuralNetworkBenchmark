"""Build the RSNA Pneumonia external test set from the Kaggle competition zip.

Uses stage_2_train_images (the only labeled split). Binary mapping:
  "Lung Opacity" -> PNEUMONIA, "Normal" -> NORMAL,
  "No Lung Opacity / Not Normal" -> excluded (no Kermany counterpart).
Writes <out>/rsna_test/{NORMAL,PNEUMONIA}/<patientId>.png (8-bit, full resolution) and
<out>/labels.csv (patientId, class, label, ViewPosition, PatientSex, PatientAge).
Resumable: existing PNGs are skipped. --max-seconds stops early so it can run in chunks.

    python prep_rsna.py ZIP OUT [--max-seconds 150]
    python prep_rsna.py ZIP OUT --tar      # pack OUT/rsna_test -> OUT/rsna_test_parts/*.tar
"""
import argparse, io, os, sys, tarfile, time, zipfile
import numpy as np, pandas as pd, pydicom
from PIL import Image

EXCLUDE = "No Lung Opacity / Not Normal"


def select(zf):
    info = pd.read_csv(zf.open("stage_2_detailed_class_info.csv")).drop_duplicates("patientId")
    info = info[info["class"] != EXCLUDE].copy()
    info["label"] = np.where(info["class"] == "Lung Opacity", "PNEUMONIA", "NORMAL")
    return info.sort_values("patientId").reset_index(drop=True)


def to_png(raw):
    ds = pydicom.dcmread(io.BytesIO(raw))
    a = ds.pixel_array.astype(np.float32)
    if ds.get("PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        a = a.max() - a
    if a.max() > 255:                       # RSNA is 8-bit already; rescale only if not
        a = (a - a.min()) / max(a.max() - a.min(), 1) * 255
    meta = {k: str(ds.get(k, "")) for k in ("ViewPosition", "PatientSex", "PatientAge")}
    return Image.fromarray(a.astype(np.uint8)), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip"); ap.add_argument("out")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--tar", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th image (parallel runs)")
    a = ap.parse_args()
    split = os.path.join(a.out, "rsna_test")

    if a.tar:                                   # pack into ~650 MB parts (Drive / Colab friendly)
        files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(split) for f in fs if f.endswith(".png"))
        parts, cur, sz = [], [], 0
        for f in files:
            cur.append(f); sz += os.path.getsize(f)
            if sz >= 650 * 2**20:
                parts.append(cur); cur, sz = [], 0
        if cur:
            parts.append(cur)
        pdir = os.path.join(a.out, "rsna_test_parts"); os.makedirs(pdir, exist_ok=True)
        for i, p in enumerate(parts):
            dst = os.path.join(pdir, f"rsna_test_part{i:02d}.tar")
            if os.path.exists(dst):
                continue
            with tarfile.open(dst + ".tmp", "w") as t:
                for f in p:
                    t.add(f, arcname=os.path.relpath(f, a.out))
            os.replace(dst + ".tmp", dst)
            print("wrote", dst, len(p))
        return

    zf = zipfile.ZipFile(a.zip)
    info = select(zf)
    si, sn = map(int, a.shard.split("/"))
    meta_path = os.path.join(a.out, f"meta_partial_{si}of{sn}.csv" if sn > 1 else "meta_partial.csv")
    done_meta = pd.read_csv(meta_path, dtype=str) if os.path.exists(meta_path) else pd.DataFrame(
        columns=["patientId", "ViewPosition", "PatientSex", "PatientAge"])
    have = set(done_meta["patientId"])
    t0, new = time.time(), []
    for lbl in ("NORMAL", "PNEUMONIA"):
        os.makedirs(os.path.join(split, lbl), exist_ok=True)
    for k, (pid, lbl) in enumerate(zip(info["patientId"], info["label"])):
        if k % sn != si:
            continue
        dst = os.path.join(split, lbl, f"{pid}.png")
        if pid in have and os.path.exists(dst):
            continue
        img, meta = to_png(zf.read(f"stage_2_train_images/{pid}.dcm"))
        img.save(dst + ".tmp", format="PNG")
        os.replace(dst + ".tmp", dst)
        new.append({"patientId": pid, **meta})
        if a.max_seconds and time.time() - t0 > a.max_seconds:
            break
    if new:
        done_meta = pd.concat([done_meta, pd.DataFrame(new)], ignore_index=True)
        done_meta.to_csv(meta_path + ".tmp", index=False)
        os.replace(meta_path + ".tmp", meta_path)   # atomic: a parallel shard never reads half a file
    import glob
    all_meta = pd.concat([pd.read_csv(f, dtype=str) for f in
                          glob.glob(os.path.join(a.out, "meta_partial*.csv"))], ignore_index=True)
    done_meta = all_meta.drop_duplicates("patientId")
    n_done = len(done_meta)
    print(f"+{len(new)} this run | {n_done}/{len(info)} done | {time.time() - t0:.0f}s")
    if n_done == len(info):
        lab = info.merge(done_meta.drop_duplicates("patientId"), on="patientId", how="left")
        lab.to_csv(os.path.join(a.out, "labels.csv"), index=False)
        print("COMPLETE ->", os.path.join(a.out, "labels.csv"))
        print(lab["label"].value_counts().to_string())
        print(pd.crosstab(lab["label"], lab["ViewPosition"]).to_string())


if __name__ == "__main__":
    sys.exit(main())
