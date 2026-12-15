"""YOLO-format dataset helpers: class remapping of public datasets onto our classes.

No ultralytics import here (see cv/detector.py)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import yaml

from playread.cv.detector import DET_CLASSES

# Roboflow basketball-player-detection-3 class names -> ours (None = drop).
ROBOFLOW_PLAYER_DET = {
    "ball": "ball",
    "ball-in-basket": "ball",
    "number": None,
    "player": "player",
    "player-in-possession": "player",
    "player-jump-shot": "player",
    "player-layup-dunk": "player",
    "player-shot-block": "player",
    "referee": "referee",
    "rim": "rim",
}


def remap_label_lines(lines: list[str], src_names: list[str], mapping: dict) -> list[str]:
    """Rewrite YOLO label lines `cls x y w h` from source class ids to DET_CLASSES ids."""
    out = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        target = mapping.get(src_names[int(parts[0])])
        if target is None:
            continue
        out.append(" ".join([str(DET_CLASSES.index(target)), *parts[1:]]))
    return out


def remap_yolo_dataset(src: Path, dst: Path, mapping: dict) -> Path:
    """Copy a YOLO dataset (train/valid/test with images/ and labels/) to `dst`, remapping
    classes. Returns the new data.yaml."""
    src_names = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))["names"]
    if dst.exists():
        shutil.rmtree(dst)
    for split in ("train", "valid", "test"):
        if not (src / split / "images").is_dir():
            continue
        (dst / split / "labels").mkdir(parents=True)
        shutil.copytree(src / split / "images", dst / split / "images")
        for lab in (src / split / "labels").glob("*.txt"):
            lines = lab.read_text(encoding="utf-8").splitlines()
            out = remap_label_lines(lines, src_names, mapping)
            (dst / split / "labels" / lab.name).write_text("\n".join(out), encoding="utf-8")
    data = {
        "path": str(dst.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": dict(enumerate(DET_CLASSES)),
    }
    (dst / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return dst / "data.yaml"


def merge_yolo(base: Path, extras: list[Path], out: Path, repeat: int = 1) -> Path:
    """Training set = `base` (a YOLO dataset with train/ valid/ [test/] and data.yaml) plus
    `extras` (folders with images/ + labels/) copied `repeat` times into train/ (oversampling
    a small in-domain set). valid/ and test/ come from `base` only. Returns the data.yaml."""
    base, out = Path(base), Path(out)
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "valid", "test"):
        if (base / split).exists():
            shutil.copytree(base / split, out / split)
    for ex in map(Path, extras):
        for img in sorted((ex / "images").iterdir()):
            lab = ex / "labels" / (img.stem + ".txt")
            for r in range(repeat):
                stem = f"{ex.name}_{img.stem}_r{r}"
                shutil.copy2(img, out / "train" / "images" / (stem + img.suffix))
                shutil.copy2(lab, out / "train" / "labels" / (stem + ".txt"))
    y = yaml.safe_load((base / "data.yaml").read_text())
    y["path"] = str(out.resolve())
    (out / "data.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    return out / "data.yaml"


def pose_dataset_yaml(src: Path, dst_yaml: Path) -> Path:
    """Write a data.yaml for a YOLO pose export (e.g. Roboflow court keypoints) with an
    absolute `path`, keeping its kpt_shape, flip_idx and names. Images are not copied.

    Roboflow exports use paths like `../train/images`, which ultralytics resolves relative
    to its own settings dir, not to the yaml; an absolute root avoids that."""
    src, dst_yaml = Path(src), Path(dst_yaml)
    y = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    out = {
        "path": str(src.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "kpt_shape": y["kpt_shape"],
        "flip_idx": y["flip_idx"],
        "names": dict(enumerate(y["names"])),
    }
    dst_yaml.parent.mkdir(parents=True, exist_ok=True)
    dst_yaml.write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    return dst_yaml


def read_yolo_pose_labels(path: Path, img_w: int, img_h: int) -> list[dict]:
    """Objects of one YOLO pose label file: {"cls", "xyxy", "kpts" (K, 2) pixels, NaN where
    the point is not labelled (visibility 0), "vis" (K,)}."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 8:
            continue
        cls, cx, cy, w, h = int(p[0]), *map(float, p[1:5])
        k = np.array(list(map(float, p[5:])), float)
        dim = 3 if len(k) % 3 == 0 else 2
        k = k.reshape(-1, dim)
        vis = k[:, 2] if dim == 3 else np.ones(len(k))
        xy = k[:, :2] * [img_w, img_h]
        xy[vis <= 0] = np.nan
        box = [
            (cx - w / 2) * img_w,
            (cy - h / 2) * img_h,
            (cx + w / 2) * img_w,
            (cy + h / 2) * img_h,
        ]
        out.append({"cls": cls, "xyxy": box, "kpts": xy, "vis": vis})
    return out
