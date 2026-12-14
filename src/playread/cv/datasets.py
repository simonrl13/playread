"""YOLO-format dataset helpers: class remapping of public datasets onto our classes.

No ultralytics import here (see cv/detector.py)."""

from __future__ import annotations

import shutil
from pathlib import Path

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
