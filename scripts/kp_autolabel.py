"""Auto-label court keypoints on kp-g1 frames, and compare auto-labels with hand labels.

    # camera-tracking homography, raw and snapped to the floor paint (no labels read)
    python scripts/kp_autolabel.py snap --rows 0-9 --out data/interim/autolabel/snap.json
    # Claude vision (needs Anthropic credentials and the anthropic package; spend capped)
    uv run --with anthropic python scripts/kp_autolabel.py claude --rows 0-9 \\
        --out data/interim/autolabel/claude.json --max-usd 2
    # compare with the hand labels from kp_label_export.py
    python scripts/kp_autolabel.py compare data/interim/autolabel/snap.json ... \\
        --labels data/interim/datasets/nbb_kp_g1/points_fiba.json
    # training folder from trusted snaps (or --labels points_fiba.json for hand labels)
    python scripts/kp_autolabel.py dataset --preds data/interim/autolabel/snap_train.json \\
        --trusted-only --out data/interim/datasets/kp_g1_snap

`snap` and `claude` read only the frames (and, for snap, the run cache): never the labels.
Predictions are {image: {method: {point: [u, v]}}} in 1280x720 pixels; a point that is not
predicted is left out.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from playread.court.homography import landmarks, project
from playread.court.spec import FIBA
from playread.cv.cvat import keypoint_names
from playread.cv.kp_labelling import (
    court_bbox,
    keypoint_bbox,
    label_qa,
    to_model_layout,
    yolo_pose_line,
)
from playread.cv.line_snap import SnapConfig, near_court_mask, paint_edges, snap_homography

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "kp_labelling.yaml"


def _rows(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _tuple(v):
    return tuple(_tuple(x) for x in v) if isinstance(v, list) else v


def _cfg() -> dict:
    return yaml.safe_load(CFG.read_text(encoding="utf-8"))


def _names(cfg: dict) -> list[str]:
    """Points to predict: the CVAT court points minus the ones the export ignores."""
    ignore = set(cfg["export"].get("ignore", []))
    return [n for n in keypoint_names(FIBA) if n not in ignore]


def _visible(uv, z, w, h, boxes, margin=2.0) -> bool:
    if not (z > 0 and np.isfinite(uv).all()):
        return False
    u, v = uv
    if not (margin <= u < w - margin and margin <= v < h - margin):
        return False
    return not any(x0 <= u < x1 and y0 <= v < y1 for x0, y0, x1, y1 in boxes)


def _project_points(H, names, w, h, boxes) -> dict[str, list[float]]:
    lm = landmarks(FIBA)
    court = np.array([lm[n] for n in names], float)
    z = np.c_[court, np.ones(len(court))] @ np.asarray(H, float).T
    uv = project(H, court)
    return {
        n: [round(float(p[0]), 1), round(float(p[1]), 1)]
        for n, p, zz in zip(names, uv, z[:, 2], strict=True)
        if _visible(p, zz, w, h, boxes)
    }


def cmd_snap(a) -> None:
    cfg = _cfg()
    al = cfg["autolabel"]
    run = ROOT / al["run"] / "cache"
    snap_cfg = SnapConfig(**{k: _tuple(v) for k, v in al["snap"].items()})
    man = pd.read_csv(ROOT / al["images"] / "../manifest.csv")
    frames = pd.read_parquet(run / "frames.parquet").set_index("frame")
    dets = pd.read_parquet(run / "dets.parquet")
    overlay = [
        tuple(b)
        for b in yaml.safe_load((ROOT / al["camera_config"]).read_text())["camera"]["ignore_boxes"]
    ]
    names = _names(cfg)
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    for i in _rows(a.rows):
        r = man.iloc[i]
        img = cv2.imread(str(ROOT / al["images"] / r.image))
        h, w = img.shape[:2]
        H0 = np.array(frames.loc[r.frame, "H"], float).reshape(3, 3)
        d = dets[(dets.frame == r.frame) & (dets.cls != "ball")]
        p = snap_cfg.people_pad_px
        people = [
            (x0 - p, y0 - p, x1 + p, y1 + p)
            for x0, y0, x1, y1 in d[["x0", "y0", "x1", "y1"]].to_numpy()
        ]
        ev = paint_edges(
            img,
            snap_cfg,
            people + overlay,
            near_court_mask(H0, FIBA, img.shape, snap_cfg.court_margin_m),
        )
        valid = np.ones((h, w), np.uint8)
        for x0, y0, x1, y1 in people + overlay:
            valid[max(int(y0), 0) : max(int(y1), 0), max(int(x0), 0) : max(int(x1), 0)] = 0
        res = snap_homography(H0, ev, FIBA, snap_cfg, valid)
        out.setdefault(r.image, {})
        out[r.image]["camera"] = _project_points(H0, names, w, h, overlay)
        out[r.image]["snap"] = _project_points(res.H, names, w, h, overlay)
        out[r.image]["snap_info"] = {
            "support_start": res.support_start,
            "support": res.support,
            "trusted": res.trusted,
        }
        print(
            f"{i:3d} {r.image}  support {res.support_start:.2f} -> {res.support:.2f}"
            f"  trusted={res.trusted}"
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"-> {a.out}")


PROMPT = ROOT / "configs" / "kp_autolabel_prompt.txt"  # {W}x{H}: image size sent


def cmd_claude(a) -> None:
    import anthropic  # only this subcommand needs it: uv run --with anthropic ...

    cfg = _cfg()
    al = cfg["autolabel"]
    cl = al["claude"]
    names = _names(cfg)
    man = pd.read_csv(ROOT / al["images"] / "../manifest.csv")
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    log_path = a.out.with_suffix(".usage.json")
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    spent = sum(e["usd"] for e in log)
    p_in, p_out = cl["usd_per_mtok_in"] / 1e6, cl["usd_per_mtok_out"] / 1e6
    worst = cl["input_tokens_est"] * p_in + cl["max_tokens"] * p_out
    schema = {
        "type": "object",
        "properties": {
            "points": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": names},
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                    },
                    "required": ["name", "x", "y"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["points"],
        "additionalProperties": False,
    }
    prompt = PROMPT.read_text(encoding="utf-8")
    client = anthropic.Anthropic()
    S = cl["upscale"]
    for i in _rows(a.rows):
        r = man.iloc[i]
        if "claude" in out.get(r.image, {}):
            print(f"{i:3d} {r.image}: done before, skipped")
            continue
        if spent + worst > a.max_usd:
            print(
                f"stop: spent ${spent:.3f}; the next call could cost up to ${worst:.3f}"
                f" (cap ${a.max_usd})"
            )
            break
        img = cv2.imread(str(ROOT / al["images"] / r.image))
        h, w = img.shape[:2]
        big = cv2.resize(img, (w * S, h * S), interpolation=cv2.INTER_CUBIC)
        ok, buf = cv2.imencode(".png", big)
        data = base64.standard_b64encode(buf.tobytes()).decode()
        t0 = time.time()
        msg = client.beta.messages.create(
            model=cl["model"],
            max_tokens=cl["max_tokens"],
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={
                "effort": cl["effort"],
                "format": {"type": "json_schema", "schema": schema},
            },
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": data},
                            "transformations": {"oversized_image": "error"},
                        },
                        {
                            "type": "text",
                            "text": prompt.replace("{W}", str(w * S)).replace("{H}", str(h * S)),
                        },
                    ],
                }
            ],
        )
        u = msg.usage
        usd = u.input_tokens * p_in + u.output_tokens * p_out
        usd += (getattr(u, "cache_creation_input_tokens", 0) or 0) * p_in * 1.25
        usd += (getattr(u, "cache_read_input_tokens", 0) or 0) * p_in * 0.1
        spent += usd
        log.append(
            {
                "image": r.image,
                "model": msg.model,
                "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens,
                "usd": round(usd, 5),
                "stop_reason": msg.stop_reason,
                "seconds": round(time.time() - t0, 1),
            }
        )
        log_path.write_text(json.dumps(log, indent=1), encoding="utf-8")
        if msg.stop_reason == "refusal":
            print(f"{i:3d} {r.image}: refused")
            continue
        text = next(b.text for b in msg.content if b.type == "text")
        pts = {
            p["name"]: [round(p["x"] / S, 1), round(p["y"] / S, 1)]
            for p in json.loads(text)["points"]
        }
        out.setdefault(r.image, {})["claude"] = pts
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"{i:3d} {r.image}: {len(pts)} points, ${usd:.4f} (total ${spent:.4f}), {msg.model}")
    print(f"spent ${spent:.4f} in {len(log)} calls -> {a.out}")


def _fit_reproject(pts: dict, names: list[str], w: int, h: int, ransac_px: float) -> dict:
    """Points re-predicted from one homography fitted (RANSAC) to the given points."""
    lm = landmarks(FIBA)
    use = [n for n in pts if n in lm]
    if len(use) < 4:
        return {}
    H, _ = cv2.findHomography(
        np.array([lm[n] for n in use]), np.array([pts[n] for n in use]), cv2.RANSAC, ransac_px
    )
    return {} if H is None else _project_points(H, names, w, h, [])


def cmd_compare(a) -> None:
    cfg = _cfg()
    tol = cfg["autolabel"]["compare_px"]
    names = _names(cfg)
    gt = json.loads(a.labels.read_text())
    preds: dict = {}
    for f in a.preds:
        for img, methods in json.loads(Path(f).read_text()).items():
            preds.setdefault(img, {}).update(
                {k: v for k, v in methods.items() if not k.endswith("_info")}
            )
    rows = []
    for img, rec in gt.items():
        w, h = rec["size"]
        lab = {n: p for n, p in rec["points"].items() if p[2] > 0 and n in names}
        methods = dict(preds.get(img, {}))
        if "claude" in methods:
            methods["claude+H"] = _fit_reproject(methods["claude"], names, w, h, 15.0)
        for m, pts in methods.items():
            for n, (u, v, _) in lab.items():
                e = float(np.hypot(pts[n][0] - u, pts[n][1] - v)) if n in pts else np.nan
                rows.append({"image": img, "method": m, "point": n, "err_px": e})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no overlap between predictions and labels")
    # Agreement of the hand labels with themselves: each point vs a homography of the others.
    lm = landmarks(FIBA)
    loo = []
    for rec in gt.values():
        lab = {n: p for n, p in rec["points"].items() if p[2] > 0 and n in names}
        ns = list(lab)
        for k, n in enumerate(ns):
            others = [m for j, m in enumerate(ns) if j != k]
            if len(others) < 4:
                continue
            H, _ = cv2.findHomography(
                np.array([lm[m] for m in others]), np.array([lab[m][:2] for m in others]), 0
            )
            loo.append(float(np.linalg.norm(project(H, np.array([lm[n]]))[0] - lab[n][:2])))
    loo = np.array(loo)
    print(
        f"{len(gt)} hand-labelled frames, "
        f"{len(df[df.method == df.method.iloc[0]])} labelled points "
        f"(ignored: {', '.join(cfg['export'].get('ignore', [])) or 'none'})"
    )
    print(
        "hand labels vs a homography of the frame's other hand labels: "
        f"median {np.median(loo):.1f} px, "
        f"{(loo <= tol).mean():.0%} within {tol:g} px"
    )
    summ = []
    for m, g in df.groupby("method"):
        e = g.err_px.to_numpy()
        found = np.isfinite(e)
        summ.append(
            {
                "method": m,
                "predicted": f"{found.mean():.0%}",
                "median_px": round(float(np.nanmedian(e)), 1) if found.any() else np.nan,
                f"within_{tol:g}px": f"{(np.nan_to_num(e, nan=1e9) <= tol).mean():.0%}",
                "within_15px": f"{(np.nan_to_num(e, nan=1e9) <= 15).mean():.0%}",
            }
        )
    print(pd.DataFrame(summ).to_string(index=False))
    print(
        "(within N px counts points a method did not predict as misses;"
        " median is over predicted points)"
    )
    if a.csv:
        df.to_csv(a.csv, index=False)


def cmd_dataset(a) -> None:
    """Training folder (images/ + labels/, YOLO pose in the model layout) from auto-labels
    (--preds, one method) or hand labels (--labels points_fiba.json)."""
    cfg = _cfg()
    names, ex = _names(cfg), cfg["export"]
    img_dir = ROOT / cfg["autolabel"]["images"]
    if a.preds:
        raw = json.loads(a.preds.read_text())
        recs = {}
        for img, m in raw.items():
            if a.trusted_only and not m.get(f"{a.method}_info", {}).get("trusted", True):
                continue
            recs[img] = {n: (*m[a.method][n], 2) for n in names if n in m.get(a.method, {})}
    else:
        recs = {
            img: {n: tuple(p) for n, p in r["points"].items() if n in names}
            for img, r in json.loads(a.labels.read_text()).items()
        }
    if a.images:
        keep = {ln.strip() for ln in a.images.read_text().splitlines() if ln.strip()}
        recs = {k: v for k, v in recs.items() if k in keep}
    for sub in ("images", "labels"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
        for old in (a.out / sub).iterdir():
            old.unlink()
    S, n_ok = ex["stretch"], 0
    for img_name, pts in sorted(recs.items()):
        img = cv2.imread(str(img_dir / img_name))
        h, w = img.shape[:2]
        q = label_qa(pts, FIBA, (w, h), ex["residual_px"], ex["min_points"], ex["border_px"])
        if q.n_points < ex["min_points"] or q.H is None:
            continue
        kp = to_model_layout(pts)
        box = court_bbox(q.H, FIBA, (w, h)) or keypoint_bbox(kp, (w, h))
        cv2.imwrite(str(a.out / "images" / img_name), cv2.resize(img, (S, S)) if S else img)
        (a.out / "labels" / (Path(img_name).stem + ".txt")).write_text(
            yolo_pose_line(kp, box, (w, h)) + "\n", encoding="utf-8"
        )
        n_ok += 1
    print(f"{n_ok} of {len(recs)} frames -> {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snap")
    s.add_argument("--rows", required=True, help="manifest rows, e.g. 0-9 or 0-9,20")
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("claude")
    c.add_argument("--rows", required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--max-usd", type=float, required=True)
    k = sub.add_parser("compare")
    k.add_argument("preds", nargs="+")
    k.add_argument("--labels", type=Path, required=True)
    k.add_argument("--csv", type=Path)
    d = sub.add_parser("dataset")
    src = d.add_mutually_exclusive_group(required=True)
    src.add_argument("--preds", type=Path)
    src.add_argument("--labels", type=Path)
    d.add_argument("--method", default="snap")
    d.add_argument("--trusted-only", action="store_true")
    d.add_argument("--images", type=Path, help="text file: image names to keep")
    d.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cmds = {"snap": cmd_snap, "claude": cmd_claude, "compare": cmd_compare, "dataset": cmd_dataset}
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
