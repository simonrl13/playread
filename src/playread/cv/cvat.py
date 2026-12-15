"""CVAT label spec (boxes + FIBA court skeleton) and pre-label conversion to CVAT shapes.

Pre-labels are kept in a neutral JSON (one record per image) and converted to CVAT's REST
annotation format here, so the labelling tool stays swappable.
"""

from __future__ import annotations

from playread.court.homography import landmarks
from playread.court.spec import CourtSpec
from playread.cv.detector import DET_CLASSES

SKELETON = "court"
BOX_COLORS = {"player": "#3d7cff", "ball": "#ff8c00", "referee": "#e02020", "rim": "#20c060"}


def keypoint_names(spec: CourtSpec) -> list[str]:
    """Court points labelled on video: all floor landmarks (rims are in the air: excluded)."""
    return [n for n in landmarks(spec) if not n.endswith("_rim")]


def _edges(names: list[str]) -> list[tuple[str, str]]:
    e = [("mid_far", "mid_near")]
    for s in ("left", "right"):

        def p(n: str, s: str = s) -> str:
            return f"{s}_{n}"

        e += [
            (p("corner_far"), "mid_far"),
            (p("corner_near"), "mid_near"),
            (p("corner_far"), p("3pt_base_far")),
            (p("3pt_base_far"), p("key_base_far")),
            (p("key_base_far"), p("key_base_near")),
            (p("key_base_near"), p("3pt_base_near")),
            (p("3pt_base_near"), p("corner_near")),
            (p("key_base_far"), p("ft_far")),
            (p("key_base_near"), p("ft_near")),
            (p("ft_far"), p("ft_center")),
            (p("ft_center"), p("ft_near")),
            (p("ft_center"), p("ft_circle_top")),
            (p("3pt_base_far"), p("3pt_join_far")),
            (p("3pt_base_near"), p("3pt_join_near")),
            (p("3pt_join_far"), p("3pt_top")),
            (p("3pt_top"), p("3pt_join_near")),
        ]
    e += [
        ("cc_far", "cc_left"),
        ("cc_left", "cc_near"),
        ("cc_near", "cc_right"),
        ("cc_right", "cc_far"),
    ]
    return [(a, b) for a, b in e if a in names and b in names]


def skeleton_svg(spec: CourtSpec) -> str:
    """SVG for CVAT's skeleton editor: points laid out like the court (far sideline on top,
    left basket on the left) on CVAT's 0..100 canvas."""
    lm = landmarks(spec)
    names = keypoint_names(spec)
    L = spec.half_length

    def xy(n):
        x, y = lm[n]
        return 5 + 90 * (x + L) / (2 * L), 50 - 45 * y / L  # keep the court's aspect ratio

    node = {n: i + 1 for i, n in enumerate(names)}
    parts = []
    for a, b in _edges(names):
        (x1, y1), (x2, y2) = xy(a), xy(b)
        parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'data-type="edge" data-node-from="{node[a]}" data-node-to="{node[b]}" '
            'stroke="black" stroke-width="0.3"></line>'
        )
    for n in names:
        x, y = xy(n)
        i = node[n]
        parts.append(
            f'<circle r="0.75" stroke="black" fill="#b3b3b3" cx="{x:.2f}" cy="{y:.2f}" '
            f'stroke-width="0.1" data-type="element node" data-element-id="{i}" '
            f'data-node-id="{i}" data-label-name="{n}"></circle>'
        )
    return "".join(parts)


def project_labels(spec: CourtSpec) -> list[dict]:
    """CVAT project labels: one rectangle label per detection class + the court skeleton."""
    labels = [
        {"name": c, "type": "rectangle", "color": BOX_COLORS.get(c, "#888888"), "attributes": []}
        for c in DET_CLASSES
    ]
    labels.append(
        {
            "name": SKELETON,
            "type": "skeleton",
            "color": "#ffd000",
            "attributes": [],
            "sublabels": [
                {"name": n, "type": "points", "color": "#ffd000", "attributes": []}
                for n in keypoint_names(spec)
            ],
            "svg": skeleton_svg(spec),
        }
    )
    return labels


def to_cvat_shapes(
    records: list[dict],
    frame_of: dict[str, int],
    label_ids: dict[str, int],
    sublabel_ids: dict[str, int],
) -> list[dict]:
    """Neutral pre-label records -> CVAT REST `shapes`.

    record = {"image": name, "boxes": [{"cls", "xyxy", "conf"}],
              "keypoints": {name: [u, v, visible]} | None}
    `frame_of` maps image names to the task's frame numbers."""
    shapes = []
    for r in records:
        f = frame_of[r["image"]]
        for b in r.get("boxes") or []:
            shapes.append(
                {
                    "type": "rectangle",
                    "frame": f,
                    "label_id": label_ids[b["cls"]],
                    "points": [float(v) for v in b["xyxy"]],
                    "occluded": False,
                    "z_order": 0,
                    "source": "auto",
                    "attributes": [],
                    "group": 0,
                }
            )
        kps = r.get("keypoints")
        if kps:
            elements = []
            for name, sid in sublabel_ids.items():
                u, v, vis = kps.get(name, (0.0, 0.0, 0))
                elements.append(
                    {
                        "type": "points",
                        "frame": f,
                        "label_id": sid,
                        "points": [float(u), float(v)],
                        "outside": not vis,
                        "occluded": False,
                        "source": "auto",
                        "attributes": [],
                    }
                )
            shapes.append(
                {
                    "type": "skeleton",
                    "frame": f,
                    "label_id": label_ids[SKELETON],
                    "points": [],
                    "occluded": False,
                    "z_order": 0,
                    "source": "auto",
                    "attributes": [],
                    "group": 0,
                    "elements": elements,
                }
            )
    return shapes


def label_name_map(labels: list[dict]) -> dict[int, str]:
    """Label id -> name for a CVAT project's labels, skeleton sublabels (the points) included:
    the labels endpoint nests those under their skeleton's `sublabels`."""
    out = {}
    for lab in labels:
        out[lab["id"]] = lab["name"]
        for sub in lab.get("sublabels") or []:
            out[sub["id"]] = sub["name"]
    return out


def skeletons_from_shapes(
    shapes: list[dict], frame_names: list[str], label_names: dict[int, str]
) -> tuple[dict[str, dict[str, tuple[float, float, int]]], dict[str, int]]:
    """CVAT `court` skeleton shapes -> {image name: {point name: (u, v, vis)}}, vis 2 =
    visible, 1 = occluded, 0 = outside (not placed). Also returns the number of skeletons
    per image: a frame should have exactly one, and only the first is kept.
    `label_names` maps label ids, sublabels included, to names."""
    out: dict[str, dict[str, tuple[float, float, int]]] = {}
    count: dict[str, int] = {}
    for s in sorted(shapes, key=lambda s: (s["frame"], s.get("id", 0))):
        if s["type"] != "skeleton" or label_names.get(s["label_id"]) != SKELETON:
            continue
        if s.get("outside"):
            continue
        name = frame_names[s["frame"]]
        count[name] = count.get(name, 0) + 1
        if name in out:
            continue
        pts = {}
        for e in s.get("elements", []):
            u, v = e["points"][:2]
            vis = 0 if e.get("outside") else (1 if e.get("occluded") else 2)
            pts[label_names[e["label_id"]]] = (float(u), float(v), vis)
        out[name] = pts
    return out, count


def boxes_to_yolo(
    shapes: list[dict],
    frame_names: list[str],
    label_names: dict[int, str],
    size: tuple[int, int],
) -> dict[str, list[str]]:
    """CVAT rectangle shapes -> YOLO label lines per image name (class order DET_CLASSES).
    `size` = (width, height) of the images. Frames without boxes get an empty list (an image
    with nothing to detect is still a valid negative). Non-box labels are ignored."""
    w, h = size
    out: dict[str, list[str]] = {n: [] for n in frame_names}
    for s in shapes:
        name = label_names.get(s["label_id"])
        if s["type"] != "rectangle" or name not in DET_CLASSES or s.get("outside"):
            continue
        x0, y0, x1, y1 = s["points"]
        x0, x1 = sorted((min(max(x0, 0), w), min(max(x1, 0), w)))
        y0, y1 = sorted((min(max(y0, 0), h), min(max(y1, 0), h)))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        cx, cy, bw, bh = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h
        out[frame_names[s["frame"]]].append(
            f"{DET_CLASSES.index(name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        )
    return out
