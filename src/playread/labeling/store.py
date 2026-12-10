"""Append-only JSONL label store: data/labels/<game_id>/<mode>.jsonl (gitignored).

Each line is one submission; the latest line per item key wins, so relabelling never
rewrites history.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from playread.data.games import ROOT
from playread.labeling.schema import MODES

LABELS_DIR = ROOT / "data/labels"


class LabelStore:
    def __init__(self, game_id: str, root: Path = LABELS_DIR):
        self.dir = Path(root) / game_id
        self.game_id = game_id
        self._lock = threading.Lock()

    def path(self, mode: str) -> Path:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        return self.dir / f"{mode}.jsonl"

    def append(
        self, mode: str, key: str, labels: dict, *, pred: dict, labeler: str, source: str = "tool"
    ) -> dict:
        rec = {
            "game_id": self.game_id,
            "mode": mode,
            "key": key,
            "labels": labels,
            "pred": pred,
            "labeler": labeler,
            "source": source,
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with self.path(mode).open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def latest(self, mode: str) -> dict[str, dict]:
        """key -> latest record."""
        p = self.path(mode)
        out: dict[str, dict] = {}
        if not p.exists():
            return out
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    out[rec["key"]] = rec
        return out
