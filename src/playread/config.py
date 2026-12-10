"""Load threshold configs (configs/*.yaml) into typed dataclasses."""

from __future__ import annotations

import dataclasses
import typing
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_yaml(name_or_path: str | Path) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = CONFIG_DIR / f"{p}.yaml"
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def from_dict(cls, data: dict):
    """Build dataclass `cls` from a nested dict. Unknown keys are an error; missing keys
    take the dataclass default."""
    if not dataclasses.is_dataclass(cls):
        return data
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for k, v in data.items():
        t = hints[k]
        kwargs[k] = from_dict(t, v) if dataclasses.is_dataclass(t) and isinstance(v, dict) else v
    return cls(**kwargs)


def load_config(cls, name_or_path: str | Path):
    return from_dict(cls, load_yaml(name_or_path))
