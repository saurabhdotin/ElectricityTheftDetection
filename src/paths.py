from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CityPaths:
    city: str
    raw_csv: Path
    out_dir: Path


def workspace_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_city_paths() -> list[CityPaths]:
    root = workspace_root()
    return [
        CityPaths(
            city="MH",
            raw_csv=root / "SM Cleaned Data MH2021.csv",
            out_dir=root / "outputs" / "MH",
        ),
        CityPaths(
            city="BR",
            raw_csv=root / "SM Cleaned Data BR2019.csv",
            out_dir=root / "outputs" / "BR",
        ),
    ]

