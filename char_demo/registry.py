"""Loads groups.yaml. A Group is everything one team registers: table, templates, thresholds."""
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

HERE = Path(__file__).parent
DB_PATH = HERE / "data" / "SYNTHETIC_char_warehouse.duckdb"
CACHE_DIR = HERE / "cache"
REGISTRY_PATH = HERE / "groups.yaml"

LOT_RE = re.compile(r"^[A-Z_]{1,32}$")  # lot ids are letters/underscore only, checked before going into SQL


@dataclass(frozen=True)
class Group:
    name: str
    table: str
    product: str
    reference_lots: tuple[str, ...]
    temps_c: tuple[int, ...]
    alpha: float
    shift_threshold_mv: float
    robust_z: float
    max_outlier_dies: int
    base: dict          # name -> sql template
    drilldown: dict     # name -> {"description", "sql"}

    def render(self, sql: str, lot: str | None = None) -> str:
        """Fill a template. {table} only ever comes from this group's own config."""
        params = {"table": self.table, "reference_lots": ", ".join(f"'{x}'" for x in self.reference_lots)}
        if "{lot}" in sql:
            if lot is None or not LOT_RE.match(lot):
                raise ValueError(f"invalid lot id {lot!r}")
            params["lot"] = lot
        return sql.format(**params)


def load_group(name: str, path: Path = REGISTRY_PATH) -> Group:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["groups"]
    if name not in cfg:
        raise KeyError(f"unknown group {name!r}; registered: {sorted(cfg)}")
    g = cfg[name]
    return Group(
        name=name,
        table=g["table"],
        product=g["product"],
        reference_lots=tuple(g["reference_lots"]),
        temps_c=tuple(g["temps_c"]),
        alpha=float(g["alpha"]),
        shift_threshold_mv=float(g["shift_threshold_mv"]),
        robust_z=float(g["robust_z"]),
        max_outlier_dies=int(g["max_outlier_dies"]),
        base=dict(g["base"]),
        drilldown=dict(g["drilldown"]),
    )


def group_names(path: Path = REGISTRY_PATH) -> list[str]:
    return sorted(yaml.safe_load(path.read_text(encoding="utf-8"))["groups"])
