"""Data loading, cleaning and feature preparation for the vehicle energy project.

Three Natural Resources Canada tables are handled separately because their
columns and units differ:

* conv - conventional / hybrid vehicles   (target: km/L)
* phev - plug-in hybrids, gasoline mode   (target: km/L)
* bev  - battery electric vehicles        (target: kWh/km)

Every vehicle is turned into two rows (City and Highway) so that the driving
condition becomes an input feature of the models.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KWH_PER_LITRE_EQ = 8.9      # 1 L of gasoline ~ 8.9 kWh (NRCan Le definition)
OFFICIAL_CITY_SHARE = 0.55  # NRCan combined rating = 55 % city + 45 % highway


@dataclass(frozen=True)
class Category:
    key: str
    label: str
    file_hint: str             # text that must appear in the CSV file name
    city_col: str
    hwy_col: str
    native_unit: str           # unit used in the dataset
    target_unit: str           # unit the models predict (as in the proposal)
    cat_features: tuple
    num_features: tuple
    fuel_col: str | None = None

    @property
    def is_electric(self) -> bool:
        return self.native_unit.startswith("kWh")

    def to_target(self, native):
        """Dataset unit -> model target unit (L/100km -> km/L, kWh/100km -> kWh/km)."""
        native = np.asarray(native, dtype=float)
        return native / 100.0 if self.is_electric else 100.0 / native

    def to_native(self, target):
        """Model target unit -> dataset unit."""
        target = np.clip(np.asarray(target, dtype=float), 1e-6, None)
        return target * 100.0 if self.is_electric else 100.0 / target


CATEGORIES: dict[str, Category] = {
    "conv": Category(
        key="conv",
        label="Conventional / Hybrid (petrol, diesel)",
        file_hint="fuel-consumption",
        city_col="City (L/100 km)",
        hwy_col="Highway (L/100 km)",
        native_unit="L/100 km",
        target_unit="km/L",
        cat_features=("Vehicle class", "Transmission type", "Fuel type", "Condition"),
        num_features=("Model year", "Engine size (L)", "Cylinders", "Gears"),
        fuel_col="Fuel type",
    ),
    "phev": Category(
        key="phev",
        label="Plug-in Hybrid (PHEV)",
        file_hint="plug-in",
        city_col="City (L/100 km)",
        hwy_col="Highway (L/100 km)",
        native_unit="L/100 km",
        target_unit="km/L",
        cat_features=("Vehicle class", "Transmission type", "Fuel type 2", "Condition"),
        num_features=("Model year", "Motor (kW)", "Engine size (L)", "Cylinders", "Gears"),
        fuel_col="Fuel type 2",
    ),
    "bev": Category(
        key="bev",
        label="Battery Electric (BEV)",
        file_hint="battery-electric",
        city_col="City (kWh/100 km)",
        hwy_col="Highway (kWh/100 km)",
        native_unit="kWh/100 km",
        target_unit="kWh/km",
        cat_features=("Vehicle class", "Transmission type", "Condition"),
        num_features=("Model year", "Motor (kW)", "Gears"),
        fuel_col=None,
    ),
}

# Columns that are (almost) direct functions of the target and are therefore
# NEVER used as model inputs (data leakage): combined values, mpg, Le/100 km,
# CO2 emissions, CO2 / smog ratings, range and recharge time.


def find_csv(data_dir: Path | str, hint: str) -> Path:
    files = sorted(Path(data_dir).glob("*.csv"))
    matches = [f for f in files if hint in f.name.lower()]
    if not matches:
        raise FileNotFoundError(
            f"No CSV with '{hint}' in its name found in {Path(data_dir).resolve()}. "
            "Put the three Natural Resources Canada files in the data/ folder."
        )
    return matches[0]


def split_transmission(code: str) -> tuple[str, int]:
    """'AS8' -> ('AS', 8); 'AV' -> ('AV', 0); 'A1' -> ('A', 1)."""
    m = re.match(r"^([A-Za-z]+)(\d+)?$", str(code).strip())
    if not m:
        return "Other", 0
    return m.group(1).upper(), int(m.group(2)) if m.group(2) else 0


def _make_labels(df: pd.DataFrame, cat: Category) -> pd.Series:
    base = df["Make"].astype(str) + " " + df["Model"].astype(str) + " (" + df["Model year"].astype(str) + ")"
    if cat.key == "bev":
        detail = df["Motor (kW)"].astype(str) + " kW"
    elif cat.key == "phev":
        detail = (
            df["Engine size (L)"].map("{:.1f}L".format) + " " + df["Cylinders"].astype(str) + "cyl + "
            + df["Motor (kW)"].astype(str) + " kW, " + df["Transmission"].astype(str)
        )
    else:
        detail = (
            df["Engine size (L)"].map("{:.1f}L".format) + " " + df["Cylinders"].astype(str) + "cyl, "
            + df["Transmission"].astype(str) + ", fuel " + df["Fuel type"].astype(str)
        )
    label = base + " | " + detail
    dup = label.groupby(label).cumcount()
    return label.where(dup == 0, label + " #" + (dup + 1).astype(str))


def load_clean(data_dir: Path | str, cat: Category) -> pd.DataFrame:
    """Load one table, remove duplicates / missing values and add helper columns."""
    df = pd.read_csv(find_csv(data_dir, cat.file_hint))
    df.columns = [c.strip() for c in df.columns]
    df = df.drop_duplicates().reset_index(drop=True)

    tt = df["Transmission"].map(split_transmission)
    df["Transmission type"] = tt.str[0]
    df["Gears"] = tt.str[1].astype(int)

    needed = [cat.city_col, cat.hwy_col, "Make", "Model", "Transmission"]
    needed += [c for c in cat.cat_features if c != "Condition"] + list(cat.num_features)

    if cat.key == "phev":
        # e.g. '2.7 ([23.2 kWh + 0.1 L]/100 km)' or '2.5 (22.3 kWh/100 km)'
        df["Electric kWh/100 km"] = (
            df["Combined Le/100 km"].astype(str).str.extract(r"([\d.]+)\s*kWh")[0].astype(float)
        )
        needed.append("Electric kWh/100 km")

    df = df.dropna(subset=[c for c in needed if c in df.columns])
    df = df[(df[cat.city_col] > 0) & (df[cat.hwy_col] > 0)].reset_index(drop=True)
    df.insert(0, "vehicle_id", np.arange(len(df)))
    df["label"] = _make_labels(df, cat)
    # Rough "model family" (make + first word of the model name) used to test
    # how well the models predict a vehicle line they have never seen.
    df["family"] = df["Make"].astype(str) + " " + df["Model"].astype(str).str.split().str[0]
    return df.set_index("vehicle_id", drop=False)


def to_long(wide: pd.DataFrame, cat: Category) -> pd.DataFrame:
    """One row per vehicle and driving condition (City / Highway)."""
    frames = []
    for cond, col in (("City", cat.city_col), ("Highway", cat.hwy_col)):
        f = wide.copy()
        f["Condition"] = cond
        f["native"] = f[col]
        frames.append(f)
    long = pd.concat(frames, ignore_index=True)
    long["target"] = cat.to_target(long["native"])
    return long


def usable_features(long: pd.DataFrame, cat: Category) -> tuple[list[str], list[str]]:
    """Drop features that never vary (e.g. model year in the 2026-only table)."""
    cat_cols = [c for c in cat.cat_features if long[c].nunique() > 1]
    num_cols = [c for c in cat.num_features if long[c].nunique() > 1]
    return cat_cols, num_cols


def mix(city, highway, city_share: float):
    """Weighted city/highway mix of any per-distance quantity."""
    return city_share * city + (1.0 - city_share) * highway