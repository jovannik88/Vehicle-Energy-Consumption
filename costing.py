"""Operating-cost and break-even calculations."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from data_utils import KWH_PER_LITRE_EQ, Category, mix


@dataclass
class Prices:
    electricity: float                                  # Rp per kWh
    fuel: dict = field(default_factory=dict)            # NRCan fuel code -> Rp per litre

    def fuel_price(self, code: str) -> float:
        return self.fuel.get(code, self.fuel.get("X", 0.0))


def condition_energy_cost(cat: Category, row, native: dict, prices: Prices, ev_share: float,
                          ev_factor: dict | None = None) -> dict:
    """Cost (Rp/km) and energy equivalent (Le/100 km) for City and Highway.

    ``native`` holds consumption in the dataset unit (L/100 km or kWh/100 km).
    For PHEVs ``native`` is the gasoline-mode consumption; the electric part uses
    the combined kWh/100 km rating from the dataset for both conditions.
    """
    out = {}
    for cond, v in native.items():
        if cat.key == "bev":
            cost = v / 100 * prices.electricity
            le = v / KWH_PER_LITRE_EQ
        elif cat.key == "phev":
            kwh = float(row["Electric kWh/100 km"]) * (ev_factor or {}).get(cond, 1.0)
            fuel_p = prices.fuel_price(row["Fuel type 2"])
            cost = ev_share * kwh / 100 * prices.electricity + (1 - ev_share) * v / 100 * fuel_p
            le = ev_share * kwh / KWH_PER_LITRE_EQ + (1 - ev_share) * v
        else:
            cost = v / 100 * prices.fuel_price(row["Fuel type"])
            le = v
        out[cond] = {"native": v, "cost_km": cost, "le100": le}
    return out


def with_mixed(per_cond: dict, city_share: float) -> dict:
    """Add a 'Mixed' entry that weights City and Highway."""
    out = dict(per_cond)
    out["Mixed"] = {k: mix(per_cond["City"][k], per_cond["Highway"][k], city_share)
                    for k in per_cond["City"]}
    return out


def break_even(price_a: float, price_b: float, cost_km_a: float, cost_km_b: float) -> dict:
    """Distance at which total cost (purchase + energy) of A and B are equal."""
    if price_a == price_b:
        return {"status": "same_price"}
    low_is_a = price_a < price_b
    p_low, p_high = (price_a, price_b) if low_is_a else (price_b, price_a)
    c_low, c_high = (cost_km_a, cost_km_b) if low_is_a else (cost_km_b, cost_km_a)
    saving = c_low - c_high            # Rp saved per km by the more expensive vehicle
    if saving <= 0:
        return {"status": "never", "cheaper_upfront": "A" if low_is_a else "B"}
    return {
        "status": "ok",
        "distance_km": (p_high - p_low) / saving,
        "cheaper_upfront": "A" if low_is_a else "B",
        "pricier": "B" if low_is_a else "A",
        "saving_per_km": saving,
    }


def cumulative_cost(price: float, cost_km: float, distance_km: np.ndarray) -> np.ndarray:
    return price + cost_km * distance_km


def fleet_cost_per_km(cat: Category, wide, prices: Prices, city_share: float,
                      ev_share: float, adjust: float = 0.0, city=None, hwy=None):
    """Mixed running cost (Rp/km) of every vehicle in a table, from the official ratings.

    ``adjust`` is the congestion adjustment (0.17 = +17 %), applied to CITY consumption only.
    """
    city = wide[cat.city_col] if city is None else city      # official rating unless model values are passed
    hwy = wide[cat.hwy_col] if hwy is None else hwy
    native = mix(city * (1.0 + adjust), hwy, city_share)
    if cat.key == "bev":
        return native / 100 * prices.electricity
    fuel_p = wide[cat.fuel_col].map(prices.fuel_price)
    if cat.key == "phev":
        kwh = (1.0 + city_share * adjust) * wide["Electric kWh/100 km"]   # city part raised, highway part not
        return ev_share * kwh / 100 * prices.electricity + (1 - ev_share) * native / 100 * fuel_p
    return native / 100 * fuel_p