"""Vehicle Running Cost Comparison for Indonesia - Streamlit app.

Machine learning (Linear Regression, Random Forest) estimates energy consumption for
vehicles that have no official NRCan rating. Running cost is then
    cost per km = consumption x fuel / electricity price entered by the user.

Run with:  streamlit run app.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from costing import (Prices, break_even, condition_energy_cost, cumulative_cost,
                     fleet_cost_per_km, with_mixed)
from data_utils import CATEGORIES, KWH_PER_LITRE_EQ, OFFICIAL_CITY_SHARE
from modeling import MODEL_NAMES, predict_custom, predict_fleet, predict_native, train_all

DATA_DIR = Path(__file__).parent / "data"
SOURCES = {
    "Auto (official rating; model for custom vehicles)": "auto",
    "Random Forest prediction": "Random Forest",
    "Linear Regression prediction": "Linear Regression",
}
CONDITIONS = ["City", "Highway", "Mixed"]
FUEL_LABELS = {"X": "X - Regular gasoline", "Z": "Z - Premium gasoline", "D": "D - Diesel", "E": "E - E85 ethanol blend"}

st.set_page_config(page_title="Vehicle Running Cost - Indonesia",layout="wide")


def rp(x: float, decimals: int = 0) -> str:
    """Rupiah in Indonesian number format (1.234.567,89)."""
    s = f"{x:,.{decimals}f}"
    return "Rp " + s.replace(",", "_").replace(".", ",").replace("_", ".")


@st.cache_resource(show_spinner="Training Linear Regression and Random Forest models (first run only)...")
def get_results():
    return train_all(DATA_DIR)


try:
    results = get_results()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# --------------------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
st.sidebar.subheader("Energy prices (Indonesia)")
elec_price = st.sidebar.number_input("Electricity (Rp / kWh)", min_value=0.0, value=1444.70, step=10.0)
fuel_prices = {
    "X": st.sidebar.number_input("Regular gasoline - Pertamax RON 92 (Rp / L)", min_value=0.0, value=15950.0, step=100.0),
    "Z": st.sidebar.number_input("Premium gasoline - Pertamax Green 95 (Rp / L)", min_value=0.0, value=19150.0, step=100.0),
    "D": st.sidebar.number_input("Diesel - Dexlite (Rp / L)", min_value=0.0, value=23700.0, step=100.0),
}
prices = Prices(electricity=elec_price, fuel=fuel_prices)

st.sidebar.subheader("Driving and usage")
city_pct = st.sidebar.slider("City driving share (%)", 0, 100, int(OFFICIAL_CITY_SHARE * 100),
                             help="55 % city / 45 % highway is the official NRCan combined weighting.")
city_share = city_pct / 100
annual_km = st.sidebar.number_input("Distance per year (km)", min_value=1000, value=15000, step=1000)
ev_pct = st.sidebar.slider("PHEV: share of km on electricity (%)", 0, 100, 50,
                           help="Only used for plug-in hybrids. 0 % = never charged, 100 % = always charged.")
ev_share = ev_pct / 100

st.sidebar.subheader("Indonesian congestion adjustment")
adjust_pct = st.sidebar.number_input(
    "Extra city consumption vs NRCan (%)", min_value=0.0, max_value=60.0, value=17.0, step=1.0,
    help="Applied to CITY consumption only. Default +17 % = fuel use at Jakarta's all-day average speed "
         "(22.8 km/h) relative to the NRCan city cycle (34 km/h). Use 33 for the rush-hour case (17.8 km/h) "
         "or 0 for the unadjusted NRCan ratings.")
adjust = adjust_pct / 100
st.sidebar.caption(
    "**Source of the +17 %:** NRCan city test cycle averages 34 km/h (NRCan, Fuel consumption testing). "
    "Jakarta averages about 22.8 km/h (10 km in 26 min 19 s, TomTom Traffic Index 2025; 17.8 km/h at rush hour). "
    "Fuel per km at each speed comes from the fuel-speed curve of Hine, Sinaga & Rudjito (TRL / Institute of Road "
    "Engineering Bandung), fuel = 57.1 + 1262.8/V + 0.00238·V² ml/km: 114 ml/km at 22.8 km/h vs 97 ml/km at 34 km/h. "
    "Air-conditioning and cold effects are not added because the NRCan 5-cycle ratings already include them. "
    "Hybrids and EVs probably lose less in slow traffic, so +17 % may overstate their penalty.")

st.sidebar.subheader("Consumption source")
source_label = st.sidebar.radio("Use for comparison", list(SOURCES), index=0)
SOURCE_MODE = SOURCES[source_label]

st.title("Vehicle Running Cost Comparison for Indonesia")
st.caption("Machine learning estimates a vehicle's energy consumption; the running cost is that consumption "
           "multiplied by the fuel and electricity prices you enter. Data: Natural Resources Canada ratings.")

tab_cmp, tab_type, tab_eval, tab_data = st.tabs(
    ["Compare vehicles", "Cost by vehicle type", "Prediction accuracy", "Dataset explorer"])


# --------------------------------------------------------------------------- vehicles
@dataclass
class Vehicle:
    cr: object
    row: object          # pandas row (dataset vehicle) or dict (custom vehicle)
    name: str
    vid: int | None      # None = custom vehicle without an official rating
    spec: dict | None = None


def custom_vehicle(cr, tag: str, ck: str) -> Vehicle:
    cat, w = cr.cat, cr.wide
    st.caption("Enter the specifications of a vehicle that has no NRCan rating. "
               "The selected model estimates its city and highway consumption.")
    name = st.text_input("Name", f"Custom vehicle {tag}", key=f"{tag}_cname_{ck}")
    spec: dict = {}
    spec["Vehicle class"] = st.selectbox("Vehicle class", sorted(w["Vehicle class"].unique()), key=f"{tag}_cls_{ck}")
    ttypes = sorted(w["Transmission type"].unique())
    spec["Transmission type"] = st.selectbox("Transmission type", ttypes, key=f"{tag}_tt_{ck}",
                                             help="A = automatic, AM = automated manual, AS = automatic with select shift, "
                                                  "AV = CVT, M = manual")
    spec["Gears"] = st.number_input("Gears (0 = CVT / unspecified)", 0, 12, int(w["Gears"].mode()[0]), key=f"{tag}_g_{ck}")
    spec["Model year"] = st.number_input("Model year", 2010, 2035, int(w["Model year"].max()), key=f"{tag}_y_{ck}")
    ev_kwh = None
    if cat.key != "bev":
        spec["Engine size (L)"] = st.number_input("Engine size (L)", 0.5, 8.5, float(w["Engine size (L)"].median()),
                                                  step=0.1, key=f"{tag}_e_{ck}")
        spec["Cylinders"] = st.number_input("Cylinders", 2, 16, int(w["Cylinders"].mode()[0]), key=f"{tag}_cy_{ck}")
        fcol = cat.fuel_col
        codes = [c for c in FUEL_LABELS if c in set(w[fcol].unique())]
        spec[fcol] = st.selectbox("Fuel type", codes, format_func=lambda c: FUEL_LABELS[c], key=f"{tag}_f_{ck}")
    if cat.key != "conv":
        spec["Motor (kW)"] = st.number_input("Electric motor power (kW)", 1.0, 800.0, float(w["Motor (kW)"].median()),
                                             step=5.0, key=f"{tag}_m_{ck}")
    if cat.key == "phev":
        ev_kwh = st.number_input("Electric consumption (kWh/100 km)", 5.0, 60.0,
                                 float(w["Electric kWh/100 km"].median()), step=0.5, key=f"{tag}_ek_{ck}",
                                 help="Not predicted by the models; enter the manufacturer figure if you have one.")

    # warn when an input lies outside what the models were trained on
    out_of_range = []
    for col in ("Engine size (L)", "Cylinders", "Motor (kW)", "Gears"):
        if col in spec and col in w and not (w[col].min() <= spec[col] <= w[col].max()):
            out_of_range.append(f"{col} {spec[col]} (training range {w[col].min():g}-{w[col].max():g})")
    if out_of_range:
        st.warning("Outside the range of the training data, so the estimate is an extrapolation: "
                   + "; ".join(out_of_range))
    fam = cr.cv.set_index("Model")["New-family CV R2"]
    msg = (f"Accuracy for vehicle lines the models have never seen ({cat.label}): "
           f"Random Forest R² ≈ {fam['Random Forest']:.2f}, Linear Regression R² ≈ {fam['Linear Regression']:.2f}.")
    (st.warning if fam.max() < 0.6 else st.info)(msg + (" Treat this estimate as unreliable." if fam.max() < 0.6 else ""))

    row = {"Fuel type": spec.get("Fuel type"), "Fuel type 2": spec.get("Fuel type 2"), "Electric kWh/100 km": ev_kwh}
    return Vehicle(cr=cr, row=row, name=name, vid=None, spec=spec)


def vehicle_picker(col, tag: str, default_cat: str) -> Vehicle:
    keys = list(CATEGORIES)
    with col:
        st.subheader(f"Vehicle {tag}")
        ck = st.selectbox("Type", keys, index=keys.index(default_cat),
                          format_func=lambda k: CATEGORIES[k].label, key=f"{tag}_cat")
        cr = results[ck]
        mode = st.radio("Vehicle", ["From the dataset", "Custom specs (no NRCan rating)"],
                        horizontal=True, key=f"{tag}_mode")
        if mode.startswith("Custom"):
            return custom_vehicle(cr, tag, ck)
        make = st.selectbox("Make", sorted(cr.wide["Make"].unique()), key=f"{tag}_make_{ck}")
        sub = cr.wide[cr.wide["Make"] == make].sort_values("label")
        vid = st.selectbox("Model", sub["vehicle_id"].tolist(),
                           format_func=lambda i: cr.wide.loc[i, "label"], key=f"{tag}_veh_{ck}_{make}")
        row = cr.wide.loc[int(vid)]
        return Vehicle(cr=cr, row=row, name=f"{row['Make']} {row['Model']}", vid=int(vid))


def effective_source(v: Vehicle) -> str:
    """'Dataset', 'Linear Regression' or 'Random Forest'."""
    if SOURCE_MODE == "auto":
        return "Dataset" if v.vid is not None else "Random Forest"
    return SOURCE_MODE


def native_consumption(v: Vehicle, src: str) -> dict:
    cat = v.cr.cat
    if src == "Dataset":
        base = {"City": float(v.row[cat.city_col]), "Highway": float(v.row[cat.hwy_col])}
    elif v.vid is not None:
        base = predict_native(v.cr, src, v.vid)
    else:
        base = predict_custom(v.cr, src, v.spec)
    return {k: x * (1 + (adjust if k == "City" else 0.0)) for k, x in base.items()}


def cost_row(v: Vehicle) -> dict:
    kwh = v.row.get("Electric kWh/100 km")
    kwh = None if kwh is None or pd.isna(kwh) else float(kwh)
    return {"Fuel type": v.row.get("Fuel type"), "Fuel type 2": v.row.get("Fuel type 2"),
            "Electric kWh/100 km": kwh}


def profile(v: Vehicle, src: str) -> dict:
    per = condition_energy_cost(v.cr.cat, cost_row(v), native_consumption(v, src), prices, ev_share,
                                ev_factor={"City": 1 + adjust, "Highway": 1.0})
    return with_mixed(per, city_share)


def profile_table(cat, per) -> pd.DataFrame:
    eff_unit = "km/kWh" if cat.is_electric else "km/L"
    cons_label = "Consumption" if cat.key != "phev" else "Gasoline-mode consumption"
    rows = {
        f"{cons_label} ({cat.native_unit})": [f"{per[c]['native']:.2f}" for c in CONDITIONS],
        f"Efficiency ({eff_unit})": [f"{100 / per[c]['native']:.2f}" for c in CONDITIONS],
        "Energy equivalent (Le/100 km)": [f"{per[c]['le100']:.2f}" for c in CONDITIONS],
        "Operating cost (Rp/km)": [rp(per[c]["cost_km"]) for c in CONDITIONS],
    }
    return pd.DataFrame(rows, index=CONDITIONS).T


def cost_by_source(v: Vehicle) -> pd.DataFrame:
    """Operating cost of one vehicle under each possible consumption source."""
    rows = {}
    sources = (["Dataset"] if v.vid is not None else []) + list(MODEL_NAMES)
    for s in sources:
        per = profile(v, s)
        label = "Official rating" if s == "Dataset" else s
        rows[label] = [rp(per[c]["cost_km"]) for c in CONDITIONS] + [rp(per["Mixed"]["cost_km"] * annual_km)]
    return pd.DataFrame(rows, index=["City (Rp/km)", "Highway (Rp/km)", "Mixed (Rp/km)", "Mixed per year"]).T


def closeness_table(v: Vehicle) -> pd.DataFrame:
    cr, cat = v.cr, v.cr.cat
    actual = {"City": float(v.row[cat.city_col]), "Highway": float(v.row[cat.hwy_col])}
    data = {f"Dataset ({cat.native_unit})": [actual["City"], actual["Highway"]]}
    for m in MODEL_NAMES:
        p = predict_native(cr, m, v.vid)
        data[m] = [p["City"], p["Highway"]]
        data[f"{m} error (%)"] = [100 * (p[c] - actual[c]) / actual[c] for c in ("City", "Highway")]
    return pd.DataFrame(data, index=["City", "Highway"]).round(2)


# --------------------------------------------------------------------------- compare tab
with tab_cmp:
    col_a, col_b = st.columns(2)
    va = vehicle_picker(col_a, "A", "conv")
    vb = vehicle_picker(col_b, "B", "bev")
    src_a, src_b = effective_source(va), effective_source(vb)
    per_a, per_b = profile(va, src_a), profile(vb, src_b)
    name_a, name_b = va.name, vb.name

    st.caption(f"Driving mix: {city_pct} % city / {100 - city_pct} % highway"
               + (f" · city consumption +{adjust_pct:.0f} % for Indonesian congestion (see sidebar for the source)" if adjust_pct else " · no congestion adjustment")
               + ". Mixed values weight consumption per distance, not km/L.")

    for col, v, per, src, tag in ((col_a, va, per_a, src_a, "A"), (col_b, vb, per_b, src_b, "B")):
        with col:
            st.markdown("**Consumption source:** " + ("official NRCan rating" if src == "Dataset"
                                                      else f"{src} estimate"
                                                      + (" (no official rating)" if v.vid is None else "")))
            st.dataframe(profile_table(v.cr.cat, per), width="stretch")
            if v.vid is not None:
                extra = f"Tailpipe CO2 (dataset): **{v.row['CO2 emissions (g/km)']:.0f} g/km**"
                if v.cr.cat.key == "phev":
                    extra += (f" · Electric use (dataset, combined): **{v.row['Electric kWh/100 km']:.1f} kWh/100 km**, "
                              f"electric range {v.row['Range 1 (km)']} km")
                if v.cr.cat.key == "bev":
                    extra += f" · Range **{v.row['Range (km)']} km** · Recharge {v.row['Recharge time (h)']} h"
                st.caption(extra)
            elif v.cr.cat.key == "phev":
                st.caption("Electric consumption is the value you entered; the model only estimates gasoline-mode use.")
            st.write("**Operating cost under each consumption source**")
            st.dataframe(cost_by_source(v), width="stretch")
            if v.vid is not None:
                with st.expander("How close is the prediction to the dataset?"):
                    in_test = v.vid in v.cr.test_ids
                    st.write("This vehicle is in the **held-out test set** (the models never saw it)." if in_test
                             else "This vehicle was in the **training set**, so its prediction is optimistic. "
                                  "Pick a held-out vehicle to see the honest error.")
                    st.dataframe(closeness_table(v), width="stretch")

    st.divider()
    m1, m2, m3 = st.columns(3)
    yearly_a = per_a["Mixed"]["cost_km"] * annual_km
    yearly_b = per_b["Mixed"]["cost_km"] * annual_km
    m1.metric(f"{name_a} - cost per year", rp(yearly_a))
    m2.metric(f"{name_b} - cost per year", rp(yearly_b))
    diff = yearly_a - yearly_b
    m3.metric("Yearly difference (A - B)", rp(abs(diff)),
              delta=("A costs more" if diff > 0 else "B costs more") if diff != 0 else "equal",
              delta_color="off")

    x = np.arange(3)
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, key, scale, title, ylabel in (
        (axes[0], "le100", 1.0, "Energy consumption (common basis)", "Le / 100 km  (lower is better)"),
        (axes[1], "cost_km", 100 / 1000, "Operating cost", "Rp thousand / 100 km  (lower is better)"),
    ):
        vals_a = [per_a[c][key] * scale for c in CONDITIONS]
        vals_b = [per_b[c][key] * scale for c in CONDITIONS]
        b1 = ax.bar(x - w / 2, vals_a, w, label=f"A: {name_a}")
        b2 = ax.bar(x + w / 2, vals_b, w, label=f"B: {name_b}")
        ax.bar_label(b1, fmt="%.1f", fontsize=8)
        ax.bar_label(b2, fmt="%.1f", fontsize=8)
        ax.set_xticks(x, CONDITIONS)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Le = litre-equivalent of gasoline (1 L = {KWH_PER_LITRE_EQ} kWh). It lets petrol, hybrid and "
               "electric vehicles be compared on one scale.")

    # ---- break-even and payback
    st.subheader("Break-even and payback")
    st.caption("Total cost = purchase price + energy cost over distance. The dataset has no prices, so enter them here.")
    p1, p2, p3 = st.columns(3)
    price_a = p1.number_input("Purchase price of A (Rp million)", min_value=0.0, value=0.0, step=10.0) * 1e6
    price_b = p2.number_input("Purchase price of B (Rp million)", min_value=0.0, value=0.0, step=10.0) * 1e6
    target_years = p3.number_input("Target payback period (years)", min_value=1, max_value=30, value=5)

    cost_a, cost_b = per_a["Mixed"]["cost_km"], per_b["Mixed"]["cost_km"]
    be = break_even(price_a, price_b, cost_a, cost_b)

    if price_a == 0 and price_b == 0:
        st.info("Enter the purchase prices of both vehicles to see the break-even distance.")
    elif be["status"] == "same_price":
        cheaper = "A" if cost_a < cost_b else "B"
        st.success(f"Both vehicles cost the same to buy, so vehicle {cheaper} is cheaper from the first kilometre."
                   if cost_a != cost_b else "Both vehicles cost the same to buy and to run.")
    elif be["status"] == "never":
        st.warning(f"Vehicle {be['cheaper_upfront']} is cheaper to buy and is not more expensive to run, "
                   "so the other vehicle never breaks even.")
    else:
        d = be["distance_km"]
        st.success(f"Vehicle {be['pricier']} costs more to buy but saves {rp(be['saving_per_km'])} per km. "
                   f"It breaks even with vehicle {be['cheaper_upfront']} after **{d:,.0f} km** "
                   f"(about **{d / annual_km:.1f} years** at {annual_km:,} km per year). "
                   f"To pay back within {target_years} years you would need to drive at least "
                   f"**{d / target_years:,.0f} km per year**.")

    xmax = max(1.5 * be["distance_km"], 2 * annual_km) if be["status"] == "ok" else 10 * annual_km
    dist = np.linspace(0, xmax, 200)
    n_plots = 2 if be["status"] == "ok" else 1
    fig2, axs = plt.subplots(1, n_plots, figsize=(6 * n_plots + 1, 3.8), constrained_layout=True)
    axs = np.atleast_1d(axs)
    ax2 = axs[0]
    ax2.plot(dist / 1000, cumulative_cost(price_a, cost_a, dist) / 1e6, label=f"A: {name_a}")
    ax2.plot(dist / 1000, cumulative_cost(price_b, cost_b, dist) / 1e6, label=f"B: {name_b}")
    if be["status"] == "ok":
        ax2.axvline(be["distance_km"] / 1000, color="gray", linestyle="--", linewidth=1)
        ax2.annotate(f"break-even\n{be['distance_km']:,.0f} km", (be["distance_km"] / 1000, ax2.get_ylim()[0]),
                     xytext=(5, 12), textcoords="offset points", fontsize=8)
    ax2.set_xlabel("Distance driven (thousand km)")
    ax2.set_ylabel("Cumulative cost (Rp million)")
    ax2.set_title("Purchase price + energy cost")
    ax2.legend(fontsize=8)
    if be["status"] == "ok":
        ax3 = axs[1]
        per_year = np.linspace(2000, 40000, 200)
        years = be["distance_km"] / per_year
        ax3.plot(per_year / 1000, years)
        ax3.axhline(target_years, color="gray", linestyle="--", linewidth=1)
        ax3.axvline(be["distance_km"] / target_years / 1000, color="gray", linestyle=":", linewidth=1)
        ax3.set_ylim(0, max(2 * target_years, min(years.max(), 40)))
        ax3.set_xlabel("Distance driven per year (thousand km)")
        ax3.set_ylabel("Years to pay back")
        ax3.set_title("Payback time vs annual distance")
    st.pyplot(fig2)
    plt.close(fig2)
    if any(v.cr.cat.key == "phev" for v in (va, vb)):
        st.caption(f"PHEV cost assumes {ev_pct} % of km on electricity (sidebar). The dataset only gives combined "
                   "electric consumption, which is used for both city and highway.")

# --------------------------------------------------------------------------- cost by type
with tab_type:
    st.subheader("What does each vehicle type cost to run?")
    type_src = st.radio("Consumption source", ["Dataset (official rating)", "Linear Regression", "Random Forest"],
                        horizontal=True, key="type_src")
    test_only = st.checkbox("Only vehicles held out from training (the models never saw them)", value=False,
                            help="Model predictions for vehicles in the training set are optimistic. Tick this for an "
                                 "honest comparison; the same vehicles are used for all three sources.")
    src_key = "Dataset" if type_src.startswith("Dataset") else type_src

    def fleet_cost(cr, src, only_test):
        cat = cr.cat
        if src == "Dataset":
            cost = fleet_cost_per_km(cat, cr.wide, prices, city_share, ev_share, adjust)
        else:
            p = predict_fleet(cr, src)
            cost = fleet_cost_per_km(cat, cr.wide, prices, city_share, ev_share, adjust, city=p["City"], hwy=p["Highway"])
        return cost[cost.index.isin(cr.test_ids)] if only_test else cost

    st.write(f"Running cost of the vehicles in the NRCan tables, using the **{type_src.lower()}** for consumption and "
             "the prices, driving mix and congestion adjustment in the sidebar.")
    summary, yearly_data = [], {}
    for key, cr in results.items():
        c = fleet_cost(cr, src_key, test_only)
        yearly = c * annual_km
        yearly_data[cr.cat.label] = yearly / 1e6
        summary.append({
            "Vehicle type": cr.cat.label, "Vehicles": len(c),
            "Median cost (Rp/km)": rp(c.median()), "Mean cost (Rp/km)": rp(c.mean()),
            "10th-90th percentile (Rp/km)": f"{rp(c.quantile(.1))} - {rp(c.quantile(.9))}",
            f"Median cost per year ({annual_km:,} km)": rp(yearly.median()),
        })
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")

    fig5, ax5 = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    ax5.boxplot(list(yearly_data.values()), tick_labels=[k.split(" (")[0] for k in yearly_data], showfliers=False)
    ax5.set_ylabel("Running cost per year (Rp million)")
    ax5.set_title(f"Yearly running cost at {annual_km:,} km ({city_pct} % city) - {type_src}")
    st.pyplot(fig5)
    plt.close(fig5)

    st.write("**Dataset vs Linear Regression vs Random Forest (same vehicles)**")
    cmp_rows = []
    for key, cr in results.items():
        base = fleet_cost(cr, "Dataset", test_only)
        row = {"Vehicle type": cr.cat.label, "Vehicles": len(base), "Dataset median (Rp/km)": rp(base.median())}
        for mname in MODEL_NAMES:
            pc = fleet_cost(cr, mname, test_only)
            row[f"{mname} median (Rp/km)"] = rp(pc.median())
            row[f"{mname} mean abs. error"] = f"{100 * ((pc - base).abs() / base).mean():.1f} %"
        cmp_rows.append(row)
    st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")
    st.caption("Mean absolute error = average difference between the model's cost per km and the cost from the official "
               "rating, per vehicle, as a share of the official cost. It shows how much the prediction error matters "
               "for the cost." + ("" if test_only else " Includes vehicles used for training, so model errors look "
                                                       "smaller than they would for unseen vehicles."))

    conv = results["conv"]
    cc = fleet_cost(conv, src_key, test_only)
    by_fuel = (pd.DataFrame({"Fuel type": conv.wide.loc[cc.index, "Fuel type"].map(lambda c: FUEL_LABELS.get(c, c)), "c": cc})
               .groupby("Fuel type")["c"].agg(["count", "median"]).reset_index())
    by_fuel["median"] = by_fuel["median"].map(rp)
    by_fuel.columns = ["Conventional/hybrid fuel type", "Vehicles", "Median cost (Rp/km)"]
    st.write("**Conventional / hybrid by fuel type**")
    st.dataframe(by_fuel, hide_index=True, width="stretch")
    st.caption("Statistics are unweighted across the vehicles in each file, not sales-weighted. The conventional file "
               "covers model year 2026 only; the PHEV and BEV files cover 2012-2026. For PHEVs the models estimate "
               "gasoline-mode consumption only; electric use comes from the dataset, and the cost uses the electric "
               "share from the sidebar.")

# --------------------------------------------------------------------------- accuracy tab
with tab_eval:
    st.subheader("How accurate are the consumption models?")
    st.write("The models matter for vehicles **without an official rating**: they estimate consumption from "
             "specifications (vehicle class, engine size, cylinders, transmission, fuel type, motor power, driving "
             "condition). Leaky columns (combined values, CO2, ratings, range, recharge time) are **not** used as inputs.")

    summary = []
    for key, cr in results.items():
        for _, m in cr.metrics.iterrows():
            cvr = cr.cv[cr.cv["Model"] == m["Model"]].iloc[0]
            summary.append({
                "Vehicle type": cr.cat.label, "Target": cr.cat.target_unit, "Model": m["Model"],
                "Train R²": m["Train R2"], "Test MAE": m["MAE"], "Test RMSE": m["RMSE"], "Test R²": m["R2"],
                "CV R² (5-fold)": cvr["CV R2 (mean)"], "New-family R²": cvr["New-family CV R2"],
            })
    sdf = pd.DataFrame(summary)
    st.dataframe(sdf.style.format({"Train R²": "{:.3f}", "Test MAE": "{:.4f}", "Test RMSE": "{:.4f}",
                                   "Test R²": "{:.3f}", "CV R² (5-fold)": "{:.3f}", "New-family R²": "{:.3f}"}),
                 width="stretch", hide_index=True)
    st.caption("Test = 20 % of vehicles held out. CV = 5-fold cross-validation grouped by vehicle. "
               "**New-family R²** holds out whole model families (make + first word of the model name), which is the "
               "honest test for predicting a vehicle line that is not in the dataset. A gap between Train R² and Test R² "
               "indicates overfitting; low Train R² indicates underfitting.")

    ek = st.selectbox("Details for", list(CATEGORIES), format_func=lambda k: CATEGORIES[k].label, key="eval_cat")
    cr = results[ek]
    st.write(f"{len(cr.wide)} vehicles, {len(cr.long)} rows after cleaning. Features used: {', '.join(cr.features)}.")
    d1, d2 = st.columns(2)
    d1.write("**Hold-out test set**")
    d1.dataframe(cr.metrics.round(4), hide_index=True, width="stretch")
    d2.write("**Cross-validation**")
    d2.dataframe(cr.cv.round(4), hide_index=True, width="stretch")

    fig3, axes3 = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True, sharex=True, sharey=True)
    lo, hi = cr.test["target"].min(), cr.test["target"].max()
    for ax, m in zip(axes3, MODEL_NAMES):
        for cond, color in (("City", "tab:orange"), ("Highway", "tab:blue")):
            sub = cr.test[cr.test["Condition"] == cond]
            ax.scatter(sub["target"], sub[f"pred {m}"], s=14, alpha=0.7, label=cond, color=color)
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(m)
        ax.set_xlabel(f"Actual ({cr.cat.target_unit})")
        ax.legend(fontsize=8)
    axes3[0].set_ylabel(f"Predicted ({cr.cat.target_unit})")
    fig3.suptitle("Predicted vs actual on the held-out test vehicles")
    st.pyplot(fig3)
    plt.close(fig3)

    fig4, ax4 = plt.subplots(figsize=(6, 3), constrained_layout=True)
    imp = cr.importance.iloc[::-1]
    ax4.barh(imp["Feature"], imp["Importance"])
    ax4.set_title("Random Forest feature importance")
    st.pyplot(fig4)
    plt.close(fig4)

# --------------------------------------------------------------------------- dataset tab
with tab_data:
    dk = st.selectbox("Vehicle table", list(CATEGORIES), format_func=lambda k: CATEGORIES[k].label, key="data_cat")
    cr = results[dk]
    cat = cr.cat
    st.write(f"{len(cr.wide)} vehicles after removing duplicates and rows with missing values.")
    show_cols = ["Make", "Model", "Model year", "Vehicle class", cat.city_col, cat.hwy_col]
    st.dataframe(cr.wide[show_cols].head(50), hide_index=True, width="stretch")
    st.write("**Summary statistics**")
    st.dataframe(cr.wide[[cat.city_col, cat.hwy_col]].describe().round(2), width="stretch")

    city, hwy = cr.wide[cat.city_col], cr.wide[cat.hwy_col]
    t, p = stats.ttest_rel(city, hwy)
    st.write(f"Mean city: **{city.mean():.2f}** {cat.native_unit}, mean highway: **{hwy.mean():.2f}** {cat.native_unit}. "
             f"Paired t-test p-value: **{p:.2g}** "
             f"({'city and highway consumption differ significantly' if p < 0.05 else 'no significant difference'}). "
             f"City consumption is higher than highway for {100 * (city > hwy).mean():.0f} % of vehicles.")

    f5, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    bins = np.linspace(min(city.min(), hwy.min()), max(city.max(), hwy.max()), 30)
    a1.hist(city, bins=bins, alpha=0.6, label="City")
    a1.hist(hwy, bins=bins, alpha=0.6, label="Highway")
    a1.set_xlabel(cat.native_unit)
    a1.set_ylabel("Number of vehicles")
    a1.set_title("Distribution of consumption")
    a1.legend()
    xcol = "Motor (kW)" if cat.key == "bev" else "Engine size (L)"
    a2.scatter(cr.wide[xcol], city, s=10, alpha=0.5, label="City")
    a2.scatter(cr.wide[xcol], hwy, s=10, alpha=0.5, label="Highway")
    a2.set_xlabel(xcol)
    a2.set_ylabel(cat.native_unit)
    a2.set_title(f"Consumption vs {xcol}")
    a2.legend()
    st.pyplot(f5)
    plt.close(f5)
    if cat.key == "conv":
        st.caption("This file only contains model year 2026, so model year is not used as a feature for this table. "
                   "Hybrids are not flagged in the data; they are mixed in with conventional vehicles.")