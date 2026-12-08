"""Vehicle Energy Consumption Prediction and Cost Comparison - Streamlit app.

Run with:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from costing import Prices, break_even, condition_energy_cost, cumulative_cost, with_mixed
from data_utils import CATEGORIES, KWH_PER_LITRE_EQ, OFFICIAL_CITY_SHARE
from modeling import MODEL_NAMES, predict_native, train_all

DATA_DIR = Path(__file__).parent / "data"
SOURCES = {
    "Random Forest prediction": "Random Forest",
    "Linear Regression prediction": "Linear Regression",
    "Dataset (official rating)": None,
}
CONDITIONS = ["City", "Highway", "Mixed"]

st.set_page_config(page_title="Vehicle Energy Comparison", page_icon="🚗", layout="wide")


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
st.sidebar.caption("Defaults: Pertamina Jakarta prices and PLN R-1 1.300-2.200 VA tariff, early December 2026. "
                   "Edit them to match your location.")
elec_price = st.sidebar.number_input("Electricity (Rp / kWh)", min_value=0.0, value=1444.70, step=10.0)
fuel_prices = {
    "X": st.sidebar.number_input("Regular gasoline - Pertamax RON 92 (Rp / L)", min_value=0.0, value=15950.0, step=100.0),
    "Z": st.sidebar.number_input("Premium gasoline - Pertamax Green 95 (Rp / L)", min_value=0.0, value=19150.0, step=100.0),
    "D": st.sidebar.number_input("Diesel - Dexlite (Rp / L)", min_value=0.0, value=23700.0, step=100.0),
}
prices = Prices(electricity=elec_price, fuel=fuel_prices)

st.sidebar.subheader("Driving and usage")
city_pct = st.sidebar.slider("City driving share (%)", 0, 100, int(OFFICIAL_CITY_SHARE * 100),
                             help="55 % city / 45 % highway is the official NRCan combined weighting. "
                                  "Raise it to mimic Indonesian stop-and-go traffic.")
city_share = city_pct / 100
annual_km = st.sidebar.number_input("Distance per year (km)", min_value=1000, value=15000, step=1000)
ev_pct = st.sidebar.slider("PHEV: share of km on electricity (%)", 0, 100, 50,
                           help="Only used for plug-in hybrids. 0 % = never charged, 100 % = always charged.")
ev_share = ev_pct / 100

st.sidebar.subheader("Consumption values")
source = st.sidebar.radio("Use for comparison", list(SOURCES), index=0)
model_name = SOURCES[source]

st.title("Vehicle Energy Consumption Prediction and Cost Comparison")
st.caption("Data: Natural Resources Canada fuel consumption ratings. Models: Linear Regression and "
           "Random Forest, trained on 80 % of the vehicles.")

tab_cmp, tab_eval, tab_data = st.tabs(["Compare vehicles", "Model evaluation", "Dataset explorer"])


# --------------------------------------------------------------------------- helpers
def vehicle_picker(col, tag: str, default_cat: str):
    keys = list(CATEGORIES)
    with col:
        st.subheader(f"Vehicle {tag}")
        ck = st.selectbox("Type", keys, index=keys.index(default_cat),
                          format_func=lambda k: CATEGORIES[k].label, key=f"{tag}_cat")
        cr = results[ck]
        make = st.selectbox("Make", sorted(cr.wide["Make"].unique()), key=f"{tag}_make_{ck}")
        sub = cr.wide[cr.wide["Make"] == make].sort_values("label")
        vid = st.selectbox("Vehicle", sub["vehicle_id"].tolist(),
                           format_func=lambda i: cr.wide.loc[i, "label"], key=f"{tag}_veh_{ck}_{make}")
    return cr, int(vid)


def get_profile(cr, vid: int):
    cat = cr.cat
    row = cr.wide.loc[vid]
    if model_name is None:
        native = {"City": float(row[cat.city_col]), "Highway": float(row[cat.hwy_col])}
    else:
        native = predict_native(cr, model_name, vid)
    per = condition_energy_cost(cat, row, native, prices, ev_share)
    return row, with_mixed(per, city_share)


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


def short_name(row) -> str:
    return f"{row['Make']} {row['Model']}"


def closeness_table(cr, vid: int) -> pd.DataFrame:
    cat, row = cr.cat, cr.wide.loc[vid]
    actual = {"City": float(row[cat.city_col]), "Highway": float(row[cat.hwy_col])}
    data = {f"Dataset ({cat.native_unit})": [actual["City"], actual["Highway"]]}
    for m in MODEL_NAMES:
        p = predict_native(cr, m, vid)
        data[m] = [p["City"], p["Highway"]]
        data[f"{m} error (%)"] = [100 * (p[c] - actual[c]) / actual[c] for c in ("City", "Highway")]
    return pd.DataFrame(data, index=["City", "Highway"]).round(2)


# --------------------------------------------------------------------------- compare tab
with tab_cmp:
    col_a, col_b = st.columns(2)
    cr_a, vid_a = vehicle_picker(col_a, "A", "conv")
    cr_b, vid_b = vehicle_picker(col_b, "B", "bev")

    row_a, per_a = get_profile(cr_a, vid_a)
    row_b, per_b = get_profile(cr_b, vid_b)
    name_a, name_b = short_name(row_a), short_name(row_b)

    st.caption(f"Consumption source: **{source}**. Driving mix: {city_pct} % city / {100 - city_pct} % highway. "
               f"Mixed values weight consumption per distance, not km/L.")

    for col, cr, vid, row, per, tag in ((col_a, cr_a, vid_a, row_a, per_a, "A"),
                                        (col_b, cr_b, vid_b, row_b, per_b, "B")):
        with col:
            st.dataframe(profile_table(cr.cat, per), width="stretch")
            extra = f"Tailpipe CO2 (dataset): **{row['CO2 emissions (g/km)']:.0f} g/km**"
            if cr.cat.key == "phev":
                extra += (f" · Electric use (dataset, combined): **{row['Electric kWh/100 km']:.1f} kWh/100 km**, "
                          f"electric range {row['Range 1 (km)']} km")
            if cr.cat.key == "bev":
                extra += f" · Range **{row['Range (km)']} km** · Recharge {row['Recharge time (h)']} h"
            st.caption(extra)
            with st.expander("How close is the prediction to the dataset?"):
                in_test = vid in cr.test_ids
                st.write("This vehicle is in the **held-out test set** (the models never saw it)." if in_test
                         else "This vehicle was in the **training set**, so its prediction is optimistic. "
                              "Pick a held-out vehicle to see the honest error.")
                st.dataframe(closeness_table(cr, vid), width="stretch")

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
        va = [per_a[c][key] * scale for c in CONDITIONS]
        vb = [per_b[c][key] * scale for c in CONDITIONS]
        b1 = ax.bar(x - w / 2, va, w, label=f"A: {name_a}")
        b2 = ax.bar(x + w / 2, vb, w, label=f"B: {name_b}")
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

    # ---- break-even
    st.subheader("Break-even analysis")
    st.caption("Total cost = purchase price + energy cost over distance. The dataset has no prices, so enter them here.")
    p1, p2 = st.columns(2)
    price_a = p1.number_input(f"Purchase price of A (Rp million)", min_value=0.0, value=0.0, step=10.0) * 1e6
    price_b = p2.number_input(f"Purchase price of B (Rp million)", min_value=0.0, value=0.0, step=10.0) * 1e6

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
                   f"(about **{d / annual_km:.1f} years** at {annual_km:,} km per year).")

    if be["status"] == "ok":
        xmax = max(1.5 * be["distance_km"], 2 * annual_km)
    else:
        xmax = 10 * annual_km
    dist = np.linspace(0, xmax, 200)
    fig2, ax2 = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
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
    st.pyplot(fig2)
    plt.close(fig2)
    if any(r.cat.key == "phev" for r in (cr_a, cr_b)):
        st.caption(f"PHEV cost assumes {ev_pct} % of km on electricity (sidebar). The dataset only gives combined "
                   "electric consumption, which is used for both city and highway.")

# --------------------------------------------------------------------------- evaluation tab
with tab_eval:
    st.subheader("How close do the models get to the dataset?")
    st.write("Each vehicle table has its own pair of models. Inputs are vehicle specifications plus the driving "
             "condition; the target is fuel consumption (km/L) or electricity consumption (kWh/km). "
             "Leaky columns (combined values, CO2, ratings, range, recharge time) are **not** used as inputs.")

    summary = []
    for key, cr in results.items():
        for _, m in cr.metrics.iterrows():
            cvr = cr.cv[cr.cv["Model"] == m["Model"]].iloc[0]
            summary.append({
                "Vehicle type": cr.cat.label, "Target": cr.cat.target_unit, "Model": m["Model"],
                "Test MAE": m["MAE"], "Test RMSE": m["RMSE"], "Test R²": m["R2"],
                "CV R² (5-fold)": cvr["CV R2 (mean)"],
            })
    sdf = pd.DataFrame(summary)
    st.dataframe(sdf.style.format({"Test MAE": "{:.4f}", "Test RMSE": "{:.4f}", "Test R²": "{:.3f}",
                                   "CV R² (5-fold)": "{:.3f}"}), width="stretch", hide_index=True)
    st.caption("Test = 20 % of vehicles held out (City and Highway rows of one vehicle stay together). "
               "CV = 5-fold cross-validation grouped by vehicle. MAE and RMSE are in the target unit.")

    wins = []
    for key, cr in results.items():
        best = cr.metrics.sort_values("RMSE").iloc[0]
        wins.append(f"{cr.cat.label}: **{best['Model']}** (test RMSE {best['RMSE']:.4f} {cr.cat.target_unit})")
    st.write("Lowest test error per table: " + " · ".join(wins))

    st.divider()
    ek = st.selectbox("Details for", list(CATEGORIES), format_func=lambda k: CATEGORIES[k].label, key="eval_cat")
    cr = results[ek]
    st.write(f"{len(cr.wide)} vehicles, {len(cr.long)} rows after cleaning. "
             f"Features used: {', '.join(cr.features)}.")
    d1, d2 = st.columns(2)
    d1.write("**Hold-out test set**")
    d1.dataframe(cr.metrics.round(4), hide_index=True, width="stretch")
    d2.write("**5-fold cross-validation**")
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
