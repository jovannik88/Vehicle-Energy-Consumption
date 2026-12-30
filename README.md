# Vehicle Running Cost Comparison for Indonesia

Streamlit app for the Fundamentals of Data Science final project.

**Idea:** machine learning (Linear Regression, Random Forest) estimates a vehicle's energy consumption from its
specifications. Running cost is then `consumption x fuel / electricity price`, with the prices entered by the user.
For vehicles that have an official NRCan rating, the app uses the official figure by default; the models matter
for vehicles with no rating (custom specs).

## Run

```bash
pip install -r requirements.txt
streamlit run app.py          # first start trains the models (about 1 minute), then it is cached
python modeling.py            # optional: print the evaluation tables in the terminal
```

The three Natural Resources Canada CSV files are in `data/` (matched by file name:
`fuel-consumption`, `plug-in`, `battery-electric`).

## App tabs

1. **Compare vehicles** - pick two vehicles from the dataset or enter custom specs; cost per km and per year under the
   official rating, Linear Regression and Random Forest; break-even distance and payback time vs annual distance.
2. **Cost by vehicle type** - running cost of every vehicle in each table (box plot, medians, by fuel type). Choose the
   consumption source (dataset, Linear Regression or Random Forest), optionally only held-out test vehicles, and see a
   side-by-side comparison of the three sources with the mean cost error of each model.
3. **Prediction accuracy** - train R², test MAE / RMSE / R², 5-fold CV R², and **new-family R²** (whole model families
   held out), predicted-vs-actual plots, feature importance.
4. **Dataset explorer** - summary statistics, histograms, city vs highway t-test.

## Files

| File | Purpose |
| --- | --- |
| `data_utils.py` | Loading, cleaning, unit conversion, city/highway long format |
| `modeling.py` | Linear Regression and Random Forest per table; metrics; `predict_custom` for vehicles not in the data |
| `costing.py` | Operating cost per km, fleet cost, break-even distance |
| `app.py` | Streamlit interface |

## Method notes

* One pair of models per table (conventional/hybrid, PHEV gasoline mode, BEV) because columns and units differ.
* Driving condition (City / Highway) is an input feature; each vehicle gives two rows.
* 80/20 split **by vehicle**; the new-family check is harder and mimics an unseen vehicle line.
* Not used as inputs (they almost reveal the target): combined values, mpg, Le/100 km, CO2, CO2/smog ratings, range, recharge time.
* Mixed consumption weights L/100 km (or kWh/100 km), not km/L. Default mix is the official 55 % city / 45 % highway.
* PHEV cost = electric share x electricity + (1 - share) x gasoline. Electric kWh/100 km comes from the dataset (or is
  typed in for a custom PHEV); the models only estimate gasoline-mode consumption.
* Indonesian congestion adjustment: **+17 % on city consumption** (sidebar, editable; 0 = unadjusted NRCan).
  Source: NRCan city cycle averages 34 km/h (https://natural-resources.canada.ca/energy-efficiency/transportation-energy-efficiency/fuel-consumption-testing);
  Jakarta averages about 22.8 km/h, 17.8 km/h at rush hour (TomTom Traffic Index 2025, https://www.tomtom.com/traffic-index/jakarta-traffic);
  fuel-vs-speed curve fuel = 57.1 + 1262.8/V + 0.00238 V^2 ml/km from Hine, Sinaga & Rudjito (TRL / Institute of Road
  Engineering Bandung, fieldwork 1996-97, Toyota Kijang). 114 / 97 = +17 % (rush hour: 129 / 97 = +33 %).
  No air-conditioning factor is added because the NRCan 5-cycle ratings already include an A/C test.
  Limits: one old vehicle on one road near Bandung used as a ratio only; hybrids/EVs probably lose less in traffic.
* Default prices (editable): Pertamina Jakarta prices and PLN 1.300-2.200 VA tariff, early December 2026.

## Known limits

* For a vehicle line the models have not seen, accuracy is acceptable for conventional vehicles (R² about 0.7),
  weak for PHEVs (about 0.5) and unreliable for BEVs (Random Forest is negative). The app warns about this.
* The dataset has no purchase prices; enter them for break-even.