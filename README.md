# Vehicle Energy Consumption Prediction and Cost Comparison


## Run

```bash
pip install -r requirements.txt
streamlit run app.py          # the first start trains the models (about 30-60 s), then it is cached
python modeling.py            # optional: print the evaluation tables in the terminal
```

The three Natural Resources Canada CSV files are in `data/` (matched by file name:
`fuel-consumption`, `plug-in`, `battery-electric`).

## Files

| File | Purpose |
| --- | --- |
| `data_utils.py` | Loading, cleaning, unit conversion (L/100 km -> km/L, kWh/100 km -> kWh/km), city/highway long format |
| `modeling.py` | Linear Regression and Random Forest per vehicle table, 80/20 split, MAE / RMSE / R², 5-fold CV, feature importance |
| `costing.py` | Operating cost per km and break-even distance |
| `app.py` | Streamlit interface (compare vehicles, model evaluation, dataset explorer) |

## Method notes

* One pair of models per table (conventional/hybrid, PHEV gasoline mode, BEV) because the columns and units differ.
* Driving condition (City / Highway) is an input feature; each vehicle gives two rows.
* Split is 80/20 **by vehicle**, so the City and Highway rows of one vehicle never land on both sides.
* Not used as inputs (they almost reveal the target): combined values, mpg, Le/100 km, CO2 emissions, CO2/smog ratings, range, recharge time.
* Conventional table contains only model year 2026, so model year is dropped there automatically.
* Mixed consumption weights L/100 km (or kWh/100 km), not km/L. Default mix is the official 55 % city / 45 % highway.
* PHEV cost = electric share x electricity + (1 - share) x gasoline. The dataset only gives combined electric consumption.
* Default prices (editable in the sidebar): Pertamina Jakarta prices and PLN 1.300-2.200 VA tariff, early December 2026.
