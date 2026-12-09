# -*- coding: utf-8 -*-
"""
AI House — ML model training script (M1 data prep / M2 training / M3 evaluation / M4 save)

Data: measured hourly temperatures for the past 365 days from the Open-Meteo
archive (Halifax) + the NS Power tariff + a per-zone physics model (heat-pump
COP curve), combined into an hourly per-zone energy-use dataset. Rows with missing temperatures are dropped; the result is saved as dataset.csv.

Model: scikit-learn RandomForestRegressor — features use the exact same definition as api.ml_features.
Evaluation: 80/20 train/test split (seed 42); test-set MAE/RMSE/R2 are recorded in metrics.json.
The model is saved as model.pkl; api.py only loads that file (no retraining at runtime).

Run: /opt/ai-house/venv/bin/python train_model.py
"""
import csv, json, os, pickle, sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Backend.API.api as A

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DAYS = 365


def fetch_year_temps():
    """Fetch the past 365 days of hourly temperatures from the Open-Meteo archive in one call."""
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=DAYS - 1)
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s"
           "&start_date=%s&end_date=%s&hourly=temperature_2m&timezone=%s"
           % (A.LAT, A.LON, start.isoformat(), end.isoformat(),
              "America%2FHalifax"))
    raw = A._fetch(url)
    hrs = raw.get("hourly", {})
    out = {}
    for t, v in zip(hrs.get("time", []), hrs.get("temperature_2m", [])):
        if v is not None:
            out[t[:13]] = v  # 'YYYY-MM-DDTHH'
    return out, start, end


def build_dataset(temps):
    """Build zone x hour rows. Returns: (X, y, csv_rows, dropped)"""
    X, y, rows, dropped = [], [], [], 0
    for key in sorted(temps.keys()):
        d = date.fromisoformat(key[:10])
        h = int(key[11:13])
        from datetime import datetime
        dt = datetime(d.year, d.month, d.day, h)
        t_out = temps[key]
        for plan in ("tou",):  # price features use the TOU plan (clearest peak structure)
            cents, period = A.price_at(plan, dt)
            for z in A.ZONES:
                kw, heat, light = A.zone_hour_kw(z, t_out, h, A.occupancy_at("routine", dt))
                feats = A.ml_features(t_out, dt, cents, period, z)
                X.append(feats)
                y.append(round(kw, 4))
                rows.append(feats + [z["id"], round(kw, 4)])
    return X, y, rows, dropped


def main():
    temps, start, end = fetch_year_temps()
    X, y, rows, dropped = build_dataset(temps)
    # M1: persist the cleaned dataset as CSV
    with open(os.path.join(HERE, "dataset.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(A.FEATURES + ["zone", "kwh"])
        w.writerows(rows)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    mae = float(mean_absolute_error(y_te, pred))
    rmse = float(mean_squared_error(y_te, pred) ** 0.5)
    r2 = float(r2_score(y_te, pred))
    import sklearn
    metrics = {
        "algorithm": "RandomForestRegressor (scikit-learn %s)" % sklearn.__version__,
        "trained_at": A.now_local().strftime("%Y-%m-%dT%H:%M"),
        "data_source": "Open-Meteo Archive hourly temperatures, Halifax NS",
        "data_range": "%s..%s" % (start.isoformat(), end.isoformat()),
        "dataset_rows": len(X),
        "train_rows": len(X_tr),
        "test_rows": len(X_te),
        "features": A.FEATURES,
        "target": "zone hourly energy use (kWh)",
        "test_metrics": {"mae_kwh": round(mae, 4), "rmse_kwh": round(rmse, 4),
                         "r2": round(r2, 4)},
    }
    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump({"model": model, "features": A.FEATURES}, f)
    with open(os.path.join(HERE, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
