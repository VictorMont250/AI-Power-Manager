# AI House Data API — Team Quick Start

Hi team — this is the data part of our Smart House project (Seungjae's part).
Everything is **already running live**, so you don't need to install anything
to use the data. This guide takes you from zero to a working ML dataset in
about 5 minutes.

- **Live API base URL:** `https://nspros.ca/ai-house`
- **Dashboard (look at the data first):** https://nspros.ca/ai-house/
- **Full technical README:** `README.md` in this repo

---

## 1. The 5 endpoints you will actually use

| What you want | URL |
|---|---|
| One full day, hour by hour (temp + price + per-room kWh + cost) | `GET /api/v1/timeline?date=2026-12-07&plan=tou&scenario=routine` |
| ML prediction vs. physics model for a day | `GET /api/v1/predict?date=2026-12-07&plan=tou` |
| Info about the trained ML model (features, scores) | `GET /api/v1/model` |
| One simulation step (for the agent part) | `GET /api/v1/observation?date=2026-12-07&hour=20&plan=tou&scenario=routine` |
| A whole year of evaluation (monthly reports) | `GET /api/v1/evaluation/year?year=2025&plan=tou&scenario=routine` |

Parameters you can change:

- `plan` — `standard` (flat 19.128 ¢/kWh), `tou` (Time-of-Use, expensive
  winter peak), `tod` (Time-of-Day, cheap overnight)
- `scenario` — `routine` (out 9–5 on weekdays), `home` (home all day),
  `travel` (away; prototype target is 15 °C, matching the approved minimum
  numerically but not guaranteeing an indoor-temperature floor)
- These are legacy API scenarios. Use the approved occupancy/activity
  schedules in `MVP_REQUIREMENTS.md` section 3 for training.
- `date` — any date, format `YYYY-MM-DD`

Just paste a URL into your browser to see the JSON.

## 2. Get the data into Python (copy-paste)

```python
import requests
import pandas as pd

BASE = "https://nspros.ca/ai-house"

# One day of hourly data -> one row per hour
r = requests.get(f"{BASE}/api/v1/timeline",
                 params={"date": "2026-12-07", "plan": "tou",
                         "scenario": "routine"})
day = r.json()

rows = []
for h in day["hours"]:
    rows.append({
        "time":        h["time"],
        "outdoor_c":   h["outdoor_c"],
        "price_cents": h["price_cents_kwh"],
        "period":      h["period"],
        "living_kwh":  h["zones"]["living"]["kwh"],
        "bedroom_kwh": h["zones"]["bedroom"]["kwh"],
        "total_kwh":   h["total_kwh"],
        "cost_cents":  h["cost_cents"],
    })
df = pd.DataFrame(rows)
print(df.head())
```

## 3. Train your own model on our dataset (the ML part)

The repo contains `dataset.csv` — **17,520 rows** (one full year of hourly
data × 2 rooms), already cleaned and ready to train on.

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("dataset.csv")

FEATURES = ["outdoor_c", "hour", "month", "weekday", "price_cents",
            "is_peak", "zone_loss_kw_per_c", "setpoint_c", "light_kw"]
X = pd.get_dummies(df[FEATURES + ["zone"]], columns=["zone"])
y = df["kwh"]                       # target: energy use of one room for one hour

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=200).fit(X_tr, y_tr)
pred = model.predict(X_te)
print("R2:", r2_score(y_te, pred), " MAE:", mean_absolute_error(y_te, pred))
```

Our reference model scores **R² 0.9998, MAE 0.0009 kWh** on the test set —
see `DATA-EXPLAINED.md` for what every column means and why the score is
that high (it's explained honestly there).

Ideas if you want to go further: try a different algorithm (Gradient
Boosting, a small neural net), add features, or compare your model against
the API's `/api/v1/predict`, which returns our ML model and the physics
model side by side.

## 4. Prefer to run it yourself?

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
./venv/bin/python train_model.py   # builds dataset.csv + model.pkl
./venv/bin/python api.py           # http://localhost:8137/
```

## 5. Questions

Ask Seungjae in the team chat — especially if an endpoint doesn't return
what you expected. Bad parameters return HTTP 400 with a message that tells
you what was wrong, so check the error text first.
