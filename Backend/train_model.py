# -*- coding: utf-8 -*-
"""
AI House — ML 모델 학습 스크립트 (M1 데이터 준비 / M2 학습 / M3 평가 / M4 저장)

데이터: Open-Meteo 아카이브의 지난 365일 시간별 실측 기온(핼리팩스) +
NS Power 요금표 + 구역 물리 모델(히트펌프 COP 곡선)로 만든 시간대별·구역별
에너지 사용량 데이터셋. 결측 기온 행은 제거하고 dataset.csv로 저장한다.

모델: scikit-learn RandomForestRegressor — 피처는 api.ml_features와 동일 정의.
평가는 train/test 분리(80/20, seed 42) 후 테스트셋 MAE·RMSE·R2를 metrics.json에 기록.
모델은 model.pkl로 저장하고, api.py는 이 파일을 로드만 한다 (재학습 없음).

실행: /opt/ai-house/venv/bin/python train_model.py
"""
import csv, json, os, pickle, sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api as A

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DAYS = 365


def fetch_year_temps():
    """Open-Meteo 아카이브에서 지난 365일 시간별 기온을 한 번에 가져온다."""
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
    """구역×시간 행을 만든다. 반환: (X, y, csv_rows, dropped)"""
    X, y, rows, dropped = [], [], [], 0
    for key in sorted(temps.keys()):
        d = date.fromisoformat(key[:10])
        h = int(key[11:13])
        from datetime import datetime
        dt = datetime(d.year, d.month, d.day, h)
        t_out = temps[key]
        for plan in ("tou",):  # 요금 피처는 TOU 기준 (피크 구조가 가장 뚜렷)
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
    # M1: 정제된 데이터셋을 CSV로 보존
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
