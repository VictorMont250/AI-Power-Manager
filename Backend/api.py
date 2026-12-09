# -*- coding: utf-8 -*-
"""
AI House API — 하나의 API로 통합한 스마트홈 에너지 데이터 서비스 (stdlib only)

통합 데이터:
  1. 바깥 온도: Open-Meteo (예보 + 과거 아카이브, 핼리팩스 44.6488,-63.5752)
  2. 전기요금: Nova Scotia Power 공식 요금표 (2026-05-01 기준)
     - standard: 19.128c/kWh 종일 + 기본료 $20.08/월
     - tou (Time-of-Use 파일럿): 겨울(11/1~3/31) 평일 피크 07-11·17-21시 37.321c,
       비피크 19.128c, 주말·공휴일 비피크 / 비겨울(4/1~10/31) 종일 13.213c
     - tod (Time-of-Day, 축열식): 겨울 평일 07-12·16-23시 25.188c, 12-16시 20.263c,
       23-07시 12.436c / 그 외 기간 평일 07-23시 20.263c, 주말 종일 12.436c
  3. 구역별 사용량 모델: 침실1·침실2·거실 — 히트펌프(외기온 COP 곡선) + 조명 + 기본부하
  4. 제어 추천: 예보 기온 + 요금 시간대를 결합한 구역별 자동 조절안

엔드포인트:
  GET /health
  GET /api/v1/zones
  GET /api/v1/weather/current
  GET /api/v1/weather/forecast?hours=24
  GET /api/v1/weather/history?days=30
  GET /api/v1/price?plan=tou&at=2026-12-07T08:00
  GET /api/v1/timeline?date=2026-12-07&plan=tou
  GET /api/v1/control?plan=tou
  GET /api/v1/model            (ML 모델 정보 + 테스트셋 지표)
  GET /api/v1/predict?date=2026-12-07&plan=tou  (ML 예측 vs 물리 모델 비교)

체크오프 대응: P1/P2 RatePlan 클래스 계층, P3 입력 검증(400), P4 모델 파일
없어도 graceful, M1 train_model.py 데이터 준비, M2 scikit-learn 학습,
M3 테스트셋 지표(metrics.json), M4 저장된 모델 로드만 (재학습 없음).
"""
import json, math, os, time, urllib.request, urllib.parse
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LAT, LON, TZ = 44.6488, -63.5752, "America/Halifax"
LOCAL = ZoneInfo(TZ)

def now_local():
    return datetime.now(LOCAL).replace(tzinfo=None)
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weather_cache.json")
CACHE_TTL = 1800  # 30분

# ---------- 요금 (Nova Scotia Power, cents/kWh) ----------
# P1/P2: RatePlan 베이스 클래스 + 요금제별 서브클래스 3종 (캡슐화)
class RatePlan:
    """요금제 베이스 클래스. 서브클래스는 price_at(dt)만 구현한다."""
    name = "base"
    base_monthly_cad = 20.08

    def price_at(self, dt):
        raise NotImplementedError


class StandardPlan(RatePlan):
    name = "standard"

    def price_at(self, dt):
        return 19.128, "flat"


class TouPlan(RatePlan):
    """Time-of-Use 파일럿: 겨울(11/1~3/31) 평일 피크 07-11·17-21시 37.321c,
    비피크 19.128c, 주말·공휴일 비피크 / 비겨울 종일 13.213c"""
    name = "tou"

    def price_at(self, dt):
        wd = dt.weekday()  # 0=Mon
        h = dt.hour
        winter = (dt.month >= 11) or (dt.month <= 3)
        if not winter:
            return 13.213, "flat-nonwinter"
        if wd >= 5:
            return 19.128, "off-peak"
        if (7 <= h < 11) or (17 <= h < 21):
            return 37.321, "peak"
        return 19.128, "off-peak"


class TodPlan(RatePlan):
    """Time-of-Day (축열식): 겨울 평일 07-12·16-23시 25.188c, 12-16시 20.263c,
    23-07시 12.436c / 그 외 기간 평일 07-23시 20.263c, 주말 종일 12.436c"""
    name = "tod"

    def price_at(self, dt):
        wd = dt.weekday()
        h = dt.hour
        deep_winter = dt.month in (12, 1, 2)
        if wd >= 5:
            return 12.436, "off-peak"
        if deep_winter:
            if (7 <= h < 12) or (16 <= h < 23):
                return 25.188, "on-peak"
            if 12 <= h < 16:
                return 20.263, "mid-peak"
            return 12.436, "off-peak"
        if 7 <= h < 23:
            return 20.263, "on-peak"
        return 12.436, "off-peak"


PLAN_OBJECTS = {"standard": StandardPlan(), "tou": TouPlan(), "tod": TodPlan()}


def price_at(plan, dt):
    """dt: naive local datetime -> (cents_per_kwh, period_label)"""
    obj = PLAN_OBJECTS.get(plan)
    if obj is None:
        raise ValueError("unknown plan: %s" % plan)
    return obj.price_at(dt)

PLANS = {
    "standard": {"name": "Standard Residential", "base_monthly_cad": 20.08},
    "tou": {"name": "Time-of-Use Pilot", "base_monthly_cad": 20.08},
    "tod": {"name": "Time-of-Day (ETS)", "base_monthly_cad": 20.08},
}

# ---------- 구역·기기 모델 (팀 문서 v1.1: 방 2개 — living + bedroom) ----------
ZONES = [
    {"id": "living", "name": "Living Room", "loss_kw_per_c": 0.095,
     "setpoint_day": 21.0, "setpoint_night": 19.0, "light_kw": 0.06,
     "light_hours": [6, 7, 8, 17, 18, 19, 20, 21, 22]},
    {"id": "bedroom", "name": "Bedroom", "loss_kw_per_c": 0.055,
     "setpoint_day": 20.0, "setpoint_night": 18.0, "light_kw": 0.03,
     "light_hours": [6, 7, 21, 22]},
]
ROOM_IDS = [z["id"] for z in ZONES]
BASE_KW = 0.05  # 구역당 상시 기본부하 (대기전력 등)

# ---------- 재실(Occupancy) — 팀 문서 v1.1 Appendix D ----------
# 재실은 환경 상태이며 정책의 행동이 아니다. 시나리오는 버전 관리 대상.
SCENARIOS = {
    "routine": {"name": "Normal daily routine",
                "description": "Weekdays: bedroom occupied overnight (sleep), living room "
                               "morning/evening, workday absence 09:00-17:00. Weekends: home all day."},
    "home": {"name": "Weekend / home day",
             "description": "Someone home all day; living room occupied daytime, bedroom overnight."},
    "travel": {"name": "Extended travel (whole-house absence)",
               "description": "Nobody home all day; away-mode safety envelope applies "
                              "(freeze protection, heating held at 15 C)."},
}
AWAY_HEAT_C = 15.0     # 부재 시 동파 방지 하한 (Appendix D away envelope)
UNOCC_SETBACK_C = 2.0  # 집에 있지만 비어 있는 방의 셋백 폭

def occupancy_at(scenario, dt):
    """dt 시각의 방별 재실 상태 {'bedroom': bool, 'living': bool, 'anyone_home': bool}"""
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario '%s' - valid: %s"
                         % (scenario, ", ".join(sorted(SCENARIOS))))
    if scenario == "travel":
        return {"bedroom": False, "living": False, "anyone_home": False}
    h = dt.hour
    bedroom = h >= 23 or h < 7
    if scenario == "home" or dt.weekday() >= 5:
        living = 7 <= h < 23
        anyone = True
    else:  # routine 평일: 09-17시 외출 (workday absence)
        living = (7 <= h < 9) or (17 <= h < 23)
        anyone = living or bedroom
    return {"bedroom": bedroom, "living": living, "anyone_home": anyone}

def cop(t_out):
    """히트펌프 COP 곡선: 외기 10도 3.8 / 0도 3.0 / -10도 2.2 수준"""
    return max(1.6, min(4.2, 3.0 + 0.08 * t_out))

def zone_setpoint(zone, hour):
    return zone["setpoint_day"] if 6 <= hour < 23 else zone["setpoint_night"]

def effective_setpoint(zone, hour, occ):
    """재실 반영 목표온도: 재실 방은 기본 셋포인트, 빈 방은 셋백, 전원 부재 시 동파 방지 하한."""
    sp = zone_setpoint(zone, hour)
    if occ is None:
        return sp
    if not occ["anyone_home"]:
        return min(sp, AWAY_HEAT_C)
    if not occ[zone["id"]]:
        return sp - UNOCC_SETBACK_C
    return sp

def zone_hour_kw(zone, t_out, hour, occ=None):
    """해당 시간 구역 소비전력(kW) = 난방(히트펌프) + 조명 + 기본부하.
    조명은 재실 중일 때만 켜진다 (Appendix D). occ=None이면 전원 재실로 간주."""
    if occ is None:
        occ = {"bedroom": True, "living": True, "anyone_home": True}
    t_in = effective_setpoint(zone, hour, occ)
    heat_kw = 0.0
    if t_in > t_out:
        heat_kw = zone["loss_kw_per_c"] * (t_in - t_out) / cop(t_out)
    light_kw = zone["light_kw"] if (hour in zone["light_hours"] and occ[zone["id"]]) else 0.0
    return heat_kw + light_kw + BASE_KW, heat_kw, light_kw

# ---------- 쾌적도 (팀 문서 §3.6/§5: comfort band 20-23 C, 0-100점) ----------
COMFORT_BAND = (20.0, 23.0)

def comfort_score(t_in):
    """실내온도의 쾌적 점수 0-100. 밴드 안이면 100, 벗어난 거리 1도마다 -25."""
    lo, hi = COMFORT_BAND
    if lo <= t_in <= hi:
        return 100.0
    dist = (lo - t_in) if t_in < lo else (t_in - hi)
    return max(0.0, 100.0 - 25.0 * dist)

# ---------- 날씨 (Open-Meteo, 캐시) ----------
def _fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "ai-house-api/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))

def _load_cache():
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def _save_cache(c):
    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(c, f)
    except Exception:
        pass

def weather_series(kind, start_d, end_d):
    """kind: 'forecast'|'archive' — {iso_hour: temp_c} 반환 (캐시 사용)"""
    key = "%s:%s:%s" % (kind, start_d, end_d)
    cache = _load_cache()
    ent = cache.get(key)
    if ent and time.time() - ent["ts"] < CACHE_TTL:
        return {k: v for k, v in ent["data"].items()}
    if kind == "forecast":
        url = ("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
               "&hourly=temperature_2m&forecast_days=7&timezone=%s" % (LAT, LON, urllib.parse.quote(TZ, safe="")))
    else:
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s"
               "&start_date=%s&end_date=%s&hourly=temperature_2m&timezone=%s"
               % (LAT, LON, start_d, end_d, urllib.parse.quote(TZ, safe="")))
    raw = _fetch(url)
    hrs = raw.get("hourly", {})
    data = {}
    for t, v in zip(hrs.get("time", []), hrs.get("temperature_2m", [])):
        if v is not None:
            data[t[:13]] = v  # 'YYYY-MM-DDTHH'
    cache[key] = {"ts": time.time(), "data": data}
    _save_cache(cache)
    return data

def temps_for_date(d):
    """해당 날짜 24시간 외기온 dict {hour: temp}. 과거=아카이브, 오늘 이후=예보."""
    today = now_local().date()
    if d < today:
        s = weather_series("archive", d.isoformat(), d.isoformat())
    else:
        s = weather_series("forecast", None, None)
    out = {}
    for h in range(24):
        k = "%sT%02d" % (d.isoformat(), h)
        if k in s:
            out[h] = s[k]
    return out

# ---------- 타임라인 (정제 통합 데이터) ----------
def build_timeline(d, plan, scenario="routine"):
    temps = temps_for_date(d)
    rows = []
    tot_kwh = tot_cost = 0.0
    for h in range(24):
        t_out = temps.get(h)
        dt = datetime(d.year, d.month, d.day, h)
        cents, period = price_at(plan, dt)
        occ = occupancy_at(scenario, dt)
        row = {"time": "%sT%02d:00" % (d.isoformat(), h),
               "outdoor_c": t_out, "price_cents_kwh": cents, "period": period,
               "occupancy": {"anyone_home": occ["anyone_home"],
                             "rooms": {z["id"]: occ[z["id"]] for z in ZONES}},
               "zones": {}, "total_kwh": 0.0, "cost_cents": 0.0}
        if t_out is not None:
            for z in ZONES:
                kw, heat, light = zone_hour_kw(z, t_out, h, occ)
                row["zones"][z["id"]] = {"kwh": round(kw, 3), "heat_kwh": round(heat, 3),
                                         "light_kwh": round(light, 3)}
                row["total_kwh"] += kw
            row["total_kwh"] = round(row["total_kwh"], 3)
            row["cost_cents"] = round(row["total_kwh"] * cents, 2)
            tot_kwh += row["total_kwh"]; tot_cost += row["cost_cents"]
        rows.append(row)
    return {"date": d.isoformat(), "plan": plan, "scenario": scenario, "location": "Halifax, NS",
            "hours": rows,
            "summary": {"total_kwh": round(tot_kwh, 2), "total_cost_cad": round(tot_cost / 100.0, 2),
                        "avg_outdoor_c": round(sum(temps.values()) / len(temps), 1) if temps else None}}

# ---------- 제어 추천 ----------
def build_control(plan):
    now = now_local()
    today = now.date()
    temps_today = temps_for_date(today)
    temps_tmr = temps_for_date(today + timedelta(days=1))
    cur_price, cur_period = price_at(plan, now)
    # 앞으로 6시간 안에 피크가 시작되는가
    peak_in = None
    for i in range(1, 7):
        _, p = price_at(plan, now + timedelta(hours=i))
        if p == "peak":
            peak_in = i; break
    t_now = temps_today.get(now.hour)
    tmr_morning = [temps_tmr.get(h) for h in (6, 7, 8) if temps_tmr.get(h) is not None]
    tmr_min = min(tmr_morning) if tmr_morning else None
    recs = []
    occ_now = occupancy_at("routine", now)
    for z in ZONES:
        sp = effective_setpoint(z, now.hour, occ_now)
        action, adj, reason = "maintain", 0.0, "Conditions are stable — hold the current setpoint."
        if cur_period == "peak":
            adj = -1.5; action = "setback"
            reason = "Peak rate in effect ($%.3f/kWh) — lower the setpoint to cut cost." % (cur_price / 100.0)
        elif peak_in is not None:
            adj = 1.0; action = "preheat"
            reason = "Peak starts in %d h — pre-heat now at the off-peak rate." % peak_in
        if tmr_min is not None and tmr_min <= -10 and action != "setback":
            adj = max(adj, 0.0); action = "steady"
            reason = "Cold snap tomorrow morning (%.0f C) — heat-pump efficiency drops, so hold steady instead of a deep setback." % tmr_min
        recs.append({"zone": z["id"], "name": z["name"], "action": action,
                     "setpoint_c": sp + adj, "adjust_c": adj, "reason": reason})
    # 절감 추정: 피크 시간 난방 부하를 비피크 단가로 옮겼을 때 차이
    saving = None
    if cur_period == "peak" and t_now is not None:
        kw = sum(zone_hour_kw(z, t_now, now.hour, occ_now)[1] for z in ZONES)
        off, _ = price_at(plan, now.replace(hour=23))
        saving = round(kw * (cur_price - off) / 100.0, 3)
    return {"now": now.strftime("%Y-%m-%dT%H:%M"), "plan": plan,
            "outdoor_c": t_now, "price_cents_kwh": cur_price, "period": cur_period,
            "peak_starts_in_hours": peak_in, "tomorrow_morning_min_c": tmr_min,
            "recommendations": recs, "est_saving_cad_per_hour": saving}

# ---------- ML 예측 모델 (scikit-learn) ----------
# M4: 앱은 저장된 모델(model.pkl)을 로드만 한다 — 재학습 없음.
# 파일이 없거나 깨졌으면 loaded=False로 gracefully 동작한다 (P4).
import pickle

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, "model.pkl")
METRICS_PATH = os.path.join(_HERE, "metrics.json")
FEATURES = ["outdoor_c", "hour", "month", "weekday", "price_cents", "is_peak",
            "zone_loss_kw_per_c", "setpoint_c", "light_kw"]


class EnergyModel:
    """학습 완료된 모델 파일을 로드해 예측만 수행하는 클래스 (캡슐화)."""

    def __init__(self, model_path=MODEL_PATH, metrics_path=METRICS_PATH):
        self._model = None
        self._metrics = None
        try:
            with open(model_path, "rb") as f:
                self._model = pickle.load(f)["model"]
            with open(metrics_path, "r", encoding="utf-8") as f:
                self._metrics = json.load(f)
        except Exception:
            self._model = None
            self._metrics = None

    @property
    def loaded(self):
        return self._model is not None

    @property
    def metrics(self):
        return self._metrics

    def predict_zone_kwh(self, feats):
        return float(self._model.predict([feats])[0])


ENERGY_MODEL = EnergyModel()


def ml_features(t_out, dt, cents, period, zone):
    """학습(train_model.py)과 반드시 같은 순서·정의의 피처 벡터.
    셋포인트·조명은 routine 재실 시나리오 기준 유효값 (문서 v1.1)."""
    occ = occupancy_at("routine", dt)
    return [t_out, dt.hour, dt.month, dt.weekday(), cents,
            1 if period in ("peak", "on-peak") else 0,
            zone["loss_kw_per_c"], effective_setpoint(zone, dt.hour, occ),
            zone["light_kw"] if (dt.hour in zone["light_hours"] and occ[zone["id"]]) else 0.0]


def build_predict(d, plan):
    tl = build_timeline(d, plan)
    hours = []
    pred_kwh = pred_cost = 0.0
    for row in tl["hours"]:
        h = int(row["time"][11:13])
        dt = datetime(d.year, d.month, d.day, h)
        pk = None
        if ENERGY_MODEL.loaded and row["outdoor_c"] is not None:
            pk = 0.0
            for z in ZONES:
                pk += ENERGY_MODEL.predict_zone_kwh(
                    ml_features(row["outdoor_c"], dt, row["price_cents_kwh"],
                                row["period"], z))
            pk = round(pk, 3)
            pred_kwh += pk
            pred_cost += pk * row["price_cents_kwh"]
        hours.append({"time": row["time"], "physics_kwh": row["total_kwh"],
                      "predicted_kwh": pk,
                      "price_cents_kwh": row["price_cents_kwh"],
                      "period": row["period"]})
    return {"date": d.isoformat(), "plan": plan,
            "model_loaded": ENERGY_MODEL.loaded, "hours": hours,
            "summary": {
                "physics_total_kwh": tl["summary"]["total_kwh"],
                "physics_cost_cad": tl["summary"]["total_cost_cad"],
                "predicted_total_kwh": round(pred_kwh, 2) if ENERGY_MODEL.loaded else None,
                "predicted_cost_cad": round(pred_cost / 100.0, 2) if ENERGY_MODEL.loaded else None}}


# ---------- 시뮬레이션 코어 (팀 문서 §5/§6: 궤적·평가) ----------
ENV_VERSION = "smart-house-env-v1.1"
SCORING_VERSION = "score-v1"

def simulate_day(d, plan, scenario="routine", temps=None, overrides=None):
    """하루 24시간을 시간 단위로 시뮬레이션한다 (실내온도 동역학 + 서모스탯 데드밴드).
    반환: (frames, hvac_starts) — frames는 문서 §6 PlaybackFrame 형태.
    overrides: {hour: {room_id: {"light": bool, "mode": str, "target": float}}}"""
    if temps is None:
        temps = temps_for_date(d)
    frames = []
    t_in = {z["id"]: zone_setpoint(z, 0) for z in ZONES}
    running = {z["id"]: False for z in ZONES}
    starts = {z["id"]: 0 for z in ZONES}
    for h in range(24):
        dt = datetime(d.year, d.month, d.day, h)
        t_out = temps.get(h)
        cents, period = price_at(plan, dt)
        occ = occupancy_at(scenario, dt)
        frame = {"step": h, "timestamp": "%sT%02d:00" % (d.isoformat(), h),
                 "outdoorTempC": t_out, "rooms": {},
                 "energy": {"lightingKwh": 0.0, "heatingKwh": 0.0, "coolingKwh": 0.0},
                 "costIncrement": 0.0, "comfort": {},
                 "occupancy": {"anyoneHome": occ["anyone_home"],
                               "rooms": {z["id"]: {"occupied": occ[z["id"]]} for z in ZONES}}}
        tot_kw = 0.0
        for z in ZONES:
            zid = z["id"]
            target = effective_setpoint(z, h, occ)
            mode = "auto"
            light_on = (h in z["light_hours"]) and occ[zid]
            ov = (overrides or {}).get(h, {}).get(zid)
            if ov:
                if "light" in ov:
                    light_on = bool(ov["light"])
                if "mode" in ov:
                    mode = ov["mode"]
                if "target" in ov:
                    target = float(ov["target"])
            heat_kw = cool_kw = 0.0
            run = running[zid]
            if t_out is not None and mode != "off":
                if mode in ("auto", "heat") and t_in[zid] < target - 0.5:
                    run = True
                elif mode in ("auto", "cool") and t_in[zid] > target + 0.5:
                    run = True
                elif mode in ("auto", "heat") and t_in[zid] >= target + 0.5:
                    run = False
                elif mode in ("auto", "cool") and t_in[zid] <= target - 0.5:
                    run = False
            if mode == "off":
                run = False
            if run and not running[zid]:
                starts[zid] += 1
            running[zid] = run
            if run and t_out is not None:
                if t_in[zid] <= target:
                    heat_kw = z["loss_kw_per_c"] * max(0.0, target - t_out) / cop(t_out)
                else:
                    cool_kw = z["loss_kw_per_c"] * max(0.0, t_out - target) / 3.0
            light_kw = z["light_kw"] if light_on else 0.0
            tot_kw += heat_kw + cool_kw + light_kw + BASE_KW
            frame["energy"]["lightingKwh"] += light_kw
            frame["energy"]["heatingKwh"] += heat_kw
            frame["energy"]["coolingKwh"] += cool_kw
            if t_out is not None:
                t_in[zid] += (t_out - t_in[zid]) * 0.06
                if run:
                    t_in[zid] += (target - t_in[zid]) * 0.45
            frame["rooms"][zid] = {"indoorTempC": round(t_in[zid], 2),
                                   "lightOn": light_on,
                                   "requestedHvacMode": mode,
                                   "targetC": target, "hvacRunning": run}
            frame["comfort"][zid] = round(comfort_score(t_in[zid]), 1) if occ[zid] else None
        frame["energy"] = {k: round(v, 3) for k, v in frame["energy"].items()}
        frame["costIncrement"] = round(tot_kw * cents / 100.0, 4)
        frame["totalKwh"] = round(tot_kw, 3)
        frames.append(frame)
    return frames, starts

def build_trajectory(d, plan, scenario="routine"):
    frames, starts = simulate_day(d, plan, scenario)
    return {"schema_version": "trajectory-v1", "environment_version": ENV_VERSION,
            "date": d.isoformat(), "plan": plan, "scenario": scenario,
            "policy": "rule-based-baseline-v1", "seed": 42,
            "hvac_starts": starts, "frames": frames}

def season_of(month):
    return {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring",
            5: "spring", 6: "summer", 7: "summer", 8: "summer",
            9: "fall", 10: "fall", 11: "fall"}[month]

def build_observation(d, hour, plan, scenario="routine"):
    """팀 문서 §3.2 관측 스키마 (obs-v1). 정책에게는 쾌적 점수·요금을 노출하지 않는다."""
    frames, _ = simulate_day(d, plan, scenario)
    f = frames[hour]
    dt = datetime(d.year, d.month, d.day, hour)
    cents, period = price_at(plan, dt)
    rooms = {}
    for zid, rf in f["rooms"].items():
        rooms[zid] = {"indoor_temp_c": rf["indoorTempC"], "light_on": rf["lightOn"],
                      "hvac_mode": rf["requestedHvacMode"], "setpoint_c": rf["targetC"],
                      "hvac_running": rf["hvacRunning"]}
    return {"schema_version": "obs-v1", "timestamp": f["timestamp"],
            "context": {"hour_of_day": hour, "day_of_year": dt.timetuple().tm_yday,
                        "month": d.month, "season": season_of(d.month),
                        "outdoor_temp_c": f["outdoorTempC"]},
            "price": {"cents_per_kwh": cents, "tariff_period": period, "plan": plan},
            "rooms": rooms, "occupancy": f["occupancy"]}

def build_year_evaluation(year, plan, scenario="routine"):
    """팀 문서 §5: 1년 8,760시간 평가 — 월별 리포트 12개 + 연간 요약 (규칙 기반 베이스라인)."""
    start = date(year, 1, 1)
    n_days = (date(year, 12, 31) - start).days + 1
    series = weather_series("archive", start.isoformat(), date(year, 12, 31).isoformat())
    fixed = PLANS[plan]["base_monthly_cad"]
    months = {}
    steps = 0
    for i in range(n_days):
        d = start + timedelta(days=i)
        temps = {}
        for h in range(24):
            k = "%sT%02d" % (d.isoformat(), h)
            if k in series:
                temps[h] = series[k]
        frames, starts = simulate_day(d, plan, scenario, temps=temps)
        m = months.setdefault(d.month, {"month": d.month, "lighting_kwh": 0.0,
                                        "heating_kwh": 0.0, "cooling_kwh": 0.0,
                                        "energy_cost_cad": 0.0, "comfort_sum": 0.0,
                                        "comfort_n": 0, "hvac_starts": 0})
        for f in frames:
            steps += 1
            m["lighting_kwh"] += f["energy"]["lightingKwh"]
            m["heating_kwh"] += f["energy"]["heatingKwh"]
            m["cooling_kwh"] += f["energy"]["coolingKwh"]
            m["energy_cost_cad"] += f["costIncrement"]
            for zid, cs in f["comfort"].items():
                if cs is not None:
                    m["comfort_sum"] += cs
                    m["comfort_n"] += 1
        m["hvac_starts"] += sum(starts.values())
    reports = []
    for mo in sorted(months):
        m = months[mo]
        tot = m["lighting_kwh"] + m["heating_kwh"] + m["cooling_kwh"]
        reports.append({"month": mo,
                        "lighting_kwh": round(m["lighting_kwh"], 1),
                        "heating_kwh": round(m["heating_kwh"], 1),
                        "cooling_kwh": round(m["cooling_kwh"], 1),
                        "total_kwh": round(tot, 1),
                        "energy_cost_cad": round(m["energy_cost_cad"], 2),
                        "fixed_charge_cad": fixed,
                        "bill_total_cad": round(m["energy_cost_cad"] + fixed, 2),
                        "comfort_score": round(m["comfort_sum"] / m["comfort_n"], 1) if m["comfort_n"] else None,
                        "hvac_starts": m["hvac_starts"]})
    annual = {"total_kwh": round(sum(r["total_kwh"] for r in reports), 1),
              "total_cost_cad": round(sum(r["bill_total_cad"] for r in reports), 2),
              "avg_comfort_score": round(sum(r["comfort_score"] for r in reports if r["comfort_score"] is not None)
                                         / max(1, len([r for r in reports if r["comfort_score"] is not None])), 1),
              "hvac_starts": sum(r["hvac_starts"] for r in reports),
              "simulation_steps": steps}
    return {"evaluation": "annual", "year": year, "plan": plan, "scenario": scenario,
            "policy": "rule-based-baseline-v1", "seed": 42,
            "environment_version": ENV_VERSION, "scoring_version": SCORING_VERSION,
            "comfort_band_c": list(COMFORT_BAND), "monthly_reports": reports,
            "annual_summary": annual}

# ---------- 명령 검증·적용 (팀 문서 §3.5) ----------
HVAC_MODES = ("off", "heat", "cool", "auto")
SETPOINT_RANGE = (16.0, 28.0)
DECISION_LOG = []

def validate_commands(cmds):
    """타입드 명령 목록 검증. 반환: (overrides, errors) — 오류가 있으면 overrides는 None.
    알 수 없는 방·모드·명령은 강제 변환하지 않고 구조화된 오류로 거부한다 (§3.5)."""
    if not isinstance(cmds, list):
        return None, [{"index": None, "message": "'commands' must be a list"}]
    errors = []
    per_room = {}
    for i, c in enumerate(cmds):
        if not isinstance(c, dict):
            errors.append({"index": i, "message": "command must be an object"})
            continue
        typ = c.get("type")
        room = c.get("room")
        if typ not in ("set_light", "set_hvac"):
            errors.append({"index": i, "message": "unknown command type '%s'" % typ})
            continue
        if room not in ROOM_IDS:
            errors.append({"index": i, "message": "unknown room '%s' - valid: %s"
                           % (room, ", ".join(ROOM_IDS))})
            continue
        slot = per_room.setdefault(room, {})
        if typ == "set_light":
            if not isinstance(c.get("on"), bool):
                errors.append({"index": i, "message": "set_light requires boolean 'on'"})
                continue
            slot["light"] = c["on"]
        else:
            mode = c.get("mode")
            if mode not in HVAC_MODES:
                errors.append({"index": i, "message": "unknown hvac mode '%s' - valid: %s"
                               % (mode, ", ".join(HVAC_MODES))})
                continue
            slot["mode"] = mode
            if "targetC" in c:
                t = c["targetC"]
                lo, hi = SETPOINT_RANGE
                if not isinstance(t, (int, float)) or not (lo <= float(t) <= hi):
                    errors.append({"index": i, "message": "targetC %s out of range %.0f-%.0f"
                                   % (t, lo, hi)})
                    continue
                slot["target"] = float(t)
    if errors:
        return None, errors
    return per_room, []

def apply_commands(body):
    """검증된 명령을 해당 시각의 시뮬레이션 스텝에 적용하고 결과 프레임을 돌려준다."""
    d_raw = body.get("date", now_local().date().isoformat())
    try:
        d = date.fromisoformat(d_raw)
    except Exception:
        return 400, {"error": "invalid date '%s' - use YYYY-MM-DD" % d_raw}
    plan = body.get("plan", "tou")
    if plan not in PLANS:
        return 400, {"error": "unknown plan '%s'" % plan}
    scenario = body.get("scenario", "routine")
    if scenario not in SCENARIOS:
        return 400, {"error": "unknown scenario '%s'" % scenario}
    hour = body.get("hour", now_local().hour)
    if not isinstance(hour, int) or not (0 <= hour <= 23):
        return 400, {"error": "hour must be an integer 0-23"}
    per_room, errors = validate_commands(body.get("commands"))
    if errors:
        DECISION_LOG.append({"at": now_local().strftime("%Y-%m-%dT%H:%M:%S"),
                             "step_time": "%sT%02d:00" % (d.isoformat(), hour),
                             "commands": body.get("commands"), "validation": "rejected",
                             "errors": errors})
        return 400, {"error": "command validation failed", "details": errors}
    overrides = {hour: per_room} if per_room else {}
    frames, _ = simulate_day(d, plan, scenario, overrides=overrides)
    DECISION_LOG.append({"at": now_local().strftime("%Y-%m-%dT%H:%M:%S"),
                         "step_time": "%sT%02d:00" % (d.isoformat(), hour),
                         "commands": body.get("commands"), "validation": "ok",
                         "rationale": body.get("rationale")})
    return 200, {"applied": body.get("commands"), "validation": "ok",
                 "frame": frames[hour]}

# ---------- HTTP ----------
def jdump(obj):
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")

DASH_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")
_dash_cache = {}
def dashboard_html():
    try:
        mt = os.path.getmtime(DASH_PATH)
        if _dash_cache.get("mt") != mt:
            with open(DASH_PATH, "r", encoding="utf-8") as f:
                _dash_cache["html"] = f.read()
            _dash_cache["mt"] = mt
        return _dash_cache["html"]
    except Exception:
        return None

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send_html(self, html):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def _send(self, code, obj):
        body = jdump(obj)
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        one = lambda k, d=None: (q.get(k) or [d])[0]
        # P3: 입력 검증 — 잘못된 값은 400 + 명확한 메시지로 응답한다
        def valid_plan():
            p = one("plan", "tou")
            if p not in PLANS:
                self._send(400, {"error": "unknown plan '%s' - valid plans: standard, tou, tod" % p})
                return None
            return p
        def valid_date():
            raw = one("date", now_local().date().isoformat())
            try:
                return date.fromisoformat(raw)
            except Exception:
                self._send(400, {"error": "invalid date '%s' - use YYYY-MM-DD" % raw})
                return None
        try:
            if u.path in ("/", "/dashboard"):
                html = dashboard_html()
                if html is not None:
                    return self._send_html(html)
                return self._send(404, {"error": "dashboard not installed"})
            if u.path == "/health":
                return self._send(200, {"ok": True, "service": "ai-house-api", "version": "2.0",
                                        "environment_version": ENV_VERSION,
                                        "spec": "Smart House Team Scope v1.1 (occupancy)"})
            if u.path in ("/api/v1/zones", "/api/v1/rooms"):
                return self._send(200, {"rooms": ZONES, "zones": ZONES, "plans": PLANS,
                                        "devices": ["heat_pump", "lights"], "base_kw_per_zone": BASE_KW,
                                        "scenarios": list(SCENARIOS.keys())})
            if u.path == "/api/v1/scenarios":
                return self._send(200, {"scenarios": SCENARIOS,
                                        "away_heat_c": AWAY_HEAT_C,
                                        "unoccupied_setback_c": UNOCC_SETBACK_C,
                                        "source": "Team Scope v1.1 Appendix D (occupancy)"})
            if u.path == "/api/v1/weather/current":
                now = now_local()
                t = temps_for_date(now.date()).get(now.hour)
                return self._send(200, {"time": now.strftime("%Y-%m-%dT%H:00"),
                                        "outdoor_c": t, "source": "Open-Meteo", "location": "Halifax, NS"})
            if u.path == "/api/v1/weather/forecast":
                hrs = int(one("hours", "24"))
                now = now_local()
                s = weather_series("forecast", None, None)
                items = []
                base = now.replace(minute=0, second=0, microsecond=0)
                for i in range(hrs):
                    t = base + timedelta(hours=i)
                    k = t.strftime("%Y-%m-%dT%H")
                    if k in s:
                        items.append({"time": t.strftime("%Y-%m-%dT%H:00"), "outdoor_c": s[k]})
                return self._send(200, {"source": "Open-Meteo", "hours": items})
            if u.path == "/api/v1/weather/history":
                days = int(one("days", "30"))
                end = now_local().date() - timedelta(days=1)
                start = end - timedelta(days=days - 1)
                s = weather_series("archive", start.isoformat(), end.isoformat())
                items = [{"time": k + ":00", "outdoor_c": v} for k, v in sorted(s.items())]
                return self._send(200, {"source": "Open-Meteo Archive", "from": start.isoformat(),
                                        "to": end.isoformat(), "hours": items})
            if u.path == "/api/v1/price":
                plan = valid_plan()
                if plan is None:
                    return
                at = one("at")
                try:
                    dt = datetime.fromisoformat(at) if at else now_local()
                except Exception:
                    return self._send(400, {"error": "invalid 'at' '%s' - use YYYY-MM-DDTHH:MM" % at})
                cents, period = price_at(plan, dt)
                return self._send(200, {"plan": plan, "at": dt.strftime("%Y-%m-%dT%H:00"),
                                        "cents_per_kwh": cents, "period": period,
                                        "source": "Nova Scotia Power tariff (2026-05-01)"})
            if u.path == "/api/v1/timeline":
                d = valid_date()
                plan = valid_plan()
                if d is None or plan is None:
                    return
                sc = one("scenario", "routine")
                if sc not in SCENARIOS:
                    return self._send(400, {"error": "unknown scenario '%s' - valid: %s"
                                             % (sc, ", ".join(sorted(SCENARIOS)))})
                return self._send(200, build_timeline(d, plan, sc))
            if u.path == "/api/v1/observation":
                d = valid_date()
                plan = valid_plan()
                if d is None or plan is None:
                    return
                sc = one("scenario", "routine")
                if sc not in SCENARIOS:
                    return self._send(400, {"error": "unknown scenario '%s'" % sc})
                try:
                    hr = int(one("hour", str(now_local().hour)))
                    if not (0 <= hr <= 23):
                        raise ValueError
                except Exception:
                    return self._send(400, {"error": "hour must be an integer 0-23"})
                return self._send(200, build_observation(d, hr, plan, sc))
            if u.path == "/api/v1/trajectory":
                d = valid_date()
                plan = valid_plan()
                if d is None or plan is None:
                    return
                sc = one("scenario", "routine")
                if sc not in SCENARIOS:
                    return self._send(400, {"error": "unknown scenario '%s'" % sc})
                return self._send(200, build_trajectory(d, plan, sc))
            if u.path == "/api/v1/evaluation/year":
                plan = valid_plan()
                if plan is None:
                    return
                sc = one("scenario", "routine")
                if sc not in SCENARIOS:
                    return self._send(400, {"error": "unknown scenario '%s'" % sc})
                try:
                    yr = int(one("year", str(now_local().year - 1)))
                    if not (2000 <= yr <= now_local().year):
                        raise ValueError
                except Exception:
                    return self._send(400, {"error": "year must be a past/current year (archive weather)"})
                return self._send(200, build_year_evaluation(yr, plan, sc))
            if u.path == "/api/v1/decisions":
                return self._send(200, {"decisions": DECISION_LOG[-50:]})
            if u.path == "/api/v1/control":
                plan = valid_plan()
                if plan is None:
                    return
                return self._send(200, build_control(plan))
            if u.path == "/api/v1/model":
                if not ENERGY_MODEL.loaded:
                    return self._send(200, {"loaded": False,
                                            "note": "model.pkl not found - run train_model.py first"})
                info = {"loaded": True}
                info.update(ENERGY_MODEL.metrics or {})
                return self._send(200, info)
            if u.path == "/api/v1/predict":
                d = valid_date()
                plan = valid_plan()
                if d is None or plan is None:
                    return
                return self._send(200, build_predict(d, plan))
            return self._send(404, {"error": "not found", "path": u.path})
        except Exception as e:
            return self._send(500, {"error": str(e)})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        try:
            if u.path == "/api/v1/commands":
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    return self._send(400, {"error": "request body must be JSON"})
                code, obj = apply_commands(body)
                return self._send(code, obj)
            return self._send(404, {"error": "not found", "path": u.path})
        except Exception as e:
            return self._send(500, {"error": str(e)})

if __name__ == "__main__":
    port = int(os.environ.get("AI_HOUSE_PORT", "8137"))
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
