"""따릉이 대여량 예측 CLI 응용 SW (bike_model.py가 만든 모델을 불러와 사용)"""
from datetime import date, datetime

import joblib
import pandas as pd

bundle = joblib.load("bike_model.joblib")
MODEL = bundle["model"]
FEATURES = bundle["features"]
DEFAULTS = bundle["defaults"]


def season_of(month):
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    if month in (9, 10, 11):
        return "Autumn"
    return "Winter"


def ask_float(prompt, default):
    """숫자 입력. 엔터만 치면 기본값 사용."""
    while True:
        s = input(f"{prompt} (엔터=기본값 {default:.1f}): ").strip()
        if s == "":
            return default
        try:
            return float(s)
        except ValueError:
            print("  숫자로 입력해주세요.")


def ask_date():
    while True:
        s = input("날짜 YYYY-MM-DD (엔터=오늘): ").strip()
        if s == "":
            return date.today()
        try:
            return datetime.strptime(s, "%Y-%m-%d").date()
        except ValueError:
            print("  형식이 틀렸어요. 예: 2026-12-04")


def ask_hour():
    while True:
        s = input("시간대 0~23: ").strip()
        if s.isdigit() and 0 <= int(s) <= 23:
            return int(s)
        print("  0~23 사이 정수를 입력해주세요.")


def ask_conditions():
    """날씨/날짜 조건을 입력받는다."""
    print("\n[날씨 조건 입력] 모르면 엔터를 누르면 평균값이 쓰여요.")
    d = ask_date()
    cond = {
        "date": d,
        "temp": ask_float("기온(°C)", DEFAULTS["temp"]),
        "humidity": ask_float("습도(%)", DEFAULTS["humidity"]),
        "wind": ask_float("풍속(m/s)", DEFAULTS["wind"]),
        "visibility": ask_float("가시거리(10m 단위)", DEFAULTS["visibility"]),
        "rain": ask_float("강수량(mm)", DEFAULTS["rain"]),
        "snow": ask_float("적설량(cm)", DEFAULTS["snow"]),
        "holiday": 1 if input("공휴일인가요? (y/n, 엔터=n): ").strip().lower() == "y" else 0,
    }
    return cond


def build_row(cond, hour):
    d = cond["date"]
    row = {
        "hour": hour,
        "temp": cond["temp"],
        "humidity": cond["humidity"],
        "wind": cond["wind"],
        "visibility": cond["visibility"],
        "solar": DEFAULTS["solar_by_hour"][hour],  # 시간대별 평균 일사량
        "rain": cond["rain"],
        "snow": cond["snow"],
        "holiday": cond["holiday"],
        "month": d.month,
        "weekday": d.weekday(),
        "is_weekend": int(d.weekday() >= 5),
        "season": season_of(d.month),
    }
    return pd.DataFrame([row])[FEATURES]


def predict_count(cond, hour):
    pred = MODEL.predict(build_row(cond, hour))[0]
    return max(0, round(pred))


# ===== 기능 1: 대여량 예측 =====
def feature_predict():
    cond = ask_conditions()
    hour = ask_hour()
    count = predict_count(cond, hour)
    print(f"\n▶ {cond['date']} {hour}시 예상 대여량: 약 {count}대")

# ===== 기능 2: 혼잡도 등급 안내 =====
QUANTILES = bundle["quantiles"]


def congestion_level(count):
    """학습 데이터 대여량 분위수(25/75/90%) 기준 등급"""
    if count < QUANTILES["q25"]:
        return "🟢 여유"
    if count < QUANTILES["q75"]:
        return "🟡 보통"
    if count < QUANTILES["q90"]:
        return "🟠 혼잡"
    return "🔴 매우 혼잡"


def feature_congestion():
    cond = ask_conditions()
    hour = ask_hour()
    count = predict_count(cond, hour)
    print(f"\n▶ {cond['date']} {hour}시 예상 대여량: 약 {count}대")
    print(f"▶ 혼잡도 등급: {congestion_level(count)}")
    print(f"  (기준: 여유 <{QUANTILES['q25']:.0f} / 보통 <{QUANTILES['q75']:.0f}"
          f" / 혼잡 <{QUANTILES['q90']:.0f} / 그 이상 매우 혼잡)")
# ===== 기능 3: 하루 시간대별 추천 =====
def feature_recommend():
    cond = ask_conditions()
    results = [(h, predict_count(cond, h)) for h in range(24)]

    print(f"\n[{cond['date']} 시간대별 예상 대여량]")
    for h, c in results:
        bar = "█" * int(c / 100)
        print(f"{h:2d}시 | {c:5d}대 {congestion_level(c)} {bar}")

    quiet = sorted(results, key=lambda x: x[1])[:3]
    busy = max(results, key=lambda x: x[1])
    print("\n▶ 가장 한산한 시간 TOP3 (여유롭게 타기 좋아요)")
    for rank, (h, c) in enumerate(quiet, 1):
        print(f"  {rank}위: {h}시 (약 {c}대)")
    print(f"▶ 가장 붐비는 시간: {busy[0]}시 (약 {busy[1]}대)")    
def main():
    print("=== 서울 따릉이 대여량 예측 서비스 ===")
    while True:
        print("\n1. 대여량 예측")
        print("2. 혼잡도 등급 안내")
        print("3. 하루 시간대별 추천")
        print("0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "1":
            feature_predict()
        elif choice == "2":
            feature_congestion()
        elif choice == "3":
            feature_recommend()
        elif choice == "0":
            print("이용해주셔서 감사합니다!")
            break
        else:
            print("올바른 메뉴를 선택해주세요.")

if __name__ == "__main__":
    main()
