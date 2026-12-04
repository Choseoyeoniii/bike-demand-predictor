"""따릉이 대여량 예측 모델 생성 코드
데이터 출처: UCI Machine Learning Repository - Seoul Bike Sharing Demand
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "data/SeoulBikeData.csv"
MODEL_PATH = "bike_model.joblib"

# 원본 컬럼명에 특수문자가 있어서, 위치 기준으로 짧은 이름으로 바꾼다.
COLUMNS = ["date", "count", "hour", "temp", "humidity", "wind", "visibility",
           "dew", "solar", "rain", "snow", "season", "holiday", "functioning"]
FEATURES = ["hour", "temp", "humidity", "wind", "visibility", "solar", "rain",
            "snow", "holiday", "month", "weekday", "is_weekend", "season"]


def load_data():
    """CSV를 읽고 전처리한다."""
    df = pd.read_csv(DATA_PATH, encoding="latin1")
    assert df.shape[1] == 14, "컬럼 개수가 14개가 아닙니다. 데이터 파일을 확인하세요."
    df.columns = COLUMNS

    # 1) 운영하지 않은 날(대여량 0)은 제거
    df = df[df["functioning"] == "Yes"].copy()

    # 2) 날짜에서 월/요일/주말 여부 추출
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)

    # 3) 공휴일 여부를 0/1로 변환
    df["holiday"] = (df["holiday"] == "Holiday").astype(int)

    # 4) 기온과 상관이 매우 높은 이슬점(dew)은 사용하지 않음 (다중공선성)
    return df


def make_pipe(regressor):
    """전처리(원-핫 인코딩) + 모델을 하나의 파이프라인으로 묶는다."""
    prep = ColumnTransformer(
        [("season", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["season"])],
        remainder="passthrough",
    )
    return Pipeline([("prep", prep), ("model", regressor)])


def main():
    df = load_data()
    print(f"데이터 크기: {df.shape}")
    X, y = df[FEATURES], df["count"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # ---------- 1단계: 여러 알고리즘 비교 (5-fold 교차검증) ----------
    models = {
        "선형 회귀": LinearRegression(),
        "결정 트리": DecisionTreeRegressor(random_state=42),
        "랜덤 포레스트": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "그래디언트 부스팅": GradientBoostingRegressor(random_state=42),
    }
    rows = []
    for name, reg in models.items():
        s = cross_validate(make_pipe(reg), X_train, y_train, cv=5,
                           scoring=("r2", "neg_root_mean_squared_error",
                                    "neg_mean_absolute_error"))
        rows.append({"모델": name,
                     "R2": s["test_r2"].mean(),
                     "RMSE": -s["test_neg_root_mean_squared_error"].mean(),
                     "MAE": -s["test_neg_mean_absolute_error"].mean()})
    result = pd.DataFrame(rows).round(3)
    print("\n=== 알고리즘 비교 (5-fold CV) ===")
    print(result.to_string(index=False))
    result.to_csv("model_comparison.csv", index=False, encoding="utf-8-sig")

    # ---------- 2단계: 상위 모델 하이퍼파라미터 튜닝 ----------
    grids = {
        "랜덤 포레스트": (
            RandomForestRegressor(random_state=42),
            {"model__n_estimators": [200, 400],
             "model__max_depth": [None, 20],
             "model__min_samples_leaf": [1, 3]}),
        "그래디언트 부스팅": (
            GradientBoostingRegressor(random_state=42),
            {"model__n_estimators": [300, 600],
             "model__max_depth": [3, 5],
             "model__learning_rate": [0.05, 0.1]}),
    }
    best_name, best_search = None, None
    for name, (reg, grid) in grids.items():
        print(f"\n{name} 튜닝 중... (1~3분 걸릴 수 있어요)")
        search = GridSearchCV(make_pipe(reg), grid, cv=3, scoring="r2", n_jobs=-1)
        search.fit(X_train, y_train)
        print(f"  최적 파라미터: {search.best_params_}")
        print(f"  CV R2: {search.best_score_:.3f}")
        if best_search is None or search.best_score_ > best_search.best_score_:
            best_name, best_search = name, search

    # ---------- 3단계: 테스트 데이터로 최종 평가 ----------
    best_model = best_search.best_estimator_
    pred = best_model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    print(f"\n=== 최종 모델: {best_name} ===")
    print(f"테스트 R2={r2:.3f}, RMSE={rmse:.1f}, MAE={mae:.1f}")
    print("목표(R2 >= 0.80) 달성!" if r2 >= 0.8 else "목표 미달: 전처리/파라미터를 다시 확인하세요.")

    # ---------- 4단계: 모델 + 앱에서 쓸 부가정보 저장 ----------
    bundle = {
        "model": best_model,
        "features": FEATURES,
        "quantiles": {  # 혼잡도 등급 기준 (기능 2에서 사용)
            "q25": float(y_train.quantile(0.25)),
            "q75": float(y_train.quantile(0.75)),
            "q90": float(y_train.quantile(0.90)),
        },
        "defaults": {  # 사용자가 입력을 생략했을 때 쓸 기본값 (학습 데이터 중앙값)
            "temp": float(df["temp"].median()),
            "humidity": float(df["humidity"].median()),
            "wind": float(df["wind"].median()),
            "visibility": float(df["visibility"].median()),
            "rain": 0.0,
            "snow": 0.0,
            "solar_by_hour": df.groupby("hour")["solar"].median().to_dict(),
        },
        "metrics": {"r2": r2, "rmse": rmse, "mae": mae, "name": best_name},
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n모델 저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    main()
    