# 서울 따릉이 대여량 예측 서비스
날씨와 시간 정보로 따릉이 대여량을 예측하는 CLI 프로그램

## 실행 방법
pip install -r requirements.txt
python bike_model.py   # 모델 생성 (bike_model.joblib)
python bike_app.py     # 응용 SW 실행

## 기능
1. 대여량 예측: 날짜, 시간, 날씨를 입력하면 예상 대여 대수를 출력
2. 혼잡도 등급 안내: 예측 대여량을 여유/보통/혼잡/매우 혼잡으로 판정
3. 하루 시간대별 추천: 0~23시 대여량을 예측해 한산한 시간 TOP3와 붐비는 시간을 안내

## 데이터 출처
UCI Machine Learning Repository - Seoul Bike Sharing Demand