ShieldChat 전처리 코드
=====================

실행
----
python preprocess.py

입력
----
Shieldchat_dataset_v3.json

출력
----
ShieldChat_sentence_data.csv

preprocessed/
- ShieldChat_token_train.csv
- ShieldChat_token_test.csv
- X_train.npz
- X_test.npz
- y_train.npy
- y_test.npy
- dict_vectorizer.pkl
- label_encoder.pkl

파일 구성
---------
preprocess.py
  전체 전처리를 한 번에 실행하는 메인 파일

config.py
  경로, 라벨, Feature, Train/Test 분할 설정

dataset_builder.py
  원본 JSON 검증 및 문장 단위 CSV 생성

dataset_preprocessing.py
  문장 데이터 로드, 엔티티 필터링, Train/Test 분할

feature_engineering.py
  Kiwi 형태소 분석, 토큰 라벨링, 문맥 및 형태 Feature 생성

vectorization.py
  DictVectorizer와 LabelEncoder 적용

storage.py
  전처리 산출물 저장
