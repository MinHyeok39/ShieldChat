# ShieldChat

**AI 기반 사내 메신저 민감정보 유출 방지 시스템**

사내 메신저로 전송되는 메시지와 첨부 파일을 전송 직전에 검사해 계좌번호, 주민등록번호, API 키, 비밀번호 같은 민감정보를 찾아내고, 위험도에 따라 허용·경고·마스킹·차단을 결정하는 Hybrid DLP(Data Loss Prevention) 프로젝트입니다.

| 항목 | 내용 |
|---|---|
| 과정 | SK쉴더스 루키즈 모듈 프로젝트 1 |
| 기간 | 2026.07.13 – 2026.07.20 (최종 발표 7/20) |
| 팀 | 2조 · 8명 |
| 담당 | ML/DL/LLM 파트 — 1차 탐지 규칙 필터(Rule Filter) 설계·개선 |
| 최종 시연 앱 | [ShieldChat_SC](https://github.com/MinHyeok39/ShieldChat_SC) (Streamlit 메신저와 학습된 모델) |

<br>

## 배경

사내 메신저에서는 업무 중 개인정보, 금융정보, 인증정보가 실수로 외부에 전송될 수 있습니다. 키워드 기반 필터는 문맥을 구분하지 못해 오탐이 많고, 정규표현식만으로는 다양한 문장 구조를 모두 다룰 수 없습니다. 실제 서비스에는 탐지뿐 아니라 마스킹, 차단, 감사 로그, 사용자 피드백까지 필요합니다.

ShieldChat은 형태가 분명한 정보는 규칙으로 빠르게 잡고, 문맥이 필요한 정보는 ML/DL 모델과 LLM이 단계적으로 판단하는 계층형 구조로 이 문제를 다룹니다.

<br>

## 시스템 구성

```mermaid
flowchart LR
    U[Streamlit<br/>메신저 UI<br/>로그인 · 채팅<br/>파일 첨부] --> R[1단계<br/>Rule Filter<br/>정규식 탐지]
    R --> M[2단계<br/>ML/DL Token<br/>Classifier<br/>앙상블]
    M --> L[3단계<br/>LLM Context<br/>Review<br/>문맥 검토]
    L --> P[4단계<br/>Policy Engine<br/>위험도 판단]
    P --> A{조치}
    A --> A1[허용]
    A --> A2[경고]
    A --> A3[마스킹]
    A --> A4[차단]
    P -.-> G[감사 로그<br/>사용자 피드백]
```

| 단계 | 역할 |
|---|---|
| Rule Filter | 전화번호, 계좌번호, 주민등록번호, API 키처럼 형태가 분명한 값을 정규식으로 탐지하고 원문 위치(span)를 반환 |
| ML/DL Token Classifier | Kiwi 형태소 분석 결과를 토큰 단위 feature로 만들어 Token Classification 수행. OneVsRest + SGD(ML)와 TruncatedSVD + MLP(DL) 중 높은 확률 채택 |
| LLM Context Review | 규칙으로 확정된 경우는 LLM 호출 없이 처리하고, 모델이 높은 확신으로 안전하다고 본 메시지는 건너뛰며, 나머지는 문맥을 분석해 민감 토큰만 정밀 마스킹 |
| Policy Engine | 대표 라벨별 위험도에 따라 최종 조치를 결정하고 감사 로그를 남김 |

<br>

<!-- 시연 화면: docs/images/ 폴더에 캡처 3장을 넣은 뒤 이 주석을 풀어 주세요.
## 시연 화면

| 전송 전 경고와 선택 | 마스킹되어 전송된 메시지 | 첨부 파일 검사 |
|---|---|---|
| ![전송 전 경고](docs/images/warning.png) | ![마스킹 전송](docs/images/masked.png) | ![첨부 파일 검사](docs/images/attachment.png) |

<br>
-->

## 탐지 라벨 체계

KDPII Dataset Revised의 33개 라벨을 사내 메신저 환경에 맞게 8개 대표 라벨로 통합했습니다. 한 문장에서 여러 라벨이 나오면 피해 가능성이 큰 라벨을 최종 라벨로 선택합니다.

| 우선순위 | 대표 라벨 | 위험도 | 조치 | 예시 |
|:---:|---|:---:|---|---|
| 1 | `CREDENTIAL_SECRET` | 높음 | 차단 | 비밀번호, API 키, 접근 토큰, 개인키, 서버 계정 |
| 2 | `IDENTITY_NUMBER` | 높음 | 차단 | 주민등록번호, 외국인등록번호, 여권번호, 운전면허번호 |
| 3 | `FINANCIAL` | 높음 | 차단 | 계좌번호, 카드번호, 결제정보, 결제금액 |
| 4 | `CONTACT_ID` | 중간 | 강한 경고 | 전화번호, 이메일, 사용자 ID, SNS ID, IP 주소 |
| 5 | `LOCATION_ASSET` | 중간 | 강한 경고 | 주소, 장소, 차량번호 |
| 6 | `AFFILIATION` | 낮음 | 약한 경고 | 직책, 부서, 직장, 학력, 전공 |
| 7 | `PERSONAL_PROFILE` | 낮음 | 약한 경고 | 이름, 나이, 성별, 생년월일 |
| 8 | `NORMAL` | 안전 | 허용 | 민감정보가 없는 문장 |

<br>

## 결과

카테고리별 개별 threshold를 적용한 최종 평가 결과입니다. 유출을 놓치지 않는 것을 우선해 recall 중심으로 조정했습니다.

**이진 분류 (민감정보 포함 여부)**

| 지표 | 목표 | 결과 |
|---|:---:|:---:|
| Accuracy | 90% 이상 | 95.20% |
| Precision | 60% 이상 | 71.02% |
| Recall | 80% 이상 | 84.42% |
| F1-score | 70% 이상 | 77.14% |
| 정상 메시지 통과율 | 90% 이상 | 96.35% |

**다중 분류 (8개 대표 라벨, macro 평균)**

| 지표 | 목표 | 결과 |
|---|:---:|:---:|
| Subset Accuracy | 90% 이상 | 94.05% |
| Precision | 50% 이상 | 77% |
| Recall | 60% 이상 | 74% |
| F1-score | 40% 이상 | 74% |

전체 라벨에 단일 threshold(0.85)를 적용했을 때는 정상 메시지 통과율이 99.7%였지만 recall이 30.64%에 그쳤습니다. 위험도에 따라 라벨별 threshold를 따로 두는 방식으로 바꿔 recall을 84.42%까지 끌어올렸습니다.

위 수치는 팀 전체 파이프라인의 최종 평가 결과입니다. 전처리 코드(`data/config.py`)는 문장 단위 데이터를 학습 8 : 평가 2로 계층 분할(stratify)합니다.

<br>

## 담당 역할: Rule Filter 재설계

`models/config_1.py`, `models/rule_filter_2.py`

초기 규칙 필터는 전화번호, 이메일, 카드번호 등 일부 정형정보만 정규식으로 찾고, 탐지된 값은 종류와 관계없이 모두 높은 위험도로 처리했습니다. 기밀, 계약서 같은 단어만 있어도 민감정보로 판단해 오탐이 많았고, 데이터셋의 세부 엔티티와 대표 라벨을 연결하는 구조도 없었습니다. 최종 데이터셋(원문 23,849문장, 35개 엔티티 타입)에 맞춰 설정과 필터를 다시 설계했습니다.

**라벨·위험도 체계**
- 대표 라벨을 8개로 정리하고(`IDENTITY_NUMBER` 추가) 라벨마다 위험도와 우선순위를 정의
- 35개 엔티티 타입을 8개 대표 라벨에 연결하는 `ENTITY_TYPE_TO_LABEL`을 추가해 정규식·ML·LLM이 서로 다른 세부 타입을 반환해도 같은 기준으로 합칠 수 있게 함

**정규식 규칙**
- 규칙마다 패턴, 대표 라벨, 표시 이름, `value_group`을 함께 저장하는 `_rule()` 구조 도입
- 사용자 ID, IP 주소, 결제정보, 생년월일, 차량번호, 여권·운전면허번호, 접근 토큰, 개인키, 서버 계정까지 탐지 범위 확장
- 계좌번호, 비밀번호, 결제금액처럼 형태만으로 판단하기 어려운 값은 주변 문맥을 함께 검사하고, `value_group`으로 실제 민감값의 위치만 반환
- 단순 키워드 규칙 제거: "API_KEY 변수명을 수정했습니다"처럼 값 없이 명칭만 언급한 문장(hard negative 245건)의 오탐 방지

**탐지 결과 정리**
- 같은 위치를 여러 규칙이 잡으면 대표 라벨 우선순위 → 더 긴 문자열 → 문장 앞쪽 순으로 하나만 남김
- 발견된 라벨을 우선순위대로 정리해 다중 라벨과 최종 라벨을 함께 반환
- 마스킹은 필터에서 분리해, 규칙·ML·LLM 결과를 모두 합치는 파이프라인과 UI에서 처리하도록 역할을 나눔

**실행해 보기**

규칙 필터는 표준 라이브러리와 `python-dotenv`만 있으면 따로 돌려 볼 수 있습니다.

```bash
git clone https://github.com/MinHyeok39/ShieldChat.git
cd ShieldChat/models
pip install python-dotenv
python -c "from rule_filter_2 import RuleFilter; print(RuleFilter().scan('김과장님 계좌번호는 110-12345-678901이고 연락처는 010-1234-5678입니다.'))"
```

출력 요약:

```text
label        : FINANCIAL                                  # 최종 대표 라벨
multi_labels : FINANCIAL, CONTACT_ID, AFFILIATION         # 우선순위 순
level        : high
detections   : 직책 '과장' [1:3] · 계좌번호 '110-12345-678901' [11:27] · 전화번호 '010-1234-5678' [35:48]
```

<br>

## 저장소 구조

```text
ShieldChat/
├── models/                     # 탐지 엔진 모듈 (팀 공통 골격)
│   ├── config_1.py             # 라벨·위험도·정규식 규칙 설정 (담당)
│   ├── rule_filter_2.py        # 1단계 규칙 필터 (담당)
│   ├── llm_censor_3.py         # LLM 문맥 검토
│   ├── ml_classifier_4.py      # ML 분류기
│   ├── dl_classifier_5.py      # DL 분류기
│   └── pipeline_6.py           # 단계 통합
├── data/                       # 데이터 전처리 (데이터 파트)
│   ├── dataset_builder.py
│   ├── dataset_preprocessing.py
│   ├── feature_engineering.py
│   ├── vectorization.py
│   └── preprocess.py
└── .streamlit/config.toml
```

최종 통합 Streamlit 메신저 앱은 [ShieldChat_SC](https://github.com/MinHyeok39/ShieldChat_SC) 저장소에 있습니다.

<br>

## 기술 스택

| 구분 | 사용 기술 |
|---|---|
| 언어 | Python |
| 데이터 | KDPII Dataset Revised, Kiwi 형태소 분석기, pandas |
| ML/DL | scikit-learn (OneVsRest + SGDClassifier, TruncatedSVD + MLPClassifier, DictVectorizer) |
| LLM | OpenAI API |
| UI | Streamlit |
| 협업 | GitHub, Google Drive |

<br>

## 팀 구성

| 파트 | 역할 | 담당 |
|---|---|---|
| Frontend | Streamlit 메신저 UI, 로그인·알림·피드백 화면 | 김\*\*, 안\*\* |
| Data | 데이터 수집·라벨 정리·전처리, Feature Engineering | 김\*\*, 김\*\* |
| ML/DL/LLM | Rule Filter, Token Classifier, LLM Context Review, Policy Engine | 신\*\*, **김민혁**, 송\*\*, 정\*\* |

<br>

## 참고

- OpenAI API 키는 `.env`의 `OPENAI_API_KEY`로 주입하며 저장소에 포함하지 않습니다.
- 데이터셋의 테스트용 값(가상 계좌번호, `FakePass!` 형식 비밀번호 등)은 모두 합성 데이터입니다.
