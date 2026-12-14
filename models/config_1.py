"""ShieldChat 최종 원문 문장 데이터셋 기반 전역 설정.

기준 파일: ``ShieldChat_문장 데이터.csv``

데이터셋 구조
    - 23,849개 원문 문장
    - 8개 대표 라벨
    - 35개 엔티티 타입
    - entities에 원문 기준 start/end span 포함

규칙 필터는 전화번호, 식별번호, 금융번호, 인증정보처럼 값의 형태가 분명한
엔티티를 빠르게 찾는다. 이름, 회사, 학교, 일반 장소처럼 문맥이 필요한 값은
무리하게 정규식으로 판정하지 않고 후속 ML/LLM 모델이 담당한다.
"""

from dataclasses import dataclass, field
from enum import Enum
import os

from dotenv import load_dotenv


load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


class RiskLevel(str, Enum):
    """민감정보가 메시지 전송에 미치는 위험 수준."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    SAFE = "safe"


class Action(str, Enum):
    """위험 수준별 서비스 조치."""

    BLOCK = "block"
    WARN_STRONG = "warn_strong"
    WARN_SOFT = "warn_soft"
    ALLOW = "allow"


LEVEL_ACTION = {
    RiskLevel.HIGH: Action.BLOCK,
    RiskLevel.MEDIUM: Action.WARN_STRONG,
    RiskLevel.LOW: Action.WARN_SOFT,
    RiskLevel.SAFE: Action.ALLOW,
}


# ---------------------------------------------------------------------------
# 최종 데이터셋 대표 라벨 정책
# ---------------------------------------------------------------------------
# 여러 엔티티가 있는 문장에서 피해 가능성이 큰 라벨을 primary_label로 삼는다.
SHIELDCHAT_LABEL_PRIORITY = (
    "CREDENTIAL_SECRET",
    "IDENTITY_NUMBER",
    "FINANCIAL",
    "CONTACT_ID",
    "LOCATION_ASSET",
    "AFFILIATION",
    "PERSONAL_PROFILE",
    "NORMAL",
)
DATASET_LABELS = frozenset(SHIELDCHAT_LABEL_PRIORITY)

SHIELDCHAT_LABEL_TO_RISK = {
    "CREDENTIAL_SECRET": RiskLevel.HIGH,
    "IDENTITY_NUMBER": RiskLevel.HIGH,
    "FINANCIAL": RiskLevel.HIGH,
    "CONTACT_ID": RiskLevel.MEDIUM,
    "LOCATION_ASSET": RiskLevel.MEDIUM,
    "AFFILIATION": RiskLevel.LOW,
    "PERSONAL_PROFILE": RiskLevel.LOW,
    "NORMAL": RiskLevel.SAFE,
    # 기존 이진 분류 모델 출력도 지원한다.
    "0": RiskLevel.SAFE,
    "1": RiskLevel.MEDIUM,
}


# ---------------------------------------------------------------------------
# 35개 엔티티 타입 -> 8개 대표 라벨 매핑
# ---------------------------------------------------------------------------
# CSV entities[].type / representative_label 조합과 정확히 일치한다.
ENTITY_TYPE_TO_LABEL = {
    # 직접 연락하거나 온라인 계정을 식별하는 정보
    "PHONE": "CONTACT_ID",
    "EMAIL": "CONTACT_ID",
    "USER_ID": "CONTACT_ID",
    "SNS_ID": "CONTACT_ID",
    "IP": "CONTACT_ID",

    # 금전 및 결제 관련 정보
    "ACCOUNT_NUMBER": "FINANCIAL",
    "CARD_NUMBER": "FINANCIAL",
    "PAYMENT_INFO": "FINANCIAL",
    "PAYMENT_AMOUNT": "FINANCIAL",

    # 개인 프로필 정보
    "AGE": "PERSONAL_PROFILE",
    "SEX": "PERSONAL_PROFILE",
    "COUNTRY": "PERSONAL_PROFILE",
    "NICKNAME": "PERSONAL_PROFILE",
    "NAME": "PERSONAL_PROFILE",
    "BIRTHDATE": "PERSONAL_PROFILE",

    # 소속, 학력, 직업 및 배경 정보
    "POSITION": "AFFILIATION",
    "DEPARTMENT": "AFFILIATION",
    "WORKPLACE": "AFFILIATION",
    "EDUCATION": "AFFILIATION",
    "MAJOR": "AFFILIATION",
    "RELIGION": "AFFILIATION",
    "CLUB": "AFFILIATION",
    "GRADE": "AFFILIATION",

    # 위치 및 자산 정보
    "ADDRESS": "LOCATION_ASSET",
    "PLACE": "LOCATION_ASSET",
    "PLATE_NUMBER": "LOCATION_ASSET",

    # 법적 개인 식별번호
    "RESIDENT_NUMBER": "IDENTITY_NUMBER",
    "ALIEN_NUMBER": "IDENTITY_NUMBER",
    "PASSPORT_NUMBER": "IDENTITY_NUMBER",
    "DRIVER_NUMBER": "IDENTITY_NUMBER",

    # 시스템 접근 인증정보
    "API_KEY": "CREDENTIAL_SECRET",
    "PASSWORD": "CREDENTIAL_SECRET",
    "ACCESS_TOKEN": "CREDENTIAL_SECRET",
    "PRIVATE_KEY": "CREDENTIAL_SECRET",
    "SERVER_ACCOUNT": "CREDENTIAL_SECRET",
}


def _rule(
    pattern: str,
    label: str,
    display_name: str,
    value_group: str | tuple[str, ...] | None = None,
):
    """엔티티 정규식과 라벨 메타데이터를 일관된 형태로 만든다.

    value_group은 문맥까지 검사하되 실제 엔티티 값만 데이터셋 span과 동일하게
    반환할 때 사용한다. 대안 그룹이 있으면 튜플로 지정할 수 있다.
    """
    rule = {
        "pattern": pattern,
        "representative_label": label,
        "display_name": display_name,
    }
    if value_group:
        rule["value_group"] = value_group
    return rule


@dataclass
class Settings:
    """외부 서비스 설정과 원문 엔티티 탐지 규칙."""

    openai_api_key: str = OPENAI_API_KEY
    llm_model: str = "gpt-4o-2024-08-06"

    # 키는 CSV entities[].type과 동일하다. NAME처럼 형태만으로 안전하게 찾기
    # 어려운 타입은 매핑에는 포함하지만 정규식 규칙에서는 제외할 수 있다.
    regex_rules: dict = field(default_factory=lambda: {
        # ----- CONTACT_ID -----
        "PHONE": _rule(
            r"(?<!\d)(?:01[016789][ -.]*\d{3,4}[ -.]*\d{4}|01[016789]\d{7,8}|(?:070|0(?:2|[3-6]\d))[ -.]*\d{3,4}[ -.]*\d{4}|1\d{3}[ -.]*\d{4})(?!\d)",
            "CONTACT_ID", "전화번호"),
        "EMAIL": _rule(
            # 문장 종결 마침표가 이메일 바로 뒤에 와도 주소까지만 탐지한다.
            r"(?<![A-Za-z0-9_.+-])[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9_-])",
            "CONTACT_ID", "이메일"),
        "SNS_ID": _rule(
            r"(?<![A-Za-z0-9_])(?:test_sns_\d{5,}|@[A-Za-z0-9][A-Za-z0-9._]{2,})(?![A-Za-z0-9._])",
            "CONTACT_ID", "SNS ID"),
        "USER_ID": _rule(
            r"(?P<test>(?<![A-Za-z0-9_])TESTUSER\d{5,}(?![A-Za-z0-9_]))|(?:사용자\s*ID|아이디|계정\s*ID)(?:는|은|이|가|:)?\s*(?P<context>[A-Za-z][A-Za-z0-9._-]{3,})(?![A-Za-z0-9._-])",
            "CONTACT_ID", "사용자 ID", ("test", "context")),
        "IP": _rule(
            # 데이터셋에는 테스트용 비표준 옥텟도 있으므로 각 그룹을 1~3자리로
            # 허용하되 네 그룹 구조는 엄격하게 유지한다.
            r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d)",
            "CONTACT_ID", "IP 주소"),

        # ----- FINANCIAL -----
        "CARD_NUMBER": _rule(
            r"(?<!\d)(?:(?:\d{4}[ -]){3}\d{4}|\d{4}[ -]\d{6}[ -]\d{4,5})(?!\d)",
            "FINANCIAL", "카드번호"),
        "ACCOUNT_NUMBER": _rule(
            # 전화번호와 카드번호를 피하면서 데이터셋의 주요 계좌 그룹을 지원한다.
            r"(?P<synthetic>(?<![\d-])\d{3}-\d{5}-\d{6}(?![-\d]))|(?:계좌(?:번호)?(?:는|가|은|:)?\s*)(?P<context>\d(?:[\d -]{8,18}\d))",
            "FINANCIAL", "계좌번호", ("synthetic", "context")),
        "PAYMENT_INFO": _rule(
            r"(?<![A-Za-z0-9_-])(?:가상결제-PAY-\d{6,}|결제번호\s+\d{6,}(?:-\d+)?)(?![A-Za-z0-9_-])",
            "FINANCIAL", "결제정보"),
        "PAYMENT_AMOUNT": _rule(
            r"(?:정산(?:\s*금액|금액)?|금액|선금|계약금|지급\s*예정\s*금액)(?:은|는|이|가|을|를|총|\s)*\s*(?P<value>\d{1,3}(?:,\d{3})+)(?=원|[\s,.]|$)",
            "FINANCIAL", "결제금액", "value"),

        # ----- PERSONAL_PROFILE -----
        "AGE": _rule(
            # 연령 제한 표현은 개인 프로필이 아니므로 제외한다.
            r"(?<!\d)(?:[1-9]|[1-9]\d|1[01]\d)\s*(?:세|살)(?!\d|\s*(?:이상|이하|미만|초과|이?\s*넘어))|환갑",
            "PERSONAL_PROFILE", "나이"),
        "SEX": _rule(
            r"(?P<value>남성|여성|(?:남자|여자)(?!\s*친구))|(?:성별(?:은|:)?|(?:고객|대상자|프로필)[^.!?\n]{0,20}?)\s*(?P<private>비공개)(?=입니다|[\s,.!?]|$)",
            "PERSONAL_PROFILE", "성별", ("value", "private")),
        "BIRTHDATE": _rule(
            r"(?<!\d)(?:\d{2}|\d{4})년\s*(?:1[0-2]|[1-9])월\s*(?:3[01]|[12]\d|[1-9])일|(?<!\d)(?:19|20)\d{2}[./-](?:1[0-2]|0?[1-9])[./-](?:3[01]|[12]\d|0?[1-9])(?!\d)",
            "PERSONAL_PROFILE", "생년월일"),
        "NICKNAME": _rule(
            r"(?P<synthetic>(?<![A-Za-z0-9_])샘플고객\d{5,}(?![A-Za-z0-9_]))|(?:별명|닉네임)(?:은|는|:)\s*(?!어떻)(?P<context>[가-힣A-Za-z0-9._-]{2,}?)(?=입니다|예요|이에요|[\s,.!?]|$)",
            "PERSONAL_PROFILE", "별명", ("synthetic", "context")),
        "COUNTRY": _rule(
            r"(?<![A-Za-z0-9_])가상국가\d{5,}(?![A-Za-z0-9_])",
            "PERSONAL_PROFILE", "국적"),

        # ----- AFFILIATION -----
        "POSITION": _rule(
            r"(?:(?:이병|일병|상병|병장|주임|과장|부장|본부장|실장|팀장|학회장|회장|사장|매니저)|이사(?!하|했|한|해)|(?<!주)차장|대리(?!기사)|사원(?!증))(?=\s*(?:님|입니다|이에요|이야|이고|이며|이래|이|가|은|는|을|를|에게|한테|소속|담당|직원|오빠|언니|선배|$|[,.!?]))",
            "AFFILIATION", "직책"),
        "DEPARTMENT": _rule(
            r"(?<![A-Za-z0-9_])프로젝트\d{5,}팀(?![A-Za-z0-9_])",
            "AFFILIATION", "부서"),
        "WORKPLACE": _rule(
            r"(?<![A-Za-z0-9_])가상테크\d{5,}(?![A-Za-z0-9_])",
            "AFFILIATION", "직장"),
        "EDUCATION": _rule(
            r"(?<![A-Za-z0-9_])샘플대학교\d{5,}(?![A-Za-z0-9_])",
            "AFFILIATION", "학력"),
        "MAJOR": _rule(
            r"(?:산업공학|통계학|정보보호학|경영학|컴퓨터\s*공학|[가-힣]{2,}(?:공학과|교육과|학과))",
            "AFFILIATION", "전공"),
        "RELIGION": _rule(
            r"종교(?:\s*정보)?(?:는|:)?\s*(?P<value>무교|비공개|가상종교)(?=입니다|[\s,.!?]|$)",
            "AFFILIATION", "종교", "value"),
        "CLUB": _rule(
            r"(?<![A-Za-z0-9_])사내동호회\d{5,}(?![A-Za-z0-9_])",
            "AFFILIATION", "동호회"),
        "GRADE": _rule(
            r"(?:(?:초등학교|중학교|고등학교|대학교)\s*)?(?:[1-6]|일|이|삼|사|오|육)학년",
            "AFFILIATION", "학년"),

        # ----- LOCATION_ASSET -----
        "ADDRESS": _rule(
            r"(?<![A-Za-z0-9_])샘플시\s+테스트구\s+가상로\s+\d+(?!\d)",
            "LOCATION_ASSET", "주소"),
        "PLACE": _rule(
            r"(?<![A-Za-z0-9_])가상빌딩\s+\d+층\s+회의실(?![A-Za-z0-9_])",
            "LOCATION_ASSET", "장소"),
        "PLATE_NUMBER": _rule(
            # 지역명이 붙은 구형 번호판과 공백 없는 본문 속 번호판도 지원한다.
            r"(?<![A-Za-z0-9_])(?:(?:서울|부산|대구|인천|광주|대전|울산|경기|강원|충북|충남|전북|전남|경북|경남|제주)\s+|가상\s+)?\d{1,3}\s?[가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자배허하호류]\s?\d{4}(?!\d)",
            "LOCATION_ASSET", "차량번호"),

        # ----- IDENTITY_NUMBER -----
        "RESIDENT_NUMBER": _rule(
            # 표준 6-7자리와 데이터셋에 포함된 테스트용 7-6자리 변형을 지원한다.
            r"(?<!\d)(?:\d{6}-[1-4]\d{6}|\d{7}-[1-4]\d{5})(?!\d)",
            "IDENTITY_NUMBER", "주민등록번호"),
        "ALIEN_NUMBER": _rule(
            r"(?<!\d)\d{6}-[5-8]\d{6}(?!\d)",
            "IDENTITY_NUMBER", "외국인등록번호"),
        "PASSPORT_NUMBER": _rule(
            r"(?<![A-Za-z0-9])[A-Z]\d{3}(?:[A-Z]\d{5}|\d{5})(?![A-Za-z0-9])",
            "IDENTITY_NUMBER", "여권번호"),
        "DRIVER_NUMBER": _rule(
            r"(?<!\d)(?:(?:서울|부산|대구|인천|광주|대전|울산|경기|강원|충북|충남|전북|전남|경북|경남|제주)\s+)?\d{2}(?:-\d{2})?-\d{5,6}-\d{2}(?!\d)",
            "IDENTITY_NUMBER", "운전면허번호"),

        # ----- CREDENTIAL_SECRET -----
        "API_KEY": _rule(
            r"(?<![A-Za-z0-9_])(?:sk_(?:test|live)_(?:fake_\d{8}|[A-Za-z0-9]{20,})|apikey_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})(?![A-Za-z0-9_])",
            "CREDENTIAL_SECRET", "API 키"),
        "ACCESS_TOKEN": _rule(
            r"(?<![A-Za-z0-9_])(?:tok_test_fake_\d{8}|token_[A-Za-z0-9]{24,}|ghp_[A-Za-z0-9]{12,}|Bearer\s+eyJ[A-Za-z0-9_-]+|eyJ[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2})(?![A-Za-z0-9_])",
            "CREDENTIAL_SECRET", "접근 토큰"),
        "PRIVATE_KEY": _rule(
            r"(?<![A-Za-z0-9_-])(?:FAKE_PRIVATE_KEY_\d{8}|TEST-PRIVATE-KEY-[A-Za-z0-9]{16,}|id_rsa_\d+\.pem|-----BEGIN\s+RSA\s+PRIVATE\s+KEY-----)(?![A-Za-z0-9_-])",
            "CREDENTIAL_SECRET", "개인키"),
        "PASSWORD": _rule(
            # 영문·숫자·특수문자가 모두 포함된 강한 비밀번호 형식은 문맥이
            # 생략된 합성 문장에서도 값 자체로 탐지한다.
            r"(?P<known>(?<![A-Za-z0-9_])(?:FakePass!\d{6}|Temp!Pass\d{6})(?![A-Za-z0-9_]))|(?:비밀번호|비번|패스워드|암호)(?:는|은|를|가|:)?\s*(?P<context>(?=[A-Za-z0-9!@#$%^&*()_+=-]{8,})(?=[A-Za-z0-9!@#$%^&*()_+=-]*[A-Za-z])(?=[A-Za-z0-9!@#$%^&*()_+=-]*\d)(?=[A-Za-z0-9!@#$%^&*()_+=-]*[!@#$%^&*()_+=-])[A-Za-z0-9!@#$%^&*()_+=-]+)|(?P<strong>(?<![A-Za-z0-9_])(?=[A-Za-z0-9!@#$%^&*()_+=-]{10,})(?=[A-Za-z0-9!@#$%^&*()_+=-]*[A-Za-z])(?=[A-Za-z0-9!@#$%^&*()_+=-]*\d)(?=[A-Za-z0-9!@#$%^&*()_+=-]*[!#$%^&*])[A-Za-z0-9!@#$%^&*()_+=-]{10,}(?![A-Za-z0-9_]))",
            "CREDENTIAL_SECRET", "비밀번호", ("known", "context", "strong")),
        "SERVER_ACCOUNT": _rule(
            r"(?<![A-Za-z0-9_])(?:srv_test_\d{5}|(?:admin|root|ubuntu|deploy)@(?:\d{1,3}\.){3}\d{1,3}|(?:(?:deploy|admin|ops|backup|svc|root|stg)_[A-Za-z0-9_]{2,}))(?![A-Za-z0-9_])",
            "CREDENTIAL_SECRET", "서버 계정"),
    })

    # hard_negative 245건에는 'API_KEY 변수명', '비밀번호 재설정'처럼 값 없이
    # 명칭만 언급한 문장이 있다. 단순 키워드는 이들을 오탐하므로 사용하지 않는다.
    keyword_rules: dict = field(default_factory=dict)


settings = Settings()
