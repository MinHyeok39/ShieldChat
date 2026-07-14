"""전역 설정: 위험 등급, 임계값, 규칙 정의"""
from enum import Enum
from dataclasses import dataclass, field

# --- .env 로드 ---
from dotenv import load_dotenv
import os

load_dotenv()  # 프로젝트 루트의 .env 파일을 읽어 환경변수로 등록

# 사용할 API Key 가져오기 (.env 안의 OPENAI_API_KEY 값을 읽음)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


class RiskLevel(str, Enum):
    HIGH = "high"      # 무조건 차단
    MEDIUM = "medium"  # 중간 경고
    LOW = "low"        # 낮은 경고
    SAFE = "safe"      # 통과


class Action(str, Enum):
    BLOCK = "block"           # 전송 차단
    WARN_STRONG = "warn_strong"
    WARN_SOFT = "warn_soft"
    ALLOW = "allow"


# 등급 -> 조치 매핑
LEVEL_ACTION = {
    RiskLevel.HIGH: Action.BLOCK,
    RiskLevel.MEDIUM: Action.WARN_STRONG,
    RiskLevel.LOW: Action.WARN_SOFT,
    RiskLevel.SAFE: Action.ALLOW,
}

# ShieldChat 대표라벨 -> 위험등급 (label_priority 순서 반영)
SHIELDCHAT_LABEL_TO_RISK = {
    "CREDENTIAL_SECRET": RiskLevel.HIGH,   # 인증정보 = 최우선 차단
    "FINANCIAL":         RiskLevel.HIGH,   # 계좌/카드 = 차단
    "CONTACT_ID":        RiskLevel.MEDIUM, # 연락처/ID = 강경고
    "LOCATION_ASSET":    RiskLevel.MEDIUM, # 주소/차량 = 강경고
    "AFFILIATION":       RiskLevel.LOW,    # 소속/직책 = 약경고
    "PERSONAL_PROFILE":  RiskLevel.LOW,    # 나이/성별 = 약경고
    "NORMAL":            RiskLevel.SAFE,
    # 이진 라벨도 함께 지원
    "0": RiskLevel.SAFE,
    "1": RiskLevel.MEDIUM,  # 이진일 땐 등급 세분이 없으니 보수적으로 MEDIUM
}

@dataclass
class Settings:
    # .env 에서 읽은 키를 기본값으로 사용
    openai_api_key: str = OPENAI_API_KEY
    llm_model: str = "gpt-4o-2024-08-06"  # structured output 지원 모델

    # 정형 민감정보 정규식 (한국 기준 예시)
    regex_rules: dict = field(default_factory=lambda: {
        "주민등록번호": r"\b\d{6}[-\s]?[1-4]\d{6}\b",
        "신용카드번호": r"\b(?:\d[ -]?){13,16}\b",
        "계좌번호": r"\b\d{2,6}-\d{2,6}-\d{2,7}\b",
        "이메일": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
        "전화번호": r"\b01[016789][-\s]?\d{3,4}[-\s]?\d{4}\b",
    })

    # 영업비밀/기밀 키워드 (등급별)
    keyword_rules: dict = field(default_factory=lambda: {
        RiskLevel.HIGH:   ["대외비", "기밀", "confidential", "영업비밀", "소스코드"],
        RiskLevel.MEDIUM: ["내부문서", "미공개", "실적", "계약서"],
        RiskLevel.LOW:    ["초안", "검토중", "draft"],
    })


settings = Settings()
