"""OpenAI API를 이용한 LLM 기반 내용 검열 (Structured Outputs)"""
from typing import List
from pydantic import BaseModel, Field
from openai import OpenAI
from config_1 import settings, RiskLevel


# ---- LLM이 반환할 구조 정의 ----
class Finding(BaseModel):
    excerpt: str = Field(description="문제가 된 원문 일부")
    reason: str = Field(description="검열이 필요한 이유")
    level: RiskLevel = Field(description="위험 등급: high/medium/low/safe")


class CensorResult(BaseModel):
    overall_level: RiskLevel = Field(description="전체 콘텐츠의 최고 위험 등급")
    findings: List[Finding] = Field(description="발견된 문제 항목 목록")
    censored_markdown: str = Field(
        description="문제 구간을 마스킹/취소선 처리한 마크다운 전체 본문"
    )
    warning_message: str = Field(description="사용자에게 보여줄 경고 문구")


SYSTEM_PROMPT = """당신은 사내 정보보안 검열 엔진입니다.
입력된 텍스트나 문서에서 유출 시 문제가 될 수 있는 내용을 탐지하고 등급을 매깁니다.

등급 기준:
- high: 개인정보(주민번호·카드번호 등), 명백한 영업비밀/대외비, 인증정보 → 무조건 차단 대상
- medium: 내부 미공개 정보, 계약/재무 관련 민감 내용
- low: 경미하게 주의가 필요한 내부 정보
- safe: 문제 없음

'censored_markdown'에는 원문을 마크다운으로 유지하되, 문제 구간을:
- high: `[기밀정보 차단됨]` 으로 완전히 치환
- medium: ~~취소선~~ 과 함께 **[경고]** 표시
- low: *기울임* 과 함께 주의 표시
로 가공해서 반환하세요."""


class LLMCensor:
    def __init__(self):
        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY 가 비어 있습니다. 프로젝트 루트의 .env 파일에 "
                "OPENAI_API_KEY=sk-... 를 설정했는지 확인하세요."
            )
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.llm_model


    def analyze_text(self, text: str) -> CensorResult:
        """메시지/텍스트 검열"""
        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"다음 내용을 검열하세요:\n\n{text}"},
            ],
            response_format=CensorResult,
        )
        return completion.choices[0].message.parsed

    def analyze_file(self, file_path: str) -> CensorResult:
        """파일 업로드 후 file search 로 내용 분석.
        간단한 방식은 텍스트 추출 후 analyze_text 재사용."""
        # 텍스트 파일은 직접 읽어서 분석하는 것이 가장 안정적
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            return self.analyze_text(content[:20000])  # 토큰 제한 고려
        except Exception as e:
            raise RuntimeError(f"파일 분석 실패: {e}")
