"""전체 검열 파이프라인 통합"""
from config_1 import settings, RiskLevel, Action, LEVEL_ACTION, SHIELDCHAT_LABEL_TO_RISK
from rule_filter_2 import RuleFilter
from llm_censor_3 import LLMCensor
from ml_classifier_4 import MLCensorClassifier
from dl_classifier_5 import DLCensorClassifier

LEVEL_RANK = {RiskLevel.SAFE: 0, RiskLevel.LOW: 1,
              RiskLevel.MEDIUM: 2, RiskLevel.HIGH: 3}


class CensorshipPipeline:
    def __init__(self, use_ml=True, use_llm=True,
                 ml_model_path=None, ml_backend="sklearn"):
        self.rule = RuleFilter()
        self.llm = LLMCensor() if use_llm else None
        self.ml = None
        if use_ml and ml_model_path:
            if ml_backend == "dl":
                self.ml = DLCensorClassifier().load(ml_model_path)
            else:
                self.ml = MLCensorClassifier().load(ml_model_path)

    def _max_level(self, *levels):
        return max(levels, key=lambda lv: LEVEL_RANK[RiskLevel(lv)])

    def process(self, text: str) -> dict:
        # 1) 규칙 기반
        rule_res = self.rule.scan(text)
        level = rule_res["level"]

        # 2) ML 분류 (라벨이 등급이라고 가정, 아니면 매핑 필요)
        ml_level = RiskLevel.SAFE
        if self.ml:
            pred = str(self.ml.predict(text)[0])
            ml_level = SHIELDCHAT_LABEL_TO_RISK.get(pred, RiskLevel.SAFE)
        level = self._max_level(level, ml_level)

        # 3) LLM 정밀 검열 (규칙에서 이미 HIGH면 비용 절감 위해 생략 가능)
        # 규칙 필터 V2는 탐지 결과와 span만 반환하므로 마스킹은 파이프라인에서 한다.
        censored_md = self._mask_spans(text, rule_res["detections"])
        warning = ""
        if self.llm and level != RiskLevel.HIGH:
            llm_res = self.llm.analyze_text(text)
            level = self._max_level(level, llm_res.overall_level)
            censored_md = llm_res.censored_markdown
            warning = llm_res.warning_message

        action = LEVEL_ACTION[RiskLevel(level)]
        return {
            "level": level,
            "action": action.value,
            "blocked": action == Action.BLOCK,
            "censored_markdown": censored_md,
            "warning": warning or self._default_warning(RiskLevel(level)),
            "rule_detections": rule_res["detections"],
        }

    @staticmethod
    def _mask_spans(text: str, detections: list[dict]) -> str:
        """탐지된 span을 문장 뒤쪽부터 마스킹 문구로 바꾼다."""
        unique = {(item["span"], item["name"]): item for item in detections}
        result = text
        for item in sorted(unique.values(), key=lambda d: d["span"][0], reverse=True):
            start, end = item["span"]
            result = result[:start] + f"`[{item['name']} 마스킹됨]`" + result[end:]
        return result

    @staticmethod
    def _default_warning(level: RiskLevel) -> str:
        return {
            RiskLevel.HIGH:   "🚫 민감정보가 감지되어 전송이 차단되었습니다.",
            RiskLevel.MEDIUM: "⚠️ 내부 민감정보가 포함될 수 있습니다. 전송 전 확인하세요.",
            RiskLevel.LOW:    "ℹ️ 경미한 주의가 필요한 내용이 포함되어 있습니다.",
            RiskLevel.SAFE:   "",
        }[level]

# 데이터셋 라벨 -> RiskLevel
LABEL_TO_RISK = {
    # 이진 분류
    "0": RiskLevel.SAFE,
    "1": RiskLevel.HIGH,
    # 다중 분류
    "high": RiskLevel.HIGH,
    "medium": RiskLevel.MEDIUM,
    "low": RiskLevel.LOW,
    "safe": RiskLevel.SAFE,
}

