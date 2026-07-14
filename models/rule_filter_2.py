"""규칙 기반(정규식 + 키워드) 1차 검열 필터"""
import re
from config_1 import settings, RiskLevel


class RuleFilter:
    def __init__(self):
        self.regex_rules = {
            name: re.compile(pat) for name, pat in settings.regex_rules.items()
        }
        self.keyword_rules = settings.keyword_rules

    def scan(self, text: str) -> dict:
        """텍스트를 스캔해 탐지 결과와 최고 위험 등급 반환"""
        detections = []

        # 1) 정규식(정형 개인정보) -> HIGH 로 취급
        for name, pattern in self.regex_rules.items():
            for m in pattern.finditer(text):
                detections.append({
                    "type": "regex",
                    "name": name,
                    "match": m.group(),
                    "span": m.span(),
                    "level": RiskLevel.HIGH,
                })

        # 2) 키워드
        lowered = text.lower()
        for level, keywords in self.keyword_rules.items():
            for kw in keywords:
                idx = lowered.find(kw.lower())
                if idx != -1:
                    detections.append({
                        "type": "keyword",
                        "name": kw,
                        "match": kw,
                        "span": (idx, idx + len(kw)),
                        "level": level,
                    })

        highest = self._highest_level(detections)
        return {"detections": detections, "level": highest}

    @staticmethod
    def _highest_level(detections) -> RiskLevel:
        order = [RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW]
        found = {d["level"] for d in detections}
        for lv in order:
            if lv in found:
                return lv
        return RiskLevel.SAFE

    def redact(self, text: str, detections: list) -> str:
        """탐지된 정형 정보를 마스킹 (뒤에서부터 치환해 인덱스 보존)"""
        result = text
        for d in sorted(detections, key=lambda x: x["span"][0], reverse=True):
            if d["type"] == "regex":
                s, e = d["span"]
                result = result[:s] + f"`[{d['name']} 마스킹됨]`" + result[e:]
        return result
