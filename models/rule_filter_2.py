"""최종 문장 데이터셋용 고정밀 1차 규칙 필터.

형태가 명확한 민감정보를 정규표현식으로 빠르게 탐지한다.
한 문장에서 여러 대표 라벨이 발견되면 config_1.py에 정의된
라벨 우선순위에 따라 최종 대표 라벨 하나를 선택한다.

이름, 학교, 회사, 일반 장소처럼 문맥 판단이 필요한 정보는
후속 ML 또는 LLM 모델에서 처리한다.
"""

import re

from config_1 import (
    SHIELDCHAT_LABEL_PRIORITY,
    SHIELDCHAT_LABEL_TO_RISK,
    RiskLevel,
    settings,
)


class RuleFilter:
    """정규표현식을 이용해 형태가 명확한 민감정보를 탐지한다."""

    def __init__(self):
        # 정규식은 객체를 만들 때 한 번만 컴파일한다.
        # 문장을 검사할 때마다 다시 컴파일하지 않아 실행 속도가 빨라진다.
        self.regex_rules = {}

        for rule_name, rule in settings.regex_rules.items():
            compiled_rule = dict(rule)

            # 영어가 들어간 값은 대소문자를 구분하지 않고 탐지한다.
            compiled_rule["pattern"] = re.compile(
                rule["pattern"],
                re.IGNORECASE,
            )

            self.regex_rules[rule_name] = compiled_rule

    def scan(self, text: str) -> dict:
        """문장에서 민감정보를 찾고 최종 대표 라벨을 반환한다.

        문자열이 아닌 값이 들어오면 TypeError를 발생시킨다.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        # 발견된 민감정보를 저장한다.
        detections = []

        # 같은 규칙이 같은 위치를 중복으로 저장하지 않게 한다.
        seen = set()

        # 등록된 모든 정규식으로 문장을 검사한다.
        for rule_name, rule in self.regex_rules.items():
            pattern = rule["pattern"]

            for match in pattern.finditer(text):
                # 기본적으로 정규식 전체 결과를 사용한다.
                group = rule.get("value_group", 0)

                # 여러 캡처 그룹 중 실제로 값이 들어간 그룹을 선택한다.
                if isinstance(group, tuple):
                    matched_group = next(
                        (
                            group_name
                            for group_name in group
                            if match.group(group_name) is not None
                        ),
                        None,
                    )

                    # 선택된 그룹이 없으면 정규식 전체 결과를 사용한다.
                    group = matched_group if matched_group is not None else 0

                span = match.span(group)
                matched_text = match.group(group)

                # 같은 규칙이 같은 위치를 다시 탐지하면 제외한다.
                key = (rule_name, span)

                if key in seen:
                    continue

                seen.add(key)

                representative_label = rule["representative_label"]

                detections.append(
                    {
                        "type": "regex",
                        "rule_name": rule_name,

                        # 기존 UI와 다른 모듈에서 사용할 수 있도록
                        # rule_name과 동일한 값을 별칭으로 제공한다.
                        "entity_type": rule_name,

                        "name": rule["display_name"],
                        "match": matched_text,
                        "span": span,
                        "level": SHIELDCHAT_LABEL_TO_RISK[
                            representative_label
                        ],
                        "representative_label": representative_label,
                    }
                )

        # 같은 위치가 여러 규칙에 걸리면 우선순위가 높은 결과만 남긴다.
        detections = self._resolve_overlaps(detections)

        # 문장에 등장한 순서대로 정렬한다.
        detections.sort(
            key=lambda item: (
                item["span"][0],
                item["span"][1],
            )
        )

        # 발견된 대표 라벨의 중복을 제거하고 우선순위대로 정리한다.
        multi_labels = self._labels_by_priority(detections)

        # 가장 우선순위가 높은 라벨을 최종 라벨로 사용한다.
        # 아무것도 발견되지 않으면 NORMAL이다.
        label = multi_labels[0] if multi_labels else "NORMAL"

        return {
            "label": label,
            "primary_label": label,
            "multi_labels": multi_labels or ["NORMAL"],
            "binary_label": int(bool(detections)),
            "level": SHIELDCHAT_LABEL_TO_RISK[label],
            "detections": detections,
        }

    @staticmethod
    def _labels_by_priority(detections: list[dict]) -> list[str]:
        """발견된 대표 라벨을 중복 없이 우선순위대로 정렬한다."""

        found_labels = {
            item["representative_label"]
            for item in detections
        }

        return [
            label
            for label in SHIELDCHAT_LABEL_PRIORITY
            if label in found_labels
        ]

    @staticmethod
    def _resolve_overlaps(detections: list[dict]) -> list[dict]:
        """서로 겹치는 탐지 결과 중 우선순위가 높은 결과만 남긴다.
        탐지 결과가 겹치는 경우, 대표 라벨 우선순위가 높은 것"""

        # 숫자가 작을수록 우선순위가 높다.
        label_rank = {
            label: index
            for index, label in enumerate(SHIELDCHAT_LABEL_PRIORITY)
        }

        # 대표 라벨 우선순위가 높은 것,
        # 탐지한 문자열이 긴 것,
        # 문장 앞쪽에 있는 것 순으로 정렬한다.
        candidates = sorted(
            detections,
            key=lambda item: (
                label_rank[item["representative_label"]],
                -(item["span"][1] - item["span"][0]),
                item["span"][0],
            ),
        )

        selected = []

        for candidate in candidates:
            start, end = candidate["span"]

            # 이미 선택한 탐지 결과와 현재 위치가 겹치는지 확인한다.
            overlaps = any(
                start < kept["span"][1]
                and kept["span"][0] < end
                for kept in selected
            )

            if overlaps:
                continue

            selected.append(candidate)

        return selected

    @staticmethod
    def _highest_level(detections: list[dict]) -> RiskLevel:
        """탐지 결과 중 가장 높은 위험 등급을 반환한다."""

        if not detections:
            return RiskLevel.SAFE

        level_rank = {
            RiskLevel.SAFE: 0,
            RiskLevel.LOW: 1,
            RiskLevel.MEDIUM: 2,
            RiskLevel.HIGH: 3,
        }

        return max(
            (item["level"] for item in detections),
            key=level_rank.get,
        )


"""
# 마스킹은 최종 pipeline 또는 UI 단계에서 처리한다.
# RuleFilter는 탐지 결과와 span만 반환한다.

    def redact(self, text: str, detections: list[dict]) -> str:
        #탐지된 민감정보를 마스킹 문구로 바꾼다.

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        result = text

        # 같은 위치와 같은 이름의 탐지 결과는 한 번만 처리한다.
        unique_detections = {
            (item["span"], item["name"]): item
            for item in detections
        }

        # 앞부분을 먼저 바꾸면 뒤쪽 위치가 달라질 수 있으므로
        # 문장 뒤쪽에 있는 값부터 마스킹한다.
        sorted_detections = sorted(
            unique_detections.values(),
            key=lambda item: item["span"][0],
            reverse=True,
        )

        for item in sorted_detections:
            start, end = item["span"]

            result = (
                result[:start]
                + f"`[{item['name']} 마스킹됨]`"
                + result[end:]
            )

        return result
"""