import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    LABEL_PRIORITY,
    RANDOM_STATE,
    TEST_SIZE,
    VALID_LABELS,
)


def parse_json_list(value):
    """CSV에 JSON 문자열로 저장된 배열을 Python 리스트로 복원한다."""
    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    value = str(value).strip()
    if not value:
        return []

    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(
            "JSON 문자열 변환에 실패했습니다.\n"
            f"value={value}"
        ) from error

    if not isinstance(parsed, list):
        raise TypeError(
            "JSON 값이 리스트 형식이 아닙니다.\n"
            f"value={parsed}"
        )

    return parsed


def find_all_occurrences(text, target):
    """text 안에서 target이 등장하는 모든 시작 위치를 반환한다."""
    positions = []
    search_start = 0

    while True:
        found_start = text.find(target, search_start)
        if found_start == -1:
            break

        positions.append(found_start)
        search_start = found_start + 1

    return positions


def correct_entity_offset(sentence_id, text, entity):
    """엔티티의 start/end를 검증하고 필요한 경우 원문 기준으로 보정한다."""
    corrected = entity.copy()

    required_keys = {
        "text",
        "start",
        "end",
        "representative_label",
    }
    missing_keys = required_keys - set(corrected)

    if missing_keys:
        raise ValueError(
            f"[{sentence_id}] 엔티티 필수 필드 누락: "
            f"{sorted(missing_keys)}"
        )

    entity_text = str(corrected["text"])
    saved_start = int(corrected["start"])
    saved_end = int(corrected["end"])

    if (
        0 <= saved_start < saved_end <= len(text)
        and text[saved_start:saved_end] == entity_text
    ):
        corrected["start"] = saved_start
        corrected["end"] = saved_end
        return corrected

    positions = find_all_occurrences(text, entity_text)

    if not positions:
        raise ValueError(
            f"[{sentence_id}] 엔티티 문자열을 원문에서 찾을 수 없습니다.\n"
            f"entity.text={entity_text!r}\n"
            f"saved_span=({saved_start}, {saved_end})\n"
            f"text={text!r}"
        )

    actual_start = min(
        positions,
        key=lambda position: abs(position - saved_start),
    )
    actual_end = actual_start + len(entity_text)

    print(
        f"[OFFSET 수정] {sentence_id}: "
        f"({saved_start}, {saved_end}) → "
        f"({actual_start}, {actual_end}) {entity_text!r}"
    )

    corrected["start"] = actual_start
    corrected["end"] = actual_end
    return corrected


def filter_entities(sentence_id, text, entities):
    """최종 8개 대표 라벨에 포함되는 엔티티만 유지한다."""
    valid_entities = []

    for entity in entities:
        label = entity.get("representative_label")

        if label not in VALID_LABELS:
            continue

        valid_entities.append(
            correct_entity_offset(
                sentence_id=sentence_id,
                text=text,
                entity=entity,
            )
        )

    return valid_entities


def load_dataset(csv_path):
    """
    문장 단위 CSV를 읽고 엔티티를 복원·검증한다.
    최종 대표 라벨에 맞추어 문장 라벨도 다시 계산한다.
    """
    dataframe = pd.read_csv(csv_path, encoding="utf-8-sig")

    required_columns = {"sentence_id", "text", "entities"}
    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"필수 컬럼이 없습니다: {sorted(missing_columns)}"
        )

    dataframe["entities"] = dataframe["entities"].apply(parse_json_list)

    if "multi_labels" in dataframe.columns:
        dataframe["multi_labels"] = (
            dataframe["multi_labels"].apply(parse_json_list)
        )

    processed_samples = []

    for _, row in dataframe.iterrows():
        sample = row.to_dict()
        sentence_id = str(sample["sentence_id"])
        text = str(sample["text"])
        original_entities = sample["entities"]

        filtered_entities = filter_entities(
            sentence_id=sentence_id,
            text=text,
            entities=original_entities,
        )

        if not original_entities:
            sample["entities"] = []
            sample["binary_label"] = 0
            sample["primary_label"] = "NORMAL"
            sample["multi_labels"] = ["NORMAL"]
            processed_samples.append(sample)
            continue

        if not filtered_entities:
            print(
                f"[문장 제외] {sentence_id}: "
                "사용 가능한 엔티티가 없습니다."
            )
            continue

        filtered_labels = {
            entity["representative_label"]
            for entity in filtered_entities
        }

        multi_labels = [
            label
            for label in LABEL_PRIORITY
            if label in filtered_labels
        ]

        sample["entities"] = filtered_entities
        sample["binary_label"] = 1
        sample["multi_labels"] = multi_labels
        sample["primary_label"] = multi_labels[0]

        processed_samples.append(sample)

    result = pd.DataFrame(processed_samples)

    if result.empty:
        raise ValueError("전처리 후 남은 데이터가 없습니다.")

    result["sentence_id"] = [
        f"SENT_{index:06d}"
        for index in range(1, len(result) + 1)
    ]

    return result


def split_dataset(dataframe):
    """형태소 분석 전에 문장 단위로 Train/Test를 분리한다."""
    if dataframe.empty:
        raise ValueError("분할할 데이터가 없습니다.")

    labels = dataframe["primary_label"]
    class_counts = labels.value_counts()
    number_of_classes = labels.nunique()
    number_of_samples = len(dataframe)

    test_count = int(np.ceil(number_of_samples * TEST_SIZE))
    train_count = number_of_samples - test_count

    reasons = []

    if (class_counts < 2).any():
        small_classes = class_counts[class_counts < 2].index.tolist()
        reasons.append(
            f"문장 수가 2개 미만인 클래스: {small_classes}"
        )

    if test_count < number_of_classes:
        reasons.append(
            f"Test 문장 수({test_count})가 "
            f"클래스 수({number_of_classes})보다 적음"
        )

    if train_count < number_of_classes:
        reasons.append(
            f"Train 문장 수({train_count})가 "
            f"클래스 수({number_of_classes})보다 적음"
        )

    if reasons:
        print("[경고] 계층 분할 조건을 충족하지 못했습니다.")
        for reason in reasons:
            print(f"- {reason}")
        print("일반 랜덤 분할을 적용합니다.")
        stratify_values = None
    else:
        print("계층 분할(stratify)을 적용합니다.")
        stratify_values = labels

    train_df, test_df = train_test_split(
        dataframe,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=stratify_values,
    )

    return (
        train_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
