import json
from pathlib import Path

import pandas as pd


# =========================
# 파일 경로
# =========================
INPUT_PATH = Path("Shieldchat_dataset_v3.json") 
OUTPUT_PATH = Path("ShieldChat_sentence_data.csv")


# =========================
# 엔티티 위치 자동 보정
# =========================
def correct_entity_offset(
    sentence_id: str,
    text: str,
    entity: dict
) -> dict:
    """
    저장된 start/end가 맞으면 그대로 사용하고,
    틀리면 entity.text를 원문에서 찾아 start/end를 자동 보정한다.

    Python 문자열 슬라이싱 기준:
    start 포함, end 미포함
    """

    corrected = entity.copy()

    entity_text = str(corrected["text"])
    saved_start = int(corrected["start"])
    saved_end = int(corrected["end"])

    # 기존 위치가 정확하면 그대로 반환
    if (
        0 <= saved_start < saved_end <= len(text)
        and text[saved_start:saved_end] == entity_text
    ):
        return corrected

    # 문장 안에서 해당 entity 문자열이 등장하는 모든 위치 탐색
    found_positions = []
    search_start = 0

    while True:
        found_start = text.find(entity_text, search_start)

        if found_start == -1:
            break

        found_positions.append(found_start)
        search_start = found_start + 1

    # 문자열이 문장에 존재하지 않는 경우
    if len(found_positions) == 0:
        raise ValueError(
            f"\n[{sentence_id}] 엔티티 문자열을 문장에서 찾을 수 없습니다.\n"
            f"entity.text : {entity_text!r}\n"
            f"saved span  : ({saved_start}, {saved_end})\n"
            f"saved text  : {text[saved_start:saved_end]!r}\n"
            f"sentence    : {text!r}\n"
        )

    # 동일 문자열이 한 번만 등장하는 경우
    if len(found_positions) == 1:
        actual_start = found_positions[0]
        actual_end = actual_start + len(entity_text)

    # 동일 문자열이 여러 번 등장하는 경우
    else:
        # 기존 start와 가장 가까운 위치 선택
        actual_start = min(
            found_positions,
            key=lambda position: abs(position - saved_start)
        )
        actual_end = actual_start + len(entity_text)

        print(
            f"[중복 문자열 경고] {sentence_id}: "
            f"{entity_text!r}가 {len(found_positions)}번 등장함. "
            f"저장 start={saved_start}와 가장 가까운 "
            f"{actual_start} 위치를 선택함."
        )

    print(
        f"[OFFSET 수정] {sentence_id}: "
        f"({saved_start}, {saved_end}) "
        f"→ ({actual_start}, {actual_end}) "
        f"{entity_text!r}"
    )

    corrected["start"] = actual_start
    corrected["end"] = actual_end

    return corrected


# =========================
# 엔티티 간 겹침 검사
# =========================
def validate_entity_overlap(
    sentence_id: str,
    entities: list[dict]
) -> None:
    """
    한 문장 안의 entity span들이 서로 겹치는지 검사한다.
    겹쳐도 프로그램은 중단하지 않고 경고만 출력한다.
    """

    sorted_entities = sorted(
        entities,
        key=lambda entity: (
            int(entity["start"]),
            int(entity["end"])
        )
    )

    for previous, current in zip(
        sorted_entities,
        sorted_entities[1:]
    ):
        previous_end = int(previous["end"])
        current_start = int(current["start"])

        if current_start < previous_end:
            print(
                f"[SPAN 겹침 경고] {sentence_id}\n"
                f"이전 entity: {previous}\n"
                f"현재 entity: {current}\n"
            )


# =========================
# 샘플 단위 검증 및 보정
# =========================
def process_sample(sample: dict) -> dict:
    sentence_id = sample["id"]
    text = sample["text"]
    original_entities = sample.get("entities", [])

    corrected_entities = []

    for entity in original_entities:
        corrected_entity = correct_entity_offset(
            sentence_id=sentence_id,
            text=text,
            entity=entity
        )

        # 보정 후 최종 검증
        start = int(corrected_entity["start"])
        end = int(corrected_entity["end"])
        entity_text = corrected_entity["text"]

        if text[start:end] != entity_text:
            raise ValueError(
                f"[{sentence_id}] 보정 후에도 위치가 일치하지 않습니다.\n"
                f"entity.text: {entity_text!r}\n"
                f"text[{start}:{end}]: {text[start:end]!r}"
            )

        corrected_entities.append(corrected_entity)

    validate_entity_overlap(
        sentence_id=sentence_id,
        entities=corrected_entities
    )

    processed = sample.copy()
    processed["entities"] = corrected_entities

    return processed


# =========================
# JSON → CSV 변환
# =========================
def convert_json_to_csv(
    input_path: Path,
    output_path: Path
) -> pd.DataFrame:

    with input_path.open(
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise TypeError(
            "JSON 최상위 구조는 배열(list)이어야 합니다."
        )

    rows = []
    corrected_count = 0
    total_entity_count = 0

    for sample in data:
        original_entities = sample.get("entities", [])

        processed_sample = process_sample(sample)
        corrected_entities = processed_sample["entities"]

        total_entity_count += len(corrected_entities)

        for original, corrected in zip(
            original_entities,
            corrected_entities
        ):
            if (
                int(original["start"]) != int(corrected["start"])
                or int(original["end"]) != int(corrected["end"])
            ):
                corrected_count += 1

        text = processed_sample["text"]
        entities = corrected_entities

        # entity가 없으면 NORMAL 강제
        if len(entities) == 0:
            binary_label = 0
            primary_label = "NORMAL"
            multi_labels = ["NORMAL"]

        else:
            binary_label = 1

            primary_label = processed_sample.get(
                "primary_label",
                entities[0].get(
                    "representative_label",
                    "UNKNOWN"
                )
            )

            multi_labels = processed_sample.get(
                "multi_labels",
                list({
                    entity.get(
                        "representative_label",
                        "UNKNOWN"
                    )
                    for entity in entities
                })
            )

        rows.append({
            "sentence_id": processed_sample["id"],
            "template_id": processed_sample.get(
                "template_id",
                ""
            ),
            "example_type": processed_sample.get(
                "example_type",
                ""
            ),
            "text": text,
            "binary_label": binary_label,
            "primary_label": primary_label,

            # 리스트와 dict는 CSV 한 칸에 JSON 문자열로 저장
            "multi_labels": json.dumps(
                multi_labels,
                ensure_ascii=False
            ),
            "entities": json.dumps(
                entities,
                ensure_ascii=False
            ),

            "source": processed_sample.get(
                "source",
                "synthetic_ai"
            ),
            "review_status": processed_sample.get(
                "review_status",
                "unreviewed"
            )
        })

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== 변환 완료 ==========")
    print(f"문장 수: {len(dataframe):,}")
    print(f"전체 entity 수: {total_entity_count:,}")
    print(f"자동 보정된 entity 수: {corrected_count:,}")
    print(f"저장 경로: {output_path.resolve()}")

    print("\n========== 대표 라벨 분포 ==========")
    print(
        dataframe["primary_label"]
        .value_counts()
        .to_string()
    )

    print("\n========== 예시 ==========")
    print(
        dataframe[
            [
                "sentence_id",
                "text",
                "primary_label",
                "entities"
            ]
        ].head()
    )

    return dataframe


# =========================
# 실행
# =========================
if __name__ == "__main__":
    df = convert_json_to_csv(
        input_path=INPUT_PATH,
        output_path=OUTPUT_PATH
    )