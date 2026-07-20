import pandas as pd
from kiwipiepy import Kiwi

from config import LABEL_PRIORITY


kiwi = Kiwi()


def is_overlap(
    token_start,
    token_end,
    entity_start,
    entity_end,
):
    """두 구간이 한 글자 이상 겹치는지 확인한다."""
    return (
        token_start < entity_end
        and token_end > entity_start
    )


def get_token_label(token_start, token_end, entities):
    """
    토큰과 겹치는 엔티티의 대표 라벨을 반환한다.
    겹치는 엔티티가 없으면 NORMAL을 반환한다.
    """
    matched_labels = []

    for entity in entities:
        if is_overlap(
            token_start=token_start,
            token_end=token_end,
            entity_start=int(entity["start"]),
            entity_end=int(entity["end"]),
        ):
            matched_labels.append(
                entity["representative_label"]
            )

    if not matched_labels:
        return "NORMAL"

    for label in LABEL_PRIORITY:
        if label in matched_labels:
            return label

    raise ValueError(
        f"우선순위에 정의되지 않은 라벨: {matched_labels}"
    )


def tokenize_sentence(text):
    """Kiwi 형태소 분석 결과를 위치 정보와 함께 반환한다."""
    return [
        {
            "word": token.form,
            "pos": token.tag,
            "start": int(token.start),
            "end": int(token.start) + int(token.len),
        }
        for token in kiwi.tokenize(text)
    ]


def get_token_shape(token):
    """
    H: 한글, U: 영문 대문자, L: 영문 소문자,
    D: 숫자, S: 특수문자
    """
    shape = []

    for char in token:
        if "가" <= char <= "힣":
            shape.append("H")
        elif char.isupper():
            shape.append("U")
        elif char.islower():
            shape.append("L")
        elif char.isdigit():
            shape.append("D")
        else:
            shape.append("S")

    return "".join(shape)


def get_basic_features(word):
    """현재 토큰의 이진 및 문자 형태 Feature를 생성한다."""
    return {
        "current_has_digit": int(
            any(char.isdigit() for char in word)
        ),
        "current_has_special": int(
            any(
                not char.isalnum()
                and not ("가" <= char <= "힣")
                for char in word
            )
        ),
        "current_shape": get_token_shape(word),
    }


def get_window_word(tokens, index, offset):
    """현재 토큰을 기준으로 앞뒤 토큰을 반환한다."""
    target_index = index + offset

    if target_index < 0:
        return f"BOS{abs(offset)}"

    if target_index >= len(tokens):
        return f"EOS{offset}"

    return tokens[target_index]["word"]


def create_token_rows(sample):
    """한 문장을 토큰 단위 학습 행으로 변환한다."""
    sentence_id = str(sample["sentence_id"])
    text = str(sample["text"])
    entities = sample["entities"]
    tokens = tokenize_sentence(text)

    rows = []

    for index, token in enumerate(tokens):
        label = get_token_label(
            token_start=token["start"],
            token_end=token["end"],
            entities=entities,
        )

        row = {
            "sentence_id": sentence_id,
            "prev2_word": get_window_word(tokens, index, -2),
            "prev1_word": get_window_word(tokens, index, -1),
            "current_word": token["word"],
            "current_pos": token["pos"],
            "next1_word": get_window_word(tokens, index, 1),
            "next2_word": get_window_word(tokens, index, 2),
            "label": label,
        }
        row.update(get_basic_features(token["word"]))
        rows.append(row)

    return rows


def convert_to_token_dataframe(sentence_dataframe):
    """문장 DataFrame 전체를 토큰 단위 DataFrame으로 변환한다."""
    all_rows = []

    for _, sample in sentence_dataframe.iterrows():
        all_rows.extend(create_token_rows(sample.to_dict()))

    columns = [
        "sentence_id",
        "prev2_word",
        "prev1_word",
        "current_word",
        "current_pos",
        "next1_word",
        "next2_word",
        "current_has_digit",
        "current_has_special",
        "current_shape",
        "label",
    ]

    return pd.DataFrame(all_rows, columns=columns)
