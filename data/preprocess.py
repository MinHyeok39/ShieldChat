from dataset_builder import convert_json_to_csv
from dataset_preprocessing import load_dataset, split_dataset
from feature_engineering import convert_to_token_dataframe
from storage import save_preprocessed_data
from vectorization import vectorize_token_data

from config import (
    INPUT_CSV,
    LABEL_ENCODER_PATH,
    TEST_TOKEN_CSV,
    TRAIN_TOKEN_CSV,
    VECTORIZER_PATH,
    X_TEST_PATH,
    X_TRAIN_PATH,
    Y_TEST_PATH,
    Y_TRAIN_PATH,
)

from pathlib import Path


RAW_JSON = Path("Shieldchat_dataset_v3.json")
SENTENCE_CSV = Path("ShieldChat_sentence_data.csv")


def print_distribution(title, dataframe, column):
    print(f"\n[{title}]")
    print(dataframe[column].value_counts().to_string())


def build_sentence_dataset():
    print("\n" + "=" * 70)
    print("1. 문장 단위 데이터셋 생성")
    print("=" * 70)

    return convert_json_to_csv(
        input_path=RAW_JSON,
        output_path=SENTENCE_CSV,
    )


def preprocess_tokens():
    print("\n" + "=" * 70)
    print("2. 문장 데이터 전처리 및 분할")
    print("=" * 70)

    sentence_df = load_dataset(INPUT_CSV)

    print(f"전처리 후 문장 수: {len(sentence_df):,}")
    print_distribution(
        "전체 문장 대표 라벨 분포",
        sentence_df,
        "primary_label",
    )

    train_sentence_df, test_sentence_df = split_dataset(sentence_df)

    print(f"Train 문장 수: {len(train_sentence_df):,}")
    print(f"Test 문장 수 : {len(test_sentence_df):,}")

    print_distribution(
        "Train 문장 라벨 분포",
        train_sentence_df,
        "primary_label",
    )
    print_distribution(
        "Test 문장 라벨 분포",
        test_sentence_df,
        "primary_label",
    )

    print("\n" + "=" * 70)
    print("3. 형태소 분석 및 Feature 생성")
    print("=" * 70)

    train_token_df = convert_to_token_dataframe(train_sentence_df)
    test_token_df = convert_to_token_dataframe(test_sentence_df)

    print(f"Train 토큰 수: {len(train_token_df):,}")
    print(f"Test 토큰 수 : {len(test_token_df):,}")

    print_distribution(
        "Train 토큰 라벨 분포",
        train_token_df,
        "label",
    )
    print_distribution(
        "Test 토큰 라벨 분포",
        test_token_df,
        "label",
    )

    duplicated_ids = (
        set(train_token_df["sentence_id"])
        & set(test_token_df["sentence_id"])
    )

    if duplicated_ids:
        raise ValueError(
            "Train/Test 문장 중복 발생: "
            f"{sorted(duplicated_ids)}"
        )

    print("\nTrain/Test 문장 중복 없음")

    print("\n" + "=" * 70)
    print("4. Feature 벡터화 및 라벨 인코딩")
    print("=" * 70)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        vectorizer,
        label_encoder,
    ) = vectorize_token_data(
        train_token_df=train_token_df,
        test_token_df=test_token_df,
    )

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape : {X_test.shape}")
    print(f"Feature 개수 : {len(vectorizer.feature_names_):,}")

    print("\n라벨 목록")
    for index, label in enumerate(label_encoder.classes_):
        print(f"{index}: {label}")

    print("\n" + "=" * 70)
    print("5. 전처리 결과 저장")
    print("=" * 70)

    save_preprocessed_data(
        train_token_df=train_token_df,
        test_token_df=test_token_df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        vectorizer=vectorizer,
        label_encoder=label_encoder,
    )

    print(f"Train 토큰 CSV : {TRAIN_TOKEN_CSV.resolve()}")
    print(f"Test 토큰 CSV  : {TEST_TOKEN_CSV.resolve()}")
    print(f"X_train        : {X_TRAIN_PATH.resolve()}")
    print(f"X_test         : {X_TEST_PATH.resolve()}")
    print(f"y_train        : {Y_TRAIN_PATH.resolve()}")
    print(f"y_test         : {Y_TEST_PATH.resolve()}")
    print(f"Vectorizer     : {VECTORIZER_PATH.resolve()}")
    print(f"LabelEncoder   : {LABEL_ENCODER_PATH.resolve()}")


def main():
    print("=" * 70)
    print("ShieldChat 데이터 전처리 시작")
    print("=" * 70)

    build_sentence_dataset()
    preprocess_tokens()

    print("\n" + "=" * 70)
    print("전체 전처리 완료")
    print("=" * 70)


if __name__ == "__main__":
    main()
