from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import LabelEncoder

from config import FEATURE_COLUMNS


def vectorize_token_data(train_token_df, test_token_df):
    """
    Train 데이터에만 DictVectorizer와 LabelEncoder를 fit하고,
    Test 데이터에는 transform만 적용한다.
    """
    missing_train_columns = (
        set(FEATURE_COLUMNS) - set(train_token_df.columns)
    )
    missing_test_columns = (
        set(FEATURE_COLUMNS) - set(test_token_df.columns)
    )

    if missing_train_columns:
        raise ValueError(
            f"Train Feature 컬럼 누락: "
            f"{sorted(missing_train_columns)}"
        )

    if missing_test_columns:
        raise ValueError(
            f"Test Feature 컬럼 누락: "
            f"{sorted(missing_test_columns)}"
        )

    X_train_dict = (
        train_token_df[FEATURE_COLUMNS]
        .to_dict(orient="records")
    )
    X_test_dict = (
        test_token_df[FEATURE_COLUMNS]
        .to_dict(orient="records")
    )

    vectorizer = DictVectorizer(sparse=True)
    X_train = vectorizer.fit_transform(X_train_dict)
    X_test = vectorizer.transform(X_test_dict)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(
        train_token_df["label"]
    )

    test_labels = set(test_token_df["label"])
    train_labels = set(label_encoder.classes_)
    unknown_test_labels = test_labels - train_labels

    if unknown_test_labels:
        raise ValueError(
            "Test 데이터에 Train에 없는 라벨이 있습니다: "
            f"{sorted(unknown_test_labels)}"
        )

    y_test = label_encoder.transform(test_token_df["label"])

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        vectorizer,
        label_encoder,
    )
