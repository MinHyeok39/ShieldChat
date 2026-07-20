import joblib
import numpy as np
from scipy.sparse import save_npz

from config import (
    LABEL_ENCODER_PATH,
    TEST_TOKEN_CSV,
    TRAIN_TOKEN_CSV,
    VECTORIZER_PATH,
    X_TEST_PATH,
    X_TRAIN_PATH,
    Y_TEST_PATH,
    Y_TRAIN_PATH,
)


def save_preprocessed_data(
    train_token_df,
    test_token_df,
    X_train,
    X_test,
    y_train,
    y_test,
    vectorizer,
    label_encoder,
):
    """토큰 CSV, 희소행렬, 라벨 배열 및 인코더를 저장한다."""
    train_token_df.to_csv(
        TRAIN_TOKEN_CSV,
        index=False,
        encoding="utf-8-sig",
    )
    test_token_df.to_csv(
        TEST_TOKEN_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    save_npz(X_TRAIN_PATH, X_train)
    save_npz(X_TEST_PATH, X_test)

    np.save(Y_TRAIN_PATH, y_train)
    np.save(Y_TEST_PATH, y_test)

    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
