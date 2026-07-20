from pathlib import Path

INPUT_CSV = Path("ShieldChat_sentence_data.csv")

OUTPUT_DIR = Path("preprocessed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_TOKEN_CSV = OUTPUT_DIR / "ShieldChat_token_train.csv"
TEST_TOKEN_CSV = OUTPUT_DIR / "ShieldChat_token_test.csv"

X_TRAIN_PATH = OUTPUT_DIR / "X_train.npz"
X_TEST_PATH = OUTPUT_DIR / "X_test.npz"

Y_TRAIN_PATH = OUTPUT_DIR / "y_train.npy"
Y_TEST_PATH = OUTPUT_DIR / "y_test.npy"

VECTORIZER_PATH = OUTPUT_DIR / "dict_vectorizer.pkl"
LABEL_ENCODER_PATH = OUTPUT_DIR / "label_encoder.pkl"

TEST_SIZE = 0.2
RANDOM_STATE = 42

VALID_LABELS = {
    "NORMAL",
    "CONTACT_ID",
    "FINANCIAL",
    "PERSONAL_PROFILE",
    "AFFILIATION",
    "LOCATION_ASSET",
    "CREDENTIAL_SECRET",
    "IDENTITY_NUMBER",
}

LABEL_PRIORITY = [
    "CREDENTIAL_SECRET",
    "IDENTITY_NUMBER",
    "FINANCIAL",
    "CONTACT_ID",
    "LOCATION_ASSET",
    "AFFILIATION",
    "PERSONAL_PROFILE",
]

FEATURE_COLUMNS = [
    "prev2_word",
    "prev1_word",
    "current_word",
    "current_pos",
    "next1_word",
    "next2_word",
    "current_has_digit",
    "current_has_special",
    "current_shape",
]
