"""딥러닝 분류기 (Keras) - 이진/다중 자동 처리, 8:2 split"""
import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from data_split_6 import group_split


class DLCensorClassifier:
    def __init__(self, max_tokens=20000, seq_len=200, embed_dim=64):
        self.max_tokens = max_tokens
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.vectorizer = None
        self.model = None
        self.le = LabelEncoder()
        self.task = None

    def _build(self, num_classes):
        if num_classes == 2:  # 이진
            out_units, out_act, loss = 1, "sigmoid", "binary_crossentropy"
            self.task = "binary"
        else:                 # 다중
            out_units, out_act, loss = num_classes, "softmax", "sparse_categorical_crossentropy"
            self.task = "multiclass"

        model = models.Sequential([
            layers.Input(shape=(1,), dtype=tf.string),
            self.vectorizer,
            layers.Embedding(self.max_tokens + 1, self.embed_dim),
            layers.GlobalAveragePooling1D(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(out_units, activation=out_act),
        ])
        model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
        return model

    def train(self, df, text_col="text", label_col="label", epochs=10):
        # 라벨 인코더는 전체 라벨로 먼저 fit (분할 후 미등장 클래스 방지)
        self.le.fit(df[label_col].values)
        num_classes = len(self.le.classes_)
        print(f"[분류 유형] {'binary' if num_classes==2 else 'multiclass'} "
            f"/ 클래스: {list(self.le.classes_)}")

        # ---- 그룹 분할 ----
        train_df, test_df = group_split(df, text_col, label_col)
        X_train = train_df[text_col].astype(str).values
        y_train = self.le.transform(train_df[label_col].values)
        X_test  = test_df[text_col].astype(str).values
        y_test  = self.le.transform(test_df[label_col].values)

        self.vectorizer = layers.TextVectorization(
            max_tokens=self.max_tokens, output_sequence_length=self.seq_len)
        self.vectorizer.adapt(X_train)   # 반드시 train으로만 adapt

        self.model = self._build(num_classes)
        self.model.fit(X_train, y_train, validation_split=0.1,
                    epochs=epochs, batch_size=32)

        loss, acc = self.model.evaluate(X_test, y_test)
        print(f"[테스트 정확도] {acc:.4f}")
        return self

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        probs = self.model.predict(np.array(texts))
        if self.task == "binary":
            idx = (probs.ravel() > 0.5).astype(int)
        else:
            idx = probs.argmax(axis=1)
        return self.le.inverse_transform(idx)

    # ---- 파이프라인 연결을 위한 저장/로드 (MLCensorClassifier 와 동일 인터페이스) ----
    def save(self, path="dl_censor_model"):
        """모델은 keras 포맷, 부가정보는 joblib 으로 저장"""
        os.makedirs(path, exist_ok=True)
        self.model.save(os.path.join(path, "model.keras"))
        joblib.dump(
            {"classes": list(self.le.classes_), "task": self.task,
             "max_tokens": self.max_tokens, "seq_len": self.seq_len},
            os.path.join(path, "meta.joblib"),
        )

    def load(self, path="dl_censor_model"):
        self.model = models.load_model(os.path.join(path, "model.keras"))
        meta = joblib.load(os.path.join(path, "meta.joblib"))
        self.le.classes_ = np.array(meta["classes"])
        self.task = meta["task"]
        self.max_tokens = meta["max_tokens"]
        self.seq_len = meta["seq_len"]
        return self
