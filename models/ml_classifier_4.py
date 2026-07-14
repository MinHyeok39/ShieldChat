"""자체 데이터셋 기반 검열 분류기 (이진/다중 자동 판별, 8:2 split)"""
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from data_split_6 import group_split


class MLCensorClassifier:
    """sklearn 기반. text 컬럼과 label 컬럼을 가진 CSV/DataFrame으로 학습."""

    def __init__(self, model_type: str = "logreg"):
        self.model_type = model_type
        self.pipeline = None
        self.classes_ = None
        self.task = None  # 'binary' or 'multiclass'

    def _build(self):
        clf = (LogisticRegression(max_iter=1000)
               if self.model_type == "logreg" else LinearSVC())
        return Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("clf", clf),
        ])

    def train(self, df, text_col="text", label_col="label"):
        self.classes_ = sorted(df[label_col].unique())
        self.task = "binary" if len(self.classes_) == 2 else "multiclass"
        print(f"[분류 유형] {self.task} / 클래스: {self.classes_}")

        # ---- 여기서 그룹 분할 ----
        train_df, test_df = group_split(df, text_col, label_col)
        X_train, y_train = train_df[text_col].astype(str), train_df[label_col]
        X_test,  y_test  = test_df[text_col].astype(str),  test_df[label_col]

        self.pipeline = self._build()
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_test)
        print(f"[정확도] {accuracy_score(y_test, y_pred):.4f}")
        print(classification_report(y_test, y_pred))
        return self

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.pipeline.predict(texts)

    def save(self, path="ml_censor_model.joblib"):
        joblib.dump({"pipeline": self.pipeline,
                     "classes": self.classes_, "task": self.task}, path)

    def load(self, path="ml_censor_model.joblib"):
        obj = joblib.load(path)
        self.pipeline, self.classes_, self.task = (
            obj["pipeline"], obj["classes"], obj["task"])
        return self
