#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   classifier.py
@Time    :   2026/04/30
@Author  :   Data Visualization App
@Version :   1.0
@Desc    :   Classification Core Logic - Pure ML algorithms, no UI dependencies
'''

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


def preprocess_data(
    dataset: pd.DataFrame,
    x_iloc_list: list,
    y_iloc: int,
    test_size: float = 0.2,
    random_state: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = dataset.iloc[:, x_iloc_list].values
    y = dataset.iloc[:, y_iloc].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    
    return X_train, X_test, y_train, y_test


def calculate_accuracy(confusion_matrix_data: np.ndarray) -> float:
    sum_diag, total = 0, 0
    for i in range(len(confusion_matrix_data)):
        for j in range(len(confusion_matrix_data[0])):
            if i == j:
                sum_diag += confusion_matrix_data[i, j]
            total += confusion_matrix_data[i, j]
    return sum_diag / total if total > 0 else 0.0


class ClassifierResult:
    def __init__(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model: Any = None,
        model_path: Optional[str] = None
    ):
        self.model_name = model_name
        self.y_true = y_true
        self.y_pred = y_pred
        self.model = model
        self.model_path = model_path
        
        self._classification_report = None
        self._confusion_matrix = None
        self._accuracy = None
    
    @property
    def classification_report_dict(self) -> Dict[str, Any]:
        if self._classification_report is None:
            self._classification_report = classification_report(
                self.y_true, self.y_pred, output_dict=True
            )
        return self._classification_report
    
    @property
    def confusion_matrix_data(self) -> np.ndarray:
        if self._confusion_matrix is None:
            self._confusion_matrix = confusion_matrix(self.y_true, self.y_pred)
        return self._confusion_matrix
    
    @property
    def accuracy(self) -> float:
        if self._accuracy is None:
            self._accuracy = calculate_accuracy(self.confusion_matrix_data)
        return self._accuracy
    
    def get_report_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.classification_report_dict)
    
    def get_confusion_matrix_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.confusion_matrix_data)


class Classifier:
    def __init__(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        model_dir: str = "model"
    ):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.model_dir = model_dir
        self._ensure_model_dir()
    
    def _ensure_model_dir(self) -> None:
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
    
    def _save_model(self, model, model_name: str) -> str:
        model_path = os.path.join(self.model_dir, f"{model_name}.sav")
        joblib.dump(model, model_path)
        return model_path
    
    def train_logistic_regression(self) -> ClassifierResult:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression()
        model.fit(self.X_train, self.y_train)
        model_path = self._save_model(model, "lr")
        y_pred = model.predict(self.X_test)
        return ClassifierResult(
            model_name="Logistic Regression",
            y_true=self.y_test,
            y_pred=y_pred,
            model=model,
            model_path=model_path
        )
    
    def train_knn(self) -> ClassifierResult:
        from sklearn.neighbors import KNeighborsClassifier
        model = KNeighborsClassifier()
        model.fit(self.X_train, self.y_train)
        model_path = self._save_model(model, "knn")
        y_pred = model.predict(self.X_test)
        return ClassifierResult(
            model_name="K-Neighbors",
            y_true=self.y_test,
            y_pred=y_pred,
            model=model,
            model_path=model_path
        )
    
    def train_svm(self, kernel_type: str = "rbf") -> ClassifierResult:
        from sklearn.svm import SVC
        model = SVC(kernel=kernel_type)
        model.fit(self.X_train, self.y_train)
        model_path = self._save_model(model, "svm")
        y_pred = model.predict(self.X_test)
        return ClassifierResult(
            model_name=f"Support Vector ({kernel_type})",
            y_true=self.y_test,
            y_pred=y_pred,
            model=model,
            model_path=model_path
        )
    
    def train_naive_bayes(self) -> ClassifierResult:
        from sklearn.naive_bayes import GaussianNB
        model = GaussianNB()
        model.fit(self.X_train, self.y_train)
        model_path = self._save_model(model, "nb")
        y_pred = model.predict(self.X_test)
        return ClassifierResult(
            model_name="Naive Bayes",
            y_true=self.y_test,
            y_pred=y_pred,
            model=model,
            model_path=model_path
        )
    
    def train_decision_tree(self) -> ClassifierResult:
        from sklearn.tree import DecisionTreeClassifier
        model = DecisionTreeClassifier()
        model.fit(self.X_train, self.y_train)
        model_path = self._save_model(model, "tree")
        y_pred = model.predict(self.X_test)
        return ClassifierResult(
            model_name="Decision Tree",
            y_true=self.y_test,
            y_pred=y_pred,
            model=model,
            model_path=model_path
        )
    
    def train_random_forest(
        self,
        n_estimators: int = 10,
        criterion: str = 'entropy'
    ) -> ClassifierResult:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=n_estimators, criterion=criterion)
        model.fit(self.X_train, self.y_train)
        model_path = self._save_model(model, "rf")
        y_pred = model.predict(self.X_test)
        return ClassifierResult(
            model_name="Random Forest",
            y_true=self.y_test,
            y_pred=y_pred,
            model=model,
            model_path=model_path
        )


def train_logistic_regression(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray
) -> ClassifierResult:
    classifier = Classifier(X_train, X_test, y_train, y_test)
    return classifier.train_logistic_regression()


def train_knn(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray
) -> ClassifierResult:
    classifier = Classifier(X_train, X_test, y_train, y_test)
    return classifier.train_knn()


def train_svm(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    kernel_type: str = "rbf"
) -> ClassifierResult:
    classifier = Classifier(X_train, X_test, y_train, y_test)
    return classifier.train_svm(kernel_type)


def train_naive_bayes(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray
) -> ClassifierResult:
    classifier = Classifier(X_train, X_test, y_train, y_test)
    return classifier.train_naive_bayes()


def train_decision_tree(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray
) -> ClassifierResult:
    classifier = Classifier(X_train, X_test, y_train, y_test)
    return classifier.train_decision_tree()


def train_random_forest(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray
) -> ClassifierResult:
    classifier = Classifier(X_train, X_test, y_train, y_test)
    return classifier.train_random_forest()


AVAILABLE_MODELS = ["LR", "KNN", "SVM", "NB", "DT", "RF"]
