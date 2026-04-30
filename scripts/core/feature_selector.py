#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   feature_selector.py
@Time    :   2026/04/30
@Author  :   Data Visualization App
@Version :   1.0
@Desc    :   Feature Selection Core Logic - Pure ML algorithms, no UI dependencies
'''

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import plotly.graph_objects as go
import plotly.express as px


class FeatureSelectionResult:
    def __init__(
        self,
        method_name: str,
        feature_names: List[str],
        importances: np.ndarray,
        model: Any = None
    ):
        self.method_name = method_name
        self.feature_names = feature_names
        self.importances = importances
        self.model = model
        
        self._importance_dict = None
        self._sorted_importance = None
    
    @property
    def importance_dict(self) -> Dict[str, float]:
        if self._importance_dict is None:
            self._importance_dict = {
                name: imp for name, imp in zip(self.feature_names, self.importances)
            }
        return self._importance_dict
    
    @property
    def sorted_importance(self) -> Dict[str, float]:
        if self._sorted_importance is None:
            self._sorted_importance = dict(
                sorted(self.importance_dict.items(), key=lambda item: item[1], reverse=True)
            )
        return self._sorted_importance
    
    def get_plot_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.sorted_importance.items(),
            columns=["Features", "Importance"]
        )
    
    def create_importance_plot(self) -> go.Figure:
        plot_df = self.get_plot_dataframe()
        fig = px.bar(
            plot_df,
            x="Features",
            y="Importance",
            title=f"Feature Importance - {self.method_name}"
        )
        fig.update_layout(
            xaxis_title="Features",
            yaxis_title="Importance",
            xaxis_tickangle=-45
        )
        return fig
    
    def get_top_features(self, n: int = 5) -> List[str]:
        return list(self.sorted_importance.keys())[:n]


class FeatureSelector:
    def __init__(self, random_state: int = 0):
        self.random_state = random_state
    
    def select_with_random_forest(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        feature_names: List[str],
        n_estimators: int = 100
    ) -> FeatureSelectionResult:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=n_estimators)
        model.fit(X, Y)
        return FeatureSelectionResult(
            method_name="Random Forest",
            feature_names=feature_names[:-1],
            importances=model.feature_importances_,
            model=model
        )
    
    def select_with_extra_trees(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        feature_names: List[str],
        n_estimators: int = 100
    ) -> FeatureSelectionResult:
        from sklearn.ensemble import ExtraTreesClassifier
        model = ExtraTreesClassifier(n_estimators=n_estimators)
        model.fit(X, Y)
        return FeatureSelectionResult(
            method_name="Extra Trees",
            feature_names=feature_names[:-1],
            importances=model.feature_importances_,
            model=model
        )
    
    def select_with_xgboost(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        feature_names: List[str]
    ) -> FeatureSelectionResult:
        from xgboost import XGBClassifier
        model = XGBClassifier(random_state=self.random_state)
        model.fit(X, Y)
        return FeatureSelectionResult(
            method_name="XGBoost",
            feature_names=feature_names[:-1],
            importances=model.feature_importances_,
            model=model
        )


def calculate_feature_importance(
    model: Any,
    feature_names: List[str]
) -> Dict[str, float]:
    importance = {}
    for name, imp in zip(feature_names, list(model.feature_importances_)):
        importance[name] = imp
    return dict(sorted(importance.items(), key=lambda item: item[1], reverse=True))


def select_features_random_forest(
    X: np.ndarray,
    Y: np.ndarray,
    feature_names: List[str]
) -> FeatureSelectionResult:
    selector = FeatureSelector()
    return selector.select_with_random_forest(X, Y, feature_names)


def select_features_extra_trees(
    X: np.ndarray,
    Y: np.ndarray,
    feature_names: List[str]
) -> FeatureSelectionResult:
    selector = FeatureSelector()
    return selector.select_with_extra_trees(X, Y, feature_names)


def select_features_xgboost(
    X: np.ndarray,
    Y: np.ndarray,
    feature_names: List[str]
) -> FeatureSelectionResult:
    selector = FeatureSelector()
    return selector.select_with_xgboost(X, Y, feature_names)


def prepare_data_for_feature_selection(
    df: pd.DataFrame,
    col_names: List[str]
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    df_selected = df[col_names]
    array = df_selected.values
    X = array[:, 0:len(col_names) - 1]
    Y = array[:, len(col_names) - 1]
    return X, Y, col_names


def filter_numeric_columns(
    df: pd.DataFrame,
    exclude_types: List[str] = ['object'],
    keep_columns: List[str] = None
) -> pd.DataFrame:
    df_without_obj = df.select_dtypes(exclude=exclude_types)
    if keep_columns:
        for col in keep_columns:
            if col in df.columns and col not in df_without_obj.columns:
                df_without_obj = pd.concat([df_without_obj, df[col]], axis=1)
    return df_without_obj


AVAILABLE_METHODS = ["Random Forest", "ExtraTree", "XGBoost"]
