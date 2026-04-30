#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   feature_select.py
@Time    :   2021/05/23 14:46:37
@Author  :   Shanto Roy 
@Version :   2.0
@Contact :   sroy10@uh.edu
@License :   (C)Copyright 2020-2021, Shanto Roy
@Desc    :   UI Layer for Feature Selection - Handles Streamlit interactions only
'''

import streamlit as st
import pandas as pd
import os
import sys

from core.data_loader import DataLoader
from core.feature_selector import (
    FeatureSelector,
    FeatureSelectionResult,
    prepare_data_for_feature_selection,
    filter_numeric_columns,
    AVAILABLE_METHODS
)


def render_feature_selection_ui(df: pd.DataFrame = None) -> None:
    if df is None:
        data_loader = DataLoader()
        try:
            df = data_loader.load_temp_data("test.csv")
        except FileNotFoundError:
            st.error("请先上传 CSV 文件！")
            return
    
    st.subheader("特征重要性分析")
    st.write(f"数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")
    
    df_processed = _prepare_data_for_selection(df)
    
    consider_features = st.sidebar.selectbox(
        '选择特征方式', 
        ["All", "Select Features"],
        format_func=lambda x: "使用所有特征" if x == "All" else "手动选择特征"
    )
    
    if consider_features == "All":
        col_names = list(df_processed.columns)
    else:
        col_names = _select_features_manually(df_processed)
    
    if len(col_names) < 2:
        st.error("请至少选择两列特征（包含目标列）！")
        return
    
    df_selected = df_processed[col_names]
    st.write("### 选择的特征:")
    st.dataframe(df_selected.head(10), use_container_width=True)
    
    try:
        X, Y, col_names = prepare_data_for_feature_selection(df_processed, col_names)
    except Exception as e:
        st.error(f"数据准备失败: {e}")
        return
    
    select_method = st.sidebar.selectbox(
        '选择特征重要性分析方法', 
        AVAILABLE_METHODS,
        format_func=_format_method_name
    )
    
    _run_feature_selection(X, Y, col_names, select_method)


def _prepare_data_for_selection(df: pd.DataFrame) -> pd.DataFrame:
    try:
        df_without_obj = df.select_dtypes(exclude=['object'])
        if "os" in df.columns:
            df_processed = pd.concat([df_without_obj, df["os"]], axis=1)
        else:
            df_processed = df_without_obj
        return df_processed
    except Exception as e:
        st.warning(f"数据预处理警告: {e}")
        return df


def _select_features_manually(df: pd.DataFrame) -> list:
    st.sidebar.write("### 特征选择")
    col_names = []
    feature_list = list(df.columns)
    for col_name in feature_list:
        check_box = st.sidebar.checkbox(col_name, value=True)
        if check_box:
            col_names.append(col_name)
    return col_names


def _format_method_name(method: str) -> str:
    method_names = {
        "Random Forest": "随机森林 (Random Forest)",
        "ExtraTree": "极端随机树 (Extra Trees)",
        "XGBoost": "XGBoost"
    }
    return method_names.get(method, method)


def _run_feature_selection(
    X: list, 
    Y: list, 
    col_names: list, 
    method: str
) -> None:
    selector = FeatureSelector()
    
    try:
        if method == "Random Forest":
            result = selector.select_with_random_forest(X, Y, col_names)
        
        elif method == "ExtraTree":
            result = selector.select_with_extra_trees(X, Y, col_names)
        
        elif method == "XGBoost":
            result = selector.select_with_xgboost(X, Y, col_names)
        
        _display_feature_selection_results(result)
        
    except Exception as e:
        st.error(f"特征选择失败: {e}")
        st.info("提示: 请确保目标列（最后一列）是分类变量，且其他列是数值型。")


def _display_feature_selection_results(result: FeatureSelectionResult) -> None:
    st.write(f"### {result.method_name} 特征重要性分析结果")
    st.write("---")
    
    st.write("**特征重要性排序:**")
    importance_df = result.get_plot_dataframe()
    st.dataframe(importance_df, use_container_width=True)
    
    top_n = min(5, len(importance_df))
    st.write(f"**前 {top_n} 个最重要的特征:**")
    top_features = result.get_top_features(top_n)
    for i, feature in enumerate(top_features, 1):
        importance = result.sorted_importance[feature]
        st.write(f"{i}. **{feature}**: {importance:.4f}")
    
    st.write("**特征重要性图表:**")
    fig = result.create_importance_plot()
    st.plotly_chart(fig, use_container_width=True)


def st_feature_selection():
    render_feature_selection_ui()
