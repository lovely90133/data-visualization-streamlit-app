#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   classification.py
@Time    :   2021/05/23 20:16:23
@Author  :   Shanto Roy 
@Version :   2.0
@Contact :   sroy10@uh.edu
@License :   (C)Copyright 2020-2021, Shanto Roy
@Desc    :   UI Layer for Classification - Handles Streamlit interactions only
'''

import streamlit as st
import pandas as pd
import plotly.express as px
import os
import sys

from core.data_loader import DataLoader
from core.classifier import (
    Classifier,
    preprocess_data,
    ClassifierResult,
    AVAILABLE_MODELS
)


def render_classification_ui(df: pd.DataFrame = None) -> None:
    if df is None:
        data_loader = DataLoader()
        try:
            df = data_loader.load_temp_data("test.csv")
        except FileNotFoundError:
            st.error("请先上传 CSV 文件！")
            return
    
    st.subheader("分类模型训练")
    st.write(f"数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")
    
    col_names = _select_features(df)
    
    try:
        df_selected = df[col_names]
        st.write("### 选择的特征:")
        st.dataframe(df_selected.head(10), use_container_width=True)
    except Exception as e:
        st.warning(f"特征选择警告: {e}")
        return
    
    if len(col_names) < 2:
        st.error("请至少选择两列特征（包含目标列）！")
        return
    
    x_iloc_list = list(range(0, len(col_names) - 1))
    y_iloc = len(col_names) - 1
    
    test_size = st.sidebar.slider(
        "测试集比例 (默认 0.2)", 
        0.0, 0.4, 0.2, 0.1
    )
    
    try:
        X_train, X_test, y_train, y_test = preprocess_data(
            df_selected, x_iloc_list, y_iloc, test_size
        )
    except Exception as e:
        st.error(f"数据预处理失败: {e}")
        return
    
    st.sidebar.write("### 模型选择")
    model_choice = st.sidebar.selectbox(
        '选择分类模型', 
        AVAILABLE_MODELS,
        format_func=_format_model_name
    )
    
    classifier = Classifier(X_train, X_test, y_train, y_test)
    
    _train_and_display_model(classifier, model_choice)


def _select_features(df: pd.DataFrame) -> list:
    st.sidebar.write("### 特征选择")
    st.sidebar.write("从数据集中选择列名")
    
    col_names = []
    feature_list = list(df.columns)
    
    for col_name in feature_list:
        check_box = st.sidebar.checkbox(col_name, value=True)
        if check_box:
            col_names.append(col_name)
    
    return col_names


def _format_model_name(model: str) -> str:
    model_names = {
        "LR": "逻辑回归 (Logistic Regression)",
        "KNN": "K近邻 (K-Neighbors)",
        "SVM": "支持向量机 (SVM)",
        "NB": "朴素贝叶斯 (Naive Bayes)",
        "DT": "决策树 (Decision Tree)",
        "RF": "随机森林 (Random Forest)"
    }
    return model_names.get(model, model)


def _train_and_display_model(classifier: Classifier, model_choice: str) -> None:
    try:
        if model_choice == "LR":
            result = classifier.train_logistic_regression()
        
        elif model_choice == "KNN":
            result = classifier.train_knn()
        
        elif model_choice == "SVM":
            kernel_choice = st.sidebar.selectbox(
                '选择核函数类型',
                ["linear", "rbf"],
                format_func=lambda x: "线性核" if x == "linear" else "径向基函数 (RBF)"
            )
            result = classifier.train_svm(kernel_choice)
        
        elif model_choice == "NB":
            result = classifier.train_naive_bayes()
        
        elif model_choice == "DT":
            result = classifier.train_decision_tree()
        
        elif model_choice == "RF":
            result = classifier.train_random_forest()
        
        _display_classification_results(result)
        
    except Exception as e:
        st.error(f"模型训练失败: {e}")
        st.info("提示: 请确保选择的特征适合所选模型，且目标列是分类变量。")


def _display_classification_results(result: ClassifierResult) -> None:
    st.write("\n")
    st.write("---")
    st.write(f"### {result.model_name} 分类器 ###")
    st.write("---")
    
    st.write('**分类报告:** ')
    st.dataframe(result.get_report_df(), use_container_width=True)
    
    st.write('**混淆矩阵:** ')
    st.dataframe(result.get_confusion_matrix_df(), use_container_width=True)
    
    st.write(f'**准确率: {result.accuracy * 100:.2f}%**')
    
    _display_classification_report_plot(result)


def _display_classification_report_plot(result: ClassifierResult) -> None:
    try:
        clf_report_df = pd.DataFrame(result.classification_report_dict).iloc[:-1, :].T
        fig = px.imshow(clf_report_df, title="分类报告热力图")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"无法生成可视化报告: {e}")


def st_classification():
    render_classification_ui()
