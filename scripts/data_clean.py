#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   data_clean.py
@Time    :   2021/05/16
@Author  :   Shanto Roy 
@Version :   2.0
@Contact :   sroy10@uh.edu
@License :   (C)Copyright 2020-2021, Shanto Roy
@Desc    :   UI Layer for Data Cleaning - Handles Streamlit interactions only
'''

import streamlit as st
import pandas as pd
import os
import sys

from core.data_loader import DataLoader
from core.data_cleaner import (
    DataCleaner,
    get_data_summary,
    AVAILABLE_CLEANING_STRATEGIES
)


def render_data_cleaning_ui(df: pd.DataFrame = None) -> pd.DataFrame:
    if df is None:
        data_loader = DataLoader()
        try:
            df = data_loader.load_temp_data("test.csv")
        except FileNotFoundError:
            st.error("请先上传 CSV 文件！")
            return None
    
    if 'cleaned_df' not in st.session_state:
        st.session_state.cleaned_df = df.copy()
    
    cleaner = DataCleaner(st.session_state.cleaned_df)
    
    st.subheader("数据清洗")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 数据概览", 
        "🔧 缺失值处理", 
        "📈 异常值处理", 
        "⚖️ 数据标准化", 
        "💾 保存结果"
    ])
    
    with tab1:
        _render_data_overview(st.session_state.cleaned_df)
    
    with tab2:
        _render_missing_values_handler(cleaner)
    
    with tab3:
        _render_outlier_handler(cleaner)
    
    with tab4:
        _render_normalization_handler(cleaner)
    
    with tab5:
        _render_save_results()
    
    return st.session_state.cleaned_df


def _render_data_overview(df: pd.DataFrame) -> None:
    st.write("### 数据概览")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总行数", df.shape[0])
    with col2:
        st.metric("总列数", df.shape[1])
    with col3:
        st.metric("总数据点", df.shape[0] * df.shape[1])
    
    summary = get_data_summary(df)
    
    st.write("**数据类型:**")
    st.dataframe(summary['data_types'], use_container_width=True)
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.write("**缺失值统计:**")
        if not summary['missing_summary'].empty:
            st.dataframe(summary['missing_summary'], use_container_width=True)
        else:
            st.success("没有缺失值！")
    
    with col_b:
        st.write("**重复行统计:**")
        st.metric("重复行数", summary['duplicate_count'])
        if summary['duplicate_count'] > 0:
            if st.button("删除重复行", key="drop_duplicates"):
                st.session_state.cleaned_df = st.session_state.cleaned_df.drop_duplicates()
                st.success(f"已删除 {summary['duplicate_count']} 行重复数据")
                st.rerun()
    
    st.write("**基本统计信息:**")
    st.dataframe(summary['basic_stats'], use_container_width=True)
    
    st.write("**前 10 行数据预览:**")
    st.dataframe(df.head(10), use_container_width=True)


def _render_missing_values_handler(cleaner: DataCleaner) -> None:
    st.write("### 缺失值处理")
    
    missing_summary = cleaner.get_missing_summary()
    
    if missing_summary.empty:
        st.success("没有缺失值需要处理！")
        return
    
    st.write("**当前缺失值情况:**")
    st.dataframe(missing_summary, use_container_width=True)
    
    st.write("---")
    st.write("**处理选项:**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**删除策略:**")
        drop_threshold = st.slider(
            "删除缺失值比例超过此阈值的列", 
            0.0, 1.0, 0.5, 0.1,
            key="drop_col_threshold"
        )
        
        if st.button("删除高缺失值列", key="drop_missing_cols"):
            cleaner.drop_missing_columns(threshold=drop_threshold)
            st.session_state.cleaned_df = cleaner.get_cleaned_data()
            st.success("已删除高缺失值列")
            st.rerun()
        
        if st.button("删除含缺失值的行", key="drop_missing_rows"):
            cleaner.drop_missing_rows()
            st.session_state.cleaned_df = cleaner.get_cleaned_data()
            st.success("已删除含缺失值的行")
            st.rerun()
    
    with col2:
        st.write("**填充策略:**")
        
        numeric_strategy = st.selectbox(
            "数值列填充方式",
            AVAILABLE_CLEANING_STRATEGIES['numeric_fill'],
            format_func=lambda x: {
                'mean': '均值填充',
                'median': '中位数填充', 
                'mode': '众数填充'
            }.get(x, x),
            key="numeric_fill_strategy"
        )
        
        categorical_strategy = st.selectbox(
            "分类列填充方式",
            AVAILABLE_CLEANING_STRATEGIES['categorical_fill'],
            format_func=lambda x: {
                'mode': '众数填充',
                'constant': '常量填充 (Unknown)'
            }.get(x, x),
            key="categorical_fill_strategy"
        )
        
        if st.button("填充缺失值", key="fill_missing"):
            cleaner.fill_missing_numeric(strategy=numeric_strategy)
            cleaner.fill_missing_categorical(strategy=categorical_strategy)
            st.session_state.cleaned_df = cleaner.get_cleaned_data()
            st.success("已填充缺失值")
            st.rerun()


def _render_outlier_handler(cleaner: DataCleaner) -> None:
    st.write("### 异常值处理")
    
    numeric_cols = st.session_state.cleaned_df.select_dtypes(include=['number']).columns.tolist()
    
    if not numeric_cols:
        st.warning("没有数值型列可以处理异常值！")
        return
    
    method = st.radio(
        "选择异常值检测方法",
        AVAILABLE_CLEANING_STRATEGIES['outlier_method'],
        format_func=lambda x: {
            'zscore': 'Z-score 方法 (基于标准差)',
            'iqr': 'IQR 方法 (四分位距)'
        }.get(x, x),
        key="outlier_method"
    )
    
    if method == 'zscore':
        threshold = st.slider(
            "Z-score 阈值 (超过此值视为异常值)",
            1.0, 5.0, 3.0, 0.5,
            key="zscore_threshold"
        )
    else:
        threshold = st.slider(
            "IQR 因子",
            1.0, 3.0, 1.5, 0.1,
            key="iqr_factor"
        )
    
    cols_to_process = st.multiselect(
        "选择要处理的列 (留空则处理所有数值列)",
        numeric_cols,
        key="outlier_cols"
    )
    
    if st.button("移除异常值", key="remove_outliers"):
        cols = cols_to_process if cols_to_process else None
        if method == 'zscore':
            cleaner.remove_outliers_zscore(columns=cols, threshold=threshold)
        else:
            cleaner.remove_outliers_iqr(columns=cols, factor=threshold)
        
        st.session_state.cleaned_df = cleaner.get_cleaned_data()
        st.success("已移除异常值")
        st.rerun()


def _render_normalization_handler(cleaner: DataCleaner) -> None:
    st.write("### 数据标准化/归一化")
    
    numeric_cols = st.session_state.cleaned_df.select_dtypes(include=['number']).columns.tolist()
    
    if not numeric_cols:
        st.warning("没有数值型列可以标准化！")
        return
    
    method = st.radio(
        "选择标准化方法",
        AVAILABLE_CLEANING_STRATEGIES['normalization_method'],
        format_func=lambda x: {
            'minmax': 'Min-Max 归一化 (缩放到 [0, 1])',
            'standard': 'Z-score 标准化 (均值为 0, 标准差为 1)'
        }.get(x, x),
        key="normalization_method"
    )
    
    cols_to_process = st.multiselect(
        "选择要标准化的列 (留空则处理所有数值列)",
        numeric_cols,
        key="normalize_cols"
    )
    
    if st.button("应用标准化", key="apply_normalization"):
        cols = cols_to_process if cols_to_process else None
        if method == 'minmax':
            cleaner.normalize_minmax(columns=cols)
        else:
            cleaner.normalize_standard(columns=cols)
        
        st.session_state.cleaned_df = cleaner.get_cleaned_data()
        st.success("已应用标准化")
        st.rerun()


def _render_save_results() -> None:
    st.write("### 保存清洗后的数据")
    
    st.write("**当前数据预览:**")
    st.dataframe(st.session_state.cleaned_df.head(10), use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        file_name = st.text_input("文件名", "cleaned_data.csv", key="save_filename")
        
        if st.button("保存到临时目录", key="save_temp"):
            data_loader = DataLoader()
            save_path = os.path.join(data_loader.temp_dir, file_name)
            st.session_state.cleaned_df.to_csv(save_path, index=False)
            st.success(f"数据已保存到: {save_path}")
    
    with col2:
        st.write("**或覆盖当前工作数据:**")
        if st.button("覆盖 test.csv (用于后续分析)", key="override_test"):
            data_loader = DataLoader()
            save_path = os.path.join(data_loader.temp_dir, "test.csv")
            st.session_state.cleaned_df.to_csv(save_path, index=False)
            st.success("已覆盖 test.csv，可以继续进行可视化和分析！")


def st_data_cleanup():
    render_data_cleaning_ui()
