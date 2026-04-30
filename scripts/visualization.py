#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   visualization.py
@Time    :   2021/05/16 18:12:14
@Author  :   Shanto Roy 
@Version :   2.0
@Contact :   sroy10@uh.edu
@License :   (C)Copyright 2020-2021, Shanto Roy
@Desc    :   UI Layer for Data Visualization - Handles Streamlit interactions only
'''

import streamlit as st
import pandas as pd
import os
import sys

from core.data_loader import DataLoader, get_column_list
from core.visualizer import (
    OneFeatureVisualizer,
    TwoFeaturesVisualizer,
    ThreeFeaturesVisualizer,
    AVAILABLE_PLOTS_ONE_FEATURE,
    AVAILABLE_PLOTS_TWO_FEATURES,
    AVAILABLE_PLOTS_THREE_FEATURES
)


def render_visualization_ui(df: pd.DataFrame = None) -> None:
    if df is None:
        data_loader = DataLoader()
        try:
            df = data_loader.load_temp_data("test.csv")
        except FileNotFoundError:
            st.error("请先上传 CSV 文件！")
            return
    
    column_list = get_column_list(df)
    
    st.subheader("数据可视化")
    st.write(f"数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")
    
    target_feature_no = st.sidebar.selectbox(
        '选择目标特征数量', ["One", "Two", "Three", "All"]
    )
    
    if target_feature_no == 'One':
        _render_one_feature_visualization(df, column_list)
    
    elif target_feature_no == 'Two':
        _render_two_features_visualization(df, column_list)
    
    elif target_feature_no == 'Three':
        _render_three_features_visualization(df, column_list)
    
    elif target_feature_no == 'All':
        _render_all_features_overview(df)


def _render_one_feature_visualization(df: pd.DataFrame, column_list: list) -> None:
    st.sidebar.write("选择一个特征列")
    x_col_name = st.sidebar.selectbox('选择 X 轴列', column_list)
    
    plot_type = st.sidebar.selectbox('选择图表类型', AVAILABLE_PLOTS_ONE_FEATURE)
    
    st.write(f"### 单特征分析: {x_col_name}")
    
    visualizer = OneFeatureVisualizer(df, x_col_name)
    
    if plot_type == "bar":
        fig = visualizer.create_bar_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("柱状图展示各类别数据的数量分布")
    
    elif plot_type == "pi":
        fig = visualizer.create_pie_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("饼图展示各类别数据的占比")
    
    elif plot_type == "histogram":
        fig = visualizer.create_histogram_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("直方图展示数据的频率分布")


def _render_two_features_visualization(df: pd.DataFrame, column_list: list) -> None:
    st.sidebar.write("选择两个特征列查看关系")
    x_col_name = st.sidebar.selectbox('选择 X 轴列', column_list)
    y_col_name = st.sidebar.selectbox('选择 Y 轴列', column_list)
    
    plot_type = st.sidebar.selectbox('选择图表类型', AVAILABLE_PLOTS_TWO_FEATURES)
    
    st.write(f"### 双特征分析: {x_col_name} vs {y_col_name}")
    
    visualizer = TwoFeaturesVisualizer(df, x_col_name, y_col_name)
    
    if plot_type == "box":
        fig = visualizer.create_box_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("箱线图展示数据的分布、中位数和异常值")
    
    elif plot_type == "violin":
        fig = visualizer.create_violin_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("小提琴图结合了箱线图和核密度估计")
    
    elif plot_type == "scatter":
        fig = visualizer.create_scatter_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("散点图展示两个变量之间的关系")
    
    elif plot_type == "bar":
        fig = visualizer.create_stacked_bar_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("堆叠柱状图展示交叉分类的数据分布")


def _render_three_features_visualization(df: pd.DataFrame, column_list: list) -> None:
    st.sidebar.write("选择两个特征列查看关系")
    x_col_name = st.sidebar.selectbox('选择 X 轴列', column_list)
    y_col_name = st.sidebar.selectbox('选择 Y 轴列', column_list)
    
    st.sidebar.write("选择分类列")
    category_col_name = st.sidebar.selectbox('选择分类列', column_list)
    
    plot_type = st.sidebar.selectbox('选择图表类型', AVAILABLE_PLOTS_THREE_FEATURES)
    
    st.write(f"### 三特征分析: {x_col_name} vs {y_col_name} (按 {category_col_name} 分类)")
    
    visualizer = ThreeFeaturesVisualizer(df, x_col_name, y_col_name, category_col_name)
    
    if plot_type == "scatter":
        fig = visualizer.create_scatter_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("分类散点图按第三维度着色展示数据")
    
    elif plot_type == "line":
        fig = visualizer.create_line_plot()
        st.plotly_chart(fig, use_container_width=True)
        st.info("折线图展示趋势和模式")


def _render_all_features_overview(df: pd.DataFrame) -> None:
    st.write("### 数据概览")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**数据形状:**")
        st.write(f"- 行数: {df.shape[0]}")
        st.write(f"- 列数: {df.shape[1]}")
        
        st.write("**列名:**")
        for i, col in enumerate(df.columns):
            st.write(f"{i+1}. {col}")
    
    with col2:
        st.write("**数据类型:**")
        dtype_df = pd.DataFrame({
            '列名': df.columns,
            '类型': df.dtypes.astype(str).values
        })
        st.dataframe(dtype_df, use_container_width=True)
    
    st.write("**基本统计信息:**")
    st.dataframe(df.describe(), use_container_width=True)
    
    st.write("**前 10 行数据:**")
    st.dataframe(df.head(10), use_container_width=True)


def st_data_visualization():
    render_visualization_ui()
