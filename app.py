#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   app.py
@Time    :   2021/05/16 18:11:21
@Author  :   Shanto Roy 
@Version :   2.0
@Contact :   sroy10@uh.edu
@License :   (C)Copyright 2020-2021, Shanto Roy
@Desc    :   Main Application Entry Point - Handles navigation and state management only
'''

import streamlit as st
import os
import sys

sys.path.append('scripts/')

from core.data_loader import DataLoader, try_read_file, preview_data
from visualization import render_visualization_ui, st_data_visualization
from classification import render_classification_ui, st_classification
from feature_select import render_feature_selection_ui, st_feature_selection
from data_clean import render_data_cleaning_ui, st_data_cleanup


st.set_page_config(
    page_title="数据可视化与分析平台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


PAGE_OPTIONS = {
    "📁 上传数据": "upload",
    "🧹 数据清洗": "cleanup",
    "📊 数据可视化": "visualization",
    "🔍 特征重要性": "feature_selection",
    "🤖 分类模型": "classification"
}


def main():
    _init_session_state()
    _render_sidebar()
    _render_main_content()


def _init_session_state():
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "upload"
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'data_loader' not in st.session_state:
        st.session_state.data_loader = DataLoader()


def _render_sidebar():
    st.sidebar.title("📊 控制面板")
    st.sidebar.info("数据可视化与机器学习分析平台")
    
    selected_page = st.sidebar.radio(
        "选择功能模块",
        list(PAGE_OPTIONS.keys()),
        format_func=lambda x: x
    )
    
    st.session_state.current_page = PAGE_OPTIONS[selected_page]
    
    _render_sidebar_status()


def _render_sidebar_status():
    st.sidebar.markdown("---")
    st.sidebar.subheader("📋 状态")
    
    temp_file = os.path.join("temp_data", "test.csv")
    if os.path.exists(temp_file):
        st.sidebar.success("✅ 数据已加载")
        
        try:
            df = st.session_state.data_loader.load_temp_data("test.csv")
            st.sidebar.write(f"- 行数: {df.shape[0]}")
            st.sidebar.write(f"- 列数: {df.shape[1]}")
            st.session_state.data_loaded = True
        except Exception as e:
            st.sidebar.warning(f"⚠️ 数据读取问题: {e}")
            st.session_state.data_loaded = False
    else:
        st.sidebar.warning("⚠️ 请先上传数据")
        st.session_state.data_loaded = False


def _render_main_content():
    page = st.session_state.current_page
    
    st.title("📊 数据可视化与分析平台")
    st.markdown("---")
    
    if page == "upload":
        _render_upload_page()
    elif page == "cleanup":
        _render_cleanup_page()
    elif page == "visualization":
        _render_visualization_page()
    elif page == "feature_selection":
        _render_feature_selection_page()
    elif page == "classification":
        _render_classification_page()


def _render_upload_page():
    st.header("📁 上传 CSV/Excel 文件")
    
    uploaded_file = st.file_uploader(
        "选择要上传的文件",
        accept_multiple_files=False,
        type=("csv", "xls", "xlsx")
    )
    
    if uploaded_file is not None:
        try:
            data = try_read_file(uploaded_file, uploaded_file.name)
            
            if data is not None:
                st.success(f"✅ 文件 `{uploaded_file.name}` 上传成功！")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("总行数", data.shape[0])
                with col2:
                    st.metric("总列数", data.shape[1])
                with col3:
                    st.metric("文件大小", f"{uploaded_file.size / 1024:.2f} KB")
                
                st.subheader("📋 数据预览（前 10 行）")
                st.dataframe(preview_data(data, 10), use_container_width=True)
                
                st.subheader("📊 基本统计信息")
                st.dataframe(data.describe(), use_container_width=True)
                
                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button("💾 保存数据并继续", type="primary", use_container_width=True):
                        save_path = st.session_state.data_loader.save_temp_file(
                            uploaded_file, "test.csv"
                        )
                        st.session_state.data_loaded = True
                        if 'cleaned_df' in st.session_state:
                            del st.session_state.cleaned_df
                        st.success(f"数据已保存到: {save_path}")
                        st.info("现在可以使用左侧菜单进行数据清洗、可视化和分析了！")
                
                with col_b:
                    if st.button("🔄 重新上传", use_container_width=True):
                        st.rerun()
            else:
                st.error("❌ 文件类型不支持，请上传 CSV 或 Excel 文件。")
        
        except Exception as e:
            st.error(f"❌ 文件读取失败: {e}")
    
    else:
        st.info("👆 请上传 CSV 或 Excel 文件开始分析")
        
        st.markdown("""
        ### 支持的功能模块：
        
        1. **📁 上传数据** - 上传 CSV/Excel 文件
        2. **🧹 数据清洗** - 处理缺失值、异常值、标准化等
        3. **📊 数据可视化** - 单特征、双特征、三特征可视化
        4. **🔍 特征重要性** - 使用随机森林、ExtraTrees、XGBoost 分析特征重要性
        5. **🤖 分类模型** - 训练逻辑回归、KNN、SVM、决策树、随机森林等模型
        """)


def _render_cleanup_page():
    if not st.session_state.data_loaded:
        st.warning("⚠️ 请先上传数据！")
        st.info("请使用左侧菜单的「上传数据」功能上传 CSV/Excel 文件。")
        return
    
    st.header("🧹 数据清洗")
    render_data_cleaning_ui()


def _render_visualization_page():
    if not st.session_state.data_loaded:
        st.warning("⚠️ 请先上传数据！")
        st.info("请使用左侧菜单的「上传数据」功能上传 CSV/Excel 文件。")
        return
    
    st.header("📊 数据可视化")
    render_visualization_ui()


def _render_feature_selection_page():
    if not st.session_state.data_loaded:
        st.warning("⚠️ 请先上传数据！")
        st.info("请使用左侧菜单的「上传数据」功能上传 CSV/Excel 文件。")
        return
    
    st.header("🔍 特征重要性分析")
    render_feature_selection_ui()


def _render_classification_page():
    if not st.session_state.data_loaded:
        st.warning("⚠️ 请先上传数据！")
        st.info("请使用左侧菜单的「上传数据」功能上传 CSV/Excel 文件。")
        return
    
    st.header("🤖 分类模型训练")
    render_classification_ui()


if __name__ == '__main__':
    main()
