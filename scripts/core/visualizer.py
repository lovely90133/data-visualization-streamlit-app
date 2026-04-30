#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   visualizer.py
@Time    :   2026/04/30
@Author  :   Data Visualization App
@Version :   1.0
@Desc    :   Visualization Core Logic - Pure chart generation, no UI dependencies
'''

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Optional, Dict, Any


class OneFeatureVisualizer:
    def __init__(self, df: pd.DataFrame, x_col_name: str):
        self.df = df
        self.x_col_name = x_col_name

    def create_bar_plot(self) -> go.Figure:
        key = self.df[self.x_col_name].value_counts().keys().tolist()
        val = self.df[self.x_col_name].value_counts().values.tolist()
        trace = go.Bar(
            x=key, 
            y=val,
            marker=dict(color=val, colorscale='Viridis', showscale=True),
            text=val
        )
        data = [trace]
        fig = go.Figure(data=data)
        fig.update_layout(
            title=f"Bar Plot - {self.x_col_name}",
            xaxis_title=self.x_col_name,
            yaxis_title="Count"
        )
        return fig

    def create_pie_plot(self) -> go.Figure:
        key = self.df[self.x_col_name].value_counts().keys().tolist()
        val = self.df[self.x_col_name].value_counts().values.tolist()
        trace = go.Pie(
            labels=key,
            values=val,
            marker=dict(colors=['red']),
            hoverinfo="value"
        )
        data = [trace]
        fig = go.Figure(data=data)
        fig.update_layout(title=f"Pie Plot - {self.x_col_name}")
        return fig

    def create_histogram_plot(self) -> go.Figure:
        trace = go.Histogram(x=self.df[self.x_col_name], nbinsx=40, histnorm='percent')
        data = [trace]
        fig = go.Figure(data=data)
        fig.update_layout(
            title=f"Histogram - {self.x_col_name}",
            xaxis_title=self.x_col_name,
            yaxis_title="Percent"
        )
        return fig


class TwoFeaturesVisualizer:
    def __init__(self, df: pd.DataFrame, x_col_name: str, y_col_name: str):
        self.df = df
        self.x_col_name = x_col_name
        self.y_col_name = y_col_name

    def create_box_plot(self) -> go.Figure:
        fig = px.box(self.df, x=self.x_col_name, y=self.y_col_name)
        fig.update_layout(
            title=f"Box Plot - {self.x_col_name} vs {self.y_col_name}",
            xaxis_title=self.x_col_name,
            yaxis_title=self.y_col_name
        )
        return fig

    def create_violin_plot(self) -> go.Figure:
        fig = px.violin(self.df, x=self.x_col_name, y=self.y_col_name)
        fig.update_layout(
            title=f"Violin Plot - {self.x_col_name} vs {self.y_col_name}",
            xaxis_title=self.x_col_name,
            yaxis_title=self.y_col_name
        )
        return fig

    def create_scatter_plot(self) -> go.Figure:
        fig = px.scatter(
            self.df, 
            x=self.x_col_name, 
            y=self.y_col_name, 
            color=self.y_col_name,
            color_continuous_scale=px.colors.sequential.Viridis
        )
        fig.update_layout(
            title=f"Scatter Plot - {self.x_col_name} vs {self.y_col_name}",
            xaxis_title=self.x_col_name,
            yaxis_title=self.y_col_name
        )
        return fig

    def create_stacked_bar_plot(self) -> go.Figure:
        grouped_df = self.df.groupby([self.x_col_name, self.y_col_name]).size().reset_index(name='quantity')
        fig = px.bar(
            grouped_df,
            x=self.x_col_name,
            y='quantity',
            color=self.y_col_name,
            barmode='stack'
        )
        fig.update_layout(
            title=f"Stacked Bar Plot - {self.x_col_name} by {self.y_col_name}",
            xaxis_title=self.x_col_name,
            yaxis_title="Quantity"
        )
        return fig


class ThreeFeaturesVisualizer:
    def __init__(self, df: pd.DataFrame, x_col_name: str, y_col_name: str, category_col_name: str):
        self.df = df
        self.x_col_name = x_col_name
        self.y_col_name = y_col_name
        self.category_col_name = category_col_name

    def create_scatter_plot(self) -> go.Figure:
        fig = px.scatter(
            self.df, 
            x=self.x_col_name, 
            y=self.y_col_name,
            color=self.category_col_name
        )
        fig.update_layout(
            title=f"Scatter Plot - {self.x_col_name} vs {self.y_col_name} (by {self.category_col_name})",
            xaxis_title=self.x_col_name,
            yaxis_title=self.y_col_name
        )
        return fig

    def create_line_plot(self) -> go.Figure:
        fig = px.line(
            data_frame=self.df,
            x=self.x_col_name,
            y=self.y_col_name,
            color=self.category_col_name
        )
        fig.update_layout(
            title=f"Line Plot - {self.x_col_name} vs {self.y_col_name} (by {self.category_col_name})",
            xaxis_title=self.x_col_name,
            yaxis_title=self.y_col_name
        )
        return fig


def create_bar_plot(df: pd.DataFrame, x_col_name: str) -> go.Figure:
    visualizer = OneFeatureVisualizer(df, x_col_name)
    return visualizer.create_bar_plot()


def create_pie_plot(df: pd.DataFrame, x_col_name: str) -> go.Figure:
    visualizer = OneFeatureVisualizer(df, x_col_name)
    return visualizer.create_pie_plot()


def create_histogram_plot(df: pd.DataFrame, x_col_name: str) -> go.Figure:
    visualizer = OneFeatureVisualizer(df, x_col_name)
    return visualizer.create_histogram_plot()


def create_box_plot(df: pd.DataFrame, x_col_name: str, y_col_name: str) -> go.Figure:
    visualizer = TwoFeaturesVisualizer(df, x_col_name, y_col_name)
    return visualizer.create_box_plot()


def create_violin_plot(df: pd.DataFrame, x_col_name: str, y_col_name: str) -> go.Figure:
    visualizer = TwoFeaturesVisualizer(df, x_col_name, y_col_name)
    return visualizer.create_violin_plot()


def create_scatter_plot(df: pd.DataFrame, x_col_name: str, y_col_name: str) -> go.Figure:
    visualizer = TwoFeaturesVisualizer(df, x_col_name, y_col_name)
    return visualizer.create_scatter_plot()


def create_stacked_bar_plot(df: pd.DataFrame, x_col_name: str, y_col_name: str) -> go.Figure:
    visualizer = TwoFeaturesVisualizer(df, x_col_name, y_col_name)
    return visualizer.create_stacked_bar_plot()


def create_line_plot(df: pd.DataFrame, x_col_name: str, y_col_name: str, category_col_name: str) -> go.Figure:
    visualizer = ThreeFeaturesVisualizer(df, x_col_name, y_col_name, category_col_name)
    return visualizer.create_line_plot()


def create_3d_scatter_plot(df: pd.DataFrame, x_col_name: str, y_col_name: str, category_col_name: str) -> go.Figure:
    visualizer = ThreeFeaturesVisualizer(df, x_col_name, y_col_name, category_col_name)
    return visualizer.create_scatter_plot()


AVAILABLE_PLOTS_ONE_FEATURE = ["bar", "pi", "histogram"]
AVAILABLE_PLOTS_TWO_FEATURES = ["box", "violin", "scatter", "bar"]
AVAILABLE_PLOTS_THREE_FEATURES = ["scatter", "line"]
