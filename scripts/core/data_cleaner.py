#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   data_cleaner.py
@Time    :   2026/04/30
@Author  :   Data Visualization App
@Version :   1.0
@Desc    :   Data Cleaning Core Logic - Pure data manipulation, no UI dependencies
'''

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from scipy import stats


class DataCleaner:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.original_df = df.copy()
    
    def get_missing_summary(self) -> pd.DataFrame:
        missing = self.df.isnull().sum()
        missing_percent = (self.df.isnull().sum() / len(self.df)) * 100
        summary = pd.DataFrame({
            'Missing Count': missing,
            'Missing Percent': missing_percent
        })
        return summary[summary['Missing Count'] > 0].sort_values(
            by='Missing Percent', ascending=False
        )
    
    def get_data_types(self) -> pd.DataFrame:
        return pd.DataFrame({
            'Column': self.df.columns,
            'Data Type': self.df.dtypes.values
        })
    
    def get_basic_stats(self) -> pd.DataFrame:
        return self.df.describe()
    
    def drop_missing_rows(self, threshold: float = 0.0) -> pd.DataFrame:
        if threshold == 0.0:
            self.df = self.df.dropna()
        else:
            self.df = self.df.dropna(thresh=int(len(self.df.columns) * (1 - threshold)))
        return self.df
    
    def drop_missing_columns(self, threshold: float = 0.5) -> pd.DataFrame:
        cols_to_drop = self.df.columns[self.df.isnull().mean() > threshold]
        self.df = self.df.drop(columns=cols_to_drop)
        return self.df
    
    def fill_missing_numeric(self, strategy: str = 'mean') -> pd.DataFrame:
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if self.df[col].isnull().any():
                if strategy == 'mean':
                    self.df[col] = self.df[col].fillna(self.df[col].mean())
                elif strategy == 'median':
                    self.df[col] = self.df[col].fillna(self.df[col].median())
                elif strategy == 'mode':
                    self.df[col] = self.df[col].fillna(self.df[col].mode()[0])
        return self.df
    
    def fill_missing_categorical(self, strategy: str = 'mode') -> pd.DataFrame:
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            if self.df[col].isnull().any():
                if strategy == 'mode':
                    self.df[col] = self.df[col].fillna(self.df[col].mode()[0])
                elif strategy == 'constant':
                    self.df[col] = self.df[col].fillna('Unknown')
        return self.df
    
    def remove_outliers_zscore(self, columns: List[str] = None, threshold: float = 3.0) -> pd.DataFrame:
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        z_scores = np.abs(stats.zscore(self.df[columns]))
        self.df = self.df[(z_scores < threshold).all(axis=1)]
        return self.df
    
    def remove_outliers_iqr(self, columns: List[str] = None, factor: float = 1.5) -> pd.DataFrame:
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        for col in columns:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - factor * IQR
            upper_bound = Q3 + factor * IQR
            self.df = self.df[(self.df[col] >= lower_bound) & (self.df[col] <= upper_bound)]
        return self.df
    
    def normalize_minmax(self, columns: List[str] = None) -> pd.DataFrame:
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        for col in columns:
            min_val = self.df[col].min()
            max_val = self.df[col].max()
            if max_val != min_val:
                self.df[col] = (self.df[col] - min_val) / (max_val - min_val)
        return self.df
    
    def normalize_standard(self, columns: List[str] = None) -> pd.DataFrame:
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        for col in columns:
            mean_val = self.df[col].mean()
            std_val = self.df[col].std()
            if std_val != 0:
                self.df[col] = (self.df[col] - mean_val) / std_val
        return self.df
    
    def encode_categorical(self, columns: List[str] = None, method: str = 'onehot') -> pd.DataFrame:
        if columns is None:
            columns = self.df.select_dtypes(include=['object', 'category']).columns
        
        if method == 'onehot':
            self.df = pd.get_dummies(self.df, columns=columns, drop_first=True)
        elif method == 'label':
            for col in columns:
                self.df[col] = pd.Categorical(self.df[col]).codes
        return self.df
    
    def drop_duplicates(self) -> pd.DataFrame:
        self.df = self.df.drop_duplicates()
        return self.df
    
    def reset(self) -> pd.DataFrame:
        self.df = self.original_df.copy()
        return self.df
    
    def get_cleaned_data(self) -> pd.DataFrame:
        return self.df.copy()


def clean_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str = 'mean',
    categorical_strategy: str = 'mode',
    drop_threshold: float = 0.5
) -> pd.DataFrame:
    cleaner = DataCleaner(df)
    cleaner.drop_missing_columns(threshold=drop_threshold)
    cleaner.fill_missing_numeric(strategy=numeric_strategy)
    cleaner.fill_missing_categorical(strategy=categorical_strategy)
    return cleaner.get_cleaned_data()


def remove_outliers(
    df: pd.DataFrame,
    method: str = 'zscore',
    threshold: float = 3.0
) -> pd.DataFrame:
    cleaner = DataCleaner(df)
    if method == 'zscore':
        cleaner.remove_outliers_zscore(threshold=threshold)
    elif method == 'iqr':
        cleaner.remove_outliers_iqr(factor=threshold)
    return cleaner.get_cleaned_data()


def normalize_data(
    df: pd.DataFrame,
    method: str = 'minmax'
) -> pd.DataFrame:
    cleaner = DataCleaner(df)
    if method == 'minmax':
        cleaner.normalize_minmax()
    elif method == 'standard':
        cleaner.normalize_standard()
    return cleaner.get_cleaned_data()


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    cleaner = DataCleaner(df)
    return {
        'shape': df.shape,
        'columns': list(df.columns),
        'data_types': cleaner.get_data_types(),
        'missing_summary': cleaner.get_missing_summary(),
        'basic_stats': cleaner.get_basic_stats(),
        'duplicate_count': df.duplicated().sum()
    }


AVAILABLE_CLEANING_STRATEGIES = {
    'numeric_fill': ['mean', 'median', 'mode'],
    'categorical_fill': ['mode', 'constant'],
    'outlier_method': ['zscore', 'iqr'],
    'normalization_method': ['minmax', 'standard']
}
