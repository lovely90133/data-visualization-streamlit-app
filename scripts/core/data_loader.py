#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   data_loader.py
@Time    :   2026/04/30
@Author  :   Data Visualization App
@Version :   1.0
@Desc    :   Data Loading Core Logic - Handles file reading and data loading
'''

import os
import pandas as pd
from typing import Optional, Tuple


class DataLoader:
    def __init__(self, temp_dir: str = "temp_data"):
        self.temp_dir = temp_dir
        self._ensure_temp_dir()
    
    def _ensure_temp_dir(self) -> None:
        if not os.path.exists(self.temp_dir):
            os.makedirs(self.temp_dir)
    
    def read_file(self, file_obj, file_name: str) -> Optional[pd.DataFrame]:
        return try_read_file(file_obj, file_name)
    
    def save_temp_file(self, file_obj, file_name: str = "test.csv") -> str:
        save_path = os.path.join(self.temp_dir, file_name)
        with open(save_path, "wb") as f:
            f.write(file_obj.getbuffer())
        return save_path
    
    def load_temp_data(self, file_name: str = "test.csv") -> pd.DataFrame:
        file_path = os.path.join(self.temp_dir, file_name)
        return pd.read_csv(file_path)
    
    def get_file_info(self, file_obj) -> dict:
        return {
            "FileName": file_obj.name,
            "FileType": file_obj.type,
            "FileSize": file_obj.size
        }


def load_csv(file_path: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(file_path, **kwargs)


def load_excel(file_path: str, **kwargs) -> pd.DataFrame:
    return pd.read_excel(file_path, **kwargs)


def try_read_file(file_obj, file_name: str) -> Optional[pd.DataFrame]:
    filename, file_extension = os.path.splitext(file_name)
    try:
        if file_extension.startswith(".xls"):
            return pd.read_excel(file_obj)
        elif file_extension.startswith(".csv"):
            return pd.read_csv(file_obj)
        else:
            return None
    except Exception as e:
        raise ValueError(f"Error reading file: {str(e)}")


def get_column_list(df: pd.DataFrame) -> list:
    return df.columns.values.tolist()


def preview_data(df: pd.DataFrame, rows: int = 10) -> pd.DataFrame:
    return df.head(rows)
