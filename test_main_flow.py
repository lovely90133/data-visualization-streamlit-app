#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   test_main_flow.py
@Time    :   2026/04/30
@Author  :   Data Visualization App
@Version :   1.0
@Desc    :   End-to-End verification test for the main data flow
'''

import os
import sys
import io
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'scripts'))

from core.data_loader import DataLoader, try_read_file, preview_data, load_csv
from core.data_cleaner import DataCleaner, clean_missing_values, remove_outliers, normalize_data, get_data_summary
from core.visualizer import (
    create_bar_plot, create_pie_plot, create_histogram_plot,
    create_box_plot, create_violin_plot, create_scatter_plot,
    create_stacked_bar_plot, create_line_plot, create_3d_scatter_plot
)


SAMPLE_CSV_CONTENT = """sepal_length,sepal_width,petal_length,petal_width,species
5.1,3.5,1.4,0.2,setosa
4.9,3.0,1.4,0.2,setosa
4.7,3.2,1.3,0.2,setosa
4.6,3.1,1.5,0.2,setosa
5.0,3.6,1.4,0.2,setosa
7.0,3.2,4.7,1.4,versicolor
6.4,3.2,4.5,1.5,versicolor
6.9,3.1,4.9,1.5,versicolor
5.5,2.3,4.0,1.3,versicolor
6.5,2.8,4.6,1.5,versicolor
6.3,3.3,6.0,2.5,virginica
5.8,2.7,5.1,1.9,virginica
7.1,3.0,5.9,2.1,virginica
6.3,2.9,5.6,1.8,virginica
6.5,3.0,5.8,2.2,virginica
"""


def test_sample_csv_creation():
    print("=" * 60)
    print("TEST 1: Creating sample CSV data")
    print("=" * 60)
    
    try:
        csv_io = io.StringIO(SAMPLE_CSV_CONTENT)
        df = pd.read_csv(csv_io)
        print(f"✅ Sample CSV created successfully!")
        print(f"   - Shape: {df.shape}")
        print(f"   - Columns: {list(df.columns)}")
        print(f"   - Species values: {df['species'].unique().tolist()}")
        print(f"   - Data types:\n{df.dtypes}")
        return df
    except Exception as e:
        print(f"❌ Failed to create sample CSV: {e}")
        return None


def test_temp_data_flow(original_df):
    print("\n" + "=" * 60)
    print("TEST 2: Verifying temp_data/test.csv flow")
    print("=" * 60)
    
    temp_dir = "temp_data"
    test_file = os.path.join(temp_dir, "test.csv")
    
    try:
        os.makedirs(temp_dir, exist_ok=True)
        original_df.to_csv(test_file, index=False)
        print(f"✅ File saved to {test_file}")
        
        data_loader = DataLoader(temp_dir=temp_dir)
        loaded_df = data_loader.load_temp_data("test.csv")
        
        print(f"✅ Data reloaded from temp_data/")
        print(f"   - Original shape: {original_df.shape}")
        print(f"   - Loaded shape: {loaded_df.shape}")
        print(f"   - Columns match: {list(original_df.columns) == list(loaded_df.columns)}")
        
        pd.testing.assert_frame_equal(original_df.reset_index(drop=True), loaded_df.reset_index(drop=True))
        print("✅ Data integrity verified: original == loaded")
        
        return loaded_df
    except Exception as e:
        print(f"❌ Temp data flow failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_data_preview(df):
    print("\n" + "=" * 60)
    print("TEST 3: Verifying data preview functionality")
    print("=" * 60)
    
    try:
        preview = preview_data(df, 10)
        print(f"✅ Preview generated")
        print(f"   - Preview shape: {preview.shape}")
        print(f"   - Preview (first 5 rows):")
        print(preview.head().to_string())
        
        stats = df.describe()
        print(f"\n✅ Basic statistics available:")
        print(stats.to_string())
        
        return True
    except Exception as e:
        print(f"❌ Data preview failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_visualization_functions(df):
    print("\n" + "=" * 60)
    print("TEST 4: Verifying visualization core functions")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 0
    
    x_col = 'species'
    y_col = 'sepal_length'
    cat_col = 'species'
    
    print("\n--- One Feature Visualizers ---")
    
    total_tests += 1
    try:
        fig = create_bar_plot(df, x_col)
        print(f"✅ create_bar_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_bar_plot() failed: {e}")
    
    total_tests += 1
    try:
        fig = create_pie_plot(df, x_col)
        print(f"✅ create_pie_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_pie_plot() failed: {e}")
    
    total_tests += 1
    try:
        fig = create_histogram_plot(df, y_col)
        print(f"✅ create_histogram_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_histogram_plot() failed: {e}")
    
    print("\n--- Two Features Visualizers ---")
    
    total_tests += 1
    try:
        fig = create_box_plot(df, x_col, y_col)
        print(f"✅ create_box_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_box_plot() failed: {e}")
    
    total_tests += 1
    try:
        fig = create_violin_plot(df, x_col, y_col)
        print(f"✅ create_violin_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_violin_plot() failed: {e}")
    
    total_tests += 1
    try:
        fig = create_scatter_plot(df, 'sepal_length', 'sepal_width')
        print(f"✅ create_scatter_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_scatter_plot() failed: {e}")
    
    total_tests += 1
    try:
        fig = create_stacked_bar_plot(df, x_col, y_col)
        print(f"✅ create_stacked_bar_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_stacked_bar_plot() failed: {e}")
    
    print("\n--- Three Features Visualizers ---")
    
    total_tests += 1
    try:
        fig = create_line_plot(df, 'sepal_length', 'sepal_width', cat_col)
        print(f"✅ create_line_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_line_plot() failed: {e}")
    
    total_tests += 1
    try:
        fig = create_3d_scatter_plot(df, 'sepal_length', 'sepal_width', cat_col)
        print(f"✅ create_3d_scatter_plot() works - Plotly Figure created")
        tests_passed += 1
    except Exception as e:
        print(f"❌ create_3d_scatter_plot() failed: {e}")
    
    print(f"\n✅ Visualization: {tests_passed}/{total_tests} tests passed")
    return tests_passed == total_tests


def test_data_cleaning_functions(df):
    print("\n" + "=" * 60)
    print("TEST 5: Verifying data cleaning core functions")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 0
    
    df_with_nan = df.copy()
    df_with_nan.loc[0, 'sepal_length'] = np.nan
    df_with_nan.loc[1, 'sepal_width'] = np.nan
    df_with_nan.loc[2, 'species'] = np.nan
    
    print("\n--- Data Summary ---")
    total_tests += 1
    try:
        summary = get_data_summary(df)
        print(f"✅ get_data_summary() works")
        print(f"   - Shape: {summary['shape']}")
        print(f"   - Columns: {summary['columns']}")
        print(f"   - Duplicate count: {summary['duplicate_count']}")
        tests_passed += 1
    except Exception as e:
        print(f"❌ get_data_summary() failed: {e}")
    
    print("\n--- DataCleaner Class ---")
    total_tests += 1
    try:
        cleaner = DataCleaner(df)
        print(f"✅ DataCleaner instantiated")
        
        missing_summary = cleaner.get_missing_summary()
        print(f"✅ get_missing_summary() works")
        print(f"   - Missing rows count: {len(missing_summary)}")
        
        data_types = cleaner.get_data_types()
        print(f"✅ get_data_types() works")
        print(f"   - Types: {dict(zip(data_types['Column'], data_types['Data Type']))}")
        
        basic_stats = cleaner.get_basic_stats()
        print(f"✅ get_basic_stats() works")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ DataCleaner class failed: {e}")
    
    print("\n--- Missing Value Handling ---")
    total_tests += 1
    try:
        result = clean_missing_values(
            df_with_nan,
            numeric_strategy='mean',
            categorical_strategy='mode',
            drop_threshold=0.5
        )
        print(f"✅ clean_missing_values() works")
        print(f"   - Original shape: {df_with_nan.shape}")
        print(f"   - Cleaned shape: {result.shape}")
        print(f"   - NaN count after: {result.isnull().sum().sum()}")
        tests_passed += 1
    except Exception as e:
        print(f"❌ clean_missing_values() failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- Outlier Removal ---")
    total_tests += 1
    try:
        df_with_outlier = df.copy()
        df_with_outlier.loc[0, 'sepal_length'] = 100.0
        
        result = remove_outliers(df_with_outlier, method='zscore', threshold=3.0)
        print(f"✅ remove_outliers() with zscore works")
        print(f"   - Original shape: {df_with_outlier.shape}")
        print(f"   - After outlier removal: {result.shape}")
        
        result2 = remove_outliers(df_with_outlier, method='iqr', threshold=1.5)
        print(f"✅ remove_outliers() with iqr works")
        print(f"   - After IQR removal: {result2.shape}")
        tests_passed += 1
    except Exception as e:
        print(f"❌ remove_outliers() failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- Normalization ---")
    total_tests += 1
    try:
        result_minmax = normalize_data(df, method='minmax')
        print(f"✅ normalize_data() with minmax works")
        
        numeric_cols = result_minmax.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            print(f"   - {col}: min={result_minmax[col].min():.4f}, max={result_minmax[col].max():.4f}")
        
        result_standard = normalize_data(df, method='standard')
        print(f"✅ normalize_data() with standard works")
        
        for col in numeric_cols:
            print(f"   - {col}: mean={result_standard[col].mean():.4f}, std={result_standard[col].std():.4f}")
        tests_passed += 1
    except Exception as e:
        print(f"❌ normalize_data() failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- DataCleaner Individual Methods ---")
    total_tests += 1
    try:
        cleaner = DataCleaner(df_with_nan)
        
        cleaner.fill_missing_numeric(strategy='mean')
        print(f"✅ fill_missing_numeric() works")
        
        cleaner.fill_missing_categorical(strategy='mode')
        print(f"✅ fill_missing_categorical() works")
        
        cleaner.normalize_minmax()
        print(f"✅ normalize_minmax() works")
        
        cleaner.encode_categorical(method='onehot')
        print(f"✅ encode_categorical() works")
        
        cleaner.drop_duplicates()
        print(f"✅ drop_duplicates() works")
        
        reset_df = cleaner.reset()
        print(f"✅ reset() works - shape: {reset_df.shape}")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ DataCleaner methods failed: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n✅ Data Cleaning: {tests_passed}/{total_tests} tests passed")
    return tests_passed == total_tests


def test_file_read_flow():
    print("\n" + "=" * 60)
    print("TEST 6: Verifying file read flow (simulating upload)")
    print("=" * 60)
    
    try:
        csv_bytes = SAMPLE_CSV_CONTENT.encode('utf-8')
        csv_file_like = io.BytesIO(csv_bytes)
        
        class MockUploadedFile:
            def __init__(self, data, name):
                self._data = data
                self.name = name
                self.type = "text/csv"
                self.size = len(data)
            
            def getbuffer(self):
                return self._data
            
            def read(self, n=-1):
                return self._data
        
        mock_file = MockUploadedFile(csv_bytes, "iris_sample.csv")
        
        file_like_for_read = io.BytesIO(csv_bytes)
        df = try_read_file(file_like_for_read, "iris_sample.csv")
        
        print(f"✅ try_read_file() works")
        print(f"   - Shape: {df.shape}")
        print(f"   - Columns: {list(df.columns)}")
        
        data_loader = DataLoader()
        save_path = data_loader.save_temp_file(mock_file, "test.csv")
        print(f"✅ save_temp_file() works - saved to: {save_path}")
        
        loaded_df = data_loader.load_temp_data("test.csv")
        print(f"✅ load_temp_data() works")
        print(f"   - Loaded shape: {loaded_df.shape}")
        
        return True
    except Exception as e:
        print(f"❌ File read flow failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 60)
    print("STREAMLIT MAIN FLOW VERIFICATION")
    print("=" * 60)
    print("\nThis test verifies the complete data flow:")
    print("1. Sample CSV data creation")
    print("2. temp_data/test.csv save/load flow")
    print("3. Data preview functionality")
    print("4. All visualization core functions")
    print("5. All data cleaning core functions")
    print("6. Simulated file upload flow")
    
    results = {}
    
    df = test_sample_csv_creation()
    results['sample_csv'] = df is not None
    
    if df is not None:
        loaded_df = test_temp_data_flow(df)
        results['temp_data_flow'] = loaded_df is not None
        
        results['data_preview'] = test_data_preview(df)
        
        results['visualization'] = test_visualization_functions(df)
        
        results['data_cleaning'] = test_data_cleaning_functions(df)
        
        results['file_read_flow'] = test_file_read_flow()
    
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {test_name}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
        print("   The main data flow is working correctly.")
        print("   - Sample CSV data: OK")
        print("   - temp_data/test.csv flow: OK")
        print("   - Data preview: OK")
        print("   - Visualization functions: OK")
        print("   - Data cleaning functions: OK")
        print("   - File upload simulation: OK")
    else:
        print("⚠️ SOME TESTS FAILED!")
        print("   Please check the errors above.")
    print("=" * 60)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
