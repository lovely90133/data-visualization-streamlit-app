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
from core.feature_selector import (
    FeatureSelector, FeatureSelectionResult,
    prepare_data_for_feature_selection, filter_numeric_columns,
    select_features_random_forest, select_features_extra_trees
)
from core.classifier import (
    Classifier, ClassifierResult, preprocess_data,
    train_logistic_regression, train_random_forest,
    calculate_accuracy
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


def test_feature_selection(df):
    print("\n" + "=" * 60)
    print("TEST 7: Verifying feature selection core functions")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 0
    
    print("\n--- Data Preparation ---")
    total_tests += 1
    try:
        numeric_df = filter_numeric_columns(df, keep_columns=['species'])
        print(f"✅ filter_numeric_columns() works")
        print(f"   - Original shape: {df.shape}")
        print(f"   - Filtered shape: {numeric_df.shape}")
        print(f"   - Columns: {list(numeric_df.columns)}")
        
        col_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
        X, Y, feature_names = prepare_data_for_feature_selection(numeric_df, col_names)
        print(f"✅ prepare_data_for_feature_selection() works")
        print(f"   - X shape: {X.shape}")
        print(f"   - Y shape: {Y.shape}")
        print(f"   - Feature names: {feature_names}")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ Data preparation failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- Feature Selection Methods ---")
    
    total_tests += 1
    try:
        col_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
        X, Y, feature_names = prepare_data_for_feature_selection(numeric_df, col_names)
        
        result = select_features_random_forest(X, Y, feature_names)
        print(f"✅ select_features_random_forest() works")
        print(f"   - Method: {result.method_name}")
        print(f"   - Feature importance: {result.sorted_importance}")
        print(f"   - Top 2 features: {result.get_top_features(2)}")
        
        plot_df = result.get_plot_dataframe()
        print(f"✅ get_plot_dataframe() works - shape: {plot_df.shape}")
        
        fig = result.create_importance_plot()
        print(f"✅ create_importance_plot() works - Plotly Figure created")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ Random Forest feature selection failed: {e}")
        import traceback
        traceback.print_exc()
    
    total_tests += 1
    try:
        result = select_features_extra_trees(X, Y, feature_names)
        print(f"✅ select_features_extra_trees() works")
        print(f"   - Method: {result.method_name}")
        print(f"   - Feature importance: {result.sorted_importance}")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Extra Trees feature selection failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- FeatureSelector Class ---")
    total_tests += 1
    try:
        selector = FeatureSelector(random_state=42)
        print(f"✅ FeatureSelector instantiated")
        
        result = selector.select_with_random_forest(X, Y, feature_names, n_estimators=50)
        print(f"✅ select_with_random_forest() works")
        print(f"   - Importance dict: {result.importance_dict}")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ FeatureSelector class failed: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n✅ Feature Selection: {tests_passed}/{total_tests} tests passed")
    return tests_passed == total_tests


def test_data_preprocessing_for_classification(df):
    print("\n" + "=" * 60)
    print("TEST 8: Verifying data preprocessing for classification")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 0
    
    total_tests += 1
    try:
        numeric_df = df.copy()
        numeric_df['species'] = numeric_df['species'].map({'setosa': 0, 'versicolor': 1, 'virginica': 2})
        
        x_iloc_list = [0, 1, 2, 3]
        y_iloc = 4
        
        X_train, X_test, y_train, y_test = preprocess_data(
            numeric_df, x_iloc_list, y_iloc, test_size=0.2, random_state=0
        )
        
        print(f"✅ preprocess_data() works")
        print(f"   - X_train shape: {X_train.shape}")
        print(f"   - X_test shape: {X_test.shape}")
        print(f"   - y_train shape: {y_train.shape}")
        print(f"   - y_test shape: {y_test.shape}")
        
        print(f"   - X_train mean: {X_train.mean(axis=0).round(4)}")
        print(f"   - X_train std: {X_train.std(axis=0).round(4)}")
        print(f"   - X_test mean: {X_test.mean(axis=0).round(4)}")
        
        tests_passed += 1
        return X_train, X_test, y_train, y_test
    except Exception as e:
        print(f"❌ Data preprocessing failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None
    
    print(f"\n✅ Data Preprocessing: {tests_passed}/{total_tests} tests passed")
    return None, None, None, None


def test_classification_models(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("TEST 9: Verifying classification models")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 0
    
    if X_train is None:
        print("❌ Skipping classification tests - preprocessing failed")
        return False
    
    print("\n--- Logistic Regression ---")
    total_tests += 1
    try:
        result = train_logistic_regression(X_train, X_test, y_train, y_test)
        print(f"✅ train_logistic_regression() works")
        print(f"   - Model name: {result.model_name}")
        print(f"   - Accuracy: {result.accuracy:.4f}")
        print(f"   - Confusion matrix:\n{result.confusion_matrix_data}")
        
        report_df = result.get_report_df()
        print(f"✅ get_report_df() works - shape: {report_df.shape}")
        
        cm_df = result.get_confusion_matrix_df()
        print(f"✅ get_confusion_matrix_df() works - shape: {cm_df.shape}")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ Logistic Regression failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- Random Forest ---")
    total_tests += 1
    try:
        result = train_random_forest(X_train, X_test, y_train, y_test)
        print(f"✅ train_random_forest() works")
        print(f"   - Model name: {result.model_name}")
        print(f"   - Accuracy: {result.accuracy:.4f}")
        
        print(f"   - Classification report dict keys: {list(result.classification_report_dict.keys())}")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ Random Forest failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- Classifier Class ---")
    total_tests += 1
    try:
        classifier = Classifier(X_train, X_test, y_train, y_test, model_dir="test_model")
        print(f"✅ Classifier instantiated")
        
        result = classifier.train_knn()
        print(f"✅ train_knn() works")
        print(f"   - Model name: {result.model_name}")
        print(f"   - Accuracy: {result.accuracy:.4f}")
        print(f"   - Model saved to: {result.model_path}")
        
        result = classifier.train_svm(kernel_type="linear")
        print(f"✅ train_svm() with linear kernel works")
        print(f"   - Model name: {result.model_name}")
        print(f"   - Accuracy: {result.accuracy:.4f}")
        
        result = classifier.train_naive_bayes()
        print(f"✅ train_naive_bayes() works")
        print(f"   - Model name: {result.model_name}")
        print(f"   - Accuracy: {result.accuracy:.4f}")
        
        result = classifier.train_decision_tree()
        print(f"✅ train_decision_tree() works")
        print(f"   - Model name: {result.model_name}")
        print(f"   - Accuracy: {result.accuracy:.4f}")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ Classifier class failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- Utility Functions ---")
    total_tests += 1
    try:
        from sklearn.metrics import confusion_matrix as sk_cm
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        cm = sk_cm(y_true, y_pred)
        acc = calculate_accuracy(cm)
        print(f"✅ calculate_accuracy() works")
        print(f"   - Confusion matrix:\n{cm}")
        print(f"   - Calculated accuracy: {acc:.4f}")
        
        tests_passed += 1
    except Exception as e:
        print(f"❌ Utility functions failed: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n✅ Classification Models: {tests_passed}/{total_tests} tests passed")
    return tests_passed == total_tests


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
    print("7. Feature selection core functions")
    print("8. Data preprocessing for classification")
    print("9. Classification models training")
    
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
        
        results['feature_selection'] = test_feature_selection(df)
        
        X_train, X_test, y_train, y_test = test_data_preprocessing_for_classification(df)
        results['data_preprocessing'] = X_train is not None
        
        results['classification_models'] = test_classification_models(X_train, X_test, y_train, y_test)
    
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
        print("   The complete data flow is working correctly.")
        print("   - Sample CSV data: OK")
        print("   - temp_data/test.csv flow: OK")
        print("   - Data preview: OK")
        print("   - Visualization functions: OK")
        print("   - Data cleaning functions: OK")
        print("   - File upload simulation: OK")
        print("   - Feature selection: OK")
        print("   - Data preprocessing: OK")
        print("   - Classification models: OK")
    else:
        print("⚠️ SOME TESTS FAILED!")
        print("   Please check the errors above.")
    print("=" * 60)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
