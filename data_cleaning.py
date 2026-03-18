"""
数据清理模块
包含缺失值处理、重复值去除、异常值检测（IQR 方法）及分类特征编码
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def data_cleaning_algorithm(data: pd.DataFrame):
    """
    数据清理完整流程

    步骤：
      1. 缺失值检测与填充（分类变量用众数，数值变量用中位数）
      2. 重复行去除
      3. 异常值检测（IQR 方法，仅统计，不删除）
      4. 分类特征标签编码 + 目标变量编码

    Parameters
    ----------
    data : pd.DataFrame
        原始数据集

    Returns
    -------
    df_clean : pd.DataFrame
        清理并编码后的数据集
    label_encoders : dict
        各分类特征的 LabelEncoder 实例
    target_encoder : LabelEncoder
        目标变量编码器
    outlier_info : dict
        各数值列的异常值数量
    """
    print("\n=== 数据清理算法 ===")
    df_clean = data.copy()

    # ------------------------------------------------------------------
    # 2.1 缺失值处理
    # ------------------------------------------------------------------
    print("缺失值检查:")
    missing_values = df_clean.isnull().sum()
    print(missing_values[missing_values > 0])

    if missing_values.sum() == 0:
        print("数据集无缺失值")
    else:
        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                if df_clean[col].dtype == "object":
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
                else:
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)

    # ------------------------------------------------------------------
    # 2.2 重复值处理
    # ------------------------------------------------------------------
    print("\n重复值检查:")
    duplicates = df_clean.duplicated().sum()
    print(f"重复行数: {duplicates}")

    if duplicates > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"删除重复行后数据形状: {df_clean.shape}")

    # ------------------------------------------------------------------
    # 2.3 异常值检测（IQR 方法）
    # ------------------------------------------------------------------
    print("\n异常值检查:")
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

    outlier_info = {}
    for col in numeric_cols:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df_clean[
            (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
        ]
        outlier_count = len(outliers)
        outlier_info[col] = outlier_count

        if outlier_count > 0:
            print(f"{col}: {outlier_count}个异常值")

    # ------------------------------------------------------------------
    # 2.4 分类特征编码
    # ------------------------------------------------------------------
    print("\n数据编码:")
    categorical_cols = df_clean.select_dtypes(include=["object"]).columns.tolist()
    categorical_cols.remove("NObeyesdad")  # 移除目标变量

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_clean[col + "_encoded"] = le.fit_transform(df_clean[col])
        label_encoders[col] = le
        print(f"{col} -> {col}_encoded")

    # 目标变量编码
    target_encoder = LabelEncoder()
    df_clean["target_encoded"] = target_encoder.fit_transform(df_clean["NObeyesdad"])

    print(f"\n清理后数据形状: {df_clean.shape}")

    return df_clean, label_encoders, target_encoder, outlier_info


if __name__ == "__main__":
    import os
    from data_loader import load_data

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "data.csv")
    df = load_data(data_path)
    df_cleaned, encoders, target_enc, outlier_info = data_cleaning_algorithm(df)
    print("\n清理后前5行:")
    print(df_cleaned.head())
