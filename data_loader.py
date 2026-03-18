"""
数据加载模块
负责从 CSV 文件读取原始数据并输出基本信息
"""

import os
import pandas as pd


def load_data(filepath: str) -> pd.DataFrame:
    """
    加载数据集并打印基本信息

    Parameters
    ----------
    filepath : str
        CSV 文件路径

    Returns
    -------
    pd.DataFrame
        原始数据 DataFrame
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"数据文件未找到: {filepath}")

    print("=== 数据导入和初始探索 ===")
    df = pd.read_csv(filepath)

    print(f"数据集形状: {df.shape}")
    print("\n数据类型:")
    print(df.dtypes)

    return df


if __name__ == "__main__":
    # 独立运行时的测试入口
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "data.csv")
    df = load_data(data_path)
    print("\n前5行数据:")
    print(df.head())
