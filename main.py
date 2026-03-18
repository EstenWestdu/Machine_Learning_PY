"""
MachineLearning_PY — 主入口
=============================
肥胖等级预测机器学习项目（基于 UCI 数据集）

运行方式：
    python main.py

完整流程：
  1. 数据加载        — data_loader.py
  2. 数据清理        — data_cleaning.py
  3. 特征影响分析    — feature_analysis.py
  4. 可视化          — visualization.py
  5. 模型评估        — model_evaluation.py
  6. 分析总结        — summary.py
"""

import os
import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 路径配置
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ------------------------------------------------------------------
# 导入各模块
# ------------------------------------------------------------------
from data_loader import load_data
from data_cleaning import data_cleaning_algorithm
from feature_analysis import feature_impact_analysis
from visualization import create_visualizations
from model_evaluation import model_evaluation_and_summary
from summary import generate_analysis_summary


def main():
    print("=" * 60)
    print("  Machine Learning Report — 肥胖等级预测")
    print("  Group 13: 郑坤 李金阳 易海波")
    print("=" * 60)

    # Step 1: 数据加载
    df = load_data(DATA_PATH)

    # Step 2: 数据清理
    df_cleaned, encoders, target_encoder, outlier_info = data_cleaning_algorithm(df)

    # Step 3: 特征影响分析
    feature_analysis = feature_impact_analysis(df_cleaned)

    # Step 4: 可视化
    create_visualizations(df_cleaned, feature_analysis, target_encoder, OUTPUT_DIR)

    # Step 5: 模型评估
    final_model = model_evaluation_and_summary(
        df_cleaned, feature_analysis, target_encoder, OUTPUT_DIR
    )

    # Step 6: 分析总结
    important_features = generate_analysis_summary(df, feature_analysis, outlier_info)

    # ------------------------------------------------------------------
    # 最终汇报
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("[OK] 分析完成!")
    print(f"  * 原始样本数量 : {df.shape[0]}")
    print(f"  * 特征数量     : {df.shape[1] - 1}")
    print(f"  * 一致性重要特征: {len(important_features)} 个")
    print(f"  * 输出图片目录 : {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
