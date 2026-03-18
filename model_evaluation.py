"""
模型评估模块
使用前 N 个最重要特征训练随机森林分类器，并输出准确率、分类报告及混淆矩阵
"""

import os

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def model_evaluation_and_summary(
    data: pd.DataFrame,
    analysis_results: dict,
    target_encoder: LabelEncoder,
    output_dir: str = "outputs",
    top_n: int = 10,
) -> RandomForestClassifier:
    """
    使用 top_n 个最重要特征训练随机森林，评估并可视化结果

    Parameters
    ----------
    data : pd.DataFrame
        清理并编码后的数据集
    analysis_results : dict
        feature_impact_analysis 返回值
    target_encoder : LabelEncoder
        目标变量编码器（用于还原类别名称）
    output_dir : str
        混淆矩阵图片保存目录
    top_n : int
        使用的最重要特征数量

    Returns
    -------
    RandomForestClassifier
        训练好的最终模型
    """
    print("\n=== 模型评估和特征重要性验证 ===")
    os.makedirs(output_dir, exist_ok=True)

    feature_cols = analysis_results["features"]
    X = data[feature_cols]
    y = data["target_encoded"]

    # 按分层抽样划分训练集 / 测试集（8:2）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    top_features = [item[0] for item in analysis_results["rf_importance"][:top_n]]

    print(f"使用前{top_n}个最重要特征训练模型:")
    print(f"特征: {[f.replace('_encoded', '') for f in top_features]}")

    X_train_top = X_train[top_features]
    X_test_top = X_test[top_features]

    # 训练随机森林
    rf_top = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_top.fit(X_train_top, y_train)

    y_pred = rf_top.predict(X_test_top)

    print(f"\n模型评估结果:")
    print(f"训练集准确率: {rf_top.score(X_train_top, y_train):.4f}")
    print(f"测试集准确率: {rf_top.score(X_test_top, y_test):.4f}")

    target_names = target_encoder.classes_
    print("\n详细分类报告:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # 混淆矩阵可视化
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("混淆矩阵")
    plt.xlabel("预测类别")
    plt.ylabel("真实类别")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()

    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    print(f"\n已保存混淆矩阵: {cm_path}")

    return rf_top


if __name__ == "__main__":
    import os
    from data_loader import load_data
    from data_cleaning import data_cleaning_algorithm
    from feature_analysis import feature_impact_analysis

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "data.csv")
    output_dir = os.path.join(base_dir, "outputs")

    df = load_data(data_path)
    df_cleaned, encoders, target_enc, outlier_info = data_cleaning_algorithm(df)
    results = feature_impact_analysis(df_cleaned)
    model = model_evaluation_and_summary(df_cleaned, results, target_enc, output_dir)
