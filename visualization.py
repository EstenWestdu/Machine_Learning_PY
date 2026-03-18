"""
可视化模块
生成特征影响分析的可视化图表，并将图片保存到 outputs/ 目录
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def create_visualizations(
    data: pd.DataFrame,
    analysis_results: dict,
    target_encoder: LabelEncoder,
    output_dir: str = "outputs",
) -> None:
    """
    生成并保存所有可视化图表

    图表一（overview.png）：
      - 相关性热力图（前10特征）
      - 随机森林特征重要性柱状图
      - 目标变量分布饼图
      - 互信息得分柱状图

    图表二（detail_analysis.png）：
      - BMI vs 肥胖类型箱线图
      - 年龄 vs 肥胖类型箱线图
      - 性别与肥胖类型关系
      - 家族史与肥胖类型关系

    Parameters
    ----------
    data : pd.DataFrame
        清理后的数据集
    analysis_results : dict
        feature_impact_analysis 的返回值
    target_encoder : LabelEncoder
        目标变量编码器
    output_dir : str
        图片保存目录
    """
    print("\n=== 可视化分析 ===")
    os.makedirs(output_dir, exist_ok=True)

    # ==================================================================
    # 图表一：特征影响综合概览
    # ==================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("特征对类别影响分析可视化", fontsize=16, fontweight="bold")

    # 4.1 相关性热力图
    top_features_corr = [item[0] for item in analysis_results["correlation"][:10]]
    corr_data = data[top_features_corr + ["target_encoded"]].corr()

    sns.heatmap(
        corr_data, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=axes[0, 0]
    )
    axes[0, 0].set_title("前10个特征相关性热力图")
    axes[0, 0].tick_params(axis="x", rotation=45)

    # 4.2 随机森林重要性柱状图
    rf_features = [item[0] for item in analysis_results["rf_importance"][:10]]
    rf_scores = [item[1] for item in analysis_results["rf_importance"][:10]]

    axes[0, 1].barh(range(len(rf_features)), rf_scores)
    axes[0, 1].set_yticks(range(len(rf_features)))
    axes[0, 1].set_yticklabels([f.replace("_encoded", "") for f in rf_features])
    axes[0, 1].set_xlabel("重要性得分")
    axes[0, 1].set_title("随机森林特征重要性 (前10名)")
    axes[0, 1].invert_yaxis()

    # 4.3 目标变量分布饼图
    target_counts = data["NObeyesdad"].value_counts()
    axes[1, 0].pie(target_counts.values, labels=target_counts.index, autopct="%1.1f%%")
    axes[1, 0].set_title("目标变量分布")

    # 4.4 互信息得分柱状图
    mi_features = [item[0] for item in analysis_results["mutual_info"][:10]]
    mi_scores = [item[1] for item in analysis_results["mutual_info"][:10]]

    axes[1, 1].barh(range(len(mi_features)), mi_scores, color="orange")
    axes[1, 1].set_yticks(range(len(mi_features)))
    axes[1, 1].set_yticklabels([f.replace("_encoded", "") for f in mi_features])
    axes[1, 1].set_xlabel("互信息得分")
    axes[1, 1].set_title("互信息得分 (前10名)")
    axes[1, 1].invert_yaxis()

    plt.tight_layout()
    overview_path = os.path.join(output_dir, "overview.png")
    plt.savefig(overview_path, dpi=150, bbox_inches="tight")
    print(f"已保存: {overview_path}")

    # ==================================================================
    # 图表二：重要特征详细分析
    # ==================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 10))
    fig2.suptitle("重要特征详细分析", fontsize=16, fontweight="bold")

    # BMI vs 目标变量
    if "Weight" in data.columns and "Height" in data.columns:
        data = data.copy()
        data["BMI"] = data["Weight"] / (data["Height"] ** 2)
        sns.boxplot(x="NObeyesdad", y="BMI", data=data, ax=axes2[0, 0])
        axes2[0, 0].set_title("BMI vs 肥胖类型")
        axes2[0, 0].tick_params(axis="x", rotation=45)

    # 年龄 vs 目标变量
    if "Age" in data.columns:
        sns.boxplot(x="NObeyesdad", y="Age", data=data, ax=axes2[0, 1])
        axes2[0, 1].set_title("年龄 vs 肥胖类型")
        axes2[0, 1].tick_params(axis="x", rotation=45)

    # 性别与肥胖类型关系
    if "Gender" in data.columns:
        gender_target = (
            pd.crosstab(data["Gender"], data["NObeyesdad"], normalize="index") * 100
        )
        gender_target.plot(kind="bar", ax=axes2[1, 0])
        axes2[1, 0].set_title("性别与肥胖类型关系")
        axes2[1, 0].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        axes2[1, 0].tick_params(axis="x", rotation=45)

    # 家族史与肥胖类型关系
    if "family_history_with_overweight" in data.columns:
        family_target = (
            pd.crosstab(
                data["family_history_with_overweight"],
                data["NObeyesdad"],
                normalize="index",
            )
            * 100
        )
        family_target.plot(kind="bar", ax=axes2[1, 1])
        axes2[1, 1].set_title("家族肥胖史与肥胖类型关系")
        axes2[1, 1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        axes2[1, 1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    detail_path = os.path.join(output_dir, "detail_analysis.png")
    plt.savefig(detail_path, dpi=150, bbox_inches="tight")
    print(f"已保存: {detail_path}")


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
    create_visualizations(df_cleaned, results, target_enc, output_dir)
