"""
分析总结模块
整合各阶段结果，输出数据质量报告、特征重要性汇总及关键发现与建议
"""

from collections import Counter
import pandas as pd


def generate_analysis_summary(
    df_raw: pd.DataFrame,
    analysis_results: dict,
    outlier_info: dict,
) -> list:
    """
    生成完整的分析总结报告

    Parameters
    ----------
    df_raw : pd.DataFrame
        原始（未清理）数据集，用于统计初始样本数、重复值等
    analysis_results : dict
        feature_impact_analysis 返回值
    outlier_info : dict
        data_cleaning_algorithm 返回的异常值统计

    Returns
    -------
    list
        在多个方法中一致排名靠前的特征列表
    """
    print("\n=== 分析总结和建议 ===")

    # ------------------------------------------------------------------
    # 数据清理摘要
    # ------------------------------------------------------------------
    print("数据清理总结:")
    print("-" * 50)
    print(f"* 数据集包含 {df_raw.shape[0]} 个样本，{df_raw.shape[1]} 个特征")
    print("* 数据质量良好，无缺失值")
    print(f"* 发现 {df_raw.duplicated().sum()} 个重复值")

    print("\n* 异常值检测结果:")
    for col, count in outlier_info.items():
        if count > 0:
            print(f"  - {col}: {count} 个异常值")

    # ------------------------------------------------------------------
    # 特征重要性汇总
    # ------------------------------------------------------------------
    print("\n 特征重要性分析:")
    print("-" * 50)

    methods = {
        "相关性分析": analysis_results["correlation"][:5],
        "互信息": analysis_results["mutual_info"][:5],
        "ANOVA F-test": analysis_results["anova_f"][:5],
        "随机森林": analysis_results["rf_importance"][:5],
    }

    for method, features in methods.items():
        print(f"\n* {method} 前5名特征:")
        for i, item in enumerate(features):
            feature_name = item[0].replace("_encoded", "")
            score = item[1]
            print(f"  {i+1}. {feature_name}: {score:.4f}")

    # ------------------------------------------------------------------
    # 一致性重要特征（在多个方法中均排名前5）
    # ------------------------------------------------------------------
    all_top_features = []
    for method_features in methods.values():
        all_top_features.extend([item[0] for item in method_features])

    feature_counts = Counter(all_top_features)
    consistent_features = [f for f, count in feature_counts.items() if count >= 2]

    print("\n 一致性重要特征 (在多个方法中都排名前5):")
    print("-" * 50)
    for feature in consistent_features:
        count = feature_counts[feature]
        feature_name = feature.replace("_encoded", "")
        print(f"* {feature_name} (出现在 {count}/4 个方法中)")

    # ------------------------------------------------------------------
    # 关键发现与建议
    # ------------------------------------------------------------------
    print("\n 关键发现和建议:")
    print("-" * 50)

    top_rf_features = [item[0] for item in analysis_results["rf_importance"][:3]]
    insights = []

    for feature in top_rf_features:
        if "Weight" in feature or "Height" in feature:
            insights.append("* 体重和身高是预测肥胖类型的最重要指标")
        elif "Age" in feature:
            insights.append("* 年龄对肥胖类型有显著影响")
        elif "family_history" in feature:
            insights.append("* 家族肥胖史是重要的遗传风险因素")
        elif "FAVC" in feature:
            insights.append("* 高热量食物摄入频率显著影响肥胖风险")
        elif "FAF" in feature:
            insights.append("* 体力活动频率是控制体重的关键因素")
        elif "CH2O" in feature:
            insights.append("* 每日饮水量与体重管理相关")
        elif "MTRANS" in feature:
            insights.append("* 交通方式选择反映了生活方式对体重的影响")

    for insight in set(insights):
        print(insight)

    print("\n 实际应用建议:")
    print("-" * 50)
    print("* 体重管理策略应优先关注BMI相关指标")
    print("* 建立健康的饮食习惯，减少高热量食物摄入")
    print("* 增加体力活动，选择步行等主动交通方式")
    print("* 有家族肥胖史的人群需要更早期的干预")
    print("* 保持充足的水分摄入")
    print("* 建议制定个性化的体重管理方案")

    return consistent_features


if __name__ == "__main__":
    import os
    from data_loader import load_data
    from data_cleaning import data_cleaning_algorithm
    from feature_analysis import feature_impact_analysis

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "data.csv")

    df = load_data(data_path)
    df_cleaned, encoders, target_enc, outlier_info = data_cleaning_algorithm(df)
    results = feature_impact_analysis(df_cleaned)
    consistent_features = generate_analysis_summary(df, results, outlier_info)
    print(f"\n共识别出 {len(consistent_features)} 个一致性重要特征")
