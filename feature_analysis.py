"""
特征影响分析模块
使用四种方法评估每个特征对目标类别的影响程度：
  1. Pearson 相关性分析
  2. 互信息（Mutual Information）
  3. ANOVA F-test
  4. 随机森林特征重要性
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif


def feature_impact_analysis(data: pd.DataFrame, target_col: str = "target_encoded") -> dict:
    """
    综合四种方法分析每个特征对目标类别的影响

    Parameters
    ----------
    data : pd.DataFrame
        经过清理和编码的数据集
    target_col : str
        目标变量列名

    Returns
    -------
    dict
        包含各方法排名结果和训练好的随机森林模型
        键：correlation, mutual_info, anova_f, rf_importance, features, rf_model
    """
    print("\n=== 特征对类别影响分析 ===")

    # ------------------------------------------------------------------
    # 准备特征列表
    # ------------------------------------------------------------------
    feature_cols = [
        col for col in data.columns if col.endswith("_encoded") and col != target_col
    ]
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

    for remove_col in [target_col, "NObeyesdad"]:
        if remove_col in numeric_cols:
            numeric_cols.remove(remove_col)

    all_features = feature_cols + [col for col in numeric_cols if col not in feature_cols]

    X = data[all_features]
    y = data[target_col]

    print(f"特征数量: {len(all_features)}")
    print(f"样本数量: {len(y)}")

    # ------------------------------------------------------------------
    # 3.1 Pearson 相关性分析
    # ------------------------------------------------------------------
    print("\n=== 相关性分析 ===")
    correlation_with_target = []
    for feature in all_features:
        corr = abs(data[feature].corr(data[target_col]))
        correlation_with_target.append((feature, corr))

    correlation_with_target.sort(key=lambda x: x[1], reverse=True)

    print("与目标变量的相关性排名 (绝对值):")
    for i, (feature, corr) in enumerate(correlation_with_target[:10]):
        print(f"{i+1:2d}. {feature}: {corr:.4f}")

    # ------------------------------------------------------------------
    # 3.2 互信息分析
    # ------------------------------------------------------------------
    print("\n=== 互信息分析 ===")
    mi_scores = mutual_info_classif(X, y, random_state=42)
    mi_ranking = [(all_features[i], score) for i, score in enumerate(mi_scores)]
    mi_ranking.sort(key=lambda x: x[1], reverse=True)

    print("互信息得分排名:")
    for i, (feature, score) in enumerate(mi_ranking[:10]):
        print(f"{i+1:2d}. {feature}: {score:.4f}")

    # ------------------------------------------------------------------
    # 3.3 ANOVA F-test
    # ------------------------------------------------------------------
    print("\n=== ANOVA F-test分析 ===")
    f_scores, p_values = f_classif(X, y)
    f_ranking = [
        (all_features[i], f_scores[i], p_values[i]) for i in range(len(all_features))
    ]
    f_ranking.sort(key=lambda x: x[1], reverse=True)

    print("F-统计量排名:")
    for i, (feature, f_score, p_val) in enumerate(f_ranking[:10]):
        print(f"{i+1:2d}. {feature}: F={f_score:.4f}, p={p_val:.4f}")

    # ------------------------------------------------------------------
    # 3.4 随机森林特征重要性
    # ------------------------------------------------------------------
    print("\n=== 随机森林特征重要性 ===")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)

    feature_importance = [
        (all_features[i], importance)
        for i, importance in enumerate(rf.feature_importances_)
    ]
    feature_importance.sort(key=lambda x: x[1], reverse=True)

    print("随机森林特征重要性排名:")
    for i, (feature, importance) in enumerate(feature_importance[:10]):
        print(f"{i+1:2d}. {feature}: {importance:.4f}")

    results = {
        "correlation": correlation_with_target,
        "mutual_info": mi_ranking,
        "anova_f": f_ranking,
        "rf_importance": feature_importance,
        "features": all_features,
        "rf_model": rf,
    }

    return results


if __name__ == "__main__":
    import os
    from data_loader import load_data
    from data_cleaning import data_cleaning_algorithm

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "data.csv")
    df = load_data(data_path)
    df_cleaned, encoders, target_enc, outlier_info = data_cleaning_algorithm(df)
    results = feature_impact_analysis(df_cleaned)
