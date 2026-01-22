"""
特征选择模块
"""
import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings('ignore')


class FeatureSelector:
    """特征选择器"""
    
    def __init__(self, n_features=30):
        self.n_features = n_features
        self.selected_features = None
        self.feature_importance = None
        
    def select_by_statistical_test(self, X, y):
        """基于统计检验选择特征"""
        print("\n" + "=" * 50)
        print("统计检验特征选择 (ANOVA F-test)")
        print("=" * 50)
        
        selector = SelectKBest(score_func=f_classif, k=min(self.n_features, X.shape[1]))
        selector.fit(X, y)
        
        scores = pd.DataFrame({
            'feature': X.columns,
            'score': selector.scores_,
            'p_value': selector.pvalues_
        }).sort_values('score', ascending=False)
        
        selected = scores.head(self.n_features)['feature'].tolist()
        
        print(f"选择了前 {len(selected)} 个特征")
        print("\n前10个特征:")
        print(scores.head(10)[['feature', 'score', 'p_value']].to_string(index=False))
        
        return selected, scores
    
    def select_by_mutual_information(self, X, y):
        """基于互信息选择特征"""
        print("\n" + "=" * 50)
        print("互信息特征选择")
        print("=" * 50)
        
        selector = SelectKBest(score_func=mutual_info_classif, k=min(self.n_features, X.shape[1]))
        selector.fit(X, y)
        
        scores = pd.DataFrame({
            'feature': X.columns,
            'mi_score': selector.scores_
        }).sort_values('mi_score', ascending=False)
        
        selected = scores.head(self.n_features)['feature'].tolist()
        
        print(f"选择了前 {len(selected)} 个特征")
        print("\n前10个特征:")
        print(scores.head(10).to_string(index=False))
        
        return selected, scores
    
    def select_by_tree_importance(self, X, y):
        """基于树模型重要性选择特征"""
        print("\n" + "=" * 50)
        print("随机森林特征重要性选择")
        print("=" * 50)
        
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        
        importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        selected = importance.head(self.n_features)['feature'].tolist()
        
        print(f"选择了前 {len(selected)} 个特征")
        print("\n前10个特征:")
        print(importance.head(10).to_string(index=False))
        
        return selected, importance
    
    def select_by_rfe(self, X, y):
        """递归特征消除"""
        print("\n" + "=" * 50)
        print("递归特征消除 (RFE)")
        print("=" * 50)
        
        estimator = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        selector = RFE(estimator, n_features_to_select=min(self.n_features, X.shape[1]), step=0.1)
        selector.fit(X, y)
        
        selected = X.columns[selector.support_].tolist()
        
        ranking = pd.DataFrame({
            'feature': X.columns,
            'ranking': selector.ranking_,
            'selected': selector.support_
        }).sort_values('ranking')
        
        print(f"选择了 {len(selected)} 个特征")
        print("\n前10个特征:")
        print(ranking.head(10).to_string(index=False))
        
        return selected, ranking
    
    def select_low_correlation(self, X, threshold=0.95):
        """移除高相关特征"""
        print("\n" + "=" * 50)
        print(f"移除相关系数 > {threshold} 的特征")
        print("=" * 50)
        
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        
        print(f"移除了 {len(to_drop)} 个高相关特征")
        if to_drop:
            print(f"移除的特征: {to_drop[:10]}...")
        
        return [col for col in X.columns if col not in to_drop]
    
    def ensemble_selection(self, X, y, methods=['statistical', 'mi', 'tree', 'rfe']):
        """集成多种特征选择方法"""
        print("\n" + "=" * 60)
        print("集成特征选择")
        print("=" * 60)
        
        feature_scores = pd.DataFrame({'feature': X.columns})
        all_selected = []
        
        if 'statistical' in methods:
            selected, scores = self.select_by_statistical_test(X, y)
            all_selected.extend(selected)
            # 合并统计检验分数与p值
            feature_scores = feature_scores.merge(
                scores[['feature', 'score', 'p_value']].rename(columns={'score': 'statistical_score'}),
                on='feature', how='left'
            )
        
        if 'mi' in methods:
            selected, scores = self.select_by_mutual_information(X, y)
            all_selected.extend(selected)
            feature_scores = feature_scores.merge(
                scores[['feature', 'mi_score']],
                on='feature', how='left'
            )
        
        if 'tree' in methods:
            selected, importance = self.select_by_tree_importance(X, y)
            all_selected.extend(selected)
            feature_scores = feature_scores.merge(
                importance[['feature', 'importance']].rename(columns={'importance': 'tree_importance'}),
                on='feature', how='left'
            )
        
        if 'rfe' in methods:
            selected, ranking = self.select_by_rfe(X, y)
            all_selected.extend(selected)
            feature_scores = feature_scores.merge(
                ranking[['feature', 'ranking']].rename(columns={'ranking': 'rfe_ranking'}),
                on='feature', how='left'
            )
        
        # 统计每个特征被选中的次数
        feature_counts = pd.Series(all_selected).value_counts()
        feature_scores['selection_count'] = feature_scores['feature'].map(feature_counts).fillna(0)
        
        # 归一化分数并计算综合得分
        # 仅对用于集成评分的度量进行归一化，排除p值
        score_cols = [
            col for col in feature_scores.columns
            if col not in ['feature', 'selection_count', 'p_value']
        ]
        for col in score_cols:
            if feature_scores[col].notna().sum() > 0:
                min_val = feature_scores[col].min()
                max_val = feature_scores[col].max()
                if max_val > min_val:
                    feature_scores[f'{col}_norm'] = (feature_scores[col] - min_val) / (max_val - min_val)
                else:
                    feature_scores[f'{col}_norm'] = 0
        
        # 计算综合得分（RFE ranking需要反转）
        norm_cols = [col for col in feature_scores.columns if col.endswith('_norm') and 'rfe' not in col]
        if 'rfe_ranking_norm' in feature_scores.columns:
            feature_scores['rfe_ranking_norm'] = 1 - feature_scores['rfe_ranking_norm']
            norm_cols.append('rfe_ranking_norm')
        
        if norm_cols:
            feature_scores['ensemble_score'] = feature_scores[norm_cols].mean(axis=1)
        else:
            feature_scores['ensemble_score'] = feature_scores['selection_count']
        
        feature_scores = feature_scores.sort_values('ensemble_score', ascending=False)
        
        # 选择得分最高的特征
        self.selected_features = feature_scores.head(self.n_features)['feature'].tolist()
        self.feature_importance = feature_scores
        
        print("\n" + "=" * 60)
        print(f"最终选择了 {len(self.selected_features)} 个特征")
        print("=" * 60)
        print("\n前20个特征:")
        print(feature_scores.head(20)[['feature', 'selection_count', 'ensemble_score']].to_string(index=False))

        return self.selected_features, feature_scores

    def select_by_p_value_and_correlation(self, X, y, external_features=None,
                                          p_threshold=0.05, corr_threshold=0.8,
                                          n_features_range=(10, 20),
                                          effect_threshold_cont=0.04,
                                          effect_threshold_cat=0.04,
                                          random_state=42):
        """
        基于p值+效应量+相关性筛选特征（用于外部验证）

        参数:
            X: 训练数据特征
            y: 训练数据标签
            external_features: 外部验证数据集可用的特征列表（如果为None则不限制）
            p_threshold: p值阈值（默认0.05，FDR校正后）
            corr_threshold: 相关性阈值（默认0.8）
            n_features_range: 目标特征数量范围（默认10-20）
            effect_threshold_cont: 连续变量效应量阈值（rank-biserial相关）
            effect_threshold_cat: 分类变量效应量阈值（Cramer's V）
            random_state: 随机种子
        """
        def _select_once(X_in, y_in, verbose=True):
            if verbose:
                print("\n" + "=" * 80)
                print("基于p值+效应量+相关性的特征选择（外部验证优化版）")
                print("=" * 80)

            # 步骤1: 如果指定了外部特征列表，先筛选出共同特征
            if external_features is not None:
                common_features = [f for f in X_in.columns if f in external_features]
                X_filtered = X_in[common_features]
                if verbose:
                    print(f"\n✓ 训练集原始特征数: {len(X_in.columns)}")
                    print(f"✓ 外部数据集特征数: {len(external_features)}")
                    print(f"✓ 共同特征数: {len(common_features)}")
            else:
                X_filtered = X_in
                common_features = X_in.columns.tolist()
                if verbose:
                    print(f"\n✓ 特征数: {len(X_in.columns)}")

            # 步骤2: 计算p值
            if verbose:
                print("\n" + "-" * 80)
                print("步骤1: 计算特征p值")
                print("-" * 80)

            p_values = {}
            effect_sizes = {}
            effect_types = {}
            feature_types = {}
            for feat in common_features:
                try:
                    X_feat = X_filtered[feat].dropna()
                    y_feat = y_in.loc[X_feat.index]

                    # 根据唯一值数量选择检验方法
                    unique_vals = X_feat.nunique()

                    if unique_vals <= 10:  # 分类特征，使用卡方检验
                        feature_types[feat] = 'categorical'
                        contingency_table = pd.crosstab(X_feat, y_feat)
                        if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
                            p_values[feat] = 1.0
                            effect_sizes[feat] = 0.0
                            effect_types[feat] = 'cramers_v'
                            continue
                        chi2, p_val, dof, expected = chi2_contingency(contingency_table)
                        p_values[feat] = p_val
                        n = contingency_table.to_numpy().sum()
                        r, k = contingency_table.shape
                        denom = min(k - 1, r - 1)
                        if n > 0 and denom > 0:
                            effect_sizes[feat] = np.sqrt(chi2 / (n * denom))
                        else:
                            effect_sizes[feat] = 0.0
                        effect_types[feat] = 'cramers_v'
                    else:  # 连续特征，使用Mann-Whitney U检验
                        feature_types[feat] = 'continuous'
                        group0 = X_feat[y_feat == 0]
                        group1 = X_feat[y_feat == 1]
                        if len(group0) == 0 or len(group1) == 0:
                            p_values[feat] = 1.0
                            effect_sizes[feat] = 0.0
                            effect_types[feat] = 'rank_biserial'
                            continue
                        u_stat, p_val = mannwhitneyu(group0, group1, alternative='two-sided')
                        p_values[feat] = p_val
                        n1 = len(group0)
                        n2 = len(group1)
                        if n1 > 0 and n2 > 0:
                            effect_sizes[feat] = 1 - (2 * u_stat) / (n1 * n2)
                        else:
                            effect_sizes[feat] = 0.0
                        effect_types[feat] = 'rank_biserial'

                except Exception as e:
                    if verbose:
                        print(f"⚠ {feat}: 计算p值失败 ({str(e)[:50]})")
                    p_values[feat] = 1.0
                    effect_sizes[feat] = 0.0
                    effect_types[feat] = 'unknown'
                    feature_types[feat] = 'unknown'

            p_values_raw = p_values.copy()
            if common_features:
                p_vals = [p_values_raw[f] for f in common_features]
                _, p_vals_fdr, _, _ = multipletests(p_vals, alpha=p_threshold, method='fdr_bh')
                p_values = dict(zip(common_features, p_vals_fdr))
            else:
                p_values = {}

            # 按p值排序
            p_values_sorted = sorted(p_values.items(), key=lambda x: x[1])

            # 显示前20个
            if verbose:
                print(f"\np值最小的前20个特征:")
                print(f"{'排名':<5} {'特征':<35} {'p值':<15} {'效应量':<10} {'类型'}")
                print("-" * 80)
                for i, (feat, p_val) in enumerate(p_values_sorted[:20], 1):
                    p_str = f"<1e-308" if p_val < 1e-308 else f"{p_val:.3e}"
                    eff = effect_sizes.get(feat, 0.0)
                    eff_str = f"{eff:.3f}"
                    eff_type = effect_types.get(feat, '')
                    print(f"{i:<5} {feat:<35} {p_str:<15} {eff_str:<10} {eff_type}")

            # 筛选显著且效应量达标的特征
            significant_features = []
            for feat, p_val in p_values.items():
                feat_type = feature_types.get(feat, 'unknown')
                eff = abs(effect_sizes.get(feat, 0.0))
                if feat_type == 'continuous':
                    eff_threshold = effect_threshold_cont
                elif feat_type == 'categorical':
                    eff_threshold = effect_threshold_cat
                else:
                    eff_threshold = max(effect_threshold_cont, effect_threshold_cat)
                if p_val < p_threshold and eff >= eff_threshold:
                    significant_features.append(feat)
            if verbose:
                print(
                    f"\n✓ FDR校正后 p<{p_threshold} 且效应量达标的特征: {len(significant_features)}个"
                )
                print(
                    f"  - 连续变量阈值: |rank-biserial|>={effect_threshold_cont}"
                )
                print(
                    f"  - 分类变量阈值: Cramer's V>={effect_threshold_cat}"
                )

            # 步骤3: 去除高相关性特征
            if verbose:
                print("\n" + "-" * 80)
                print(f"步骤2: 去除高相关性特征（|r| > {corr_threshold}）")
                print("-" * 80)

            X_significant = X_filtered[significant_features]
            corr_matrix = X_significant.corr(method='spearman').abs()

            # 找出高度相关的特征对
            high_corr_pairs = []
            for i in range(len(significant_features)):
                for j in range(i + 1, len(significant_features)):
                    corr_val = corr_matrix.iloc[i, j]
                    if corr_val > corr_threshold:
                        feat1 = significant_features[i]
                        feat2 = significant_features[j]
                        high_corr_pairs.append((feat1, feat2, corr_val))

            if high_corr_pairs and verbose:
                print(f"\n发现 {len(high_corr_pairs)} 对高相关特征:")
                for feat1, feat2, corr_val in high_corr_pairs[:10]:
                    print(f"  {feat1:<35} <-> {feat2:<35}: r={corr_val:.4f}")
                if len(high_corr_pairs) > 10:
                    print(f"  ... (还有 {len(high_corr_pairs)-10} 对)")

            # 从高相关对中移除p值较大的特征
            features_to_remove = set()
            for feat1, feat2, corr_val in high_corr_pairs:
                p1 = p_values[feat1]
                p2 = p_values[feat2]
                if p1 < p2 and feat2 not in features_to_remove:
                    features_to_remove.add(feat2)
                elif p2 < p1 and feat1 not in features_to_remove:
                    features_to_remove.add(feat1)
                else:
                    e1 = abs(effect_sizes.get(feat1, 0.0))
                    e2 = abs(effect_sizes.get(feat2, 0.0))
                    if e1 >= e2 and feat2 not in features_to_remove:
                        features_to_remove.add(feat2)
                    elif feat1 not in features_to_remove:
                        features_to_remove.add(feat1)

            if verbose:
                print(f"\n✓ 移除 {len(features_to_remove)} 个高相关特征")

            # 最终特征
            final_features = [f for f in significant_features if f not in features_to_remove]

            # 步骤4: 如果特征数量不在目标范围内，调整
            min_features, max_features = n_features_range

            if len(final_features) < min_features:
                if verbose:
                    print(f"\n⚠ 特征数量({len(final_features)})少于目标最小值({min_features})")
                    print(f"   放宽相关性阈值，增加特征...")
                # 从被移除的特征中按p值选择补充
                removed_sorted = sorted([(f, p_values[f]) for f in features_to_remove],
                                       key=lambda x: x[1])
                for feat, _ in removed_sorted:
                    if len(final_features) >= min_features:
                        break
                    final_features.append(feat)

            elif len(final_features) > max_features:
                if verbose:
                    print(f"\n⚠ 特征数量({len(final_features)})多于目标最大值({max_features})")
                    print(f"   选择p值最小的{max_features}个特征...")
                # 按p值排序，选择前N个
                final_features_sorted = sorted(final_features, key=lambda x: p_values[x])
                final_features = final_features_sorted[:max_features]

            return {
                'final_features': final_features,
                'p_values': p_values,
                'p_values_raw': p_values_raw,
                'common_features': common_features,
                'effect_sizes': effect_sizes,
                'effect_types': effect_types,
                'feature_types': feature_types
            }

        base_result = _select_once(X, y, verbose=True)
        base_features = base_result['final_features']
        p_values = base_result['p_values']
        p_values_raw = base_result['p_values_raw']
        common_features = base_result['common_features']
        effect_sizes = base_result['effect_sizes']
        effect_types = base_result['effect_types']
        feature_types = base_result['feature_types']

        min_features, max_features = n_features_range
        final_features = base_features

        # 保存结果
        self.selected_features = final_features

        # 创建特征信息DataFrame
        feature_data = {
            'feature': final_features,
            'p_value': [p_values.get(f, 1.0) for f in final_features],
            'p_value_raw': [p_values_raw.get(f, 1.0) for f in final_features],
            'effect_size': [effect_sizes.get(f, 0.0) for f in final_features],
            'effect_size_type': [effect_types.get(f, '') for f in final_features],
            'feature_type': [feature_types.get(f, '') for f in final_features],
        }

        feature_importance = pd.DataFrame(feature_data)
        feature_importance = feature_importance.sort_values('p_value')

        self.feature_importance = feature_importance

        # 最终总结
        print("\n" + "=" * 80)
        print("特征选择完成")
        print("=" * 80)
        print(f"✓ 最终选择特征数: {len(final_features)}")
        print(f"✓ 特征数量范围: {min_features}-{max_features}")
        print(f"✓ p值阈值(FDR校正后): < {p_threshold}")
        print(f"✓ 相关性阈值: |r| < {corr_threshold}")
        print(
            f"✓ 效应量阈值: 连续 |rank-biserial| >= {effect_threshold_cont}, "
            f"分类 Cramer's V >= {effect_threshold_cat}"
        )

        print(f"\n最终特征列表:")
        print(f"{'排名':<5} {'特征':<35} {'p值':<15} {'效应量':<10} {'类型'}")
        print("-" * 80)
        for i, row in self.feature_importance.iterrows():
            p_str = f"<1e-308" if row['p_value'] < 1e-308 else f"{row['p_value']:.3e}"
            eff_str = f"{row['effect_size']:.3f}" if 'effect_size' in row else ""
            eff_type = row['effect_size_type'] if 'effect_size_type' in row else ""
            print(f"{i+1:<5} {row['feature']:<35} {p_str:<15} {eff_str:<10} {eff_type}")

        return self.selected_features, self.feature_importance
