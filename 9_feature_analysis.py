#!/usr/bin/env python3
"""
特征重要性与交互作用分析模块
============================================

目标：
1. 识别对高血压控制最重要的特征
2. 检测特征间的协同/拮抗作用

Author: Research Team
Date: 2025-10
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class FeatureAnalysis:
    """特征重要性与交互作用分析"""
    
    def __init__(self, input_dir='processed', output_dir='results'):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        (self.output_dir / 'feature_analysis').mkdir(exist_ok=True, parents=True)
        
    def load_data(self):
        """加载数据"""
        print("\n加载数据...")
        
        # 加载患者特征
        df_features = pd.read_csv(
            self.input_dir / 'patient_features_complete.csv',
            encoding='utf-8-sig'
        )
        original_rows = len(df_features)
        
        # 加载聚类结果（如果存在）
        # 尝试多个可能的聚类结果文件
        cluster_files = [
            self.output_dir / 'vae_clusters.csv',
            self.output_dir / 'cluster_assignments.csv',
            self.output_dir / 'clustering_kmeans_k5.csv',
            self.output_dir / 'clustering_gmm_k5.csv',
        ]
        
        cluster_loaded = False
        for cluster_file in cluster_files:
            if cluster_file.exists():
                print(f"  加载聚类结果: {cluster_file.name}")
                df_clusters = pd.read_csv(cluster_file, encoding='utf-8-sig')
                
                # 查找聚类标签列（可能叫cluster或cluster_label或聚类标签）
                cluster_col = None
                for col in ['cluster', 'cluster_label', 'Cluster', 'label', '聚类标签', 'Cluster_Label']:
                    if col in df_clusters.columns:
                        cluster_col = col
                        break
                
                if cluster_col:
                    df_clusters = df_clusters.rename(columns={cluster_col: 'cluster'})
                    df = df_features.merge(
                        df_clusters[['用户标识', 'cluster']], 
                        on='用户标识', 
                        how='left'
                    )
                    if len(df) != original_rows:
                        print(f"  警告: 合并后样本量 {len(df):,} 与原始特征 {original_rows:,} 不一致，可能存在重复或缺失ID")
                    missing_ratio = df['cluster'].isna().mean()
                    if missing_ratio > 0:
                        print(f"  警告: 有 {missing_ratio:.2%} 的样本缺少聚类标签，请确认ID匹配")
                    cluster_loaded = True
                    print(f"  成功加载聚类标签: {df['cluster'].nunique()} 个聚类")
                    break
        
        if not cluster_loaded:
            print("  警告: 未找到聚类结果文件，请先运行聚类分析")
            df = df_features
            df['cluster'] = -1
        
        print(f"  加载 {len(df):,} 个患者的数据")
        return df
    
    def feature_importance_anova(self, df, feature_cols):
        """
        方法1: 基于ANOVA的特征重要性分析
        计算各特征在聚类间的差异显著性和效应量
        """
        print("\n" + "="*80)
        print("1. 基于聚类差异的特征重要性分析 (ANOVA)")
        print("="*80)
        
        if 'cluster' not in df.columns or df['cluster'].max() < 0:
            print("  错误: 缺少聚类标签，跳过此分析")
            return None
        
        results = []
        n_clusters = df['cluster'].nunique()
        
        for feature in tqdm(feature_cols, desc="计算特征重要性"):
            try:
                # 检查特征是否存在且有有效值
                if feature not in df.columns:
                    continue
                
                # 提取各聚类的数据
                groups = [df[df['cluster'] == i][feature].dropna() 
                         for i in range(n_clusters)]
                
                # 过滤空组
                groups = [g for g in groups if len(g) > 0]
                if len(groups) < 2:
                    continue
                
                # ANOVA检验
                f_stat, p_value = stats.f_oneway(*groups)
                
                # 计算效应量 (eta-squared)
                all_values = df[feature].dropna()
                ss_between = sum(len(g) * (g.mean() - all_values.mean())**2 
                               for g in groups)
                ss_total = ((all_values - all_values.mean())**2).sum()
                eta_squared = ss_between / ss_total if ss_total > 0 else 0
                
                # 计算聚类间变异系数
                cluster_means = [g.mean() for g in groups]
                overall_mean = np.mean(cluster_means)
                cv_between = (np.std(cluster_means) / abs(overall_mean) * 100 
                             if overall_mean != 0 else 0)
                
                results.append({
                    'feature': feature,
                    'f_statistic': f_stat,
                    'p_value': p_value,
                    'eta_squared': eta_squared,
                    'cv_between': cv_between,
                    'effect_size_label': self._interpret_effect_size(eta_squared)
                })
                
            except Exception as e:
                print(f"  警告: 特征 {feature} 计算失败: {str(e)}")
                continue
        
        if not results:
            print("  错误: 没有成功计算任何特征的重要性")
            return None
        
        # 转为DataFrame并排序
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('eta_squared', ascending=False)
        
        # 保存结果
        output_file = self.output_dir / 'feature_analysis' / 'feature_importance_anova.csv'
        results_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        # 显示Top特征
        print("\nTop 15 最重要特征 (基于效应量 η²):")
        print("-" * 80)
        print(results_df.head(15).to_string(index=False))
        
        print(f"\n结果已保存至: {output_file}")
        
        return results_df

    def feature_importance_random_forest(self, df, target_col='收缩压_趋势'):
        """
        方法2: 基于随机森林的特征重要性
        使用回归模型预测血压趋势，评估各输入特征的贡献
        """
        print("\n" + "="*80)
        print("2. 基于随机森林的特征重要性分析")
        print("="*80)

        if target_col not in df.columns:
            print(f"  错误: 数据中不存在目标列 {target_col}，跳过此分析")
            return None

        # 仅保留数值列，避免将类别型字段直接送入模型导致伪信号
        df_numeric = df.select_dtypes(include=[np.number]).copy()
        if target_col not in df_numeric.columns:
            print(f"  错误: 目标列 {target_col} 不是数值型，跳过")
            return None

        # 丢弃目标缺失样本
        df_numeric = df_numeric.dropna(subset=[target_col])
        if len(df_numeric) < 100:
            print("  错误: 可用样本量不足，跳过随机森林分析")
            return None

        # 明确需要排除的列，避免ID或聚类标签“泄漏”到特征中
        exclude_cols = {'用户标识', 'cluster', target_col}
        feature_cols = [c for c in df_numeric.columns if c not in exclude_cols]

        if not feature_cols:
            print("  错误: 没有可用特征列")
            return None

        X = df_numeric[feature_cols].fillna(0)
        y = df_numeric[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        rf = RandomForestRegressor(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        r2 = r2_score(y_test, rf.predict(X_test))

        importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)

        print("\nTop 15 最重要特征 (随机森林):")
        print("-" * 80)
        print(importance_df.head(15).to_string(index=False))
        print(f"\n模型R²评分: {r2:.4f}")

        output_file = self.output_dir / 'feature_analysis' / 'feature_importance_rf.csv'
        importance_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"结果已保存至: {output_file}")

        return importance_df
    
    def _interpret_effect_size(self, eta_squared):
        """解释效应量大小"""
        if eta_squared >= 0.14:
            return "大效应"
        elif eta_squared >= 0.06:
            return "中效应"
        elif eta_squared >= 0.01:
            return "小效应"
        else:
            return "极小效应"
    
    def interaction_analysis(self, df, interaction_pairs, target='血压改善率'):
        """
        特征交互作用分析
        检测协同或拮抗效应
        
        Parameters:
        -----------
        interaction_pairs : list of tuples
            要检测的特征对，例如 [('服药规律率', '随访规律性'), ...]
        """
        print("\n" + "="*80)
        print("3. 特征交互作用分析 (协同 vs 拮抗)")
        print("="*80)
        
        if target not in df.columns:
            if '收缩压_基线' in df.columns and '收缩压_最终' in df.columns:
                df[target] = ((df['收缩压_基线'] - df['收缩压_最终']) / 
                             df['收缩压_基线'] * 100)
            elif '收缩压_前3次均值' in df.columns and '收缩压_后3次均值' in df.columns:
                baseline = df['收缩压_前3次均值'].replace(0, np.nan)
                followup = df['收缩压_后3次均值']
                df[target] = (baseline - followup) / baseline * 100
            else:
                print(f"  错误: 目标变量 {target} 不存在，跳过分析")
                return None
        
        results = []
        
        for feat1, feat2 in tqdm(interaction_pairs, desc="分析特征交互"):
            try:
                # 检查特征是否存在
                if feat1 not in df.columns or feat2 not in df.columns:
                    print(f"  警告: 特征 {feat1} 或 {feat2} 不存在，跳过")
                    continue
                
                # 准备数据
                data_subset = df[[feat1, feat2, target]].dropna()
                if len(data_subset) < 50:
                    continue
                
                # 标准化特征
                scaler = StandardScaler()
                X1 = scaler.fit_transform(data_subset[[feat1]]).flatten()
                X2 = scaler.fit_transform(data_subset[[feat2]]).flatten()
                y = data_subset[target].values
                
                # 创建交互项
                X_interaction = X1 * X2
                
                # 拟合模型: Y = β0 + β1*X1 + β2*X2 + β12*(X1*X2)
                X = np.column_stack([X1, X2, X_interaction])
                reg = LinearRegression()
                reg.fit(X, y)
                
                beta1, beta2, beta12 = reg.coef_
                r2_score = reg.score(X, y)
                
                # 判断交互类型
                interaction_type, interpretation = self._interpret_interaction(
                    beta1, beta2, beta12
                )
                
                # 置换检验计算p值
                p_value = self._permutation_test(X, y, beta12, n_permutations=1000)
                
                results.append({
                    'feature_1': feat1,
                    'feature_2': feat2,
                    'beta_1': beta1,
                    'beta_2': beta2,
                    'beta_interaction': beta12,
                    'interaction_type': interaction_type,
                    'interpretation': interpretation,
                    'p_value': p_value,
                    'significant': p_value < 0.05,
                    'r2_score': r2_score,
                    'n_samples': len(data_subset)
                })
                
            except Exception as e:
                print(f"  警告: 分析 {feat1} × {feat2} 失败: {str(e)}")
                continue
        
        if not results:
            print("  错误: 没有成功分析任何特征交互")
            return None
        
        # 转为DataFrame
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('beta_interaction', 
                                            key=abs, ascending=False)
        
        # 保存结果
        output_file = self.output_dir / 'feature_analysis' / 'interaction_analysis.csv'
        results_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        # 显示显著交互
        significant = results_df[results_df['significant']]
        print(f"\n发现 {len(significant)} 对显著交互作用:")
        print("-" * 80)
        if len(significant) > 0:
            print(significant[['feature_1', 'feature_2', 'interaction_type', 
                              'beta_interaction', 'p_value']].to_string(index=False))
        else:
            print("  未发现显著的特征交互作用")
        
        print(f"\n结果已保存至: {output_file}")
        
        return results_df
    
    def _interpret_interaction(self, beta1, beta2, beta12, threshold=0.01):
        """解释交互作用类型"""
        if abs(beta12) < threshold:
            return "无显著交互", "两特征独立作用"
        
        if beta12 > 0:
            if (beta1 > 0 and beta2 > 0) or (beta1 < 0 and beta2 < 0):
                return "协同作用", "两因素联合效果 > 各自效果之和"
            else:
                return "正交互", "存在正向交互但模式复杂"
        else:  # beta12 < 0
            if (beta1 > 0 and beta2 < 0) or (beta1 < 0 and beta2 > 0):
                return "拮抗作用", "一个因素削弱另一个的效果"
            else:
                return "负交互", "存在负向交互但模式复杂"
    
    def _permutation_test(self, X, y, observed_beta12, n_permutations=1000):
        """置换检验计算p值"""
        null_betas = []
        
        for _ in range(n_permutations):
            y_perm = np.random.permutation(y)
            reg_perm = LinearRegression()
            reg_perm.fit(X, y_perm)
            null_betas.append(reg_perm.coef_[2])
        
        p_value = np.mean(np.abs(null_betas) >= np.abs(observed_beta12))
        return p_value
    
    def plot_feature_importance(self, importance_df, top_n=15, method='ANOVA'):
        """绘制特征重要性条形图"""
        print(f"\n绘制特征重要性图 ({method})...")
        
        top_features = importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if method == 'ANOVA':
            y_col = 'eta_squared'
            xlabel = '效应量 (η²)'
            colors = top_features['eta_squared'].values
        else:
            y_col = 'importance'
            xlabel = '特征重要性'
            colors = top_features['importance'].values
        
        bars = ax.barh(range(top_n), top_features[y_col].values)
        
        # 颜色映射
        norm = plt.Normalize(vmin=colors.min(), vmax=colors.max())
        cmap = plt.cm.viridis
        for bar, color in zip(bars, colors):
            bar.set_color(cmap(norm(color)))
        
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(top_features['feature'].values)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_title(f'Top {top_n} 最重要特征 ({method})', 
                    fontsize=14, fontweight='bold', pad=15)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / 'feature_analysis' / f'feature_importance_{method.lower()}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  图表已保存至: {save_path}")
        plt.close()
    
    def plot_interaction_heatmap(self, interaction_df):
        """绘制交互作用热图"""
        print("\n绘制交互作用热图...")
        
        # 创建交互矩阵
        features = list(set(interaction_df['feature_1'].tolist() + 
                          interaction_df['feature_2'].tolist()))
        n_features = len(features)
        
        interaction_matrix = np.zeros((n_features, n_features))
        
        for _, row in interaction_df.iterrows():
            i = features.index(row['feature_1'])
            j = features.index(row['feature_2'])
            interaction_matrix[i, j] = row['beta_interaction']
            interaction_matrix[j, i] = row['beta_interaction']
        
        # 绘制热图
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(interaction_matrix, cmap='RdBu_r', aspect='auto')
        im.set_clim(-0.2, 0.2)
        
        ax.set_xticks(range(n_features))
        ax.set_yticks(range(n_features))
        ax.set_xticklabels(features, rotation=45, ha='right')
        ax.set_yticklabels(features)
        
        # 添加数值标注
        for i in range(n_features):
            for j in range(n_features):
                if abs(interaction_matrix[i, j]) > 0.01:
                    text = ax.text(j, i, f'{interaction_matrix[i, j]:.2f}',
                                 ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im, ax=ax, label='交互系数 β₁₂')
        ax.set_title('特征交互作用矩阵', fontsize=14, fontweight='bold', pad=15)
        
        plt.tight_layout()
        save_path = self.output_dir / 'feature_analysis' / 'interaction_heatmap.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  图表已保存至: {save_path}")
        plt.close()
    
    def run_full_analysis(self):
        """运行完整的特征分析流程"""
        print("\n" + "="*80)
        print(" "*20 + "特征重要性与交互作用分析")
        print("="*80)
        
        # 1. 加载数据
        df = self.load_data()
        
        # 2. 定义特征列表（仅保留数值列，避免字符串列导致ANOVA报错）
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numeric_cols
                       if col not in ['用户标识', 'cluster', '控制类型', 
                                     '依从性类型', '症状类型', '血压改善率']]
        
        print(f"\n分析 {len(feature_cols)} 个特征")
        
        # 3. 特征重要性分析（ANOVA）
        importance_anova = self.feature_importance_anova(df, feature_cols)
        if importance_anova is not None:
            self.plot_feature_importance(importance_anova, method='ANOVA')

        # 4. 基于随机森林的特征重要性（仅数值特征且排除目标列，避免泄露）
        importance_rf = self.feature_importance_random_forest(df)
        if importance_rf is not None:
            self.plot_feature_importance(importance_rf, method='RF')
        
        # 5. 交互作用分析 - 重点特征对
        interaction_pairs = [
            ('服药规律率', '随访规律性'),
            ('综合依从性评分', '随访总次数'),
            ('收缩压_均值', '舒张压_均值'),
            ('收缩压_变异系数', '服药规律率'),
            ('盐控制良好率', '无症状率'),
        ]
        
        # 过滤存在的特征对
        valid_pairs = [(f1, f2) for f1, f2 in interaction_pairs 
                      if f1 in df.columns and f2 in df.columns]
        
        if valid_pairs:
            interaction_results = self.interaction_analysis(df, valid_pairs)
            if interaction_results is not None:
                self.plot_interaction_heatmap(interaction_results)
        
        print("\n" + "="*80)
        print("✓ 特征分析完成！")
        print("="*80)
        print(f"\n结果保存在: {self.output_dir / 'feature_analysis'}")


if __name__ == '__main__':
    analyzer = FeatureAnalysis()
    analyzer.run_full_analysis()
