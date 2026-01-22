"""
聚类分析模块
- 基于多维特征的聚类（K-means, 层次聚类, GMM）
- 聚类评估（轮廓系数、DB指数等）
- 最优聚类数选择
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class MultiFeatureClustering:
    def __init__(self, input_dir='processed', output_dir='results'):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / 'figures').mkdir(exist_ok=True)
        
    def load_features(self):
        """加载特征数据"""
        print("加载特征数据...")
        df = pd.read_csv(
            self.input_dir / 'patient_features.csv',
            encoding='utf-8-sig'
        )
        return df
    
    def select_features(self, df, feature_groups='all'):
        """
        选择用于聚类的特征
        
        Parameters:
        -----------
        feature_groups: str or list
            'all': 所有数值特征
            'bp': 血压相关特征
            'compliance': 依从性特征
            'combined': 综合特征
            或自定义特征列表
        """
        # 排除的列
        exclude_cols = ['用户标识', '控制类型', '依从性类型', '症状类型']
        
        if feature_groups == 'all':
            # 选择所有数值特征
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [col for col in numeric_cols if col not in exclude_cols]
            
        elif feature_groups == 'bp':
            # 血压轨迹特征
            feature_cols = [
                '收缩压_均值', '收缩压_标准差', '收缩压_变异系数', '收缩压_趋势',
                '舒张压_均值', '舒张压_标准差', '舒张压_变异系数', '舒张压_趋势',
                '血压达标率', '早期达标率', '近期达标率',
                '脉压差_均值'
            ]
            
        elif feature_groups == 'compliance':
            # 依从性特征
            feature_cols = [
                '服药评分_均值', '服药规律率',
                '盐摄入评分_均值', '盐控制良好率',
                '尊医评分_均值', '尊医良好率',
                '心理评分_均值', '心理良好率',
                '综合依从性评分'
            ]
            
        elif feature_groups == 'combined':
            # 综合关键特征
            feature_cols = [
                # 血压控制
                '血压达标率', '收缩压_均值', '收缩压_变异系数', '收缩压_趋势',
                # 依从性
                '综合依从性评分', '服药规律率', '盐控制良好率',
                # 症状
                '无症状率', '有症状率',
                # 时序
                '随访总次数', '随访规律性'
            ]
            
        elif isinstance(feature_groups, list):
            feature_cols = feature_groups
        else:
            raise ValueError(f"未知的feature_groups: {feature_groups}")
        
        # 确保所有特征都存在
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        print(f"选择了 {len(feature_cols)} 个特征:")
        for col in feature_cols:
            print(f"  - {col}")
        
        return feature_cols
    
    def preprocess_features(self, df, feature_cols):
        """预处理特征"""
        X = df[feature_cols].copy()
        
        # 处理缺失值
        X = X.fillna(X.median())
        
        # 处理无穷值
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        return X
    
    def find_optimal_k(self, X, k_range=range(2, 11), method='kmeans'):
        """寻找最优聚类数"""
        print(f"\n寻找最优聚类数 (方法: {method})...")
        
        metrics = {
            'k': [],
            'inertia': [],
            'silhouette': [],
            'davies_bouldin': [],
            'calinski_harabasz': []
        }
        
        for k in tqdm(k_range, desc="测试不同K值"):
            if method == 'kmeans':
                model = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = model.fit_predict(X)
                inertia = model.inertia_
            elif method == 'gmm':
                model = GaussianMixture(n_components=k, random_state=42)
                labels = model.fit_predict(X)
                inertia = -model.bic(X)  # 负BIC作为inertia
            else:
                raise ValueError(f"未知方法: {method}")
            
            metrics['k'].append(k)
            metrics['inertia'].append(inertia)
            metrics['silhouette'].append(silhouette_score(X, labels))
            metrics['davies_bouldin'].append(davies_bouldin_score(X, labels))
            metrics['calinski_harabasz'].append(calinski_harabasz_score(X, labels))
        
        df_metrics = pd.DataFrame(metrics)
        
        # 绘制指标曲线
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0, 0].plot(df_metrics['k'], df_metrics['inertia'], 'o-')
        axes[0, 0].set_xlabel('聚类数 K')
        axes[0, 0].set_ylabel('Inertia / -BIC')
        axes[0, 0].set_title('肘部法则')
        axes[0, 0].grid(True)
        
        axes[0, 1].plot(df_metrics['k'], df_metrics['silhouette'], 'o-', color='green')
        axes[0, 1].set_xlabel('聚类数 K')
        axes[0, 1].set_ylabel('轮廓系数')
        axes[0, 1].set_title('轮廓系数 (越大越好)')
        axes[0, 1].grid(True)
        
        axes[1, 0].plot(df_metrics['k'], df_metrics['davies_bouldin'], 'o-', color='red')
        axes[1, 0].set_xlabel('聚类数 K')
        axes[1, 0].set_ylabel('Davies-Bouldin指数')
        axes[1, 0].set_title('Davies-Bouldin指数 (越小越好)')
        axes[1, 0].grid(True)
        
        axes[1, 1].plot(df_metrics['k'], df_metrics['calinski_harabasz'], 'o-', color='purple')
        axes[1, 1].set_xlabel('聚类数 K')
        axes[1, 1].set_ylabel('Calinski-Harabasz指数')
        axes[1, 1].set_title('Calinski-Harabasz指数 (越大越好)')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        save_path = self.output_dir / 'figures' / f'optimal_k_{method}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"最优K值分析图已保存: {save_path}")
        plt.close()
        
        # 推荐K值
        best_k_silhouette = df_metrics.loc[df_metrics['silhouette'].idxmax(), 'k']
        best_k_db = df_metrics.loc[df_metrics['davies_bouldin'].idxmin(), 'k']
        
        print(f"\n推荐的聚类数:")
        print(f"  - 基于轮廓系数: K = {best_k_silhouette}")
        print(f"  - 基于Davies-Bouldin指数: K = {best_k_db}")
        
        return df_metrics, int(best_k_silhouette)
    
    def fit_kmeans(self, X, n_clusters=5):
        """K-means聚类"""
        print(f"\n执行K-means聚类 (k={n_clusters})...")
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
        labels = model.fit_predict(X)
        return model, labels
    
    def fit_hierarchical(self, X, n_clusters=5):
        """层次聚类"""
        print(f"\n执行层次聚类 (k={n_clusters})...")
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
        labels = model.fit_predict(X)
        return model, labels
    
    def fit_gmm(self, X, n_clusters=5):
        """高斯混合模型"""
        print(f"\n执行GMM聚类 (k={n_clusters})...")
        model = GaussianMixture(n_components=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        return model, labels
    
    def plot_dendrogram(self, X, save_path=None):
        """绘制层次聚类树状图"""
        print("\n生成树状图...")
        
        # 只使用前1000个样本（太多会很慢）
        if len(X) > 1000:
            np.random.seed(42)
            indices = np.random.choice(len(X), size=1000, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        linkage_matrix = linkage(X_sample, method='ward')
        
        plt.figure(figsize=(15, 8))
        dendrogram(linkage_matrix, no_labels=True, color_threshold=0)
        plt.title('层次聚类树状图 (Ward方法)', fontsize=14)
        plt.xlabel('样本索引', fontsize=12)
        plt.ylabel('距离', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"树状图已保存: {save_path}")
        
        plt.close()
    
    def plot_pca_clusters(self, X, labels, save_path=None):
        """PCA降维可视化聚类结果"""
        print("\n生成PCA可视化...")
        
        # PCA降维到2维
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X)
        
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, 
                             cmap='Set3', s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=12)
        plt.title('聚类结果 (PCA降维可视化)', fontsize=14)
        plt.colorbar(scatter, label='聚类标签')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PCA可视化已保存: {save_path}")
        
        plt.close()
        
        return pca, X_pca
    
    def evaluate_clustering(self, X, labels):
        """评估聚类质量"""
        print("\n聚类评估指标:")
        
        silhouette = silhouette_score(X, labels)
        davies_bouldin = davies_bouldin_score(X, labels)
        calinski_harabasz = calinski_harabasz_score(X, labels)
        
        print(f"  轮廓系数 (Silhouette): {silhouette:.4f}")
        print(f"  Davies-Bouldin指数: {davies_bouldin:.4f}")
        print(f"  Calinski-Harabasz指数: {calinski_harabasz:.2f}")
        print(f"  各类别样本数: {np.bincount(labels)}")
        
        return {
            'silhouette': silhouette,
            'davies_bouldin': davies_bouldin,
            'calinski_harabasz': calinski_harabasz,
            'cluster_sizes': np.bincount(labels).tolist()
        }
    
    def analyze_cluster_characteristics(self, df, labels, feature_cols):
        """分析每个聚类的特征"""
        print("\n分析各聚类特征...")
        
        df_analysis = df.copy()
        df_analysis['聚类标签'] = labels
        
        # 统计每个聚类的平均特征
        cluster_summary = df_analysis.groupby('聚类标签')[feature_cols].mean()
        
        print("\n各聚类的平均特征:")
        print(cluster_summary.round(2))
        
        return df_analysis, cluster_summary
    
    def run(self, feature_groups='combined', n_clusters=5, 
            methods=['kmeans', 'hierarchical', 'gmm'],
            find_k=True):
        """
        执行完整的聚类分析流程
        
        Parameters:
        -----------
        feature_groups: str, 特征组 ('all', 'bp', 'compliance', 'combined')
        n_clusters: int, 聚类数量
        methods: list, 聚类方法列表
        find_k: bool, 是否自动寻找最优K值
        """
        print("="*60)
        print("开始多维特征聚类分析")
        print(f"特征组: {feature_groups}, 聚类数: {n_clusters}")
        print("="*60)
        
        # 1. 加载和准备数据
        df = self.load_features()
        feature_cols = self.select_features(df, feature_groups)
        X = self.preprocess_features(df, feature_cols)
        
        # 2. 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 3. 寻找最优K值（可选）
        if find_k and 'kmeans' in methods:
            df_metrics, optimal_k = self.find_optimal_k(X_scaled, method='kmeans')
            print(f"\n建议使用 K = {optimal_k}")
            df_metrics.to_csv(
                self.output_dir / 'optimal_k_metrics.csv',
                index=False,
                encoding='utf-8-sig'
            )
        
        # 4. 对每种方法进行聚类
        results = {}
        for method in methods:
            print(f"\n{'='*60}")
            print(f"方法: {method.upper()}")
            print(f"{'='*60}")
            
            if method == 'kmeans':
                model, labels = self.fit_kmeans(X_scaled, n_clusters)
            elif method == 'hierarchical':
                model, labels = self.fit_hierarchical(X_scaled, n_clusters)
            elif method == 'gmm':
                model, labels = self.fit_gmm(X_scaled, n_clusters)
            else:
                print(f"未知方法: {method}，跳过")
                continue
            
            # 评估
            evaluation = self.evaluate_clustering(X_scaled, labels)
            
            # 可视化
            self.plot_pca_clusters(
                X_scaled, labels,
                save_path=self.output_dir / 'figures' / f'pca_clusters_{method}_k{n_clusters}.png'
            )
            
            # 分析特征
            df_analysis, cluster_summary = self.analyze_cluster_characteristics(
                df, labels, feature_cols
            )
            
            # 保存结果
            df_analysis.to_csv(
                self.output_dir / f'clustering_{method}_k{n_clusters}.csv',
                index=False,
                encoding='utf-8-sig'
            )
            cluster_summary.to_csv(
                self.output_dir / f'cluster_summary_{method}_k{n_clusters}.csv',
                encoding='utf-8-sig'
            )
            
            results[method] = {
                'model': model,
                'labels': labels,
                'evaluation': evaluation,
                'cluster_summary': cluster_summary
            }
        
        # 5. 绘制树状图（如果使用层次聚类）
        if 'hierarchical' in methods:
            self.plot_dendrogram(
                X_scaled,
                save_path=self.output_dir / 'figures' / 'dendrogram.png'
            )
        
        print("\n" + "="*60)
        print("多维特征聚类分析完成！")
        print(f"结果保存在: {self.output_dir}")
        print("="*60)
        
        return results


if __name__ == '__main__':
    clusterer = MultiFeatureClustering()
    
    # 执行聚类分析
    results = clusterer.run(
        feature_groups='combined',  # 使用综合特征
        n_clusters=5,               # 5个聚类
        methods=['kmeans', 'hierarchical', 'gmm'],  # 三种方法
        find_k=True                 # 自动寻找最优K
    )
    
    # 比较不同方法的结果
    print("\n" + "="*60)
    print("不同方法的评估指标对比:")
    print("="*60)
    for method, result in results.items():
        eval_metrics = result['evaluation']
        print(f"\n{method.upper()}:")
        print(f"  轮廓系数: {eval_metrics['silhouette']:.4f}")
        print(f"  Davies-Bouldin指数: {eval_metrics['davies_bouldin']:.4f}")

