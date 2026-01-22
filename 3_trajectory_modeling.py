"""
轨迹建模模块
- 时间序列重采样和对齐
- 基于DTW距离的时间序列K-means聚类
- 轨迹可视化
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class TrajectoryModeler:
    def __init__(self, input_dir='processed', output_dir='results'):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / 'figures').mkdir(exist_ok=True)
        (self.output_dir / 'models').mkdir(exist_ok=True)
        
    def load_data(self):
        """加载时序数据"""
        print("加载时序数据...")
        df = pd.read_csv(
            self.input_dir / 'hypertension_sequences.csv',
            encoding='utf-8-sig'
        )
        df['随访时间'] = pd.to_datetime(df['随访时间'])
        return df
    
    def resample_trajectory(self, group, variable='收缩压', n_points=10):
        """
        将不同长度的时序数据重采样为固定长度
        使用线性插值
        """
        if len(group) < 2:
            return np.full(n_points, group[variable].iloc[0])
        
        # 原始时间点（归一化到0-1）
        x_old = np.linspace(0, 1, len(group))
        y_old = group[variable].values
        
        # 新的时间点
        x_new = np.linspace(0, 1, n_points)
        
        # 线性插值
        f = interp1d(x_old, y_old, kind='linear', fill_value='extrapolate')
        y_new = f(x_new)
        
        return y_new
    
    def create_trajectory_matrix(self, df, variables=['收缩压', '舒张压'], 
                                 n_points=10, min_visits=3):
        """
        创建轨迹矩阵
        返回: (n_patients, n_points, n_variables)
        """
        print(f"\n构建轨迹矩阵 (重采样为{n_points}个时间点)...")
        
        trajectories = []
        patient_ids = []
        
        for patient_id, group in tqdm(df.groupby('用户标识'), desc="重采样轨迹"):
            if len(group) < min_visits:
                continue
            
            group = group.sort_values('随访时间')
            
            # 为每个变量重采样
            traj = []
            for var in variables:
                resampled = self.resample_trajectory(group, var, n_points)
                traj.append(resampled)
            
            trajectories.append(np.array(traj).T)  # (n_points, n_variables)
            patient_ids.append(patient_id)
        
        trajectory_matrix = np.array(trajectories)  # (n_patients, n_points, n_variables)
        
        print(f"轨迹矩阵形状: {trajectory_matrix.shape}")
        print(f"患者数量: {len(patient_ids)}")
        
        return trajectory_matrix, patient_ids
    
    def fit_kmeans_dtw(self, trajectory_matrix, n_clusters=5, metric='dtw'):
        """
        使用DTW距离进行K-means聚类
        """
        print(f"\n使用{metric}距离进行K-means聚类 (k={n_clusters})...")
        
        # 标准化
        scaler = TimeSeriesScalerMeanVariance()
        X_scaled = scaler.fit_transform(trajectory_matrix)
        
        # DTW K-means
        model = TimeSeriesKMeans(
            n_clusters=n_clusters,
            metric=metric,
            max_iter=10,
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        
        labels = model.fit_predict(X_scaled)
        
        print(f"聚类完成！")
        print(f"各类别样本数: {np.bincount(labels)}")
        
        return model, labels, scaler
    
    def fit_kmeans_euclidean(self, trajectory_matrix, n_clusters=5):
        """
        使用欧式距离进行K-means聚类（更快）
        """
        print(f"\n使用欧式距离进行K-means聚类 (k={n_clusters})...")
        
        # 将3D矩阵展平为2D (n_patients, n_points*n_variables)
        n_patients = trajectory_matrix.shape[0]
        X_flat = trajectory_matrix.reshape(n_patients, -1)
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_flat)
        
        # K-means
        model = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10,
            max_iter=300
        )
        
        labels = model.fit_predict(X_scaled)
        
        print(f"聚类完成！")
        print(f"各类别样本数: {np.bincount(labels)}")
        
        return model, labels, scaler
    
    def plot_trajectory_clusters(self, trajectory_matrix, labels, 
                                 variable_names=['收缩压', '舒张压'],
                                 save_path=None):
        """可视化轨迹聚类结果"""
        n_clusters = len(np.unique(labels))
        n_variables = trajectory_matrix.shape[2]
        
        fig, axes = plt.subplots(n_variables, n_clusters, 
                                figsize=(4*n_clusters, 4*n_variables))
        
        if n_variables == 1:
            axes = axes.reshape(1, -1)
        
        colors = plt.cm.Set3(np.linspace(0, 1, n_clusters))
        
        for var_idx, var_name in enumerate(variable_names):
            for cluster_idx in range(n_clusters):
                ax = axes[var_idx, cluster_idx]
                
                # 获取该类别的所有轨迹
                cluster_trajectories = trajectory_matrix[labels == cluster_idx, :, var_idx]
                
                # 绘制所有轨迹（半透明）
                for traj in cluster_trajectories:
                    ax.plot(traj, alpha=0.1, color=colors[cluster_idx])
                
                # 绘制平均轨迹（粗线）
                mean_traj = cluster_trajectories.mean(axis=0)
                ax.plot(mean_traj, linewidth=3, color=colors[cluster_idx], 
                       label=f'平均轨迹')
                
                # 绘制标准差带
                std_traj = cluster_trajectories.std(axis=0)
                x = np.arange(len(mean_traj))
                ax.fill_between(x, mean_traj - std_traj, mean_traj + std_traj,
                               alpha=0.3, color=colors[cluster_idx])
                
                ax.set_title(f'类别 {cluster_idx} (n={len(cluster_trajectories)})\n{var_name}')
                ax.set_xlabel('时间点')
                ax.set_ylabel(var_name)
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"轨迹图已保存: {save_path}")
        
        plt.close()
    
    def analyze_clusters(self, df_features, labels, patient_ids):
        """分析每个聚类的特征"""
        print("\n分析聚类特征...")
        
        # 添加聚类标签
        df_analysis = df_features[df_features['用户标识'].isin(patient_ids)].copy()
        label_map = dict(zip(patient_ids, labels))
        df_analysis['轨迹聚类'] = df_analysis['用户标识'].map(label_map)
        
        # 统计关键特征
        key_features = [
            '血压达标率', '早期达标率', '近期达标率',
            '收缩压_均值', '收缩压_标准差', '收缩压_变异系数',
            '综合依从性评分', '服药规律率', '盐控制良好率',
            '随访总次数', '随访规律性'
        ]
        
        cluster_summary = df_analysis.groupby('轨迹聚类')[key_features].mean()
        
        print("\n各聚类的平均特征:")
        print(cluster_summary.round(2))
        
        return df_analysis, cluster_summary
    
    def run(self, n_clusters=5, method='euclidean', n_points=10):
        """
        执行完整的轨迹建模流程
        
        Parameters:
        -----------
        n_clusters: int, 聚类数量
        method: str, 'dtw' 或 'euclidean'
        n_points: int, 重采样的时间点数量
        """
        print("="*60)
        print("开始轨迹建模")
        print(f"聚类方法: {method}, 聚类数量: {n_clusters}")
        print("="*60)
        
        # 1. 加载数据
        df_sequences = self.load_data()
        df_features = pd.read_csv(
            self.input_dir / 'patient_features.csv',
            encoding='utf-8-sig'
        )
        
        # 2. 创建轨迹矩阵
        trajectory_matrix, patient_ids = self.create_trajectory_matrix(
            df_sequences, 
            variables=['收缩压', '舒张压'],
            n_points=n_points
        )
        
        # 3. 轨迹聚类
        if method == 'dtw':
            model, labels, scaler = self.fit_kmeans_dtw(
                trajectory_matrix, n_clusters=n_clusters
            )
        else:
            model, labels, scaler = self.fit_kmeans_euclidean(
                trajectory_matrix, n_clusters=n_clusters
            )
        
        # 4. 可视化轨迹
        self.plot_trajectory_clusters(
            trajectory_matrix, 
            labels,
            variable_names=['收缩压', '舒张压'],
            save_path=self.output_dir / 'figures' / f'trajectory_clusters_{method}_k{n_clusters}.png'
        )
        
        # 5. 分析聚类特征
        df_analysis, cluster_summary = self.analyze_clusters(
            df_features, labels, patient_ids
        )
        
        # 6. 保存结果
        print("\n保存结果...")
        df_analysis.to_csv(
            self.output_dir / f'trajectory_clustering_{method}_k{n_clusters}.csv',
            index=False,
            encoding='utf-8-sig'
        )
        cluster_summary.to_csv(
            self.output_dir / f'cluster_summary_{method}_k{n_clusters}.csv',
            encoding='utf-8-sig'
        )
        
        # 保存模型
        import pickle
        with open(self.output_dir / 'models' / f'trajectory_model_{method}_k{n_clusters}.pkl', 'wb') as f:
            pickle.dump({
                'model': model,
                'scaler': scaler,
                'patient_ids': patient_ids,
                'labels': labels,
                'method': method,
                'n_clusters': n_clusters,
                'n_points': n_points
            }, f)
        
        print("\n" + "="*60)
        print("轨迹建模完成！")
        print(f"聚类结果: {self.output_dir / f'trajectory_clustering_{method}_k{n_clusters}.csv'}")
        print(f"聚类摘要: {self.output_dir / f'cluster_summary_{method}_k{n_clusters}.csv'}")
        print("="*60)
        
        return df_analysis, cluster_summary


if __name__ == '__main__':
    modeler = TrajectoryModeler()
    
    # 使用欧式距离（更快）
    df_analysis, cluster_summary = modeler.run(
        n_clusters=5, 
        method='euclidean',
        n_points=10
    )
    
    # 如果想尝试DTW（更准确但更慢），取消下面注释
    # df_analysis_dtw, cluster_summary_dtw = modeler.run(
    #     n_clusters=5, 
    #     method='dtw',
    #     n_points=10
    # )

