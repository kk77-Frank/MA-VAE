"""
可视化模块
- 聚类结果综合可视化
- 特征分布对比
- 患者轨迹对比
- 生成研究报告图表
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style('whitegrid')


class ClusterVisualizer:
    def __init__(self, input_dir='processed', results_dir='results', output_dir='results/figures'):
        self.input_dir = Path(input_dir)
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
    def load_clustering_results(self, method='kmeans', n_clusters=5):
        """加载聚类结果"""
        print(f"加载聚类结果 (方法: {method}, K={n_clusters})...")
        
        df = pd.read_csv(
            self.results_dir / f'clustering_{method}_k{n_clusters}.csv',
            encoding='utf-8-sig'
        )
        
        cluster_summary = pd.read_csv(
            self.results_dir / f'cluster_summary_{method}_k{n_clusters}.csv',
            encoding='utf-8-sig'
        )
        
        return df, cluster_summary
    
    def plot_cluster_distribution(self, df, save_path=None):
        """绘制聚类分布"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 柱状图
        cluster_counts = df['聚类标签'].value_counts().sort_index()
        axes[0].bar(cluster_counts.index, cluster_counts.values, 
                   color=sns.color_palette('Set3', len(cluster_counts)))
        axes[0].set_xlabel('聚类标签', fontsize=12)
        axes[0].set_ylabel('患者数量', fontsize=12)
        axes[0].set_title('各聚类的患者分布', fontsize=14)
        axes[0].grid(True, alpha=0.3)
        
        # 添加数量标注
        for i, (idx, val) in enumerate(cluster_counts.items()):
            axes[0].text(idx, val, str(val), ha='center', va='bottom', fontsize=10)
        
        # 饼图
        axes[1].pie(cluster_counts.values, labels=cluster_counts.index, autopct='%1.1f%%',
                   colors=sns.color_palette('Set3', len(cluster_counts)), startangle=90)
        axes[1].set_title('各聚类占比', fontsize=14)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"聚类分布图已保存: {save_path}")
        
        plt.close()
    
    def plot_feature_comparison(self, cluster_summary, features=None, save_path=None):
        """对比不同聚类的关键特征"""
        if features is None:
            # 选择关键特征
            features = [
                '血压达标率', '早期达标率', '近期达标率',
                '收缩压_均值', '收缩压_变异系数',
                '综合依从性评分', '服药规律率', '盐控制良好率',
                '随访总次数', '随访规律性'
            ]
        
        # 确保特征存在
        features = [f for f in features if f in cluster_summary.columns]
        
        n_features = len(features)
        n_rows = (n_features + 2) // 3
        
        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5*n_rows))
        axes = axes.flatten()
        
        for i, feature in enumerate(features):
            cluster_summary[feature].plot(kind='bar', ax=axes[i], 
                                         color=sns.color_palette('Set3', len(cluster_summary)))
            axes[i].set_title(feature, fontsize=12)
            axes[i].set_xlabel('聚类标签', fontsize=10)
            axes[i].set_ylabel('平均值', fontsize=10)
            axes[i].grid(True, alpha=0.3)
            axes[i].tick_params(axis='x', rotation=0)
        
        # 隐藏多余的子图
        for i in range(n_features, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征对比图已保存: {save_path}")
        
        plt.close()
    
    def plot_heatmap(self, cluster_summary, save_path=None):
        """绘制聚类特征热力图"""
        # 选择数值列
        numeric_cols = cluster_summary.select_dtypes(include=[np.number]).columns
        
        # 标准化数据用于热力图
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(cluster_summary[numeric_cols])
        df_scaled = pd.DataFrame(data_scaled, 
                                index=cluster_summary.index, 
                                columns=numeric_cols)
        
        # 绘制热力图
        plt.figure(figsize=(16, 8))
        sns.heatmap(df_scaled.T, cmap='RdYlGn', center=0, 
                   annot=True, fmt='.2f', cbar_kws={'label': '标准化值'},
                   linewidths=0.5)
        plt.title('聚类特征热力图 (标准化后)', fontsize=14)
        plt.xlabel('聚类标签', fontsize=12)
        plt.ylabel('特征', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"热力图已保存: {save_path}")
        
        plt.close()
    
    def plot_radar_chart(self, cluster_summary, features=None, save_path=None):
        """绘制雷达图对比聚类"""
        if features is None:
            features = [
                '血压达标率', '早期达标率', '综合依从性评分',
                '服药规律率', '盐控制良好率', '随访规律性'
            ]
        
        # 确保特征存在
        features = [f for f in features if f in cluster_summary.columns]
        
        # 归一化到0-1
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(cluster_summary[features])
        
        # 雷达图设置
        angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
        angles += angles[:1]  # 闭合
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        colors = sns.color_palette('Set3', len(cluster_summary))
        
        for i, (idx, row) in enumerate(cluster_summary.iterrows()):
            values = data_scaled[i].tolist()
            values += values[:1]  # 闭合
            
            ax.plot(angles, values, 'o-', linewidth=2, label=f'聚类 {idx}', color=colors[i])
            ax.fill(angles, values, alpha=0.15, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(features, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        ax.set_title('聚类特征雷达图', fontsize=14, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"雷达图已保存: {save_path}")
        
        plt.close()
    
    def plot_box_comparison(self, df, features=None, save_path=None):
        """绘制箱线图对比不同聚类的特征分布"""
        if features is None:
            features = [
                '收缩压_均值', '舒张压_均值', '血压达标率',
                '综合依从性评分', '随访总次数'
            ]
        
        # 确保特征存在
        features = [f for f in features if f in df.columns]
        
        n_features = len(features)
        n_cols = 2
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5*n_rows))
        axes = axes.flatten()
        
        for i, feature in enumerate(features):
            df.boxplot(column=feature, by='聚类标签', ax=axes[i])
            axes[i].set_title(feature, fontsize=12)
            axes[i].set_xlabel('聚类标签', fontsize=10)
            axes[i].set_ylabel(feature, fontsize=10)
            axes[i].get_figure().suptitle('')  # 移除默认标题
        
        # 隐藏多余的子图
        for i in range(n_features, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('不同聚类的特征分布箱线图', fontsize=14, y=1.00)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"箱线图已保存: {save_path}")
        
        plt.close()
    
    def plot_scatter_matrix(self, df, features=None, save_path=None):
        """绘制散点图矩阵"""
        if features is None:
            features = ['血压达标率', '综合依从性评分', '收缩压_均值', '随访总次数']
        
        # 确保特征存在
        features = [f for f in features if f in df.columns]
        
        # 添加聚类标签
        plot_data = df[features + ['聚类标签']].copy()
        
        # 使用seaborn的pairplot
        g = sns.pairplot(plot_data, hue='聚类标签', palette='Set3',
                        plot_kws={'alpha': 0.6, 's': 30},
                        diag_kind='kde', height=2.5)
        
        g.fig.suptitle('聚类特征散点图矩阵', y=1.02, fontsize=14)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"散点图矩阵已保存: {save_path}")
        
        plt.close()
    
    def create_cluster_report(self, df, cluster_summary, method='kmeans', n_clusters=5):
        """生成聚类分析报告（文本）"""
        report_path = self.output_dir / f'cluster_report_{method}_k{n_clusters}.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write(f"高血压患者分层与轨迹识别 - 聚类分析报告\n")
            f.write(f"聚类方法: {method.upper()}, 聚类数: {n_clusters}\n")
            f.write("="*60 + "\n\n")
            
            # 整体统计
            f.write("1. 整体统计\n")
            f.write("-"*60 + "\n")
            f.write(f"总患者数: {len(df)}\n")
            f.write(f"聚类数量: {n_clusters}\n")
            cluster_counts = df['聚类标签'].value_counts().sort_index()
            for idx, count in cluster_counts.items():
                percentage = count / len(df) * 100
                f.write(f"  聚类 {idx}: {count} 人 ({percentage:.1f}%)\n")
            f.write("\n")
            
            # 各聚类特征描述
            f.write("2. 各聚类特征描述\n")
            f.write("-"*60 + "\n")
            
            for cluster_id in cluster_summary.index:
                f.write(f"\n聚类 {cluster_id}:\n")
                
                row = cluster_summary.loc[cluster_id]
                
                # 血压控制特征
                f.write(f"  血压控制:\n")
                f.write(f"    - 血压达标率: {row['血压达标率']:.2%}\n")
                f.write(f"    - 早期达标率: {row['早期达标率']:.2%}\n")
                f.write(f"    - 近期达标率: {row['近期达标率']:.2%}\n")
                f.write(f"    - 平均收缩压: {row['收缩压_均值']:.1f} mmHg\n")
                f.write(f"    - 收缩压变异系数: {row['收缩压_变异系数']:.3f}\n")
                
                # 依从性特征
                f.write(f"  依从性:\n")
                f.write(f"    - 综合依从性评分: {row['综合依从性评分']:.2f}\n")
                f.write(f"    - 服药规律率: {row['服药规律率']:.2%}\n")
                f.write(f"    - 盐控制良好率: {row['盐控制良好率']:.2%}\n")
                
                # 随访特征
                f.write(f"  随访情况:\n")
                f.write(f"    - 平均随访次数: {row['随访总次数']:.1f} 次\n")
                f.write(f"    - 随访规律性: {row['随访规律性']:.2f}\n")
                
                # 症状特征
                if '无症状率' in row:
                    f.write(f"  症状表现:\n")
                    f.write(f"    - 无症状率: {row['无症状率']:.2%}\n")
                
                f.write("\n")
            
            # 类别命名建议
            f.write("3. 类别命名建议\n")
            f.write("-"*60 + "\n")
            f.write("基于特征分析，建议对各聚类命名如下：\n\n")
            
            for cluster_id in cluster_summary.index:
                row = cluster_summary.loc[cluster_id]
                
                # 根据特征自动命名
                if row['血压达标率'] >= 0.7 and row['早期达标率'] >= 0.6:
                    name = "快速控制型"
                elif row['收缩压_变异系数'] > cluster_summary['收缩压_变异系数'].median():
                    name = "波动控制型"
                elif row['血压达标率'] < 0.4:
                    name = "难控制型"
                else:
                    name = "中等控制型"
                
                if row['综合依从性评分'] >= cluster_summary['综合依从性评分'].quantile(0.7):
                    compliance = "高依从"
                elif row['综合依从性评分'] <= cluster_summary['综合依从性评分'].quantile(0.3):
                    compliance = "低依从"
                else:
                    compliance = "中等依从"
                
                f.write(f"  聚类 {cluster_id}: {name} + {compliance}\n")
                f.write(f"    人数: {cluster_counts[cluster_id]}\n")
                f.write(f"    特点: ")
                
                features = []
                if row['血压达标率'] >= 0.7:
                    features.append("血压控制良好")
                elif row['血压达标率'] < 0.4:
                    features.append("血压控制困难")
                    
                if row['服药规律率'] >= 0.8:
                    features.append("服药规律")
                elif row['服药规律率'] < 0.5:
                    features.append("服药不规律")
                
                if row['随访总次数'] >= cluster_summary['随访总次数'].quantile(0.7):
                    features.append("随访频繁")
                elif row['随访总次数'] <= cluster_summary['随访总次数'].quantile(0.3):
                    features.append("随访较少")
                
                f.write(", ".join(features) + "\n\n")
        
        print(f"聚类报告已保存: {report_path}")
    
    def run(self, method='kmeans', n_clusters=5):
        """执行完整的可视化流程"""
        print("="*60)
        print("开始生成可视化报告")
        print(f"方法: {method}, K={n_clusters}")
        print("="*60)
        
        # 加载数据
        df, cluster_summary = self.load_clustering_results(method, n_clusters)
        
        # 1. 聚类分布
        self.plot_cluster_distribution(
            df,
            save_path=self.output_dir / f'cluster_distribution_{method}_k{n_clusters}.png'
        )
        
        # 2. 特征对比
        self.plot_feature_comparison(
            cluster_summary,
            save_path=self.output_dir / f'feature_comparison_{method}_k{n_clusters}.png'
        )
        
        # 3. 热力图
        self.plot_heatmap(
            cluster_summary,
            save_path=self.output_dir / f'heatmap_{method}_k{n_clusters}.png'
        )
        
        # 4. 雷达图
        self.plot_radar_chart(
            cluster_summary,
            save_path=self.output_dir / f'radar_{method}_k{n_clusters}.png'
        )
        
        # 5. 箱线图
        self.plot_box_comparison(
            df,
            save_path=self.output_dir / f'boxplot_{method}_k{n_clusters}.png'
        )
        
        # 6. 散点图矩阵
        self.plot_scatter_matrix(
            df,
            save_path=self.output_dir / f'scatter_matrix_{method}_k{n_clusters}.png'
        )
        
        # 7. 生成文本报告
        self.create_cluster_report(df, cluster_summary, method, n_clusters)
        
        print("\n" + "="*60)
        print("可视化报告生成完成！")
        print(f"所有图表保存在: {self.output_dir}")
        print("="*60)


if __name__ == '__main__':
    visualizer = ClusterVisualizer()
    
    # 为K-means结果生成可视化
    visualizer.run(method='kmeans', n_clusters=5)
    
    # 如果有其他方法的结果，也可以生成
    # visualizer.run(method='hierarchical', n_clusters=5)
    # visualizer.run(method='gmm', n_clusters=5)

