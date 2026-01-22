"""
可视化模块
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """可视化工具类"""
    
    def __init__(self, output_dir='output/figures'):
        self.output_dir = output_dir
        import os
        os.makedirs(output_dir, exist_ok=True)
        
    def plot_roc_curves(self, results, save_path=None):
        """绘制ROC曲线"""
        plt.figure(figsize=(10, 8))
        
        for model_name, result in results.items():
            fpr, tpr, _ = roc_curve(result['y_test_proba'].index.map(
                lambda x: result['y_test_proba'].loc[x] if x in result['y_test_proba'].index else 0
            ), result['y_test_proba'])
            
            # 简化版本：直接使用存储的预测
            try:
                from sklearn.metrics import roc_auc_score
                auc_score = result['test_auc']
                
                # 重新计算ROC曲线
                y_test = [0] * len(result['y_test_proba'])
                fpr, tpr, _ = roc_curve(y_test, result['y_test_proba'])
                
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.3f})', linewidth=2)
            except:
                print(f"警告: 无法绘制 {model_name} 的ROC曲线")
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC曲线已保存: {save_path}")
        
        plt.close()
    
    def plot_feature_importance(self, model, feature_names, top_n=20, save_path=None):
        """绘制特征重要性"""
        # 获取特征重要性
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            print("模型不支持特征重要性可视化")
            return
        
        # 创建DataFrame
        feature_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        # 绘图
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feature_imp, y='feature', x='importance', palette='viridis')
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征重要性图已保存: {save_path}")
        
        plt.close()
    
    def plot_confusion_matrix(self, cm, model_name, save_path=None):
        """绘制混淆矩阵"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存: {save_path}")
        
        plt.close()
    
    def plot_model_comparison(self, results_df, save_path=None):
        """绘制模型比较图"""
        # 准备数据
        metrics = ['测试准确率', '测试精确率', '测试召回率', '测试F1分数', '测试AUC']
        
        # 转换为数值
        plot_data = results_df.copy()
        for metric in metrics:
            plot_data[metric] = plot_data[metric].astype(float)
        
        # 创建子图
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # 绘制每个指标
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            plot_data_sorted = plot_data.sort_values(metric, ascending=True)
            
            bars = ax.barh(plot_data_sorted['模型'], plot_data_sorted[metric], color='skyblue')
            
            # 添加数值标签
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2, 
                       f'{width:.3f}', ha='left', va='center', fontsize=9)
            
            ax.set_xlabel('Score', fontsize=10)
            ax.set_title(metric, fontsize=12, fontweight='bold')
            ax.set_xlim([0, 1])
            ax.grid(axis='x', alpha=0.3)
        
        # 删除多余的子图
        fig.delaxes(axes[5])
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"模型比较图已保存: {save_path}")
        
        plt.close()
    
    def plot_score_distribution(self, scores, labels, save_path=None):
        """绘制分数分布"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # 总体分布
        axes[0].hist(scores, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Risk Score', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Overall Score Distribution', fontsize=14, fontweight='bold')
        axes[0].grid(alpha=0.3)
        
        # 按标签分布
        scores_pos = scores[labels == 1]
        scores_neg = scores[labels == 0]
        
        axes[1].hist(scores_neg, bins=30, alpha=0.5, label='Negative', color='green', edgecolor='black')
        axes[1].hist(scores_pos, bins=30, alpha=0.5, label='Positive', color='red', edgecolor='black')
        axes[1].set_xlabel('Risk Score', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Score Distribution by Class', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"分数分布图已保存: {save_path}")
        
        plt.close()
    
    def plot_calibration_curve(self, y_true, y_pred_proba, n_bins=10, save_path=None):
        """绘制校准曲线"""
        # 计算校准曲线
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        calibration_data = []
        for i in range(n_bins):
            mask = (y_pred_proba >= bin_edges[i]) & (y_pred_proba < bin_edges[i + 1])
            if mask.sum() > 0:
                true_prob = y_true[mask].mean()
                pred_prob = y_pred_proba[mask].mean()
                count = mask.sum()
                calibration_data.append({
                    'predicted': pred_prob,
                    'actual': true_prob,
                    'count': count
                })
        
        calib_df = pd.DataFrame(calibration_data)
        
        # 绘图
        plt.figure(figsize=(10, 8))
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')
        
        if len(calib_df) > 0:
            plt.scatter(calib_df['predicted'], calib_df['actual'], 
                       s=calib_df['count']*2, alpha=0.6, c='blue', label='Model')
            plt.plot(calib_df['predicted'], calib_df['actual'], 'b-', linewidth=2)
        
        plt.xlabel('Predicted Probability', fontsize=12)
        plt.ylabel('Actual Probability', fontsize=12)
        plt.title('Calibration Curve', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"校准曲线已保存: {save_path}")
        
        plt.close()
    
    def plot_pr_curve(self, y_true, y_pred_proba, save_path=None):
        """绘制Precision-Recall曲线"""
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, 'b-', linewidth=2, label='PR Curve')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR曲线已保存: {save_path}")
        
        plt.close()
    
    def create_eda_plots(self, df, target_col='target', save_dir=None):
        """创建探索性数据分析图表"""
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
        
        # 1. 目标变量分布
        plt.figure(figsize=(8, 6))
        df[target_col].value_counts().plot(kind='bar', color=['green', 'red'])
        plt.xlabel('Class', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Target Distribution', fontsize=14, fontweight='bold')
        plt.xticks(rotation=0)
        plt.tight_layout()
        if save_dir:
            plt.savefig(f'{save_dir}/target_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 数值特征分布
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:9]
        if len(numeric_cols) > 0:
            fig, axes = plt.subplots(3, 3, figsize=(15, 12))
            axes = axes.flatten()
            
            for idx, col in enumerate(numeric_cols):
                if idx < 9:
                    df[col].hist(bins=30, ax=axes[idx], color='skyblue', edgecolor='black')
                    axes[idx].set_title(col, fontsize=10)
                    axes[idx].set_xlabel('')
            
            plt.suptitle('Numeric Features Distribution', fontsize=14, fontweight='bold')
            plt.tight_layout()
            if save_dir:
                plt.savefig(f'{save_dir}/numeric_distributions.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. 相关性矩阵
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:15]
        if len(numeric_cols) > 1:
            plt.figure(figsize=(12, 10))
            corr = df[numeric_cols].corr()
            sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, 
                       square=True, linewidths=0.5)
            plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
            plt.tight_layout()
            if save_dir:
                plt.savefig(f'{save_dir}/correlation_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"EDA图表已生成并保存到: {save_dir}")

