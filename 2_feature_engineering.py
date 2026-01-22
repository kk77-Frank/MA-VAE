"""
特征工程模块
- 提取血压轨迹特征
- 计算依从性特征
- 构建症状特征
- 生成时序统计特征
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    def __init__(self, input_dir='processed', output_dir='processed'):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        
    def load_sequences(self):
        """加载预处理后的时序数据"""
        print("加载时序数据...")
        df = pd.read_csv(
            self.input_dir / 'hypertension_sequences.csv',
            encoding='utf-8-sig'
        )
        df['随访时间'] = pd.to_datetime(df['随访时间'])
        return df
    
    def extract_bp_trajectory_features(self, group):
        """提取血压轨迹特征"""
        features = {}
        
        # 基本统计特征
        features['收缩压_均值'] = group['收缩压'].mean()
        features['收缩压_标准差'] = group['收缩压'].std()
        features['收缩压_最大值'] = group['收缩压'].max()
        features['收缩压_最小值'] = group['收缩压'].min()
        features['收缩压_极差'] = features['收缩压_最大值'] - features['收缩压_最小值']
        
        features['舒张压_均值'] = group['舒张压'].mean()
        features['舒张压_标准差'] = group['舒张压'].std()
        features['舒张压_最大值'] = group['舒张压'].max()
        features['舒张压_最小值'] = group['舒张压'].min()
        features['舒张压_极差'] = features['舒张压_最大值'] - features['舒张压_最小值']
        
        # 脉压差
        features['脉压差_均值'] = features['收缩压_均值'] - features['舒张压_均值']
        
        # 血压达标情况（收缩压<140 且 舒张压<90）
        bp_controlled = (group['收缩压'] < 140) & (group['舒张压'] < 90)
        features['血压达标率'] = bp_controlled.mean()
        features['血压达标次数'] = bp_controlled.sum()
        
        # 趋势特征（线性回归斜率）
        if len(group) >= 3:
            x = np.arange(len(group))
            
            # 收缩压趋势
            slope_sbp, _, _, _, _ = stats.linregress(x, group['收缩压'].values)
            features['收缩压_趋势'] = slope_sbp
            
            # 舒张压趋势
            slope_dbp, _, _, _, _ = stats.linregress(x, group['舒张压'].values)
            features['舒张压_趋势'] = slope_dbp
        else:
            features['收缩压_趋势'] = 0
            features['舒张压_趋势'] = 0
        
        # 波动性特征（变异系数 CV）
        features['收缩压_变异系数'] = features['收缩压_标准差'] / features['收缩压_均值']
        features['舒张压_变异系数'] = features['舒张压_标准差'] / features['舒张压_均值']
        
        # 前3次随访的平均血压（早期控制情况）
        features['收缩压_前3次均值'] = group['收缩压'].head(3).mean()
        features['舒张压_前3次均值'] = group['舒张压'].head(3).mean()
        early_controlled = ((group['收缩压'].head(3) < 140) & 
                           (group['舒张压'].head(3) < 90)).mean()
        features['早期达标率'] = early_controlled
        
        # 最后3次随访的平均血压（近期控制情况）
        features['收缩压_后3次均值'] = group['收缩压'].tail(3).mean()
        features['舒张压_后3次均值'] = group['舒张压'].tail(3).mean()
        late_controlled = ((group['收缩压'].tail(3) < 140) & 
                          (group['舒张压'].tail(3) < 90)).mean()
        features['近期达标率'] = late_controlled
        
        return features
    
    def extract_compliance_features(self, group):
        """提取依从性特征"""
        features = {}
        
        # 服药依从性
        features['服药评分_均值'] = group['服药评分'].mean()
        features['服药评分_最小值'] = group['服药评分'].min()
        features['服药规律率'] = (group['服药评分'] == 3).mean()  # 规律服药的比例
        
        # 盐摄入控制
        features['盐摄入评分_均值'] = group['盐摄入评分'].mean()
        features['盐控制良好率'] = (group['盐摄入评分'] == 1).mean()  # 轻盐的比例
        
        # 尊医行为
        features['尊医评分_均值'] = group['尊医评分'].mean()
        features['尊医良好率'] = (group['尊医评分'] == 3).mean()
        
        # 心理状况
        features['心理评分_均值'] = group['心理评分'].mean()
        features['心理良好率'] = (group['心理评分'] == 3).mean()
        
        # 综合依从性评分
        features['综合依从性评分'] = (
            features['服药评分_均值'] * 0.4 +
            features['尊医评分_均值'] * 0.3 +
            (4 - features['盐摄入评分_均值']) * 0.3  # 盐摄入越低越好
        )
        
        return features
    
    def extract_symptom_features(self, group):
        """提取症状特征"""
        features = {}
        
        # 症状出现频率
        features['无症状率'] = group['症状_无症状'].mean()
        features['有症状率'] = group['症状_有症状'].mean()
        
        # 症状持续性（连续有症状的次数）
        symptom_changes = group['症状_有症状'].diff().fillna(0)
        features['症状变化次数'] = (symptom_changes != 0).sum()
        
        return features
    
    def extract_temporal_features(self, group):
        """提取时序统计特征"""
        features = {}
        
        # 随访次数
        features['随访总次数'] = len(group)
        
        # 随访时间跨度
        features['随访天数'] = (group['随访时间'].max() - 
                               group['随访时间'].min()).days
        features['随访月数'] = features['随访天数'] / 30.0
        
        # 随访频率
        if features['随访天数'] > 0:
            features['随访频率_次每月'] = features['随访总次数'] / features['随访月数']
        else:
            features['随访频率_次每月'] = 0
        
        # 随访间隔
        intervals = group['随访间隔天数'].dropna()
        if len(intervals) > 0:
            features['随访间隔_均值'] = intervals.mean()
            features['随访间隔_标准差'] = intervals.std()
            features['随访间隔_最大值'] = intervals.max()
        else:
            features['随访间隔_均值'] = 0
            features['随访间隔_标准差'] = 0
            features['随访间隔_最大值'] = 0
        
        # 随访规律性（间隔标准差越小越规律）
        if features['随访间隔_均值'] > 0:
            features['随访规律性'] = 1 / (1 + features['随访间隔_标准差'] / 
                                         features['随访间隔_均值'])
        else:
            features['随访规律性'] = 0
        
        return features
    
    def extract_clinical_features(self, group):
        """提取临床指标特征"""
        features = {}
        
        # BMI
        features['BMI_均值'] = group['体质指数'].mean()
        features['BMI_标准差'] = group['体质指数'].std()
        
        # 心率
        features['心率_均值'] = group['心率'].mean()
        features['心率_标准差'] = group['心率'].std()
        
        # 血压控制分类
        if '血压控制' in group.columns:
            features['控制满意率'] = (group['血压控制'] == 1).mean()
            features['控制不满意率'] = (group['血压控制'] == 0).mean()
        
        return features
    
    def extract_all_features(self, df):
        """提取所有特征"""
        print("\n提取患者特征...")
        
        all_features = []
        for patient_id, group in tqdm(df.groupby('用户标识'), desc="提取特征"):
            features = {'用户标识': patient_id}
            
            # 提取各类特征
            features.update(self.extract_bp_trajectory_features(group))
            features.update(self.extract_compliance_features(group))
            features.update(self.extract_symptom_features(group))
            features.update(self.extract_temporal_features(group))
            features.update(self.extract_clinical_features(group))
            
            all_features.append(features)
        
        df_features = pd.DataFrame(all_features)
        
        print(f"\n提取了 {len(df_features)} 位患者的特征")
        print(f"特征维度: {df_features.shape[1] - 1}")  # 减去用户标识列
        
        return df_features
    
    def create_trajectory_classes(self, df_features):
        """基于特征创建轨迹类别标签（用于监督验证）"""
        df = df_features.copy()
        
        # 1. 血压控制类型
        # 快速控制型: 早期达标率高
        # 波动控制型: 变异系数大
        # 难控制型: 总体达标率低
        df['控制类型'] = 'unknown'
        
        fast_control = (df['早期达标率'] >= 0.67) & (df['血压达标率'] >= 0.6)
        df.loc[fast_control, '控制类型'] = '快速控制型'
        
        volatile_control = ((df['收缩压_变异系数'] > df['收缩压_变异系数'].median()) & 
                           (df['血压达标率'] >= 0.3) & 
                           (df['血压达标率'] < 0.8))
        df.loc[volatile_control, '控制类型'] = '波动控制型'
        
        poor_control = (df['血压达标率'] < 0.4)
        df.loc[poor_control, '控制类型'] = '难控制型'
        
        # 2. 依从性类型
        df['依从性类型'] = 'unknown'
        
        high_compliance = (df['综合依从性评分'] >= df['综合依从性评分'].quantile(0.67))
        df.loc[high_compliance, '依从性类型'] = '高依从型'
        
        low_compliance = (df['综合依从性评分'] <= df['综合依从性评分'].quantile(0.33))
        df.loc[low_compliance, '依从性类型'] = '低依从型'
        
        medium_compliance = ((df['综合依从性评分'] > df['综合依从性评分'].quantile(0.33)) & 
                            (df['综合依从性评分'] < df['综合依从性评分'].quantile(0.67)))
        df.loc[medium_compliance, '依从性类型'] = '中等依从型'
        
        # 3. 症状类型
        df['症状类型'] = 'unknown'
        
        asymptomatic = (df['无症状率'] >= 0.8)
        df.loc[asymptomatic, '症状类型'] = '无症状型'
        
        persistent_symptom = (df['有症状率'] >= 0.5)
        df.loc[persistent_symptom, '症状类型'] = '症状持续型'
        
        intermittent_symptom = ((df['有症状率'] > 0) & (df['有症状率'] < 0.5))
        df.loc[intermittent_symptom, '症状类型'] = '症状间断型'
        
        return df
    
    def run(self):
        """执行完整的特征工程流程"""
        print("="*60)
        print("开始特征工程")
        print("="*60)
        
        # 1. 加载数据
        df_sequences = self.load_sequences()
        
        # 2. 提取特征
        df_features = self.extract_all_features(df_sequences)
        
        # 3. 创建参考类别标签
        df_features = self.create_trajectory_classes(df_features)
        
        # 4. 保存特征
        print("\n保存特征数据...")
        df_features.to_csv(
            self.output_dir / 'patient_features.csv',
            index=False,
            encoding='utf-8-sig'
        )
        
        print("\n" + "="*60)
        print("特征工程完成！")
        print(f"输出文件: {self.output_dir / 'patient_features.csv'}")
        print("="*60)
        
        return df_features


if __name__ == '__main__':
    engineer = FeatureEngineer()
    df_features = engineer.run()
    
    # 打印特征统计
    print("\n特征统计摘要:")
    print(f"患者数量: {len(df_features)}")
    print(f"特征数量: {df_features.shape[1]}")
    
    print("\n控制类型分布:")
    print(df_features['控制类型'].value_counts())
    
    print("\n依从性类型分布:")
    print(df_features['依从性类型'].value_counts())
    
    print("\n症状类型分布:")
    print(df_features['症状类型'].value_counts())
    
    print("\n关键特征统计:")
    key_features = ['血压达标率', '早期达标率', '综合依从性评分', 
                    '收缩压_均值', '随访总次数']
    print(df_features[key_features].describe())

