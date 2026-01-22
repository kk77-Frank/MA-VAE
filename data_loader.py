"""
数据加载和预处理模块
"""
import pandas as pd
import numpy as np
from typing import List, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / 'output'
MEDIAN_PATH = OUTPUT_DIR / 'median_values.json'


class DataLoader:
    """数据加载器"""

    def __init__(self, encoding='gbk', external_district=None):
        self.encoding = encoding
        self.external_district = external_district  # 用于外部验证的区县标识

    def load_multiple_files(self, file_paths: List[str], exclude_district=None) -> pd.DataFrame:
        """
        加载多个CSV文件并合并

        参数:
            file_paths: 文件路径列表
            exclude_district: 要排除的区县标识（用于分离外部验证集）
        """
        dfs = []
        for file_path in file_paths:
            try:
                df = pd.read_csv(file_path, encoding=self.encoding, low_memory=False)

                # 如果指定了要排除的区县，则过滤
                if exclude_district is not None and '区县标识' in df.columns:
                    original_len = len(df)
                    df = df[df['区县标识'] != exclude_district]
                    filtered_len = len(df)
                    if filtered_len < original_len:
                        print(f"[OK] 成功加载: {file_path} - {filtered_len} 条记录 (排除区县{exclude_district}: {original_len - filtered_len}条)")
                    else:
                        print(f"[OK] 成功加载: {file_path} - {len(df)} 条记录")
                else:
                    print(f"[OK] 成功加载: {file_path} - {len(df)} 条记录")

                dfs.append(df)
            except Exception as e:
                print(f"[ERROR] 加载失败: {file_path} - {str(e)}")

        if dfs:
            combined_df = pd.concat(dfs, ignore_index=True)
            print(f"\n总计: {len(combined_df)} 条记录")
            return combined_df
        return pd.DataFrame()
    
    def load_healthy_population(self, file_paths: List[str], exclude_district=None) -> pd.DataFrame:
        """
        加载健康人群数据

        参数:
            file_paths: 文件路径列表
            exclude_district: 要排除的区县标识
        """
        print("=" * 50)
        print("加载健康人群数据...")
        print("=" * 50)
        df = self.load_multiple_files(file_paths, exclude_district=exclude_district)
        df['target'] = 0  # 健康人群标记为0
        df['group'] = 'healthy'
        return df

    def load_hypertension_patients(self, file_paths: List[str], exclude_district=None) -> pd.DataFrame:
        """
        加载高血压患者数据

        参数:
            file_paths: 文件路径列表
            exclude_district: 要排除的区县标识
        """
        print("\n" + "=" * 50)
        print("加载高血压患者数据...")
        print("=" * 50)
        df = self.load_multiple_files(file_paths, exclude_district=exclude_district)
        df['target'] = 1  # 高血压患者标记为1
        df['group'] = 'hypertension'
        return df
    
    def load_followup_data(self, file_paths: List[str]) -> pd.DataFrame:
        """加载随访数据"""
        print("\n" + "=" * 50)
        print("加载随访数据...")
        print("=" * 50)
        df = self.load_multiple_files(file_paths)
        return df

    def load_external_district_data(self,
                                     healthy_files: List[str],
                                     hypertension_files: List[str],
                                     district: int) -> pd.DataFrame:
        """
        加载指定区县的数据作为外部验证集

        参数:
            healthy_files: 健康人群文件列表
            hypertension_files: 高血压患者文件列表
            district: 区县标识
        """
        print("\n" + "=" * 80)
        print(f"加载区县{district}的数据作为外部验证集...")
        print("=" * 80)

        # 加载健康人群数据并筛选指定区县
        dfs_healthy = []
        for file_path in healthy_files:
            try:
                df = pd.read_csv(file_path, encoding=self.encoding, low_memory=False)
                if '区县标识' in df.columns:
                    df_district = df[df['区县标识'] == district]
                    if len(df_district) > 0:
                        df_district['target'] = 0
                        df_district['group'] = 'healthy'
                        dfs_healthy.append(df_district)
                        print(f"[OK] {file_path}: 健康人群 {len(df_district)} 条")
            except Exception as e:
                print(f"[ERROR] 加载失败: {file_path} - {str(e)}")

        # 加载高血压患者数据并筛选指定区县
        dfs_hypertension = []
        for file_path in hypertension_files:
            try:
                df = pd.read_csv(file_path, encoding=self.encoding, low_memory=False)
                if '区县标识' in df.columns:
                    df_district = df[df['区县标识'] == district]
                    if len(df_district) > 0:
                        df_district['target'] = 1
                        df_district['group'] = 'hypertension'
                        dfs_hypertension.append(df_district)
                        print(f"[OK] {file_path}: 高血压患者 {len(df_district)} 条")
            except Exception as e:
                print(f"[ERROR] 加载失败: {file_path} - {str(e)}")

        # 合并所有数据
        all_dfs = dfs_healthy + dfs_hypertension
        if all_dfs:
            combined_df = pd.concat(all_dfs, ignore_index=True)
            healthy_count = (combined_df['target'] == 0).sum()
            hypertension_count = (combined_df['target'] == 1).sum()
            print(f"\n外部验证集（区县{district}）汇总:")
            print(f"  - 健康人群: {healthy_count} 条 ({healthy_count/len(combined_df)*100:.1f}%)")
            print(f"  - 高血压患者: {hypertension_count} 条 ({hypertension_count/len(combined_df)*100:.1f}%)")
            print(f"  - 总计: {len(combined_df)} 条")
            return combined_df
        else:
            print(f"⚠️ 未找到区县{district}的数据")
            return pd.DataFrame()


class DataPreprocessor:
    """数据预处理器"""

    def __init__(self, median_values=None, save_median=True):
        """
        初始化数据预处理器

        Args:
            median_values: 预先计算的中位数字典，用于外部验证集
            save_median: 是否保存计算的中位数到文件（仅对训练集为True）
        """
        self.feature_cols = None
        self.numeric_cols = None
        self.categorical_cols = None
        self.freq_encoders = {}
        self.median_values = median_values
        self.save_median = save_median
        
    def parse_bitwise_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """解析位运算编码的特征"""
        df = df.copy()
        
        # 高血压随访症状解析
        if '症状' in df.columns:
            symptom_mapping = {
                '无症状': 1,
                '头痛头晕': 2,
                '恶心呕吐': 4,
                '眼花耳鸣': 8,
                '呼吸困难': 16,
                '心悸胸闷': 32,
                '鼻衄': 64,
                '四肢发麻': 128,
                '下肢水肿': 256
            }
            
            for symptom_name, bit_value in symptom_mapping.items():
                df[f'症状_{symptom_name}'] = df['症状'].apply(
                    lambda x: 1 if pd.notna(x) and (int(x) & bit_value) else 0
                )
        
        # 饮食习惯解析
        if '饮食习惯' in df.columns:
            diet_mapping = {
                '荤素均衡': 1,
                '荤食为主': 2,
                '素食为主': 4,
                '嗜盐': 8,
                '嗜油': 16,
                '嗜糖': 32
            }
            
            for diet_name, bit_value in diet_mapping.items():
                df[f'饮食_{diet_name}'] = df['饮食习惯'].apply(
                    lambda x: 1 if pd.notna(x) and (int(x) & bit_value) else 0
                )
        
        # 饮酒种类解析
        if '饮酒种类' in df.columns:
            alcohol_mapping = {
                '白酒': 1,
                '啤酒': 2,
                '红酒': 4,
                '黄酒': 8,
                '其他': 16
            }
            
            for alcohol_name, bit_value in alcohol_mapping.items():
                df[f'饮酒_{alcohol_name}'] = df['饮酒种类'].apply(
                    lambda x: 1 if pd.notna(x) and (int(x) & bit_value) else 0
                )
        
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """数据清洗"""
        df = df.copy()
        initial_count = len(df)

        # 删除无用列和会导致数据泄露的列
        cols_to_drop = ['ROWNO', 'ROWNUM', 'PERSON_ID', '用户标识', '区县标识',
                       '乡镇标识', '村标识', '出生日期',
                       '慢性病',  # 数据泄露：直接包含疾病信息
                       '体检时间', '随访时间',  # 时间信息可能导致泄露
                       ]
        df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')

        # 删除血尿素氮特征（按数据筛选规则）
        if '血尿素氮' in df.columns:
            df = df.drop('血尿素氮', axis=1)
            print(f"  删除特征: 血尿素氮")

        # 处理年龄异常值
        if '年龄' in df.columns:
            df['年龄'] = pd.to_numeric(df['年龄'], errors='coerce')
            # 将超出范围的值设为NaN（而不是删除整行）
            df.loc[df['年龄'] < 18, '年龄'] = np.nan
            df.loc[df['年龄'] > 120, '年龄'] = np.nan
            # 缺失值会在后续用中位数填充

        # 处理血压异常值
        bp_cols = ['左侧收缩压', '左侧舒张压', '右侧收缩压', '右侧舒张压', '收缩压', '舒张压']
        for col in bp_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df.loc[df[col] < 50, col] = np.nan
                df.loc[df[col] > 250, col] = np.nan

        # 处理体重和身高异常值
        if '体重' in df.columns:
            df['体重'] = pd.to_numeric(df['体重'], errors='coerce')
            df = df[(df['体重'] >= 30) & (df['体重'] <= 200) | df['体重'].isna()]

        if '身高' in df.columns:
            df['身高'] = pd.to_numeric(df['身高'], errors='coerce')
            df = df[(df['身高'] >= 120) & (df['身高'] <= 230) | df['身高'].isna()]

        # ========== 实验室指标处理（按数据筛选规则） ==========
        print(f"\n  处理实验室指标异常值和单位转换...")

        # 1. 总胆固醇处理
        if '总胆固醇' in df.columns:
            df['总胆固醇'] = pd.to_numeric(df['总胆固醇'], errors='coerce').abs()
            # 单位转换
            mask_convert1 = (df['总胆固醇'] > 1) & (df['总胆固醇'] < 1.5)
            if mask_convert1.sum() > 0:
                df.loc[mask_convert1, '总胆固醇'] = df.loc[mask_convert1, '总胆固醇'] / 0.3867
                print(f"    总胆固醇单位转换(÷0.3867): {mask_convert1.sum()}条")

            mask_convert2 = df['总胆固醇'] > 100
            if mask_convert2.sum() > 0:
                df.loc[mask_convert2, '总胆固醇'] = df.loc[mask_convert2, '总胆固醇'] / 38.67
                print(f"    总胆固醇单位转换(÷38.67): {mask_convert2.sum()}条")

            # 删除异常值
            before = len(df)
            mask_delete = (df['总胆固醇'] < 1) | ((df['总胆固醇'] > 15) & (df['总胆固醇'] < 100))
            df = df[~mask_delete]
            if before > len(df):
                print(f"    总胆固醇删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 2. 血小板处理
        if '血小板' in df.columns:
            df['血小板'] = pd.to_numeric(df['血小板'], errors='coerce').abs()
            # 单位转换
            mask_convert = df['血小板'] < 1
            if mask_convert.sum() > 0:
                df.loc[mask_convert, '血小板'] = df.loc[mask_convert, '血小板'] * 1000
                print(f"    血小板单位转换(×1000): {mask_convert.sum()}条")

            # 删除异常值
            before = len(df)
            mask_delete = (df['血小板'] < 10) | (df['血小板'] >= 1500)
            df = df[~mask_delete]
            if before > len(df):
                print(f"    血小板删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 3. 甘油三酯处理
        if '甘油三酯' in df.columns:
            df['甘油三酯'] = pd.to_numeric(df['甘油三酯'], errors='coerce').abs()
            before = len(df)
            mask_delete = df['甘油三酯'] > 15
            df = df[~mask_delete]
            if before > len(df):
                print(f"    甘油三酯删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 4. 高密度脂蛋白胆固醇处理
        hdl_col = None
        for col in ['高密度脂蛋白胆固醇', '高', 'HDL']:
            if col in df.columns:
                hdl_col = col
                break

        if hdl_col:
            df[hdl_col] = pd.to_numeric(df[hdl_col], errors='coerce').abs()
            before = len(df)
            mask_delete = (df[hdl_col] >= 4) | (df[hdl_col] < 0.15)
            df = df[~mask_delete]
            if before > len(df):
                print(f"    高密度脂蛋白胆固醇删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 5. 血清谷丙转氨酶处理
        alt_col = None
        for col in ['血清谷丙转氨酶', 'ALT', '谷丙转氨酶']:
            if col in df.columns:
                alt_col = col
                break

        if alt_col:
            df[alt_col] = pd.to_numeric(df[alt_col], errors='coerce').abs()
            before = len(df)
            mask_delete = (df[alt_col] <= 0) | (df[alt_col] > 1000)
            df = df[~mask_delete]
            if before > len(df):
                print(f"    血清谷丙转氨酶删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 6. 血清谷草转氨酶处理
        ast_col = None
        for col in ['血清谷草转氨酶', 'AST', '谷草转氨酶']:
            if col in df.columns:
                ast_col = col
                break

        if ast_col:
            df[ast_col] = pd.to_numeric(df[ast_col], errors='coerce').abs()
            before = len(df)
            mask_delete = (df[ast_col] <= 0) | (df[ast_col] > 2000)
            df = df[~mask_delete]
            if before > len(df):
                print(f"    血清谷草转氨酶删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 7. 结合胆红素处理
        bilirubin_col = None
        for col in ['结合胆红素', '直接胆红素']:
            if col in df.columns:
                bilirubin_col = col
                break

        if bilirubin_col:
            df[bilirubin_col] = pd.to_numeric(df[bilirubin_col], errors='coerce').abs()
            before = len(df)
            mask_delete = (df[bilirubin_col] <= 0) | (df[bilirubin_col] > 200)
            df = df[~mask_delete]
            if before > len(df):
                print(f"    结合胆红素删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 8. 血清肌酐处理
        creatinine_col = None
        for col in ['血清肌酐', '肌酐']:
            if col in df.columns:
                creatinine_col = col
                break

        if creatinine_col:
            df[creatinine_col] = pd.to_numeric(df[creatinine_col], errors='coerce').abs()
            # 单位转换
            mask_convert = df[creatinine_col] <= 10
            if mask_convert.sum() > 0:
                df.loc[mask_convert, creatinine_col] = df.loc[mask_convert, creatinine_col] * 88.4
                print(f"    血清肌酐单位转换(×88.4): {mask_convert.sum()}条")

            # 删除异常值
            before = len(df)
            mask_delete = (df[creatinine_col] > 2000) | ((df[creatinine_col] > 10) & (df[creatinine_col] < 20))
            df = df[~mask_delete]
            if before > len(df):
                print(f"    血清肌酐删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 9. 脉率处理
        if '脉率' in df.columns:
            df['脉率'] = pd.to_numeric(df['脉率'], errors='coerce').abs()
            before = len(df)
            mask_delete = df['脉率'] < 30
            df = df[~mask_delete]
            if before > len(df):
                print(f"    脉率删除异常值: {before - len(df)}条, 剩余: {len(df):,}")

        # 高密度脂蛋白胆固醇缺失值中位数补充
        if hdl_col and df[hdl_col].isna().sum() > 0:
            missing_count = df[hdl_col].isna().sum()
            median_value = df[hdl_col].median()
            df[hdl_col] = df[hdl_col].fillna(median_value)
            print(f"    高密度脂蛋白胆固醇补充缺失值: {missing_count}条 (中位数: {median_value:.2f})")

        # 甘油三酯缺失值中位数补充
        if '甘油三酯' in df.columns and df['甘油三酯'].isna().sum() > 0:
            missing_count = df['甘油三酯'].isna().sum()
            median_value = df['甘油三酯'].median()
            df['甘油三酯'] = df['甘油三酯'].fillna(median_value)
            print(f"    甘油三酯补充缺失值: {missing_count}条 (中位数: {median_value:.2f})")

        print(f"\n  数据清洗完成: 清洗前 {initial_count:,}条, 清洗后 {len(df):,}条, 删除 {initial_count - len(df):,}条")

        # 计算平均血压
        if '左侧收缩压' in df.columns and '右侧收缩压' in df.columns:
            df['平均收缩压'] = df[['左侧收缩压', '右侧收缩压']].mean(axis=1)
            df['平均舒张压'] = df[['左侧舒张压', '右侧舒张压']].mean(axis=1)

        return df
    
    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """特征工程"""
        df = df.copy()
        
        # BMI计算
        if 'BMI' not in df.columns and '体质指标' in df.columns:
            df['BMI'] = pd.to_numeric(df['体质指标'], errors='coerce')
        if '体重' in df.columns and '身高' in df.columns:
            df['BMI'] = df['体重'] / ((df['身高'] / 100) ** 2)
        if 'BMI' in df.columns:
            df['BMI_category'] = pd.cut(df['BMI'], 
                                        bins=[0, 18.5, 24, 28, 100],
                                        labels=['偏瘦', '正常', '超重', '肥胖'])
            # 只保留BMI，避免身高/体重重复作为特征
            df = df.drop(columns=[col for col in ['体重', '身高', '体质指标'] if col in df.columns],
                         errors='ignore')
        
        # 脉压差
        if '平均收缩压' in df.columns and '平均舒张压' in df.columns:
            df['脉压差'] = df['平均收缩压'] - df['平均舒张压']
        
        # 年龄分组
        if '年龄' in df.columns:
            df['年龄组'] = pd.cut(df['年龄'],
                                bins=[0, 35, 45, 55, 65, 120],
                                labels=['青年', '中年前期', '中年后期', '老年前期', '老年'])
        
        # 吸烟量分类
        if '吸烟量' in df.columns:
            df['吸烟量'] = pd.to_numeric(df['吸烟量'], errors='coerce')
            df['重度吸烟'] = (df['吸烟量'] >= 20).astype(int)
        
        # 饮酒量分类
        if '饮酒量' in df.columns:
            df['饮酒量'] = pd.to_numeric(df['饮酒量'], errors='coerce')
            df['过量饮酒'] = (df['饮酒量'] >= 3).astype(int)
        
        # 血糖异常
        if '空腹血糖' in df.columns:
            df['空腹血糖'] = pd.to_numeric(df['空腹血糖'], errors='coerce')
            df['空腹血糖异常'] = (df['空腹血糖'] >= 6.1).astype(int)
        
        # 血脂异常
        if '总胆固醇' in df.columns:
            df['总胆固醇'] = pd.to_numeric(df['总胆固醇'], errors='coerce')
            df['胆固醇异常'] = (df['总胆固醇'] >= 5.7).astype(int)
            
        if '甘油三酯' in df.columns:
            df['甘油三酯'] = pd.to_numeric(df['甘油三酯'], errors='coerce')
            df['甘油三酯异常'] = (df['甘油三酯'] >= 1.7).astype(int)
        
        return df
    
    def prepare_features_base(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """仅做清洗/特征工程，不做编码和缺失填充。"""
        df = df.copy()

        # 解析位运算特征
        df = self.parse_bitwise_features(df)

        # 清洗数据
        df = self.clean_data(df)

        # 特征工程
        df = self.feature_engineering(df)

        # 分离特征和标签
        if 'target' in df.columns:
            y = df['target']
            X = df.drop(columns=['target', 'group'], errors='ignore')
        else:
            y = None
            X = df

        return X, y

    def fit_transform_encoded(self, X: pd.DataFrame, y: pd.Series = None) -> Tuple[pd.DataFrame, pd.Series]:
        """使用训练集统计量进行编码/缺失填充。"""
        return self._encode_and_impute(X, y=y, fit=True)

    def transform_encoded(self, X: pd.DataFrame, y: pd.Series = None) -> Tuple[pd.DataFrame, pd.Series]:
        """使用已拟合的统计量进行编码/缺失填充。"""
        if self.numeric_cols is None or self.categorical_cols is None or self.median_values is None:
            raise ValueError("请先调用 fit_transform_encoded 以拟合训练统计量")
        return self._encode_and_impute(X, y=y, fit=False)

    def _encode_and_impute(self, X: pd.DataFrame, y: pd.Series = None, fit: bool = False) -> Tuple[pd.DataFrame, pd.Series]:
        X = X.copy()

        # 识别数值和分类特征
        if fit or self.numeric_cols is None or self.categorical_cols is None:
            self.numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            self.categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

        missing_numeric_cols = [col for col in self.numeric_cols if col not in X.columns]
        for col in missing_numeric_cols:
            X[col] = np.nan

        missing_categorical_cols = [col for col in self.categorical_cols if col not in X.columns]
        for col in missing_categorical_cols:
            X[col] = np.nan

        # 定义序数编码规则（基于医学风险从低到高）
        ORDINAL_ENCODINGS = {
            '吸烟情况': {
                '从不吸烟': 0,  # 无风险
                '已戒烟': 1,    # 低风险
                '被动吸烟': 2,  # 中风险
                '偶尔吸烟': 2,  # 中风险（与被动吸烟类似）
                '吸烟': 3,      # 高风险
                '目前吸烟': 3,  # 高风险
                'Unknown': 0,   # 默认为无风险
            },
            '饮酒情况': {
                # 原始数据的实际格式（简短格式）
                '从不': 0,      # 从不饮酒 - 无风险
                '偶尔': 2,      # 偶尔饮酒 - 中风险
                '每天': 3,      # 每天饮酒 - 高风险
                # 兼容完整格式
                '从不饮酒': 0,  # 无风险
                '已戒酒': 1,    # 低风险
                '偶尔饮酒': 2,  # 中风险
                '少量饮酒': 2,  # 中风险
                '饮酒': 2,      # 中高风险
                '经常饮酒': 3,  # 高风险
                '过量饮酒': 4,  # 极高风险
                'Unknown': 0,   # 默认为无风险
            },
        }

        # 饮水编码规则（基于水质安全等级）
        # 需要通过模糊匹配列名（可能是"饮用水来源"、"水源"等）
        WATER_ORDINAL_ENCODING = {
            '0_安全': 0,      # 自来水、净化水、经消毒处理的水
            '1_中等风险': 1,  # 井水、山泉水
            '2_高风险': 2,    # 河湖水、塘水
        }

        def encode_water_source(value):
            """根据水源类型返回序数编码"""
            if pd.isna(value):
                return 0  # 默认为安全水源
            value = str(value).lower()
            # 安全水源（0级）
            if any(kw in value for kw in ['自来水', '净化', '消毒', '处理', '过滤']):
                return 0
            # 中等风险（1级）
            elif any(kw in value for kw in ['井水', '山泉', '泉水']):
                return 1
            # 高风险（2级）
            elif any(kw in value for kw in ['河', '湖', '塘', '溪', '江']):
                return 2
            else:
                return 0  # 默认为安全水源

        def encode_urine_result(value):
            """尿常规结果序数编码（基于检测结果严重程度）"""
            if pd.isna(value):
                return 0
            value = str(value).strip()
            # 阴性/- → 0
            if '阴性' in value or value == '-':
                return 0
            # +-/± → 1
            elif '+-' in value or '±' in value:
                return 1
            # 1+ → 2
            elif '1+' in value:
                return 2
            # 2+ → 3
            elif '2+' in value:
                return 3
            # 3+ → 4
            elif '3+' in value:
                return 4
            # 4+ → 5
            elif '4+' in value:
                return 5
            return 0

        if fit:
            self.freq_encoders = {}
        use_saved_freq = bool(self.freq_encoders)

        # 处理分类变量
        for col in self.categorical_cols:
            if col in missing_categorical_cols:
                X[f'{col}_encoded'] = 0
                continue

            # 先转换为字符串类型（解决Categorical类型问题）
            X[col] = X[col].astype(str)
            X[col] = X[col].replace('nan', 'Unknown').replace('None', 'Unknown')

            # 根据列名选择编码方式
            if col in ORDINAL_ENCODINGS:
                # 使用序数编码（风险从低到高：0,1,2,3...）
                X[f'{col}_encoded'] = X[col].map(ORDINAL_ENCODINGS[col]).fillna(0)
            elif col == '性别':
                # 性别使用固定映射，与外部验证集保持一致
                # 先删除"未知"性别的样本（数量很少，<0.05%）
                unknown_mask = ~X[col].isin(['女', '男'])
                n_unknown = unknown_mask.sum()
                if n_unknown > 0:
                    print(f"  - {col}: 删除 {n_unknown} 个未知性别样本 ({n_unknown/len(X)*100:.4f}%)")
                    X = X[~unknown_mask]
                    if y is not None:
                        y = y[~unknown_mask]

                # 使用固定映射编码
                X['性别_encoded'] = X[col].map({'女': 0, '男': 1}).fillna(0)
                print(f"  - {col} → 性别_encoded (固定映射: 女=0, 男=1)")
            elif '饮水' in col or '饮用水' in col or '水源' in col or '水来源' in col:
                # 饮水相关列使用序数编码（基于水质安全等级）
                X[f'{col}_encoded'] = X[col].apply(encode_water_source)
                print(f"  - {col} → 饮水_encoded (序数编码: 0=安全水源, 1=井水, 2=河湖水)")
            elif col in ['尿蛋白', '尿糖', '尿酮体', '尿潜血', '尿隐血']:
                # 尿常规使用序数编码（基于检测结果严重程度：0=阴性 → 5=4+）
                X[f'{col}_encoded'] = X[col].apply(encode_urine_result)
                print(f"  - {col} → {col}_encoded (序数编码: 0=阴性, 1=+-, 2=1+, 3=2+, 4=3+, 5=4+)")
            else:
                # 其他分类变量使用频率编码
                freq_encoding = None
                if fit or not use_saved_freq:
                    freq_encoding = X[col].value_counts(normalize=True).to_dict()
                    if fit:
                        self.freq_encoders[col] = freq_encoding
                if use_saved_freq:
                    freq_encoding = self.freq_encoders.get(col, {})
                if freq_encoding is None:
                    freq_encoding = {}
                X[f'{col}_encoded'] = X[col].map(freq_encoding).fillna(0)

        # 填充数值缺失值
        import json

        if fit:
            # 计算新的中位数（训练集）
            median_values = {}
            for col in self.numeric_cols:
                median_val = X[col].median()
                # 保存中位数（用于外部验证集）
                median_values[col] = float(median_val) if pd.notna(median_val) else 0.0

                # 如果median也是NaN（整列都是NaN），用0填充
                if pd.isna(median_val):
                    X[col] = X[col].fillna(0)
                else:
                    X[col] = X[col].fillna(median_val)

            self.median_values = median_values

            # 保存中位数到文件（仅当save_median=True时）
            if self.save_median:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                with open(MEDIAN_PATH, 'w', encoding='utf-8') as f:
                    json.dump(median_values, f, indent=2, ensure_ascii=False)
                print(f"\n  - 已保存 {len(median_values)} 个数值特征的中位数到 {MEDIAN_PATH}")
        else:
            if self.median_values is not None:
                # 使用预先提供的中位数（外部验证集）
                print(f"\n  - 使用预存的中位数填充缺失值")
                median_values = self.median_values
                used_count = 0
                for col in self.numeric_cols:
                    if col in median_values:
                        median_val = median_values[col]
                        X[col] = X[col].fillna(median_val)
                        used_count += 1
                    else:
                        # 如果预存的中位数中没有这个特征，使用0填充
                        X[col] = X[col].fillna(0)
                print(f"    成功使用 {used_count}/{len(self.numeric_cols)} 个特征的中位数")
            else:
                # 未提供中位数时，退化为本地计算
                median_values = {}
                for col in self.numeric_cols:
                    median_val = X[col].median()
                    median_values[col] = float(median_val) if pd.notna(median_val) else 0.0
                    if pd.isna(median_val):
                        X[col] = X[col].fillna(0)
                    else:
                        X[col] = X[col].fillna(median_val)
                self.median_values = median_values

        # 只保留数值特征用于建模
        feature_cols = [
            col for col in X.columns
            if X[col].dtype in [np.float64, np.int64, np.int32, np.float32]
        ]
        X = X[feature_cols]

        # 最终检查：替换任何剩余的inf和NaN
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)

        if fit:
            self.feature_cols = feature_cols
        elif self.feature_cols:
            for col in self.feature_cols:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_cols]
            feature_cols = self.feature_cols

        # 验证没有NaN
        nan_count = X.isna().sum().sum()
        inf_count = np.isinf(X.values).sum()

        print(f"\n特征准备完成:")
        print(f"  - 样本数: {len(X)}")
        print(f"  - 特征数: {len(feature_cols)}")
        print(f"  - NaN数量: {nan_count}")
        print(f"  - Inf数量: {inf_count}")
        if y is not None:
            print(f"  - 正样本: {y.sum()} ({y.sum()/len(y)*100:.2f}%)")
            print(f"  - 负样本: {len(y)-y.sum()} ({(len(y)-y.sum())/len(y)*100:.2f}%)")

        return X, y

    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """准备特征和标签"""
        X, y = self.prepare_features_base(df)
        fit = self.median_values is None
        return self._encode_and_impute(X, y=y, fit=fit)
