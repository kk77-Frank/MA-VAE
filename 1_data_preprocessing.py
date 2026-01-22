"""
数据预处理模块
- 合并多个随访文件
- 清洗数据（处理缺失值、异常值）
- 按患者ID分组构建时序数据
"""

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    def __init__(self, data_dir='data', output_dir='processed'):
        self.data_dir = self._resolve_data_dir(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        if not self.data_dir.exists():
            print(f"⚠️ 数据目录不存在: {self.data_dir}")

    def _resolve_data_dir(self, data_dir):
        data_path = Path(data_dir)
        if data_path.is_absolute():
            return data_path

        repo_root = Path(__file__).resolve().parents[2]
        candidates = [
            Path.cwd() / data_path,
            Path(__file__).resolve().parents[1] / data_path,  # vae/data
            repo_root / data_path,
            repo_root / 'predict' / data_path,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]
        
    def load_hypertension_data(self):
        """加载所有高血压随访数据"""
        print("正在加载高血压随访数据...")
        dfs = []
        for i in range(1, 5):
            file_path = self.data_dir / f'高血压随访{i}.csv'
            if file_path.exists():
                print(f"  读取 {file_path.name}")
                df = pd.read_csv(file_path, encoding='gbk')
                dfs.append(df)

        if not dfs:
            expected_files = [self.data_dir / f'高血压随访{i}.csv' for i in range(1, 5)]
            expected_str = "\n  - " + "\n  - ".join(str(p) for p in expected_files)
            raise FileNotFoundError(
                "未找到任何高血压随访数据文件。\n"
                f"请确认文件是否存在，或传入正确的 data_dir。\n"
                f"当前搜索目录: {self.data_dir}\n"
                f"期望文件: {expected_str}"
            )

        df_all = pd.concat(dfs, ignore_index=True)
        print(f"共加载 {len(df_all)} 条随访记录")
        return df_all
    
    def load_healthy_data(self):
        """加载健康人群数据"""
        print("\n正在加载健康人群数据...")
        dfs = []
        for i in range(1, 4):
            file_path = self.data_dir / f'健康人群{i}.csv'
            if file_path.exists():
                print(f"  读取 {file_path.name}")
                df = pd.read_csv(file_path, encoding='gbk')
                dfs.append(df)

        if not dfs:
            expected_files = [self.data_dir / f'健康人群{i}.csv' for i in range(1, 4)]
            expected_str = "\n  - " + "\n  - ".join(str(p) for p in expected_files)
            raise FileNotFoundError(
                "未找到任何健康人群数据文件。\n"
                f"请确认文件是否存在，或传入正确的 data_dir。\n"
                f"当前搜索目录: {self.data_dir}\n"
                f"期望文件: {expected_str}"
            )

        df_all = pd.concat(dfs, ignore_index=True)
        print(f"共加载 {len(df_all)} 条健康人群记录")
        return df_all

    def clean_healthy_data(self, df):
        """清洗健康人群数据（应用与患者数据相同的实验室指标规则）"""
        print("\n开始清洗健康人群数据...")
        initial_count = len(df)
        print(f"初始记录数: {initial_count:,}")

        # 删除无用列
        if 'ROWNO' in df.columns:
            df = df.drop('ROWNO', axis=1)

        # 处理体检时间
        if '体检时间' in df.columns:
            df['体检时间'] = pd.to_datetime(df['体检时间'], errors='coerce')
            time_missing = df['体检时间'].isna().sum()
            if time_missing > 0:
                print(f"  删除体检时间格式错误的记录: {time_missing}条")
                df = df.dropna(subset=['体检时间'])
                print(f"  剩余记录: {len(df):,}")

            # 筛选合理的时间范围（2011-2025年）
            print(f"\n  筛选合理时间范围（2011-2025年）...")
            df['年份'] = df['体检时间'].dt.year
            before_filter = len(df)
            df = df[(df['年份'] >= 2011) & (df['年份'] <= 2025)]
            after_filter = len(df)
            if before_filter > after_filter:
                print(f"    删除异常时间记录: {before_filter - after_filter}条")
                print(f"    剩余记录: {after_filter:,}")
            df = df.drop('年份', axis=1)

        # 血压值异常处理（正常范围：收缩压80-140，舒张压50-90，健康人群范围更严格）
        if '收缩压' in df.columns and '舒张压' in df.columns:
            print(f"\n  处理血压异常值（健康人群标准）...")
            before = len(df)
            df = df[(df['收缩压'] >= 80) & (df['收缩压'] <= 140)]
            df = df[(df['舒张压'] >= 50) & (df['舒张压'] <= 90)]
            if before > len(df):
                print(f"    删除血压异常记录: {before - len(df)}条")
                print(f"    剩余记录: {len(df):,}")

        # 体重、身高异常处理
        if '体重' in df.columns and '身高' in df.columns:
            print(f"\n  处理体重身高异常值...")
            before = len(df)
            df = df[(df['体重'] > 30) & (df['体重'] < 200)]
            df = df[(df['身高'] > 100) & (df['身高'] < 220)]
            if before > len(df):
                print(f"    删除体重身高异常记录: {before - len(df)}条")
                print(f"    剩余记录: {len(df):,}")

            # 计算BMI
            if '体质指标' not in df.columns:
                df['体质指标'] = df['体重'] / ((df['身高'] / 100) ** 2)

        # ========== 实验室指标处理（与患者数据相同规则） ==========
        print(f"\n  处理实验室指标异常值和单位转换...")

        # 删除血尿素氮特征
        if '血尿素氮' in df.columns:
            df = df.drop('血尿素氮', axis=1)
            print(f"    删除特征: 血尿素氮")

        before_lab = len(df)

        # 1. 总胆固醇处理
        if '总胆固醇' in df.columns:
            print(f"\n    总胆固醇:")
            df['总胆固醇'] = pd.to_numeric(df['总胆固醇'], errors='coerce').abs()
            # 单位转换
            mask_convert1 = (df['总胆固醇'] > 1) & (df['总胆固醇'] < 1.5)
            if mask_convert1.sum() > 0:
                df.loc[mask_convert1, '总胆固醇'] = df.loc[mask_convert1, '总胆固醇'] / 0.3867
                print(f"      单位转换(÷0.3867): {mask_convert1.sum()}条")

            mask_convert2 = df['总胆固醇'] > 100
            if mask_convert2.sum() > 0:
                df.loc[mask_convert2, '总胆固醇'] = df.loc[mask_convert2, '总胆固醇'] / 38.67
                print(f"      单位转换(÷38.67): {mask_convert2.sum()}条")

            # 删除异常值
            mask_delete = (df['总胆固醇'] < 1) | ((df['总胆固醇'] > 15) & (df['总胆固醇'] < 100))
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 2. 血小板处理
        if '血小板' in df.columns:
            print(f"\n    血小板:")
            df['血小板'] = pd.to_numeric(df['血小板'], errors='coerce').abs()
            # 单位转换
            mask_convert = df['血小板'] < 1
            if mask_convert.sum() > 0:
                df.loc[mask_convert, '血小板'] = df.loc[mask_convert, '血小板'] * 1000
                print(f"      单位转换(×1000): {mask_convert.sum()}条")

            # 删除异常值
            mask_delete = (df['血小板'] < 10) | (df['血小板'] >= 1500)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 3. 甘油三酯处理
        if '甘油三酯' in df.columns:
            print(f"\n    甘油三酯:")
            df['甘油三酯'] = pd.to_numeric(df['甘油三酯'], errors='coerce').abs()
            mask_delete = df['甘油三酯'] > 15
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 4. 高密度脂蛋白胆固醇处理
        hdl_col = None
        for col in ['高密度脂蛋白胆固醇', '高', 'HDL']:
            if col in df.columns:
                hdl_col = col
                break

        if hdl_col:
            print(f"\n    高密度脂蛋白胆固醇:")
            df[hdl_col] = pd.to_numeric(df[hdl_col], errors='coerce').abs()
            mask_delete = (df[hdl_col] >= 4) | (df[hdl_col] < 0.15)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 5. 血清谷丙转氨酶处理
        alt_col = None
        for col in ['血清谷丙转氨酶', 'ALT', '谷丙转氨酶']:
            if col in df.columns:
                alt_col = col
                break

        if alt_col:
            print(f"\n    血清谷丙转氨酶:")
            df[alt_col] = pd.to_numeric(df[alt_col], errors='coerce').abs()
            mask_delete = (df[alt_col] <= 0) | (df[alt_col] > 1000)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 6. 血清谷草转氨酶处理
        ast_col = None
        for col in ['血清谷草转氨酶', 'AST', '谷草转氨酶']:
            if col in df.columns:
                ast_col = col
                break

        if ast_col:
            print(f"\n    血清谷草转氨酶:")
            df[ast_col] = pd.to_numeric(df[ast_col], errors='coerce').abs()
            mask_delete = (df[ast_col] <= 0) | (df[ast_col] > 2000)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 7. 结合胆红素处理
        bilirubin_col = None
        for col in ['结合胆红素', '直接胆红素']:
            if col in df.columns:
                bilirubin_col = col
                break

        if bilirubin_col:
            print(f"\n    结合胆红素:")
            df[bilirubin_col] = pd.to_numeric(df[bilirubin_col], errors='coerce').abs()
            mask_delete = (df[bilirubin_col] <= 0) | (df[bilirubin_col] > 200)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 8. 血清肌酐处理
        creatinine_col = None
        for col in ['血清肌酐', '肌酐']:
            if col in df.columns:
                creatinine_col = col
                break

        if creatinine_col:
            print(f"\n    血清肌酐:")
            df[creatinine_col] = pd.to_numeric(df[creatinine_col], errors='coerce').abs()
            # 单位转换
            mask_convert = df[creatinine_col] <= 10
            if mask_convert.sum() > 0:
                df.loc[mask_convert, creatinine_col] = df.loc[mask_convert, creatinine_col] * 88.4
                print(f"      单位转换(×88.4): {mask_convert.sum()}条")

            # 删除异常值
            mask_delete = (df[creatinine_col] > 2000) | ((df[creatinine_col] > 10) & (df[creatinine_col] < 20))
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 9. 脉率处理
        if '脉率' in df.columns:
            print(f"\n    脉率:")
            df['脉率'] = pd.to_numeric(df['脉率'], errors='coerce').abs()
            mask_delete = df['脉率'] < 30
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        after_lab = len(df)
        if before_lab > after_lab:
            print(f"\n  实验室指标清洗总计删除: {before_lab - after_lab}条")
            print(f"  剩余记录: {after_lab:,}")

        # 高密度脂蛋白胆固醇缺失值中位数补充
        if hdl_col and df[hdl_col].isna().sum() > 0:
            print(f"\n  高密度脂蛋白胆固醇缺失值补充:")
            missing_count = df[hdl_col].isna().sum()
            median_value = df[hdl_col].median()
            df[hdl_col] = df[hdl_col].fillna(median_value)
            print(f"    补充缺失值: {missing_count}条 (中位数: {median_value:.2f})")

        # 甘油三酯缺失值中位数补充
        if '甘油三酯' in df.columns and df['甘油三酯'].isna().sum() > 0:
            print(f"\n  甘油三酯缺失值补充:")
            missing_count = df['甘油三酯'].isna().sum()
            median_value = df['甘油三酯'].median()
            df['甘油三酯'] = df['甘油三酯'].fillna(median_value)
            print(f"    补充缺失值: {missing_count}条 (中位数: {median_value:.2f})")

        # 按用户ID排序（如果有）
        if '用户标识' in df.columns:
            df = df.sort_values('用户标识').reset_index(drop=True)

        print(f"\n{'='*60}")
        print(f"健康人群数据清洗完成!")
        print(f"  初始记录数: {initial_count:,}")
        print(f"  清洗后记录数: {len(df):,}")
        print(f"  删除记录数: {initial_count - len(df):,} ({(initial_count - len(df))/initial_count*100:.2f}%)")
        if '用户标识' in df.columns:
            print(f"  剩余人数: {df['用户标识'].nunique():,}")
        print(f"{'='*60}")

        return df
    
    def clean_hypertension_data(self, df):
        """清洗高血压随访数据"""
        print("\n开始清洗高血压随访数据...")
        initial_count = len(df)
        print(f"初始记录数: {initial_count:,}")

        # 删除无用列
        if 'ROWNO' in df.columns:
            df = df.drop('ROWNO', axis=1)

        # 转换随访时间为日期格式
        df['随访时间'] = pd.to_datetime(df['随访时间'], errors='coerce')

        # 删除随访时间转换失败的记录（通常是格式错误，数量极少，如'0201/3/12'）
        time_missing = df['随访时间'].isna().sum()
        if time_missing > 0:
            print(f"  删除随访时间格式错误的记录: {time_missing}条")
            df = df.dropna(subset=['随访时间'])
            print(f"  剩余记录: {len(df):,}")

        # 筛选合理的时间范围（2011-2025年）
        print(f"\n  筛选合理时间范围（2011-2025年）...")
        df['年份'] = df['随访时间'].dt.year
        before_filter = len(df)
        df = df[(df['年份'] >= 2011) & (df['年份'] <= 2025)]
        after_filter = len(df)
        if before_filter > after_filter:
            print(f"    删除异常时间记录: {before_filter - after_filter}条")
            print(f"    剩余记录: {after_filter:,}")
        df = df.drop('年份', axis=1)  # 删除临时列

        # 血压值异常处理（正常范围：收缩压80-250，舒张压50-150）
        print(f"\n  处理血压异常值...")
        before = len(df)
        df = df[(df['收缩压'] >= 80) & (df['收缩压'] <= 250)]
        df = df[(df['舒张压'] >= 50) & (df['舒张压'] <= 150)]
        if before > len(df):
            print(f"    删除血压异常记录: {before - len(df)}条")
            print(f"    剩余记录: {len(df):,}")

        # 体重、身高异常处理
        print(f"\n  处理体重身高异常值...")
        before = len(df)
        df = df[(df['体重'] > 30) & (df['体重'] < 200)]
        df = df[(df['身高'] > 100) & (df['身高'] < 220)]
        if before > len(df):
            print(f"    删除体重身高异常记录: {before - len(df)}条")
            print(f"    剩余记录: {len(df):,}")

        # 计算BMI（如果BMI缺失）
        df['体质指数'] = df['体重'] / ((df['身高'] / 100) ** 2)

        # ========== 实验室指标处理（按数据筛选规则） ==========
        print(f"\n  处理实验室指标异常值和单位转换...")

        # 删除血尿素氮特征（按规则要求）
        if '血尿素氮' in df.columns:
            df = df.drop('血尿素氮', axis=1)
            print(f"    删除特征: 血尿素氮")

        # 处理前记录数
        before_lab = len(df)

        # 1. 总胆固醇处理
        if '总胆固醇' in df.columns:
            print(f"\n    总胆固醇:")
            before = len(df)
            df['总胆固醇'] = pd.to_numeric(df['总胆固醇'], errors='coerce').abs()
            # 单位转换：1<n<1.5的数据需要除以0.3867（转换为mmol/L）
            mask_convert1 = (df['总胆固醇'] > 1) & (df['总胆固醇'] < 1.5)
            if mask_convert1.sum() > 0:
                df.loc[mask_convert1, '总胆固醇'] = df.loc[mask_convert1, '总胆固醇'] / 0.3867
                print(f"      单位转换(÷0.3867): {mask_convert1.sum()}条")

            # 单位转换：n>100的数据需要除以38.67（转换为mmol/L）
            mask_convert2 = df['总胆固醇'] > 100
            if mask_convert2.sum() > 0:
                df.loc[mask_convert2, '总胆固醇'] = df.loc[mask_convert2, '总胆固醇'] / 38.67
                print(f"      单位转换(÷38.67): {mask_convert2.sum()}条")

            # 删除异常值：n<1或15<n<100
            mask_delete = (df['总胆固醇'] < 1) | ((df['总胆固醇'] > 15) & (df['总胆固醇'] < 100))
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 2. 血小板处理
        if '血小板' in df.columns:
            print(f"\n    血小板:")
            before = len(df)
            df['血小板'] = pd.to_numeric(df['血小板'], errors='coerce').abs()
            # 单位转换：n<1的数据乘以1000（转换为10^9/L）
            mask_convert = df['血小板'] < 1
            if mask_convert.sum() > 0:
                df.loc[mask_convert, '血小板'] = df.loc[mask_convert, '血小板'] * 1000
                print(f"      单位转换(×1000): {mask_convert.sum()}条")

            # 删除异常值：n<10或n>=1500
            mask_delete = (df['血小板'] < 10) | (df['血小板'] >= 1500)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 3. 甘油三酯处理
        if '甘油三酯' in df.columns:
            print(f"\n    甘油三酯:")
            before = len(df)
            df['甘油三酯'] = pd.to_numeric(df['甘油三酯'], errors='coerce').abs()
            # 删除异常值：n>15
            mask_delete = df['甘油三酯'] > 15
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 4. 高密度脂蛋白胆固醇处理（特征名为"高"）
        hdl_col = None
        for col in ['高密度脂蛋白胆固醇', '高', 'HDL']:
            if col in df.columns:
                hdl_col = col
                break

        if hdl_col:
            print(f"\n    高密度脂蛋白胆固醇:")
            before = len(df)
            df[hdl_col] = pd.to_numeric(df[hdl_col], errors='coerce').abs()
            # 删除异常值：n>=4或n<0.15
            mask_delete = (df[hdl_col] >= 4) | (df[hdl_col] < 0.15)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 5. 血清谷丙转氨酶（ALT）处理
        alt_col = None
        for col in ['血清谷丙转氨酶', 'ALT', '谷丙转氨酶']:
            if col in df.columns:
                alt_col = col
                break

        if alt_col:
            print(f"\n    血清谷丙转氨酶:")
            before = len(df)
            df[alt_col] = pd.to_numeric(df[alt_col], errors='coerce').abs()
            # 删除异常值：n<=0或n>1000
            mask_delete = (df[alt_col] <= 0) | (df[alt_col] > 1000)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 6. 血清谷草转氨酶（AST）处理
        ast_col = None
        for col in ['血清谷草转氨酶', 'AST', '谷草转氨酶']:
            if col in df.columns:
                ast_col = col
                break

        if ast_col:
            print(f"\n    血清谷草转氨酶:")
            before = len(df)
            df[ast_col] = pd.to_numeric(df[ast_col], errors='coerce').abs()
            # 删除异常值：n<=0或n>2000
            mask_delete = (df[ast_col] <= 0) | (df[ast_col] > 2000)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 7. 结合胆红素处理
        bilirubin_col = None
        for col in ['结合胆红素', '直接胆红素']:
            if col in df.columns:
                bilirubin_col = col
                break

        if bilirubin_col:
            print(f"\n    结合胆红素:")
            before = len(df)
            df[bilirubin_col] = pd.to_numeric(df[bilirubin_col], errors='coerce').abs()
            # 删除异常值：n<=0或n>200
            mask_delete = (df[bilirubin_col] <= 0) | (df[bilirubin_col] > 200)
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 8. 血清肌酐处理
        creatinine_col = None
        for col in ['血清肌酐', '肌酐']:
            if col in df.columns:
                creatinine_col = col
                break

        if creatinine_col:
            print(f"\n    血清肌酐:")
            before = len(df)
            df[creatinine_col] = pd.to_numeric(df[creatinine_col], errors='coerce').abs()
            # 单位转换：n<=10的数据乘以88.4（转换为μmol/L）
            mask_convert = df[creatinine_col] <= 10
            if mask_convert.sum() > 0:
                df.loc[mask_convert, creatinine_col] = df.loc[mask_convert, creatinine_col] * 88.4
                print(f"      单位转换(×88.4): {mask_convert.sum()}条")

            # 删除异常值：n>2000或10<n<20
            mask_delete = (df[creatinine_col] > 2000) | ((df[creatinine_col] > 10) & (df[creatinine_col] < 20))
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        # 9. 脉率处理
        if '脉率' in df.columns:
            print(f"\n    脉率:")
            before = len(df)
            df['脉率'] = pd.to_numeric(df['脉率'], errors='coerce').abs()
            # 删除异常值：n<30
            mask_delete = df['脉率'] < 30
            df = df[~mask_delete]
            if mask_delete.sum() > 0:
                print(f"      删除异常值: {mask_delete.sum()}条")
                print(f"      剩余记录: {len(df):,}")

        after_lab = len(df)
        if before_lab > after_lab:
            print(f"\n  实验室指标清洗总计删除: {before_lab - after_lab}条")
            print(f"  剩余记录: {after_lab:,}")

        # 高密度脂蛋白胆固醇缺失值中位数补充（按规则要求）
        if hdl_col and df[hdl_col].isna().sum() > 0:
            print(f"\n  高密度脂蛋白胆固醇缺失值补充:")
            missing_count = df[hdl_col].isna().sum()
            median_value = df[hdl_col].median()
            df[hdl_col] = df[hdl_col].fillna(median_value)
            print(f"    补充缺失值: {missing_count}条 (中位数: {median_value:.2f})")

        # 甘油三酯缺失值中位数补充（按规则要求）
        if '甘油三酯' in df.columns and df['甘油三酯'].isna().sum() > 0:
            print(f"\n  甘油三酯缺失值补充:")
            missing_count = df['甘油三酯'].isna().sum()
            median_value = df['甘油三酯'].median()
            df['甘油三酯'] = df['甘油三酯'].fillna(median_value)
            print(f"    补充缺失值: {missing_count}条 (中位数: {median_value:.2f})")

        # 症状编码（参考字段说明）
        if '症状' in df.columns:
            df['症状_无症状'] = (df['症状'] == 1).astype(int)
            df['症状_有症状'] = (df['症状'] > 1).astype(int)
        
        # 编码分类变量
        # 盐摄入情况: 轻、中、重 -> 1, 2, 3
        salt_map = {'轻': 1, '中': 2, '重': 3}
        df['盐摄入评分'] = df['盐摄入情况'].map(salt_map)
        
        # 心理情况: 良好、一般、差 -> 3, 2, 1
        psych_map = {'良好': 3, '一般': 2, '差': 1}
        df['心理评分'] = df['心理情况'].map(psych_map)
        
        # 尊医行为: 良好、一般、差 -> 3, 2, 1
        comply_map = {'良好': 3, '一般': 2, '差': 1}
        df['尊医评分'] = df['尊医行为'].map(comply_map)
        
        # 服药情况: 规律、间断、不服药 -> 3, 2, 1
        med_map = {'规律': 3, '间断': 2, '不服药': 1}
        df['服药评分'] = df['服药情况'].map(med_map)
        
        # 随访分类: 控制满意、控制不满意、不良反应 -> 1, 0, -1
        control_map = {'控制满意': 1, '控制不满意': 0, '不良反应': -1}
        df['血压控制'] = df['随访分类'].map(control_map)
        
        # 按用户和时间排序
        df = df.sort_values(['用户标识', '随访时间']).reset_index(drop=True)

        print(f"\n{'='*60}")
        print(f"清洗完成!")
        print(f"  初始记录数: {initial_count:,}")
        print(f"  清洗后记录数: {len(df):,}")
        print(f"  删除记录数: {initial_count - len(df):,} ({(initial_count - len(df))/initial_count*100:.2f}%)")
        print(f"  剩余患者数: {df['用户标识'].nunique():,}")
        print(f"{'='*60}")

        return df
    
    def filter_patients_by_follow_up(self, df, min_visits=3, max_days=None):
        """
        筛选符合条件的患者
        min_visits: 最少随访次数
        max_days: 随访时间跨度（天），None表示不限制（修正：移除5年限制）
        """
        print(f"\n筛选至少有{min_visits}次随访的患者...")
        if max_days:
            print(f"  随访时间跨度限制: ≤{max_days}天")
        else:
            print(f"  随访时间跨度: 不限制（包括>5年的长期随访）")
        
        # 计算每个患者的随访次数和时间跨度
        patient_stats = df.groupby('用户标识').agg({
            '随访时间': ['count', lambda x: (x.max() - x.min()).days]
        })
        patient_stats.columns = ['随访次数', '随访天数']
        
        # 筛选条件（移除max_days限制，保留所有有效随访数据）
        if max_days:
            valid_patients = patient_stats[
                (patient_stats['随访次数'] >= min_visits) & 
                (patient_stats['随访天数'] <= max_days) &
                (patient_stats['随访天数'] > 0)
            ].index
        else:
            # 修正：不限制随访天数上限，只要随访次数≥min_visits且随访天数>0即可
            valid_patients = patient_stats[
                (patient_stats['随访次数'] >= min_visits) & 
                (patient_stats['随访天数'] > 0)
            ].index
        
        df_filtered = df[df['用户标识'].isin(valid_patients)]
        
        print(f"筛选后剩余 {len(valid_patients)} 位患者，{len(df_filtered)} 条记录")
        
        # 显示随访时间分布
        valid_stats = patient_stats.loc[valid_patients]
        print(f"\n随访时间分布:")
        print(f"  <1年: {(valid_stats['随访天数'] < 365).sum():,} 患者")
        print(f"  1-2年: {((valid_stats['随访天数'] >= 365) & (valid_stats['随访天数'] < 730)).sum():,} 患者")
        print(f"  2-3年: {((valid_stats['随访天数'] >= 730) & (valid_stats['随访天数'] < 1095)).sum():,} 患者")
        print(f"  3-5年: {((valid_stats['随访天数'] >= 1095) & (valid_stats['随访天数'] < 1825)).sum():,} 患者")
        print(f"  >5年: {(valid_stats['随访天数'] >= 1825).sum():,} 患者")
        print(f"  最长随访: {valid_stats['随访天数'].max():.0f} 天 ({valid_stats['随访天数'].max()/365:.1f} 年)")
        
        return df_filtered, patient_stats.loc[valid_patients]
    
    def create_patient_sequences(self, df):
        """为每个患者创建时序数据"""
        print("\n构建患者时序数据...")
        
        patients = []
        for patient_id, group in tqdm(df.groupby('用户标识'), desc="处理患者"):
            group = group.sort_values('随访时间').reset_index(drop=True)
            
            # 添加时序特征
            group['随访序号'] = range(1, len(group) + 1)
            group['随访间隔天数'] = group['随访时间'].diff().dt.days
            
            patients.append(group)
        
        df_sequences = pd.concat(patients, ignore_index=True)
        
        return df_sequences
    
    def run(self, min_visits=3, max_days=None):
        """
        执行完整的预处理流程
        
        Parameters:
        -----------
        min_visits : int
            最少随访次数，默认3次
        max_days : int or None
            随访时间跨度上限（天），None表示不限制（推荐）
        """
        print("="*60)
        print("开始数据预处理")
        print("="*60)
        
        # 1. 加载数据
        df_hyper = self.load_hypertension_data()
        
        # 2. 清洗数据
        df_clean = self.clean_hypertension_data(df_hyper)
        
        # 3. 筛选患者（不限制随访时间上限）
        df_filtered, patient_stats = self.filter_patients_by_follow_up(
            df_clean, min_visits=min_visits, max_days=max_days
        )
        
        # 4. 创建时序数据
        df_sequences = self.create_patient_sequences(df_filtered)
        
        # 5. 保存处理后的数据
        print("\n保存处理后的数据...")
        df_sequences.to_csv(
            self.output_dir / 'hypertension_sequences.csv',
            index=False,
            encoding='utf-8-sig'
        )
        patient_stats.to_csv(
            self.output_dir / 'patient_stats.csv',
            encoding='utf-8-sig'
        )
        
        print("\n" + "="*60)
        print("数据预处理完成！")
        print(f"输出文件: {self.output_dir / 'hypertension_sequences.csv'}")
        print(f"患者统计: {self.output_dir / 'patient_stats.csv'}")
        print("="*60)
        
        return df_sequences, patient_stats


if __name__ == '__main__':
    preprocessor = DataPreprocessor()
    df_sequences, patient_stats = preprocessor.run(min_visits=3)
    
    # 打印基本统计信息
    print("\n数据统计摘要:")
    print(f"患者数量: {df_sequences['用户标识'].nunique()}")
    print(f"总随访次数: {len(df_sequences)}")
    print(f"平均随访次数: {patient_stats['随访次数'].mean():.2f}")
    print(f"随访次数中位数: {patient_stats['随访次数'].median():.0f}")
    print(f"最多随访次数: {patient_stats['随访次数'].max()}")
