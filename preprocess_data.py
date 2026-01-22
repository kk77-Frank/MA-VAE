"""
数据预处理主程序
将区县4分离作为外部验证集，其他区县用于模型训练
"""
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
DATA_DIR = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'output'
RESULTS_DIR = OUTPUT_DIR / 'results'

# 添加src目录到路径
src_path = str(SRC_DIR)
if src_path not in sys.path:
    sys.path.append(src_path)

from data_loader import DataLoader, DataPreprocessor

import warnings
warnings.filterwarnings('ignore')


def main():
    print("\n" + "=" * 100)
    print("数据预处理程序 - 区县4作为外部验证集")
    print("=" * 100)

    # 配置参数
    EXTERNAL_DISTRICT = 4  # 用于外部验证的区县

    healthy_files = [
        DATA_DIR / '健康人群1.csv',
        DATA_DIR / '健康人群2.csv',
        DATA_DIR / '健康人群3.csv'
    ]

    hypertension_files = [
        DATA_DIR / '高血压患者1.csv',
        DATA_DIR / '高血压患者2.csv'
    ]

    # ========== 步骤1: 加载训练数据（排除区县4） ==========
    print("\n" + "=" * 100)
    print(f"步骤1: 加载训练数据（排除区县{EXTERNAL_DISTRICT}）")
    print("=" * 100)

    loader = DataLoader(encoding='gbk')

    # 加载健康人群（排除区县4）
    df_healthy_train = loader.load_healthy_population(
        healthy_files,
        exclude_district=EXTERNAL_DISTRICT
    )

    # 加载高血压患者（排除区县4）
    df_hypertension_train = loader.load_hypertension_patients(
        hypertension_files,
        exclude_district=EXTERNAL_DISTRICT
    )

    # 合并训练数据
    df_train = pd.concat([df_healthy_train, df_hypertension_train], ignore_index=True)

    print("\n训练数据汇总:")
    print(f"  - 健康人群: {(df_train['target'] == 0).sum():,} 条")
    print(f"  - 高血压患者: {(df_train['target'] == 1).sum():,} 条")
    print(f"  - 总计: {len(df_train):,} 条")
    print(f"  - 患病率: {(df_train['target'] == 1).sum() / len(df_train) * 100:.1f}%")

    # ========== 步骤2: 加载外部验证数据（区县4） ==========
    print("\n" + "=" * 100)
    print(f"步骤2: 加载外部验证数据（区县{EXTERNAL_DISTRICT}）")
    print("=" * 100)

    df_external = loader.load_external_district_data(
        healthy_files,
        hypertension_files,
        district=EXTERNAL_DISTRICT
    )

    # ========== 步骤3: 预处理训练数据（仅清洗+特征工程） ==========
    print("\n" + "=" * 100)
    print("步骤3: 预处理训练数据（仅清洗+特征工程）")
    print("=" * 100)

    preprocessor = DataPreprocessor(median_values=None, save_median=False)
    X_base, y_base = preprocessor.prepare_features_base(df_train)

    # ========== 步骤4: 划分训练/测试集 ==========
    print("\n" + "=" * 100)
    print("步骤4: 划分训练/测试集")
    print("=" * 100)

    test_size = 0.2
    random_state = 42
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_base, y_base, test_size=test_size, random_state=random_state, stratify=y_base
    )

    print(f"\n训练集: {X_train_raw.shape}, 患病率: {y_train.mean()*100:.1f}%")
    print(f"测试集: {X_test_raw.shape}, 患病率: {y_test.mean()*100:.1f}%")

    # ========== 步骤5: 预处理外部验证数据（仅清洗+特征工程） ==========
    print("\n" + "=" * 100)
    print("步骤5: 预处理外部验证数据（仅清洗+特征工程）")
    print("=" * 100)

    X_external_raw, y_external = preprocessor.prepare_features_base(df_external)

    # ========== 步骤6: 特征对齐 ==========
    print("\n" + "=" * 100)
    print("步骤6: 特征对齐")
    print("=" * 100)

    # 获取训练集和外部验证集的共同特征
    train_features = set(X_train_raw.columns)
    external_features = set(X_external_raw.columns)

    common_features = sorted(list(train_features & external_features))
    train_only = train_features - external_features
    external_only = external_features - train_features

    print(f"\n特征统计:")
    print(f"  - 训练集特征数: {len(train_features)}")
    print(f"  - 外部验证集特征数: {len(external_features)}")
    print(f"  - 共同特征数: {len(common_features)}")

    if train_only:
        print(f"  - 仅训练集有的特征: {len(train_only)} 个")
        if len(train_only) <= 10:
            print(f"    {list(train_only)}")

    if external_only:
        print(f"  - 仅外部验证集有的特征: {len(external_only)} 个")
        if len(external_only) <= 10:
            print(f"    {list(external_only)}")

    # 只保留共同特征
    X_train_raw = X_train_raw[common_features]
    X_test_raw = X_test_raw[common_features]
    X_external_raw = X_external_raw[common_features]

    print(f"\n[OK] 特征已对齐，使用 {len(common_features)} 个共同特征")

    # ========== 步骤7: 保存原始特征数据（未编码/未填充） ==========
    print("\n" + "=" * 100)
    print("步骤7: 保存原始特征数据（未编码/未填充）")
    print("=" * 100)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 保存训练/测试数据
    train_features_path = RESULTS_DIR / 'train_raw_features.csv'
    train_labels_path = RESULTS_DIR / 'train_raw_labels.csv'
    test_features_path = RESULTS_DIR / 'test_raw_features.csv'
    test_labels_path = RESULTS_DIR / 'test_raw_labels.csv'

    X_train_raw.to_csv(train_features_path, index=False, encoding='utf-8-sig')
    y_train.to_frame('target').to_csv(train_labels_path, index=False, encoding='utf-8-sig')
    X_test_raw.to_csv(test_features_path, index=False, encoding='utf-8-sig')
    y_test.to_frame('target').to_csv(test_labels_path, index=False, encoding='utf-8-sig')

    print(f"[OK] 训练/测试数据已保存:")
    print(f"  - {train_features_path} ({len(X_train_raw):,} 行 × {len(common_features)} 列)")
    print(f"  - {train_labels_path} ({len(y_train):,} 行)")
    print(f"  - {test_features_path} ({len(X_test_raw):,} 行 × {len(common_features)} 列)")
    print(f"  - {test_labels_path} ({len(y_test):,} 行)")

    # 保存外部验证数据（区县4）
    external_features_path = RESULTS_DIR / 'external_district4_raw_features.csv'
    external_labels_path = RESULTS_DIR / 'external_district4_raw_labels.csv'
    X_external_raw.to_csv(external_features_path, index=False, encoding='utf-8-sig')
    y_external.to_frame('target').to_csv(external_labels_path, index=False, encoding='utf-8-sig')

    print(f"\n[OK] 外部验证数据（区县{EXTERNAL_DISTRICT}）已保存:")
    print(f"  - {external_features_path} ({len(X_external_raw):,} 行 × {len(common_features)} 列)")
    print(f"  - {external_labels_path} ({len(y_external):,} 行)")

    # 保存特征列表
    feature_list_path = RESULTS_DIR / 'raw_feature_list.csv'
    pd.DataFrame({'feature': common_features}).to_csv(
        feature_list_path,
        index=False, encoding='utf-8-sig'
    )
    print(f"\n[OK] 特征列表已保存: {feature_list_path}")

    # ========== 步骤8: 数据统计摘要 ==========
    print("\n" + "=" * 100)
    print("数据预处理完成！")
    print("=" * 100)

    print(f"\n📊 训练集统计（未编码/未填充）:")
    print(f"  - 样本数: {len(X_train_raw):,}")
    print(f"  - 特征数: {len(common_features)}")
    print(f"  - 健康人群: {(y_train == 0).sum():,} ({(y_train == 0).sum()/len(y_train)*100:.1f}%)")
    print(f"  - 高血压患者: {(y_train == 1).sum():,} ({(y_train == 1).sum()/len(y_train)*100:.1f}%)")
    print(f"  - 来源区县: 3, 5, 6, 7, 8, 9")

    print(f"\n📊 测试集统计（未编码/未填充）:")
    print(f"  - 样本数: {len(X_test_raw):,}")
    print(f"  - 特征数: {len(common_features)}")
    print(f"  - 健康人群: {(y_test == 0).sum():,} ({(y_test == 0).sum()/len(y_test)*100:.1f}%)")
    print(f"  - 高血压患者: {(y_test == 1).sum():,} ({(y_test == 1).sum()/len(y_test)*100:.1f}%)")

    print(f"\n📊 外部验证集（区县{EXTERNAL_DISTRICT}）统计（未编码/未填充）:")
    print(f"  - 样本数: {len(X_external_raw):,}")
    print(f"  - 特征数: {len(common_features)}")
    print(f"  - 健康人群: {(y_external == 0).sum():,} ({(y_external == 0).sum()/len(y_external)*100:.1f}%)")
    print(f"  - 高血压患者: {(y_external == 1).sum():,} ({(y_external == 1).sum()/len(y_external)*100:.1f}%)")

    print(f"\n💡 下一步:")
    print(f"  1. 运行 python main.py 进行编码/缺失填充与模型训练")
    print(f"  2. 使用区县4的外部验证集测试模型")
    print(f"  3. 使用 external_processed.csv 进行时间维度的外部验证")

    print("\n" + "=" * 100)


if __name__ == '__main__':
    main()
