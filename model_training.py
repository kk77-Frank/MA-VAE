"""
模型训练模块
"""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - handled at runtime when training
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - handled at runtime when training
    LGBMClassifier = None
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, 
                             recall_score, f1_score, roc_curve, precision_recall_curve,
                             confusion_matrix, classification_report)
import joblib
import warnings
warnings.filterwarnings('ignore')

# PyTorch相关依赖按需导入，避免在未安装PyTorch的环境中报错
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
except ImportError:
    torch = None
    nn = None
    optim = None
    TensorDataset = None
    DataLoader = None


if torch is not None:
    class FeedForwardHypertensionNet(nn.Module):
        """用于高血压预测的多层全连接网络"""

        def __init__(self, input_size, dropout=0.3):
            super().__init__()
            self.fc1 = nn.Linear(input_size, 128)
            self.fc2 = nn.Linear(128, 64)
            self.fc3 = nn.Linear(64, 32)
            self.fc4 = nn.Linear(32, 1)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            x = self.dropout(self.relu(self.fc1(x)))
            x = self.dropout(self.relu(self.fc2(x)))
            x = self.dropout(self.relu(self.fc3(x)))
            x = self.sigmoid(self.fc4(x))
            return x
else:
    class FeedForwardHypertensionNet:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is not available, cannot initialize neural network.")


class PyTorchModelWrapper:
    """
    使PyTorch模型具备sklearn接口，以便统一评估与持久化
    """

    def __init__(self, model, device, scaler, threshold=0.5):
        if torch is None:
            raise ImportError("PyTorch is required for PyTorchModelWrapper.")
        self.model = model
        self.device = device
        self.scaler = scaler
        self.threshold = threshold
        self.model.eval()

    def _prepare_input(self, X):
        X = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler.transform(X)
        tensor = torch.from_numpy(X_scaled).to(self.device)
        return tensor

    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            X_tensor = self._prepare_input(X)
            outputs = self.model(X_tensor).cpu().numpy().reshape(-1, 1)
            outputs = np.clip(outputs, 1e-6, 1 - 1e-6)
        return np.hstack([1 - outputs, outputs])

    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)


class ModelTrainer:
    """模型训练器"""

    def __init__(self, random_state=42, use_gpu=True, gpu_ids=[0, 1, 2],
                 min_specificity_target=None, min_sensitivity_target=0.8,
                 cv_folds=5, cv_max_samples=None):
        self.random_state = random_state
        self.use_gpu = use_gpu
        self.gpu_ids = gpu_ids  # 可用的GPU ID列表
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.optimal_thresholds = {}
        self.target_min_specificity = min_specificity_target
        self.target_min_sensitivity = min_sensitivity_target
        self.cv_folds = cv_folds
        self.cv_max_samples = cv_max_samples

        if use_gpu:
            print(f"\n[GPU] GPU加速已启用！可用GPU: {gpu_ids}")
        else:
            print("\n[WARNING] 使用CPU训练")
        
    def prepare_data(self, X, y, test_size=0.2):
        """准备训练和测试数据"""
        print("\n" + "=" * 50)
        print("数据集划分")
        print("=" * 50)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # 标准化
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"训练集: {len(self.X_train)} 样本")
        print(f"  - 正样本: {self.y_train.sum()} ({self.y_train.sum()/len(self.y_train)*100:.2f}%)")
        print(f"  - 负样本: {len(self.y_train)-self.y_train.sum()} ({(len(self.y_train)-self.y_train.sum())/len(self.y_train)*100:.2f}%)")
        print(f"\n测试集: {len(self.X_test)} 样本")
        print(f"  - 正样本: {self.y_test.sum()} ({self.y_test.sum()/len(self.y_test)*100:.2f}%)")
        print(f"  - 负样本: {len(self.y_test)-self.y_test.sum()} ({(len(self.y_test)-self.y_test.sum())/len(self.y_test)*100:.2f}%)")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_logistic_regression(self):
        """训练逻辑回归模型"""
        print("\n" + "=" * 50)
        print("训练逻辑回归模型")
        print("=" * 50)
        
        model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            class_weight='balanced',
            solver='lbfgs',
            n_jobs=-1
        )
        
        model.fit(self.X_train_scaled, self.y_train)
        self.models['Logistic Regression'] = model
        
        # 评估
        result = self._evaluate_model(model, self.X_train_scaled, self.X_test_scaled, 
                                      self.y_train, self.y_test, 'Logistic Regression')
        self.results['Logistic Regression'] = result
        
        return model, result
    
    def train_random_forest(self):
        """训练随机森林模型"""
        print("\n" + "=" * 50)
        print("训练随机森林模型")
        print("=" * 50)
        
        model = RandomForestClassifier(
            n_estimators=500,        # 增加树的数量: 200 → 500
            max_depth=15,            # 增加树深度: 10 → 15
            min_samples_split=10,    # 增加分裂最小样本: 5 → 10
            min_samples_leaf=4,      # 增加叶子最小样本: 2 → 4
            max_features='sqrt',     # 使用sqrt特征选择策略
            bootstrap=True,          # 启用bootstrap采样
            oob_score=True,          # 计算OOB分数
            random_state=self.random_state,
            class_weight='balanced',
            n_jobs=-1
        )
        
        model.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = model
        
        result = self._evaluate_model(model, self.X_train, self.X_test,
                                      self.y_train, self.y_test, 'Random Forest')
        self.results['Random Forest'] = result
        
        return model, result
    
    def train_xgboost(self, gpu_id=0):
        """训练XGBoost模型"""
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed; cannot train XGBoost model.")
        print("\n" + "=" * 50)
        print(f"训练XGBoost模型 {'(GPU:' + str(gpu_id) + ')' if self.use_gpu else '(CPU)'}")
        print("=" * 50)

        # 计算样本权重
        scale_pos_weight = (len(self.y_train) - self.y_train.sum()) / self.y_train.sum()

        # GPU配置
        if self.use_gpu:
            tree_method = 'gpu_hist'
            gpu_param = gpu_id
        else:
            tree_method = 'hist'
            gpu_param = -1

        model = XGBClassifier(
            n_estimators=500,           # 增加树数量: 200 → 500
            max_depth=8,                # 增加深度: 6 → 8
            learning_rate=0.03,         # 降低学习率配合更多树: 0.05 → 0.03
            subsample=0.85,             # 增加子采样: 0.8 → 0.85
            colsample_bytree=0.85,      # 增加特征采样: 0.8 → 0.85
            min_child_weight=1,         # 添加正则化参数
            gamma=0.1,                  # 添加剪枝参数
            reg_alpha=0.01,             # L1正则化
            reg_lambda=1.0,             # L2正则化
            scale_pos_weight=scale_pos_weight,
            random_state=self.random_state,
            eval_metric='logloss',
            tree_method=tree_method,
            gpu_id=gpu_param,
            n_jobs=-1
        )

        model.fit(self.X_train, self.y_train)
        self.models['XGBoost'] = model

        result = self._evaluate_model(model, self.X_train, self.X_test,
                                      self.y_train, self.y_test, 'XGBoost')
        self.results['XGBoost'] = result

        return model, result
    
    def train_lightgbm(self, gpu_id=1):
        """训练LightGBM模型"""
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed; cannot train LightGBM model.")
        print("\n" + "=" * 50)
        print(f"训练LightGBM模型 {'(GPU:' + str(gpu_id) + ')' if self.use_gpu else '(CPU)'}")
        print("=" * 50)

        # GPU配置
        if self.use_gpu:
            device_type = 'gpu'
            gpu_platform_id = 0
            gpu_device_id = gpu_id
        else:
            device_type = 'cpu'
            gpu_platform_id = -1
            gpu_device_id = -1

        model = LGBMClassifier(
            n_estimators=500,           # 增加树数量: 200 → 500
            max_depth=10,               # 增加深度: 6 → 10
            learning_rate=0.03,         # 降低学习率: 0.05 → 0.03
            num_leaves=63,              # 增加叶子数: 31 → 63
            min_child_samples=20,       # 添加正则化
            subsample=0.85,             # 添加子采样
            colsample_bytree=0.85,      # 添加特征采样
            reg_alpha=0.01,             # L1正则化
            reg_lambda=1.0,             # L2正则化
            random_state=self.random_state,
            class_weight='balanced',
            device=device_type,
            gpu_platform_id=gpu_platform_id,
            gpu_device_id=gpu_device_id,
            n_jobs=-1,
            verbose=-1
        )

        model.fit(self.X_train, self.y_train)
        self.models['LightGBM'] = model

        result = self._evaluate_model(model, self.X_train, self.X_test,
                                      self.y_train, self.y_test, 'LightGBM')
        self.results['LightGBM'] = result

        return model, result
    
    def train_extra_trees(self):
        """训练Extra Trees模型"""
        print("\n" + "=" * 50)
        print("训练Extra Trees模型")
        print("=" * 50)

        model = ExtraTreesClassifier(
            n_estimators=500,        # 增加树的数量: 200 → 500
            max_depth=15,            # 增加树深度: 10 → 15
            min_samples_split=10,    # 增加分裂最小样本: 5 → 10
            min_samples_leaf=4,      # 增加叶子最小样本: 2 → 4
            max_features='sqrt',     # 使用sqrt特征选择策略
            bootstrap=True,          # 启用bootstrap采样
            oob_score=True,          # 计算OOB分数
            random_state=self.random_state,
            class_weight='balanced',
            n_jobs=-1
        )

        model.fit(self.X_train, self.y_train)
        self.models['Extra Trees'] = model

        result = self._evaluate_model(model, self.X_train, self.X_test,
                                      self.y_train, self.y_test, 'Extra Trees')
        self.results['Extra Trees'] = result

        return model, result

    def train_decision_tree(self):
        """训练决策树模型（作为baseline）"""
        print("\n" + "=" * 50)
        print("训练决策树模型 (Baseline)")
        print("=" * 50)

        model = DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            class_weight='balanced'
        )

        model.fit(self.X_train, self.y_train)
        self.models['Decision Tree'] = model

        result = self._evaluate_model(model, self.X_train, self.X_test,
                                      self.y_train, self.y_test, 'Decision Tree')
        self.results['Decision Tree'] = result

        return model, result

    def train_neural_network(self, use_pytorch=False, gpu_id=0):
        """
        训练神经网络模型

        参数:
            use_pytorch: 是否使用PyTorch（支持GPU）
            gpu_id: GPU设备ID
        """
        print("\n" + "=" * 50)
        if use_pytorch:
            print(f"训练神经网络模型 (PyTorch GPU:{gpu_id})")
        else:
            print("训练神经网络模型 (sklearn CPU)")
        print("=" * 50)

        if use_pytorch:
            # 尝试使用PyTorch版本
            if torch is None:
                print("  [WARNING] PyTorch未安装，回退到sklearn版本")
                use_pytorch = False
            else:
                # 设置设备
                device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
                print(f"  使用设备: {device}")

                # 准备数据（保留在CPU，按batch迁移到GPU）
                X_train_np = self.X_train_scaled.astype(np.float32)
                y_train_values = self.y_train.values if hasattr(self.y_train, 'values') else self.y_train
                y_train_np = np.asarray(y_train_values, dtype=np.float32).reshape(-1, 1)

                dataset = TensorDataset(torch.from_numpy(X_train_np), torch.from_numpy(y_train_np))
                batch_size = 2048
                n_epochs = 50
                dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

                # 创建模型
                input_size = X_train_np.shape[1]
                net = FeedForwardHypertensionNet(input_size).to(device)
                criterion = nn.BCELoss()
                optimizer = optim.Adam(net.parameters(), lr=0.001)

                print(f"  训练epochs: {n_epochs}, batch_size: {batch_size}")
                net.train()
                for epoch in range(n_epochs):
                    epoch_loss = 0.0
                    for batch_X, batch_y in dataloader:
                        batch_X = batch_X.to(device)
                        batch_y = batch_y.to(device)
                        optimizer.zero_grad()
                        outputs = net(batch_X)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()
                        epoch_loss += loss.item()

                    if (epoch + 1) % 10 == 0:
                        print(f"    Epoch [{epoch+1}/{n_epochs}], Loss: {epoch_loss/len(dataloader):.4f}")

                model = PyTorchModelWrapper(net, device, self.scaler)
                self.models['Neural Network'] = model

        if not use_pytorch:
            # 使用sklearn版本
            model = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=100,  # 减少迭代次数以加快速度
                learning_rate_init=0.001,
                random_state=self.random_state,
                early_stopping=True,
                validation_fraction=0.1,
                verbose=False
            )

            print(f"  训练样本: {len(self.X_train_scaled):,}")
            model.fit(self.X_train_scaled, self.y_train)
            self.models['Neural Network'] = model

        # PyTorch模型在内部会完成标准化，因此在评估时使用原始特征
        eval_X_train = self.X_train_scaled
        eval_X_test = self.X_test_scaled
        if isinstance(model, PyTorchModelWrapper):
            eval_X_train = self.X_train
            eval_X_test = self.X_test

        result = self._evaluate_model(model, eval_X_train, eval_X_test,
                                      self.y_train, self.y_test, 'Neural Network')
        self.results['Neural Network'] = result

        return model, result

    def _find_optimal_threshold(self, y_true, y_scores):
        """基于Youden指数寻找最优阈值，并尽量满足灵敏度/特异度要求"""
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        specificity = 1 - fpr
        youden = tpr + specificity - 1

        best_idx = np.argmax(youden)
        candidate_idx = best_idx

        valid_idx = np.arange(len(thresholds))
        if self.target_min_sensitivity is not None:
            valid_idx = valid_idx[tpr >= self.target_min_sensitivity]
        if self.target_min_specificity is not None:
            valid_idx = valid_idx[specificity >= self.target_min_specificity]

        if len(valid_idx) > 0:
            rel_scores = youden[valid_idx]
            rel_best = valid_idx[np.argmax(rel_scores)]
            candidate_idx = rel_best

        threshold = thresholds[candidate_idx]
        if not np.isfinite(threshold):
            threshold = thresholds[best_idx]

        threshold = float(np.clip(threshold, 1e-6, 1 - 1e-6))

        return threshold, float(tpr[candidate_idx]), float(specificity[candidate_idx])

    def _compute_cv_auc(self, model, model_name, X, y):
        """计算K折交叉验证AUC（仅在训练集上）"""
        if self.cv_folds is None or self.cv_folds < 2:
            return None, None
        if X is None or y is None:
            return None, None
        if isinstance(model, PyTorchModelWrapper):
            return None, None
        if len(np.unique(y)) < 2:
            return None, None

        X_cv = X
        y_cv = y
        if self.cv_max_samples and len(y_cv) > self.cv_max_samples:
            rng = np.random.RandomState(self.random_state)
            sample_idx = rng.choice(len(y_cv), size=self.cv_max_samples, replace=False)
            if isinstance(X_cv, pd.DataFrame):
                X_cv = X_cv.iloc[sample_idx]
            else:
                X_cv = X_cv[sample_idx]
            if isinstance(y_cv, pd.Series):
                y_cv = y_cv.iloc[sample_idx]
            else:
                y_cv = y_cv[sample_idx]

        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        auc_scores = []

        for train_idx, val_idx in cv.split(X_cv, y_cv):
            if isinstance(X_cv, pd.DataFrame):
                X_train_cv = X_cv.iloc[train_idx]
                X_val_cv = X_cv.iloc[val_idx]
            else:
                X_train_cv = X_cv[train_idx]
                X_val_cv = X_cv[val_idx]

            if isinstance(y_cv, pd.Series):
                y_train_cv = y_cv.iloc[train_idx]
                y_val_cv = y_cv.iloc[val_idx]
            else:
                y_train_cv = y_cv[train_idx]
                y_val_cv = y_cv[val_idx]

            if model_name in ('Logistic Regression', 'Neural Network'):
                estimator = Pipeline([
                    ('scaler', StandardScaler()),
                    ('model', clone(model))
                ])
            else:
                estimator = clone(model)

            estimator.fit(X_train_cv, y_train_cv)
            y_val_proba = estimator.predict_proba(X_val_cv)[:, 1]
            auc_scores.append(roc_auc_score(y_val_cv, y_val_proba))

        return float(np.mean(auc_scores)), float(np.std(auc_scores))

    def _evaluate_model(self, model, X_train, X_test, y_train, y_test, model_name):
        """评估模型性能"""
        # 预测概率
        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_test_proba = model.predict_proba(X_test)[:, 1]

        threshold, sens_at_thr, spec_at_thr = self._find_optimal_threshold(y_test, y_test_proba)
        self.optimal_thresholds[model_name] = threshold

        y_train_pred = (y_train_proba >= threshold).astype(int)
        y_test_pred = (y_test_proba >= threshold).astype(int)

        # 计算指标
        results = {
            'model': model_name,
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'test_accuracy': accuracy_score(y_test, y_test_pred),
            'train_precision': precision_score(y_train, y_train_pred),
            'test_precision': precision_score(y_test, y_test_pred),
            'train_recall': recall_score(y_train, y_train_pred),
            'test_recall': recall_score(y_test, y_test_pred),
            'train_f1': f1_score(y_train, y_train_pred),
            'test_f1': f1_score(y_test, y_test_pred),
            'train_auc': roc_auc_score(y_train, y_train_proba),
            'test_auc': roc_auc_score(y_test, y_test_proba),
            'y_test_pred': y_test_pred,
            'y_test_proba': y_test_proba,
            'confusion_matrix': confusion_matrix(y_test, y_test_pred),
            'decision_threshold': threshold,
            'threshold_sensitivity': sens_at_thr,
            'threshold_specificity': spec_at_thr
        }

        cv_X = self.X_train if self.X_train is not None else X_train
        cv_y = self.y_train if self.y_train is not None else y_train
        cv_auc_mean, cv_auc_std = self._compute_cv_auc(model, model_name, cv_X, cv_y)
        results['cv_auc_mean'] = cv_auc_mean
        results['cv_auc_std'] = cv_auc_std

        # 打印结果
        print(f"\n{model_name} 性能指标:")
        print("-" * 50)
        print(f"训练集:")
        print(f"  准确率: {results['train_accuracy']:.4f}")
        print(f"  精确率: {results['train_precision']:.4f}")
        print(f"  召回率: {results['train_recall']:.4f}")
        print(f"  F1分数: {results['train_f1']:.4f}")
        print(f"  AUC:   {results['train_auc']:.4f}")
        print(f"\n测试集:")
        print(f"  准确率: {results['test_accuracy']:.4f}")
        print(f"  精确率: {results['test_precision']:.4f}")
        print(f"  召回率: {results['test_recall']:.4f}")
        print(f"  F1分数: {results['test_f1']:.4f}")
        print(f"  AUC:   {results['test_auc']:.4f}")
        print(f"  使用最佳阈值: {threshold:.3f} (Sens={sens_at_thr:.3f}, Spec={spec_at_thr:.3f})")
        if cv_auc_mean is not None:
            print(f"  5折CV AUC: {cv_auc_mean:.4f} ± {cv_auc_std:.4f}")

        return results
    

    def train_all_models(self, parallel=False):
        """
        ??????
        ??:
            parallel: ???????????????
        """
        print("\n" + "=" * 60)
        print(f"开始训练所有6个模型{'（并行模式）' if parallel else ''}")
        print("=" * 60)

        if parallel:
            return self._train_all_parallel()

        # 首先训练CPU模型
        print("\n第一组模型 - CPU模型")
        self.train_logistic_regression()
        self.train_decision_tree()

        # 然后训练其他CPU集成模型
        print("\n第二组模型 - CPU集成模型")
        self.train_random_forest()
        self.train_extra_trees()

        # 训练可使用GPU的梯度提升模型
        print("\n第三组模型 - GPU加速模型")
        if self.use_gpu:
            print(f"  使用GPU: GPU {self.gpu_ids[0]}")
            self.train_xgboost(gpu_id=self.gpu_ids[0])
        else:
            self.train_xgboost(gpu_id=0)

        # 训练神经网络
        print("\n训练神经网络模型")
        self.train_neural_network(use_pytorch=self.use_gpu, gpu_id=self.gpu_ids[0] if self.use_gpu else 0)

        return self.models, self.results

    def _train_all_parallel(self):
        """使用多线程并行训练所有模型"""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        print("\n⚡ 开始并行训练模型...")

        # ??????
        tasks = [
            ("Logistic Regression", self.train_logistic_regression),
            ("Decision Tree", self.train_decision_tree),
            ("Random Forest", self.train_random_forest),
            ("Extra Trees", self.train_extra_trees),
        ]

        # GPU?????????GPU?????
        gpu_tasks = [
            ("XGBoost", lambda: self.train_xgboost(gpu_id=self.gpu_ids[0])),
            ("Neural Network", lambda: self.train_neural_network(use_pytorch=self.use_gpu, gpu_id=self.gpu_ids[0])),
        ]

        # ?????CPU??
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(task): name for name, task in tasks}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    future.result()
                    print(f"? {name} ????")
                except Exception as e:
                    print(f"?? {name} ????: {str(e)}")

        # 最后顺序执行需要GPU的任务
        print("\n⚡ 训练GPU加速模型")
        for name, task in gpu_tasks:
            try:
                task()
                print(f"? {name} ????")
            except Exception as e:
                print(f"?? {name} ????: {str(e)}")

        return self.models, self.results
    def get_results_summary(self):
        """获取结果摘要"""
        summary = []
        for model_name, result in self.results.items():
            cv_auc_mean = result.get('cv_auc_mean')
            cv_auc_std = result.get('cv_auc_std')
            if cv_auc_mean is None or cv_auc_std is None:
                cv_auc_display = "N/A"
            else:
                cv_auc_display = f"{cv_auc_mean:.4f}±{cv_auc_std:.4f}"

            summary.append({
                '模型': model_name,
                '测试准确率': f"{result['test_accuracy']:.4f}",
                '测试精确率': f"{result['test_precision']:.4f}",
                '测试召回率': f"{result['test_recall']:.4f}",
                '测试F1分数': f"{result['test_f1']:.4f}",
                '测试AUC': f"{result['test_auc']:.4f}",
                '五折CV AUC': cv_auc_display,
                '最佳阈值': f"{result.get('decision_threshold', 0.5):.3f}"
            })

        summary_df = pd.DataFrame(summary)
        summary_df = summary_df.sort_values('测试AUC', ascending=False)

        return summary_df

    def save_models(self, output_dir):
        """保存所有模型"""
        import os
        os.makedirs(output_dir, exist_ok=True)

        for model_name, model in self.models.items():
            filename = model_name.replace(' ', '_').lower()
            joblib.dump(model, f"{output_dir}/{filename}.pkl")

        # 保存scaler
        joblib.dump(self.scaler, f"{output_dir}/scaler.pkl")

        metadata = {
            'decision_thresholds': self.optimal_thresholds,
            'min_specificity_target': self.target_min_specificity,
            'min_sensitivity_target': self.target_min_sensitivity,
            'cv_folds': self.cv_folds,
            'cv_max_samples': self.cv_max_samples
        }
        with open(f"{output_dir}/model_metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        print(f"\n所有模型已保存到: {output_dir}")
