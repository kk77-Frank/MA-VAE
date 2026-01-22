"""
评分卡构建模块 - 按照冠心病论文方法实现
包含：特征分箱、WoE计算、100分制评分卡、KS曲线风险分层
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')


class ChiMergeBinning:
    """基于卡方检验的特征分箱器"""

    def __init__(self, initial_bins=20, min_bins=2, max_bins=10, min_samples=30):
        """
        参数:
            initial_bins: 初始分箱数
            min_bins: 最小分箱数
            max_bins: 最大分箱数
            min_samples: 每个箱最小样本数
        """
        self.initial_bins = initial_bins
        self.min_bins = min_bins
        self.max_bins = max_bins
        self.min_samples = min_samples
        self.bins = {}  # 存储每个特征的分箱边界

    def _calculate_chi2(self, arr1, arr2):
        """计算两个分箱之间的卡方值"""
        # 创建列联表
        total_pos = arr1[1] + arr2[1]
        total_neg = arr1[0] + arr2[0]

        if total_pos == 0 or total_neg == 0:
            return float('inf')

        # 期望频数
        expected_11 = arr1[0] + arr1[1] * (total_neg / (total_pos + total_neg))
        expected_12 = arr1[0] + arr1[1] * (total_pos / (total_pos + total_neg))
        expected_21 = arr2[0] + arr2[1] * (total_neg / (total_pos + total_neg))
        expected_22 = arr2[0] + arr2[1] * (total_pos / (total_pos + total_neg))

        # 卡方统计量
        chi2 = 0
        if expected_11 > 0:
            chi2 += (arr1[0] - expected_11) ** 2 / expected_11
        if expected_12 > 0:
            chi2 += (arr1[1] - expected_12) ** 2 / expected_12
        if expected_21 > 0:
            chi2 += (arr2[0] - expected_21) ** 2 / expected_21
        if expected_22 > 0:
            chi2 += (arr2[1] - expected_22) ** 2 / expected_22

        return chi2

    def _initial_binning(self, X, y):
        """初始等频分箱"""
        # 使用分位数进行初始分箱
        bins = pd.qcut(X, q=self.initial_bins, duplicates='drop', retbins=True)[1]

        # 计算每个箱的正负样本数
        bin_labels = pd.cut(X, bins=bins, include_lowest=True, duplicates='drop')

        # 确保bin_labels是Series类型
        if not isinstance(bin_labels, pd.Series):
            bin_labels = pd.Series(bin_labels)

        bin_stats = []
        for i, bin_label in enumerate(bin_labels.cat.categories):
            mask = bin_labels == bin_label
            neg_count = np.sum((y[mask] == 0).astype(int))
            pos_count = np.sum((y[mask] == 1).astype(int))
            bin_stats.append([neg_count, pos_count])

        return bins, bin_stats

    def _merge_bins(self, bins, bin_stats, target_bins):
        """使用卡方检验合并分箱"""
        current_bins = list(bins)
        current_stats = bin_stats.copy()

        # 持续合并直到达到目标箱数
        while len(current_stats) > target_bins:
            # 计算相邻箱的卡方值
            chi2_values = []
            for i in range(len(current_stats) - 1):
                chi2 = self._calculate_chi2(current_stats[i], current_stats[i+1])
                chi2_values.append(chi2)

            if not chi2_values:
                break

            # 找到卡方值最小的相邻箱（P值最大）
            min_idx = np.argmin(chi2_values)

            # 合并这两个箱
            merged_stats = [
                current_stats[min_idx][0] + current_stats[min_idx + 1][0],
                current_stats[min_idx][1] + current_stats[min_idx + 1][1]
            ]

            # 更新统计信息
            current_stats = (
                current_stats[:min_idx] +
                [merged_stats] +
                current_stats[min_idx + 2:]
            )

            # 更新分箱边界（删除中间的边界）
            current_bins = (
                current_bins[:min_idx + 1] +
                current_bins[min_idx + 2:]
            )

        return np.array(current_bins), current_stats

    def fit(self, X, y, feature_name=None):
        """
        拟合分箱器

        参数:
            X: 特征值（一维数组或Series）
            y: 目标变量（0/1）
            feature_name: 特征名称
        """
        if feature_name is None:
            feature_name = 'feature'

        # 初始分箱
        initial_bins, bin_stats = self._initial_binning(X, y)

        # 尝试不同的箱数，选择最优的
        best_bins = initial_bins
        best_stats = bin_stats
        best_iv = -1

        for n_bins in range(self.min_bins, min(self.max_bins + 1, len(bin_stats) + 1)):
            bins, stats = self._merge_bins(initial_bins, bin_stats, n_bins)

            # 计算IV值
            iv = self._calculate_iv(stats)

            if iv > best_iv:
                best_iv = iv
                best_bins = bins
                best_stats = stats

        self.bins[feature_name] = best_bins

        print(f"特征 {feature_name}: 最终分为 {len(best_stats)} 箱, IV = {best_iv:.4f}")

        return best_bins, best_stats

    def _calculate_iv(self, bin_stats):
        """计算信息价值(IV)"""
        total_pos = sum([s[1] for s in bin_stats])
        total_neg = sum([s[0] for s in bin_stats])

        if total_pos == 0 or total_neg == 0:
            return 0

        iv = 0
        for neg, pos in bin_stats:
            if pos == 0 or neg == 0:
                continue

            pos_rate = pos / total_pos
            neg_rate = neg / total_neg

            if pos_rate > 0 and neg_rate > 0:
                woe = np.log(neg_rate / pos_rate)
                iv += (neg_rate - pos_rate) * woe

        return iv

    def transform(self, X, feature_name=None):
        """将特征值转换为分箱标签"""
        if feature_name is None:
            feature_name = 'feature'

        bins = self.bins.get(feature_name)
        if bins is None:
            raise ValueError(f"特征 {feature_name} 未拟合")

        result = pd.cut(X, bins=bins, include_lowest=True, duplicates='drop')

        # 确保返回Series类型
        if not isinstance(result, pd.Series):
            result = pd.Series(result, index=X.index if hasattr(X, 'index') else None)

        return result


class WoEEncoder:
    """WoE编码器"""

    def __init__(self, epsilon=1e-6):
        self.woe_map = {}
        self.iv_map = {}
        self.epsilon = epsilon

    def fit(self, X_binned, y, feature_name=None):
        """
        计算WoE值

        参数:
            X_binned: 分箱后的特征
            y: 目标变量
            feature_name: 特征名称
        """
        if feature_name is None:
            feature_name = 'feature'

        # 计算每个箱的正负样本比例
        bin_stats = {}
        total_pos = np.sum(y)
        total_neg = len(y) - total_pos

        if total_pos == 0 or total_neg == 0:
            raise ValueError("目标变量必须包含正负样本")

        for bin_label in X_binned.cat.categories:
            mask = X_binned == bin_label
            pos_count = np.sum(y[mask])
            neg_count = mask.sum() - pos_count  # 总数减去正样本数

            # 计算比例（添加平滑避免除零）
            pos_rate = (pos_count + self.epsilon) / (total_pos + self.epsilon * 2)
            neg_rate = (neg_count + self.epsilon) / (total_neg + self.epsilon * 2)

            # WoE = ln(健康人比例 / 患者比例) = ln(neg_rate / pos_rate)
            woe = np.log(neg_rate / pos_rate)

            bin_stats[bin_label] = {
                'woe': woe,
                'pos_count': pos_count,
                'neg_count': neg_count,
                'pos_rate': pos_rate,
                'neg_rate': neg_rate
            }

        # 计算IV值
        iv = 0
        for stats in bin_stats.values():
            iv += (stats['neg_rate'] - stats['pos_rate']) * stats['woe']

        self.woe_map[feature_name] = bin_stats
        self.iv_map[feature_name] = iv

        print(f"特征 {feature_name} IV值: {iv:.4f}")

        return bin_stats

    def transform(self, X_binned, feature_name=None):
        """将分箱后的特征转换为WoE值"""
        if feature_name is None:
            feature_name = 'feature'

        woe_dict = self.woe_map.get(feature_name)
        if woe_dict is None:
            raise ValueError(f"特征 {feature_name} 未拟合")

        # 将分箱标签映射为WoE值
        woe_values = X_binned.map(lambda x: woe_dict.get(x, {}).get('woe', 0))

        return woe_values


class ScorecardBuilder:
    """评分卡构建器 - 100分制（按照论文方法）"""

    def __init__(self, P0=50, PDO=20, base_odds=1.0, gender=None):
        """
        参数（100分制）:
            P0: 基准分数（当odds=base_odds时的分数）
            PDO: Points to Double Odds（odds翻倍时分数增加的值）
            base_odds: 基准odds比率
            gender: 'male' 或 'female'，使用论文中的A、B参数；None则自动计算
        """
        self.P0 = P0
        self.PDO = PDO
        self.base_odds = base_odds
        self.gender = gender

        # 论文中的A、B参数（第8页）
        self.paper_params = {
            'male': {'A': 41.02, 'B': 7.64},
            'female': {'A': 48.94, 'B': 8.094}
        }

        self.A = None  # 将由P0和PDO计算，或使用论文参数
        self.B = None
        self.scorecard = None
        self.scale_min = None
        self.scale_max = None
        self.model = None
        self.binning = {}
        self.woe_encoder = {}
        self.feature_info = {}

    def calculate_score_parameters(self):
        """计算评分参数A和B（健康/患病odds，高分=低风险）"""
        # 按文档：B 为正，采用健康/患病odds
        if self.gender in self.paper_params:
            self.A = self.paper_params[self.gender]['A']
            self.B = self.paper_params[self.gender]['B']
        else:
            # P0 = A + B * ln(base_odds); P0 + PDO = A + B * ln(2*base_odds)
            self.B = self.PDO / np.log(2)
            self.A = self.P0 - self.B * np.log(self.base_odds)

        print("\n" + "=" * 50)
        print("评分卡参数（100分制，自动计算）")
        print("=" * 50)
        print(f"基准分数 P0: {self.P0}")
        print(f"PDO (Points to Double Odds): {self.PDO}")
        print(f"基准Odds: {self.base_odds}")
        print(f"参数 A: {self.A:.4f}")
        print(f"参数 B: {self.B:.4f}")
        print(f"公式: Score = A + B × ln(odds_healthy)")
        print("=" * 50)

    def build_scorecard(self, X_train, y_train, feature_names=None,
                       categorical_features=None):
        """
        构建评分卡

        参数:
            X_train: 训练数据（DataFrame或ndarray）
            y_train: 目标变量
            feature_names: 特征名称列表
            categorical_features: 分类特征列表（不需要分箱）
        """
        print("\n" + "=" * 50)
        print("构建评分卡（按照论文方法）")
        print("=" * 50)

        # 转换为DataFrame
        if not isinstance(X_train, pd.DataFrame):
            if feature_names is None:
                feature_names = [f'X{i}' for i in range(X_train.shape[1])]
            X_train = pd.DataFrame(X_train, columns=feature_names)
        else:
            feature_names = X_train.columns.tolist()

        if categorical_features is None:
            categorical_features = []

        # 步骤1: 对连续变量进行分箱
        print("\n步骤1: 特征分箱（初始20箱，卡方合并，基于IV选择最优箱数）")
        print("-" * 50)

        X_binned = pd.DataFrame(index=X_train.index)
        for col in feature_names:
            if col in categorical_features:
                X_binned[col] = X_train[col].astype('category')
                self.binning[col] = {'edges': None, 'categorical': True}
                self.feature_info[col] = {
                    'bins': None,
                    'type': 'categorical'
                }
                print(f"特征 {col}: 分类/低基数，直接类别处理")
            else:
                binner = ChiMergeBinning(initial_bins=20, min_bins=2, max_bins=10)
                bins, bin_stats = binner.fit(X_train[col], y_train, feature_name=col)
                X_binned[col] = binner.transform(X_train[col], feature_name=col)

                self.binning[col] = {'edges': bins, 'categorical': False, 'binner': binner}
                self.feature_info[col] = {
                    'bins': bins,
                    'bin_stats': bin_stats,
                    'type': 'continuous'
                }
                print(f"特征 {col}: 卡方分箱 -> {len(bin_stats)} 箱")

        # 步骤2: 计算WoE值（平滑项1e-6）
        print("\n步骤2: 计算WoE（Weight of Evidence）值")
        print("-" * 50)

        X_woe = pd.DataFrame(index=X_train.index)

        for col in feature_names:
            encoder = WoEEncoder(epsilon=1e-6)
            woe_stats = encoder.fit(X_binned[col], y_train, feature_name=col)
            X_woe[col] = encoder.transform(X_binned[col], feature_name=col)

            self.woe_encoder[col] = encoder
            self.feature_info[col]['woe_stats'] = woe_stats

        # 步骤3: 使用WoE值训练逻辑回归
        print("\n步骤3: 训练逻辑回归模型（基于WoE值）")
        print("-" * 50)

        self.model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            solver='lbfgs',
            C=1.0
        )
        self.model.fit(X_woe, y_train)

        # 步骤4: 计算评分参数
        self.calculate_score_parameters()

        # 步骤5: 生成评分卡
        print("\n步骤4: 生成评分卡")
        print("-" * 50)

        coef = self.model.coef_[0]
        intercept = self.model.intercept_[0]

        # 基础分数（不受特征影响的部分）
        base_score = self.A - self.B * intercept

        # 每个特征的评分卡
        scorecard_items = []

        for i, feature in enumerate(feature_names):
            feature_coef = coef[i]
            woe_stats = self.feature_info[feature]['woe_stats']

            # 为每个分箱计算得分
            for bin_label, stats in woe_stats.items():
                woe = stats['woe']
                score = -self.B * feature_coef * woe

                scorecard_items.append({
                    '特征': feature,
                    '分箱': str(bin_label),
                    'WoE': woe,
                    '系数': feature_coef,
                    '得分': score,
                    '正样本数': stats['pos_count'],
                    '负样本数': stats['neg_count']
                })

        self.scorecard = pd.DataFrame(scorecard_items)

        print(f"\n[OK] 评分卡已构建")
        print(f"  - 基础分数: {base_score:.2f}")
        print(f"  - 特征数量: {len(feature_names)}")
        print(f"  - 总分箱数: {len(scorecard_items)}")

        # 基于训练集的原始得分确定线性缩放区间（0-100）
        raw_train_scores = self._compute_raw_scores(X_train)
        self.scale_min = float(np.min(raw_train_scores))
        self.scale_max = float(np.max(raw_train_scores))
        if abs(self.scale_max - self.scale_min) < 1e-6:
            # 避免除零，保证至少有1分的跨度
            self.scale_max = self.scale_min + 1.0
        print(f"  - 训练集原始得分范围: {self.scale_min:.2f} ~ {self.scale_max:.2f}（线性映射到0-100）")

        return self.scorecard

    def _compute_raw_scores(self, X):
        """内部使用：计算未缩放的原始得分（按健康/患病odds）"""
        if self.model is None:
            raise ValueError("请先使用 build_scorecard 方法构建评分卡")

        # 转换为DataFrame
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_info.keys())

        # 步骤1: 分箱（复用训练边界）
        X_binned = pd.DataFrame(index=X.index)
        for col in X.columns:
            bin_info = self.binning.get(col, None)
            if bin_info is None or bin_info.get('categorical', True):
                X_binned[col] = X[col].astype('category')
            else:
                edges = bin_info['edges']
                X_binned[col] = pd.cut(X[col], bins=edges, include_lowest=True, duplicates='drop')

        # 步骤2: WoE编码
        X_woe = pd.DataFrame(index=X.index)
        for col in X.columns:
            X_woe[col] = self.woe_encoder[col].transform(X_binned[col], feature_name=col)

        # 步骤3: 预测概率
        proba_disease = self.model.predict_proba(X_woe)[:, 1]
        proba_healthy = 1 - proba_disease

        # 步骤4: 计算odds和原始分数（高分=低风险）
        odds = proba_disease / (proba_healthy + 1e-10)
        raw_scores = self.A - self.B * np.log(odds)

        return raw_scores

    def calculate_score(self, X):
        """计算样本得分，并线性缩放到0-100"""
        raw_scores = self._compute_raw_scores(X)

        # 如未在训练阶段设定缩放区间，则用当前样本的范围
        if self.scale_min is None or self.scale_max is None:
            self.scale_min = float(np.min(raw_scores))
            self.scale_max = float(np.max(raw_scores))

        # 防止除零
        if abs(self.scale_max - self.scale_min) < 1e-6:
            scaled_scores = np.full_like(raw_scores, 50.0, dtype=float)
        else:
            scaled_scores = 100 * (raw_scores - self.scale_min) / (self.scale_max - self.scale_min)

        return np.clip(scaled_scores, 0, 100)

    def create_ks_based_risk_levels(self, scores, y, n_levels=5):
        """
        基于KS曲线创建风险等级

        参数:
            scores: 分数数组
            y: 真实标签
            n_levels: 风险等级数量

        返回:
            risk_levels: 风险等级标签
            thresholds: 分界点
        """
        # 计算KS曲线
        df = pd.DataFrame({'score': scores, 'target': y})
        df = df.sort_values('score', ascending=False)

        total_pos = (df['target'] == 1).sum()
        total_neg = (df['target'] == 0).sum()

        df['cum_pos'] = (df['target'] == 1).cumsum() / total_pos
        df['cum_neg'] = (df['target'] == 0).cumsum() / total_neg
        df['ks'] = np.abs(df['cum_pos'] - df['cum_neg'])

        # 找到KS最大值对应的分数
        ks_max = df['ks'].max()
        ks_idx = df['ks'].idxmax()
        ks_score = df.loc[ks_idx, 'score']

        print(f"\nKS统计量: {ks_max:.4f} (分数={ks_score:.1f})")

        # 根据KS曲线和分数分布确定阈值
        # 使用分位数方法结合KS值
        thresholds = []
        for i in range(1, n_levels):
            percentile = 100 * i / n_levels
            threshold = np.percentile(scores, percentile)
            thresholds.append(threshold)

        # 调整阈值使KS最大点成为一个重要分界
        all_thresholds = sorted(set(thresholds + [ks_score]))

        # 确保正好有n_levels-1个阈值
        if len(all_thresholds) > n_levels - 1:
            # 选择最均匀分布的n_levels-1个阈值
            indices = np.linspace(0, len(all_thresholds)-1, n_levels-1, dtype=int)
            thresholds = [all_thresholds[i] for i in indices]
        elif len(all_thresholds) < n_levels - 1:
            # 不足时使用原始分位数
            thresholds = sorted(thresholds)[:n_levels-1]
        else:
            thresholds = all_thresholds

        # 创建风险等级标签
        risk_labels = ['低风险', '较低风险', '中风险', '较高风险', '高风险']

        # 去除重复的阈值
        unique_thresholds = []
        for t in thresholds:
            if not unique_thresholds or abs(t - unique_thresholds[-1]) > 0.01:
                unique_thresholds.append(t)

        bins = [-np.inf] + unique_thresholds + [np.inf]
        actual_n_levels = len(bins) - 1

        risk_levels = pd.cut(scores,
                            bins=bins,
                            labels=risk_labels[:actual_n_levels],
                            duplicates='drop')

        print(f"\n风险等级阈值:")
        for i, threshold in enumerate(thresholds):
            print(f"  {risk_labels[i]} / {risk_labels[i+1]}: {threshold:.1f}")

        return risk_levels, thresholds, ks_max

    def generate_scorecard_report(self):
        """生成评分卡报告"""
        if self.scorecard is None:
            raise ValueError("请先使用 build_scorecard 方法构建评分卡")

        report = {
            '评分卡参数': {
                'P0': self.P0,
                'PDO': self.PDO,
                '基准Odds': self.base_odds,
                'A': self.A,
                'B': self.B
            },
            '特征数量': len(self.feature_info),
            '评分卡详情': self.scorecard
        }

        return report

    def score_to_probability(self, score):
        """将分数转换为概率"""
        # score = A - B × ln(odds)
        # ln(odds) = (A - score) / B
        # odds = exp((A - score) / B)
        # p = odds / (1 + odds)

        log_odds = (self.A - score) / self.B
        odds = np.exp(log_odds)
        probability = odds / (1 + odds)

        return probability
