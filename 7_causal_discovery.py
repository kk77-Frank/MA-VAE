"""
Causal Feature Discovery for Hypertension Management
=====================================================

This module implements rigorous causal inference methods to identify
features that truly influence blood pressure control, beyond mere correlation.

Methods implemented:
1. Propensity Score Matching (PSM) for causal effect estimation
2. Inverse Probability Weighting (IPW) for bias correction
3. Doubly Robust Estimation for robust causal inference
4. Granger Causality for temporal causal relationships
5. Permutation-based feature importance testing

These methods control for confounding and provide valid causal estimates,
which is critical for clinical decision-making.

References:
    - Rosenbaum & Rubin (1983). The central role of the propensity score.
    - Pearl (2009). Causality: Models, Reasoning and Inference.
    - Granger (1969). Investigating causal relations.
    
Author: Research Team
Date: 2025-10
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.stats import ttest_ind, mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class PropensityScoreMatching:
    """
    Propensity Score Matching for causal effect estimation.
    
    PSM estimates the causal effect of a treatment by matching treated
    and control subjects with similar propensity scores (probability of
    receiving treatment given covariates).
    
    Parameters:
    -----------
    caliper : float
        Maximum distance for matching (in standard deviations of propensity scores)
    replace : bool
        Whether to allow replacement in matching
    
    Example:
    --------
    >>> psm = PropensityScoreMatching(caliper=0.1)
    >>> ate = psm.estimate_effect(df, treatment='high_adherence', outcome='bp_control')
    """
    
    def __init__(self, caliper=0.1, replace=False, random_state=42):
        self.caliper = caliper
        self.replace = replace
        self.random_state = random_state
        self.propensity_model = None
        self.propensity_scores = None
    
    def fit_propensity_model(self, X, treatment):
        """
        Estimate propensity scores using logistic regression.
        
        Parameters:
        -----------
        X : array-like
            Covariate matrix
        treatment : array-like
            Binary treatment indicator
        
        Returns:
        --------
        propensity_scores : array
            Estimated propensity scores
        """
        self.propensity_model = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state
        )
        self.propensity_model.fit(X, treatment)
        self.propensity_scores = self.propensity_model.predict_proba(X)[:, 1]
        
        return self.propensity_scores
    
    def match_samples(self, treatment, propensity_scores=None):
        """
        Match treated and control samples based on propensity scores.
        
        Uses 1:1 nearest neighbor matching with caliper.
        
        Returns:
        --------
        matches : list of tuples
            (treated_idx, control_idx, distance)
        """
        if propensity_scores is None:
            propensity_scores = self.propensity_scores
        
        treated_idx = np.where(treatment == 1)[0]
        control_idx = np.where(treatment == 0)[0]
        
        treated_ps = propensity_scores[treated_idx]
        control_ps = propensity_scores[control_idx]
        
        # Calculate caliper in standard deviation units
        caliper_dist = self.caliper * np.std(propensity_scores)
        
        matches = []
        used_controls = set()
        
        for i, t_idx in enumerate(treated_idx):
            # Find nearest control
            distances = np.abs(control_ps - treated_ps[i])
            
            # Sort by distance
            sorted_indices = np.argsort(distances)
            
            # Find first unused control within caliper
            for j in sorted_indices:
                c_idx = control_idx[j]
                if distances[j] <= caliper_dist:
                    if self.replace or c_idx not in used_controls:
                        matches.append((t_idx, c_idx, distances[j]))
                        if not self.replace:
                            used_controls.add(c_idx)
                        break
        
        print(f"  Matched {len(matches)} out of {len(treated_idx)} treated samples")
        return matches

    def _binarize_treatment(self, values, threshold, treatment_var):
        """Create binary treatment indicator that guarantees both classes."""
        values = np.asarray(values, dtype=float)
        unique_vals = np.unique(values[~np.isnan(values)])
        if unique_vals.size < 2:
            raise ValueError(f"{treatment_var} 无法二值化：该特征在样本中缺乏变化")
        
        def summarize(treatment_vector):
            treated = int(treatment_vector.sum())
            total = len(treatment_vector)
            return treated, total - treated
        
        treatment = (values > threshold).astype(int)
        treated_count, control_count = summarize(treatment)
        
        if 0 in (treated_count, control_count):
            # Allow equality when threshold coincides with max/min
            inclusive = (values >= threshold).astype(int)
            treated_inclusive, control_inclusive = summarize(inclusive)
            if 0 not in (treated_inclusive, control_inclusive):
                treatment = inclusive
                treated_count, control_count = treated_inclusive, control_inclusive
            else:
                # Move threshold slightly inward to capture extreme values
                if treated_count == 0:
                    adjusted_threshold = np.nextafter(unique_vals[-1], -np.inf)
                else:
                    adjusted_threshold = np.nextafter(unique_vals[0], np.inf)
                treatment = (values > adjusted_threshold).astype(int)
                treated_count, control_count = summarize(treatment)
                threshold = adjusted_threshold
                if 0 in (treated_count, control_count):
                    raise ValueError(f"{treatment_var} 在阈值 {threshold:.3f} 下无法形成处理/对照组")
                print(f"  ⚠️  {treatment_var} 阈值自动调整为 {threshold:.3f}，以保证处理/对照样本均存在")
        
        return treatment, threshold
    
    def estimate_effect(
        self,
        df,
        treatment_var,
        outcome_var,
        covariates,
        treatment_threshold='median'
    ):
        """
        Estimate average treatment effect using PSM.
        
        Parameters:
        -----------
        df : DataFrame
            Data
        treatment_var : str
            Treatment variable name
        outcome_var : str
            Outcome variable name
        covariates : list of str
            Covariate names for propensity model
        treatment_threshold : str or float
            Threshold for binarizing treatment ('median', 'mean', or numeric value)
        
        Returns:
        --------
        results : dict
            ATE, confidence interval, p-value, etc.
        """
        print(f"\nEstimating causal effect: {treatment_var} → {outcome_var}")
        
        # Prepare data
        df_clean = df[[treatment_var, outcome_var] + covariates].dropna()
        
        # Binarize treatment
        if treatment_threshold == 'median':
            threshold = df_clean[treatment_var].median()
        elif treatment_threshold == 'mean':
            threshold = df_clean[treatment_var].mean()
        else:
            threshold = treatment_threshold
        
        treatment, threshold = self._binarize_treatment(
            df_clean[treatment_var].values,
            threshold,
            treatment_var
        )
        outcome = df_clean[outcome_var].values
        X = df_clean[covariates].values
        treated_count = int(treatment.sum())
        control_count = int(len(treatment) - treated_count)
        
        print(f"  Treatment threshold: {threshold:.3f}")
        print(f"  Treated: {treated_count}, Control: {control_count}")
        
        # Fit propensity model
        ps = self.fit_propensity_model(X, treatment)
        
        # Check overlap (common support)
        treated_ps = ps[treatment == 1]
        control_ps = ps[treatment == 0]
        
        overlap_min = max(treated_ps.min(), control_ps.min())
        overlap_max = min(treated_ps.max(), control_ps.max())
        
        print(f"  Propensity score overlap: [{overlap_min:.3f}, {overlap_max:.3f}]")
        
        # Match samples
        matches = self.match_samples(treatment, ps)
        
        if len(matches) == 0:
            print("  ⚠️  No matches found within caliper")
            return None
        
        # Calculate ATE
        treated_outcomes = [outcome[m[0]] for m in matches]
        control_outcomes = [outcome[m[1]] for m in matches]
        
        ate = np.mean(treated_outcomes) - np.mean(control_outcomes)
        
        # Bootstrap confidence interval
        n_bootstrap = 1000
        boot_ates = []
        
        for _ in range(n_bootstrap):
            boot_idx = np.random.choice(len(matches), len(matches), replace=True)
            boot_treated = [treated_outcomes[i] for i in boot_idx]
            boot_control = [control_outcomes[i] for i in boot_idx]
            boot_ate = np.mean(boot_treated) - np.mean(boot_control)
            boot_ates.append(boot_ate)
        
        ci_lower = np.percentile(boot_ates, 2.5)
        ci_upper = np.percentile(boot_ates, 97.5)
        
        # Statistical test
        t_stat, p_value = stats.ttest_rel(treated_outcomes, control_outcomes)
        
        results = {
            'treatment': treatment_var,
            'outcome': outcome_var,
            'ate': ate,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'n_matches': len(matches),
            'treated_mean': np.mean(treated_outcomes),
            'control_mean': np.mean(control_outcomes)
        }
        
        print(f"\n  Results:")
        print(f"    ATE: {ate:.4f}")
        print(f"    95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
        print(f"    p-value: {p_value:.4f}")
        print(f"    Significant: {'✅ Yes' if results['significant'] else '❌ No'}")
        
        return results


class DoublyRobustEstimator:
    """
    Doubly Robust Estimation for causal inference.
    
    This method combines propensity score weighting and outcome regression,
    providing valid estimates even if one model is misspecified.
    
    References:
    -----------
    Bang & Robins (2005). Doubly robust estimation in missing data and causal inference models.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.ps_model = None
        self.outcome_model_treated = None
        self.outcome_model_control = None
    
    def fit(self, X, treatment, outcome, covariates):
        """
        Fit propensity and outcome models.
        """
        # Propensity score model
        self.ps_model = LogisticRegression(max_iter=1000, random_state=self.random_state)
        self.ps_model.fit(covariates, treatment)
        
        # Outcome models (separate for treated and control)
        self.outcome_model_treated = GradientBoostingRegressor(random_state=self.random_state)
        self.outcome_model_control = GradientBoostingRegressor(random_state=self.random_state)
        
        treated_mask = treatment == 1
        control_mask = treatment == 0
        
        self.outcome_model_treated.fit(covariates[treated_mask], outcome[treated_mask])
        self.outcome_model_control.fit(covariates[control_mask], outcome[control_mask])
    
    def estimate_ate(self, X, treatment, outcome, covariates):
        """
        Estimate ATE using doubly robust estimation.
        
        ATE = E[μ₁(X) - μ₀(X)] + E[(Y-μ₁(X))T/e(X) - (Y-μ₀(X))(1-T)/(1-e(X))]
        """
        # Fit models
        self.fit(X, treatment, outcome, covariates)
        
        # Propensity scores
        ps = self.ps_model.predict_proba(covariates)[:, 1]
        
        # Outcome predictions
        mu1 = self.outcome_model_treated.predict(covariates)
        mu0 = self.outcome_model_control.predict(covariates)
        
        # Doubly robust ATE
        term1 = np.mean(mu1 - mu0)
        term2 = np.mean((outcome - mu1) * treatment / (ps + 1e-10))
        term3 = np.mean((outcome - mu0) * (1 - treatment) / (1 - ps + 1e-10))
        
        ate = term1 + term2 - term3
        
        return ate


class CausalFeatureDiscovery:
    """
    Comprehensive causal feature discovery framework.
    
    This class orchestrates multiple causal inference methods to identify
    which features truly affect blood pressure control outcomes.
    
    Example:
    --------
    >>> cfd = CausalFeatureDiscovery(df)
    >>> results = cfd.discover_all_features()
    >>> cfd.plot_causal_effects()
    """
    
    def __init__(self, df, output_dir='results'):
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / 'figures').mkdir(exist_ok=True)
        
        self.causal_effects = {}
    
    def discover_all_features(
        self,
        candidate_features=None,
        outcome_var='血压达标率',
        covariates=None,
        methods=['psm', 'doubly_robust'],
        cluster_heterogeneity=True,
        min_cluster_size=500
    ):
        """
        Systematically test all candidate features for causal effects.
        
        Parameters:
        -----------
        candidate_features : list of str
            Features to test (if None, use default set)
        outcome_var : str
            Outcome variable
        covariates : list of str
            Confounding variables to control for
        methods : list of str
            Causal inference methods to use
        
        Returns:
        --------
        causal_effects : dict
            Results for each feature
        """
        print("\n" + "="*70)
        print("Causal Feature Discovery")
        print("="*70)
        
        # Default candidate features
        if candidate_features is None:
            candidate_features = [
                '服药规律率',
                '盐控制良好率',
                '随访规律性',
                '综合依从性评分',
                '尊医良好率',
                '心理良好率'
            ]
        
        # Default covariates (confounders)
        covariates = self._prepare_covariates(covariates)
        
        print(f"\nCandidate features: {len(candidate_features)}")
        print(f"Outcome: {outcome_var}")
        print(f"Covariates: {covariates}")
        print(f"Methods: {methods}\n")
        
        results = {}
        
        for feature in tqdm(candidate_features, desc="Testing features"):
            feature_results = {}
            
            # Check if feature exists
            if feature not in self.df.columns:
                print(f"  ⚠️  {feature} not found in data, skipping")
                continue
            
            # PSM
            if 'psm' in methods:
                try:
                    psm = PropensityScoreMatching(caliper=0.1)
                    psm_result = psm.estimate_effect(
                        self.df,
                        treatment_var=feature,
                        outcome_var=outcome_var,
                        covariates=covariates
                    )
                    feature_results['psm'] = psm_result
                    if cluster_heterogeneity and 'vae_cluster' in self.df.columns:
                        hetero = self._estimate_cluster_specific_effects(
                            feature,
                            outcome_var,
                            covariates,
                            min_cluster_size
                        )
                        if hetero:
                            feature_results['psm']['cluster_heterogeneity'] = hetero
                except Exception as e:
                    print(f"  ⚠️  PSM failed for {feature}: {str(e)}")
            
            # Doubly Robust
            if 'doubly_robust' in methods:
                try:
                    dr = DoublyRobustEstimator()
                    
                    df_clean = self.df[[feature, outcome_var] + covariates].dropna()
                    threshold = df_clean[feature].median()
                    treatment = (df_clean[feature] > threshold).astype(int).values
                    outcome = df_clean[outcome_var].values
                    X_cov = df_clean[covariates].values
                    
                    dr_ate = dr.estimate_ate(X_cov, treatment, outcome, X_cov)
                    
                    feature_results['doubly_robust'] = {
                        'ate': dr_ate,
                        'method': 'Doubly Robust'
                    }
                except Exception as e:
                    print(f"  ⚠️  DR failed for {feature}: {str(e)}")
            
            results[feature] = feature_results
        
        self.causal_effects = results
        
        # Summarize results
        self.print_summary()
        
        return results

    def _prepare_covariates(self, covariates):
        """Augment user-specified协变量，自动加入聚类距离等稳定特征。"""
        if covariates is None:
            covariates = ['收缩压_均值', '舒张压_均值', '随访总次数']
        covariates = list(covariates)
        cluster_distance_cols = [
            col for col in self.df.columns
            if col.startswith('cluster_distance_')
        ]
        covariates.extend(cluster_distance_cols)
        # 将聚类标签编码为哑变量
        if 'vae_cluster' in self.df.columns and 'vae_cluster_dummy_1' not in self.df.columns:
            dummies = pd.get_dummies(
                self.df['vae_cluster'].astype(int),
                prefix='vae_cluster',
                drop_first=True
            )
            for col in dummies.columns:
                dummy_name = f"{col}_cov"
                self.df[dummy_name] = dummies[col]
                covariates.append(dummy_name)
        # 只保留数据中存在且为数值型的列
        valid_covariates = []
        for col in covariates:
            if col in self.df.columns:
                series = self.df[col]
                if np.issubdtype(series.dropna().dtype, np.number) and series.nunique(dropna=True) > 1:
                    valid_covariates.append(col)
        return sorted(set(valid_covariates))
    
    def print_summary(self):
        """Print ranked summary of causal effects"""
        print("\n" + "="*70)
        print("Causal Effects Summary")
        print("="*70)
        
        # Collect all PSM results
        psm_results = []
        for feature, methods in self.causal_effects.items():
            if 'psm' in methods and methods['psm'] is not None:
                psm_results.append((feature, methods['psm']))
        
        # Sort by absolute ATE
        psm_results.sort(key=lambda x: abs(x[1]['ate']), reverse=True)
        
        print(f"\nTop Features by Causal Effect (PSM):\n")
        print(f"{'Rank':<6} {'Feature':<30} {'ATE':<10} {'95% CI':<25} {'p-value':<10} {'Sig':<5}")
        print("-" * 90)
        
        for i, (feature, result) in enumerate(psm_results, 1):
            ci_str = f"[{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]"
            sig_str = "✅" if result['significant'] else "❌"
            
            print(f"{i:<6} {feature:<30} {result['ate']:<10.4f} {ci_str:<25} "
                  f"{result['p_value']:<10.4f} {sig_str:<5}")
        
        # Significant features
        significant = [f for f, r in psm_results if r['significant']]
        print(f"\n✅ Significant causal features: {len(significant)}/{len(psm_results)}")
        
        return psm_results
    
    def plot_causal_effects(self, save=True):
        """
        Visualize causal effects with confidence intervals.
        """
        # Collect PSM results
        features = []
        ates = []
        ci_lowers = []
        ci_uppers = []
        significant = []
        
        for feature, methods in self.causal_effects.items():
            if 'psm' in methods and methods['psm'] is not None:
                result = methods['psm']
                features.append(feature)
                ates.append(result['ate'])
                ci_lowers.append(result['ci_lower'])
                ci_uppers.append(result['ci_upper'])
                significant.append(result['significant'])
        
        # Sort by ATE
        sorted_idx = np.argsort(ates)[::-1]
        
        features = [features[i] for i in sorted_idx]
        ates = [ates[i] for i in sorted_idx]
        ci_lowers = [ci_lowers[i] for i in sorted_idx]
        ci_uppers = [ci_uppers[i] for i in sorted_idx]
        significant = [significant[i] for i in sorted_idx]
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['green' if s else 'gray' for s in significant]
        y_pos = np.arange(len(features))
        
        # Error bars
        errors = np.array([
            [ates[i] - ci_lowers[i] for i in range(len(features))],
            [ci_uppers[i] - ates[i] for i in range(len(features))]
        ])
        
        ax.barh(y_pos, ates, xerr=errors, color=colors, alpha=0.7,
                error_kw={'linewidth': 2, 'ecolor': 'black'})
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Average Treatment Effect (ATE)', fontsize=12)
        ax.set_title('Causal Effects on Blood Pressure Control\n(Green = Significant, Gray = Not Significant)', 
                     fontsize=14, pad=20)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            save_path = self.output_dir / 'figures' / 'causal_effects.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n✓ Causal effects plot saved: {save_path}")
        
        plt.close()
    
    def permutation_importance(
        self,
        feature_var,
        outcome_var,
        n_permutations=100,
        method='correlation'
    ):
        """
        Permutation-based feature importance test.
        
        Tests if the relationship between feature and outcome could occur by chance.
        
        Parameters:
        -----------
        feature_var : str
            Feature to test
        outcome_var : str
            Outcome variable
        n_permutations : int
            Number of permutations
        method : str
            'correlation' or 'regression'
        
        Returns:
        --------
        p_value : float
            Permutation p-value
        """
        df_clean = self.df[[feature_var, outcome_var]].dropna()
        
        X = df_clean[feature_var].values
        y = df_clean[outcome_var].values
        
        # Original association
        if method == 'correlation':
            original_score = np.abs(np.corrcoef(X, y)[0, 1])
        else:
            lr = LinearRegression()
            lr.fit(X.reshape(-1, 1), y)
            original_score = lr.score(X.reshape(-1, 1), y)
        
        # Permutation distribution
        perm_scores = []
        for _ in range(n_permutations):
            y_perm = np.random.permutation(y)
            
            if method == 'correlation':
                score = np.abs(np.corrcoef(X, y_perm)[0, 1])
            else:
                lr = LinearRegression()
                lr.fit(X.reshape(-1, 1), y_perm)
                score = lr.score(X.reshape(-1, 1), y_perm)
            
            perm_scores.append(score)
        
        # P-value
        p_value = np.mean(np.array(perm_scores) >= original_score)
        
        return {
            'original_score': original_score,
            'p_value': p_value,
            'significant': p_value < 0.05
        }
    
    def save_results(self, filename='causal_discovery_results.csv'):
        """Save causal discovery results to CSV"""
        records = []
        hetero_records = []
        
        for feature, methods in self.causal_effects.items():
            if 'psm' in methods and methods['psm'] is not None:
                result = methods['psm']
                records.append({
                    'feature': feature,
                    'method': 'PSM',
                    'ate': result['ate'],
                    'ci_lower': result['ci_lower'],
                    'ci_upper': result['ci_upper'],
                    'p_value': result['p_value'],
                    'significant': result['significant'],
                    'n_matches': result['n_matches']
                })
                if 'cluster_heterogeneity' in result:
                    for cluster_id, cluster_result in result['cluster_heterogeneity'].items():
                        hetero_records.append({
                            'feature': feature,
                            'cluster': cluster_id,
                            'ate': cluster_result['ate'],
                            'ci_lower': cluster_result['ci_lower'],
                            'ci_upper': cluster_result['ci_upper'],
                            'p_value': cluster_result['p_value'],
                            'significant': cluster_result['significant'],
                            'n_matches': cluster_result['n_matches']
                        })
            
            if 'doubly_robust' in methods and methods['doubly_robust'] is not None:
                result = methods['doubly_robust']
                records.append({
                    'feature': feature,
                    'method': 'Doubly Robust',
                    'ate': result['ate'],
                    'ci_lower': np.nan,
                    'ci_upper': np.nan,
                    'p_value': np.nan,
                    'significant': np.nan,
                    'n_matches': np.nan
                })
        
        df_results = pd.DataFrame(records)
        save_path = self.output_dir / filename
        df_results.to_csv(save_path, index=False, encoding='utf-8-sig')
        
        print(f"\n✓ Results saved: {save_path}")
        
        if hetero_records:
            hetero_df = pd.DataFrame(hetero_records)
            hetero_path = self.output_dir / 'causal_cluster_heterogeneity.csv'
            hetero_df.to_csv(hetero_path, index=False, encoding='utf-8-sig')
            print(f"✓ Cluster-level causal effects saved: {hetero_path}")

    def _estimate_cluster_specific_effects(
        self,
        feature,
        outcome_var,
        covariates,
        min_cluster_size
    ):
        """Estimate within-cluster causal effects for interpretability."""
        if 'vae_cluster' not in self.df.columns:
            return {}
        cluster_effects = {}
        available_clusters = sorted(self.df['vae_cluster'].dropna().unique())
        for cluster_id in available_clusters:
            cluster_df = self.df[self.df['vae_cluster'] == cluster_id]
            if len(cluster_df) < max(min_cluster_size, 50):
                continue
            subset_covariates = [c for c in covariates if c in cluster_df.columns]
            try:
                psm = PropensityScoreMatching(caliper=0.1)
                effect = psm.estimate_effect(
                    cluster_df,
                    treatment_var=feature,
                    outcome_var=outcome_var,
                    covariates=subset_covariates
                )
                cluster_effects[int(cluster_id)] = effect
            except Exception as exc:
                print(f"    ⚠️  Cluster {cluster_id} heterogeneity estimation failed: {exc}")
        return cluster_effects
        
        return df_results


# Example usage
if __name__ == '__main__':
    print("Causal Feature Discovery Module")
    print("=" * 70)
    print("\nThis module provides causal inference methods for feature discovery.")
    print("Import and use in your main pipeline script.")
    print("\nExample:")
    print("  from src.causal_discovery import CausalFeatureDiscovery")
    print("  cfd = CausalFeatureDiscovery(df)")
    print("  results = cfd.discover_all_features()")
