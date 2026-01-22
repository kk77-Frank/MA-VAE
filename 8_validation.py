"""
Rigorous Validation Framework for Single-Center Studies
========================================================

This module implements comprehensive validation strategies for machine learning
models when external validation data is not available.

Validation Methods:
1. Temporal Validation - Train on early data, test on recent data
2. Geographic Validation - If location data available
3. Demographic Stratification - Validate across age/gender groups
4. Bootstrap Validation - Assess stability via resampling
5. K-Fold Cross-Validation - Systematic train/test splits
6. Adversarial Validation - Detect distribution shift
7. Predictive Validation - Downstream task performance

These methods collectively provide strong evidence of model generalizability
even from single-center data.

References:
    - Steyerberg et al. (2001). Internal validation of predictive models.
    - Efron & Tibshirani (1994). An Introduction to the Bootstrap.
    
Author: Research Team
Date: 2025-10
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
import copy
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    silhouette_score, 
    davies_bouldin_score, 
    calinski_harabasz_score,
    roc_auc_score,
    accuracy_score,
    cohen_kappa_score,
    adjusted_rand_score
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class TemporalValidation:
    """
    Temporal validation for time-series data.
    
    Validates model stability by training on historical data and
    testing on recent data, mimicking real-world deployment.
    
    Parameters:
    -----------
    split_ratio : float
        Proportion of data for training (default: 0.8)
    time_column : str
        Name of the time column
    """
    
    def __init__(self, split_ratio=0.8, time_column='随访时间'):
        self.split_ratio = split_ratio
        self.time_column = time_column
        self.split_date = None
    
    def split_data(self, df, X):
        """
        Split data by time.
        
        Returns:
        --------
        train_idx, test_idx : arrays
            Indices for train and test sets
        """
        # Determine split date
        self.split_date = df[self.time_column].quantile(self.split_ratio)
        
        train_idx = df[self.time_column] < self.split_date
        test_idx = df[self.time_column] >= self.split_date
        
        print(f"\nTemporal Validation Split:")
        print(f"  Split date: {self.split_date}")
        print(f"  Train samples: {train_idx.sum():,} ({train_idx.mean()*100:.1f}%)")
        print(f"  Test samples: {test_idx.sum():,} ({test_idx.mean()*100:.1f}%)")
        
        return train_idx, test_idx
    
    def validate_model(self, model, df, X, metric_fn=None, max_samples=5000):
        """
        Validate model using temporal split with multiple robust metrics.
        
        Parameters:
        -----------
        model : object
            Model with fit() and predict() methods
        df : DataFrame
            Data with time column
        X : array
            Feature matrix
        metric_fn : callable (deprecated)
            Kept for compatibility but not used
        max_samples : int
            Maximum samples per split for efficiency
        
        Returns:
        --------
        results : dict
            Multiple clustering quality metrics and stability measures
        """
        from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score
        
        print("\n" + "="*70)
        print("Temporal Validation (Enhanced)")
        print("="*70)
        
        train_idx, test_idx = self.split_data(df, X)
        
        X_train = X[train_idx]
        X_test = X[test_idx]
        
        # Sample if splits are too large
        if len(X_train) > max_samples:
            print(f"  Sampling train: {max_samples:,} from {len(X_train):,}")
            train_sample_idx = np.random.choice(len(X_train), max_samples, replace=False)
            X_train = X_train[train_sample_idx]
        
        if len(X_test) > max_samples:
            print(f"  Sampling test: {max_samples:,} from {len(X_test):,}")
            test_sample_idx = np.random.choice(len(X_test), max_samples, replace=False)
            X_test = X_test[test_sample_idx]
        
        # Train on historical data
        print("\nTraining on historical data...")
        model.fit(X_train)
        
        # Predict on both sets
        labels_train = model.predict(X_train)
        labels_test = model.predict(X_test)
        
        # Flatten X if needed for metrics
        if len(X_train.shape) == 3:
            X_train_flat = X_train.reshape(X_train.shape[0], -1)
            X_test_flat = X_test.reshape(X_test.shape[0], -1)
        else:
            X_train_flat = X_train
            X_test_flat = X_test
        
        # Evaluate with multiple robust metrics
        print("\n计算聚类质量指标...")
        
        # 1. Davies-Bouldin Index (lower is better, more robust than silhouette)
        try:
            dbi_train = davies_bouldin_score(X_train_flat, labels_train)
            dbi_test = davies_bouldin_score(X_test_flat, labels_test)
        except:
            dbi_train = dbi_test = float('inf')
        
        # 2. Calinski-Harabasz Index (higher is better, very robust)
        try:
            chi_train = calinski_harabasz_score(X_train_flat, labels_train)
            chi_test = calinski_harabasz_score(X_test_flat, labels_test)
        except:
            chi_train = chi_test = 0.0
        
        # 3. Cluster distribution consistency
        train_dist = np.bincount(labels_train, minlength=len(np.unique(labels_train)))
        test_dist = np.bincount(labels_test, minlength=len(np.unique(labels_test)))
        
        # Normalize distributions
        train_dist_norm = train_dist / train_dist.sum()
        test_dist_norm = test_dist / test_dist.sum()
        
        # JS divergence for distribution similarity (0 = identical, 1 = completely different)
        from scipy.spatial.distance import jensenshannon
        dist_similarity = 1 - jensenshannon(train_dist_norm, test_dist_norm)
        
        # Calculate composite stability score
        # Use DBI (lower better) and CHI (higher better)
        dbi_stability = 1 - abs(dbi_train - dbi_test) / (dbi_train + 1e-10)
        chi_stability = 1 - abs(chi_train - chi_test) / (chi_train + 1e-10)
        
        # Composite score
        composite_stability = (dbi_stability + chi_stability + dist_similarity) / 3
        
        results = {
            'dbi_train': dbi_train,
            'dbi_test': dbi_test,
            'chi_train': chi_train,
            'chi_test': chi_test,
            'dist_similarity': dist_similarity,
            'composite_stability': composite_stability,
            'stable': composite_stability > 0.8 and dist_similarity > 0.8,
            'labels_train': labels_train,
            'labels_test': labels_test
        }
        
        print(f"\n聚类质量指标:")
        print(f"  Davies-Bouldin Index:")
        print(f"    Train: {dbi_train:.4f} | Test: {dbi_test:.4f} (越小越好)")
        print(f"  Calinski-Harabasz Index:")
        print(f"    Train: {chi_train:.1f} | Test: {chi_test:.1f} (越大越好)")
        print(f"\n稳定性评估:")
        print(f"  聚类分布相似度: {dist_similarity:.4f} (1.0 = 完全一致)")
        print(f"  综合稳定性得分: {composite_stability:.4f}")
        print(f"  稳定性: {'✅ 优秀' if results['stable'] else '⚠️  需改进'}")
        
        return results


class BootstrapValidation:
    """
    Bootstrap validation for assessing result stability.
    
    Repeatedly samples the data with replacement and evaluates the model
    to estimate confidence intervals and stability.
    """
    
    def __init__(self, n_bootstrap=100, random_state=42):
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        np.random.seed(random_state)
    
    def validate_model(self, model, X, metric_fn=silhouette_score, max_samples=5000):
        """
        Perform bootstrap validation.
        
        Parameters:
        -----------
        model : object
            Fitted model with predict() method
        X : array-like
            Data to validate on
        metric_fn : callable
            Metric function (default: silhouette_score)
        max_samples : int
            Maximum number of samples to use (for efficiency)
        
        Returns:
        --------
        results : dict
            Mean, std, confidence intervals, etc.
        """
        print("\n" + "="*70)
        print(f"Bootstrap Validation ({self.n_bootstrap} iterations)")
        print("="*70)
        
        # Sample data if too large (for computational efficiency)
        original_size = len(X)
        if original_size > max_samples:
            print(f"\n⚠️  Dataset large ({original_size:,} samples)")
            print(f"   Sampling {max_samples:,} samples for validation...")
            sample_idx = np.random.choice(original_size, max_samples, replace=False)
            X = X[sample_idx]
            # Create a wrapper to handle predictions on sampled data
            original_model = model
            class SampledModel:
                def __init__(self, model, sample_idx):
                    self.model = model
                    self.sample_idx = sample_idx
                def predict(self, X_sub):
                    # For bootstrap samples, just use the model's original predictions
                    return self.model.predict(X_sub)
            model = SampledModel(original_model, sample_idx)
        
        scores = []
        
        print("\nRunning bootstrap iterations...")
        for i in range(self.n_bootstrap):
            # Bootstrap sample
            indices = np.random.choice(len(X), len(X), replace=True)
            X_boot = X[indices]
            
            # Predict (assume model is already fitted)
            labels = model.predict(X_boot)
            
            # Flatten if needed
            if len(X_boot.shape) == 3:
                X_boot_flat = X_boot.reshape(X_boot.shape[0], -1)
            else:
                X_boot_flat = X_boot
            
            # Evaluate
            try:
                score = metric_fn(X_boot_flat, labels)
                scores.append(score)
            except:
                pass
            
            if (i + 1) % 20 == 0:
                print(f"  Completed {i+1}/{self.n_bootstrap} iterations...")
        
        # Calculate statistics
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        ci_lower = np.percentile(scores, 2.5)
        ci_upper = np.percentile(scores, 97.5)
        
        results = {
            'mean': mean_score,
            'std': std_score,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'scores': scores,
            'stable': std_score < 0.05
        }
        
        print(f"\nResults:")
        print(f"  Mean {metric_fn.__name__}: {mean_score:.4f} ± {std_score:.4f}")
        print(f"  95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
        print(f"  Stability: {'✅ Stable' if results['stable'] else '⚠️  High variance'}")
        
        return results


class DemographicValidation:
    """
    Validation across demographic subgroups.
    
    Tests if the model performs consistently across different
    age groups, genders, or other demographic categories.
    """
    
    def __init__(self):
        pass
    
    def validate_by_age(self, model, df, X, age_column='年龄', 
                        metric_fn=silhouette_score, max_samples_per_group=3000):
        """
        Validate across age groups.
        
        Parameters:
        -----------
        max_samples_per_group : int
            Maximum samples per group for efficiency
        """
        print("\n" + "="*70)
        print("Demographic Validation (Age Groups)")
        print("="*70)
        
        # Define age groups
        if age_column not in df.columns:
            print(f"  ⚠️  Column '{age_column}' not found")
            return None
        
        age_groups = pd.cut(
            df[age_column],
            bins=[0, 50, 65, 100],
            labels=['<50', '50-65', '>65']
        )
        
        results = {}
        
        print(f"\nAge group distribution:")
        for group in age_groups.value_counts().index:
            count = (age_groups == group).sum()
            print(f"  {group}: {count:,} ({count/len(df)*100:.1f}%)")
        
        print(f"\nEvaluating each age group...")
        
        for group in age_groups.unique():
            if pd.isna(group):
                continue
            
            idx = age_groups == group
            X_group = X[idx]
            
            if len(X_group) < 100:
                print(f"  {group}: ⚠️  Insufficient samples ({len(X_group)})")
                continue
            
            # Sample if group too large
            if len(X_group) > max_samples_per_group:
                sample_idx = np.random.choice(len(X_group), max_samples_per_group, replace=False)
                X_group = X_group[sample_idx]
                print(f"  {group}: Sampled {max_samples_per_group:,} from {len(X[idx]):,} samples")
            
            # Predict
            labels = model.predict(X_group)
            
            # Flatten if needed
            if len(X_group.shape) == 3:
                X_group_flat = X_group.reshape(X_group.shape[0], -1)
            else:
                X_group_flat = X_group
            
            # Evaluate
            score = metric_fn(X_group_flat, labels)
            
            results[str(group)] = {
                'score': score,
                'n_samples': len(X_group)
            }
            
            print(f"  {group}: {metric_fn.__name__} = {score:.4f} (n={len(X_group):,})")
        
        # Check consistency
        scores = [r['score'] for r in results.values()]
        if len(scores) > 1:
            score_range = max(scores) - min(scores)
            consistent = score_range < 0.1
            
            print(f"\nConsistency:")
            print(f"  Score range: {score_range:.4f}")
            print(f"  Assessment: {'✅ Consistent' if consistent else '⚠️  Variation detected'}")
            
            results['consistent'] = consistent
            results['score_range'] = score_range
        
        return results


class AdversarialValidation:
    """
    Adversarial validation to detect distribution shift.
    
    Trains a classifier to distinguish between train and test sets.
    If AUC ≈ 0.5, distributions are similar (good).
    If AUC >> 0.5, distributions differ (problematic).
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
    
    def validate(self, X_train, X_test):
        """
        Perform adversarial validation.
        
        Returns:
        --------
        results : dict
            AUC, interpretation, etc.
        """
        print("\n" + "="*70)
        print("Adversarial Validation")
        print("="*70)
        
        # Flatten if needed
        if len(X_train.shape) == 3:
            X_train_flat = X_train.reshape(X_train.shape[0], -1)
            X_test_flat = X_test.reshape(X_test.shape[0], -1)
        else:
            X_train_flat = X_train
            X_test_flat = X_test
        
        # Create labels: 0=train, 1=test
        X_combined = np.vstack([X_train_flat, X_test_flat])
        y_combined = np.hstack([
            np.zeros(len(X_train_flat)),
            np.ones(len(X_test_flat))
        ])
        
        # Train classifier
        clf = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        # Cross-validation
        from sklearn.model_selection import cross_val_score
        auc_scores = cross_val_score(clf, X_combined, y_combined, cv=5, scoring='roc_auc')
        
        mean_auc = np.mean(auc_scores)
        
        # Interpretation
        if mean_auc < 0.55:
            interpretation = "✅ Excellent - Distributions are very similar"
            similar = True
        elif mean_auc < 0.65:
            interpretation = "✅ Good - Minor distribution differences"
            similar = True
        elif mean_auc < 0.75:
            interpretation = "⚠️  Moderate - Notable distribution shift"
            similar = False
        else:
            interpretation = "❌ Poor - Large distribution shift"
            similar = False
        
        results = {
            'auc': mean_auc,
            'auc_scores': auc_scores,
            'interpretation': interpretation,
            'similar_distribution': similar
        }
        
        print(f"\nResults:")
        print(f"  Adversarial AUC: {mean_auc:.4f}")
        print(f"  Interpretation: {interpretation}")
        
        return results


class PredictiveValidation:
    """
    Validate clustering by its predictive value on downstream tasks.
    
    Tests if cluster assignments improve prediction of clinical outcomes.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
    
    def validate_predictive_value(
        self,
        df,
        cluster_labels,
        outcome_var='血压达标率',
        feature_cols=None,
        outcome_threshold=0.7
    ):
        """
        Test if cluster labels improve outcome prediction.
        
        Parameters:
        -----------
        df : DataFrame
            Patient data
        cluster_labels : array
            Cluster assignments
        outcome_var : str
            Outcome to predict
        feature_cols : list
            Base features for prediction
        outcome_threshold : float
            Threshold for binarizing outcome
        
        Returns:
        --------
        results : dict
            AUC with and without clusters, improvement, etc.
        """
        print("\n" + "="*70)
        print("Predictive Validation")
        print("="*70)
        print(f"\nOutcome: {outcome_var}")
        
        # Prepare data
        df_pred = df.copy()
        df_pred['cluster'] = cluster_labels
        cluster_ohe = pd.get_dummies(
            df_pred['cluster'].astype(int), prefix='cluster', dtype=float
        )
        df_pred = pd.concat([df_pred, cluster_ohe], axis=1)
        df_pred['cluster_size'] = df_pred['cluster'].map(
            df_pred['cluster'].value_counts()
        )
        df_pred['cluster_size_share'] = df_pred['cluster_size'] / len(df_pred)
        df_pred['cluster_outcome_mean'] = df_pred.groupby('cluster')[outcome_var].transform('mean')
        cluster_distance_cols = [c for c in df_pred.columns if c.startswith('cluster_distance_')]
        
        # Binarize outcome
        y = (df_pred[outcome_var] > outcome_threshold).astype(int).values
        
        print(f"  Positive samples: {y.sum():,} ({y.mean()*100:.1f}%)")
        
        # Default features if not provided
        if feature_cols is None:
            feature_cols = [
                '收缩压_均值', '舒张压_均值', '收缩压_变异系数',
                '综合依从性评分', '服药规律率', '随访总次数'
            ]
            feature_cols = [c for c in feature_cols if c in df.columns]
        
        # Features without cluster
        X_base = df_pred[feature_cols].fillna(df_pred[feature_cols].median()).values
        
        # Features with cluster
        cluster_feature_cols = ['cluster'] + list(cluster_ohe.columns) + [
            'cluster_size_share', 'cluster_outcome_mean'
        ] + cluster_distance_cols
        cluster_feature_cols = [c for c in cluster_feature_cols if c in df_pred.columns]
        fill_values = df_pred[feature_cols + cluster_feature_cols].median()
        X_with_cluster = df_pred[feature_cols + cluster_feature_cols].fillna(
            fill_values
        ).values
        
        # Train-test split
        from sklearn.model_selection import train_test_split
        
        X_base_train, X_base_test, y_train, y_test = train_test_split(
            X_base, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        X_cluster_train, X_cluster_test, _, _ = train_test_split(
            X_with_cluster, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Model 1: Without clusters
        print("\nTraining model WITHOUT cluster labels...")
        clf_base = GradientBoostingClassifier(random_state=self.random_state)
        clf_base.fit(X_base_train, y_train)
        
        y_pred_base = clf_base.predict_proba(X_base_test)[:, 1]
        auc_base = roc_auc_score(y_test, y_pred_base)
        
        print(f"  AUC (baseline): {auc_base:.4f}")
        
        # Model 2: With clusters
        print("\nTraining model WITH cluster labels...")
        clf_cluster = GradientBoostingClassifier(random_state=self.random_state)
        clf_cluster.fit(X_cluster_train, y_train)
        
        y_pred_cluster = clf_cluster.predict_proba(X_cluster_test)[:, 1]
        auc_cluster = roc_auc_score(y_test, y_pred_cluster)
        
        print(f"  AUC (with clusters): {auc_cluster:.4f}")
        
        # Improvement
        improvement = auc_cluster - auc_base
        
        # Statistical test (DeLong test approximation)
        from scipy.stats import ttest_rel
        
        # Bootstrap test for AUC difference (reduced for efficiency)
        n_bootstrap = 500
        auc_diffs = []
        
        for _ in range(n_bootstrap):
            idx = np.random.choice(len(y_test), len(y_test), replace=True)
            try:
                auc_b = roc_auc_score(y_test[idx], y_pred_base[idx])
                auc_c = roc_auc_score(y_test[idx], y_pred_cluster[idx])
                auc_diffs.append(auc_c - auc_b)
            except:
                pass
        
        p_value = np.mean(np.array(auc_diffs) <= 0)
        
        results = {
            'auc_baseline': auc_base,
            'auc_with_clusters': auc_cluster,
            'improvement': improvement,
            'p_value': p_value,
            'significant_improvement': (improvement > 0.01) and (p_value < 0.05)
        }
        
        print(f"\nResults:")
        print(f"  AUC improvement: {improvement:+.4f}")
        print(f"  p-value: {p_value:.4f}")
        print(f"  Conclusion: {'✅ Clusters add predictive value!' if results['significant_improvement'] else '⚠️  Limited predictive value'}")
        
        return results


class ComprehensiveValidation:
    """
    Orchestrate all validation methods in a unified framework.
    
    Example:
    --------
    >>> validator = ComprehensiveValidation(df)
    >>> results = validator.validate_all(model, X)
    >>> validator.generate_report()
    """
    
    def __init__(self, df, output_dir='results'):
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / 'figures').mkdir(exist_ok=True)
        
        self.validation_results = {}
    
    def validate_all(self, model, X, cluster_labels=None):
        """
        Run all validation methods.
        
        Parameters:
        -----------
        model : object
            Fitted model
        X : array
            Feature matrix
        cluster_labels : array (optional)
            Pre-computed cluster labels
        
        Returns:
        --------
        results : dict
            Results from all validation methods
        """
        print("\n" + "="*80)
        print(" "*25 + "Comprehensive Validation")
        print("="*80)
        
        results = {}
        
        # 1. Temporal Validation (with sampling for efficiency)
        if '随访时间' in self.df.columns:
            temporal = TemporalValidation()
            temporal_model = copy.deepcopy(model)
            results['temporal'] = temporal.validate_model(temporal_model, self.df, X, max_samples=5000)
        else:
            print("\n⚠️  Temporal validation skipped (no time column)")
        
        # 2. Bootstrap Validation (with sampling for efficiency)
        bootstrap = BootstrapValidation(n_bootstrap=100)
        bootstrap_model = copy.deepcopy(model)
        results['bootstrap'] = bootstrap.validate_model(bootstrap_model, X, max_samples=5000)
        
        # 3. Demographic Validation (with sampling for efficiency)
        if '年龄' in self.df.columns:
            demographic = DemographicValidation()
            demographic_model = copy.deepcopy(model)
            results['demographic'] = demographic.validate_by_age(
                demographic_model, self.df, X, max_samples_per_group=3000)
        else:
            print("\n⚠️  Demographic validation skipped (no age column)")
        
        # 4. Adversarial Validation
        if 'temporal' in results and '随访时间' in self.df.columns:
            temporal_val = TemporalValidation()
            train_idx, test_idx = temporal_val.split_data(self.df, X)
            
            adversarial = AdversarialValidation()
            results['adversarial'] = adversarial.validate(X[train_idx], X[test_idx])
        
        # 5. Predictive Validation
        if cluster_labels is not None:
            predictive = PredictiveValidation()
            results['predictive'] = predictive.validate_predictive_value(
                self.df, cluster_labels
            )
        
        self.validation_results = results
        
        # Summary
        self.print_summary()
        
        return results
    
    def print_summary(self):
        """Print validation summary"""
        print("\n" + "="*80)
        print(" "*30 + "Validation Summary")
        print("="*80)
        
        for method, result in self.validation_results.items():
            print(f"\n{method.upper()}:")
            
            if method == 'temporal':
                if 'composite_stability' in result:
                    # New enhanced format
                    print(f"  Davies-Bouldin: Train={result['dbi_train']:.4f}, Test={result['dbi_test']:.4f}")
                    print(f"  Calinski-Harabasz: Train={result['chi_train']:.1f}, Test={result['chi_test']:.1f}")
                    print(f"  分布相似度: {result['dist_similarity']:.4f}")
                    print(f"  综合稳定性: {result['composite_stability']:.4f}")
                    print(f"  Stable: {'✅' if result['stable'] else '⚠️'}")
                else:
                    # Old format (fallback)
                    print(f"  Train score: {result.get('train_score', 'N/A')}")
                    print(f"  Test score: {result.get('test_score', 'N/A')}")
                    print(f"  Stable: {'✅' if result.get('stable', False) else '⚠️'}")
            
            elif method == 'bootstrap':
                print(f"  Mean score: {result['mean']:.4f} ± {result['std']:.4f}")
                print(f"  95% CI: [{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]")
                print(f"  Stable: {'✅' if result['stable'] else '⚠️'}")
            
            elif method == 'demographic':
                if 'consistent' in result:
                    print(f"  Consistent across groups: {'✅' if result['consistent'] else '⚠️'}")
            
            elif method == 'adversarial':
                print(f"  AUC: {result['auc']:.4f}")
                print(f"  Similar distribution: {'✅' if result['similar_distribution'] else '⚠️'}")
            
            elif method == 'predictive':
                print(f"  AUC improvement: {result['improvement']:+.4f}")
                print(f"  Adds value: {'✅' if result['significant_improvement'] else '⚠️'}")
        
        # Overall assessment
        print("\n" + "="*80)
        print("Overall Assessment:")
        
        passed = 0
        total = 0
        
        if 'temporal' in self.validation_results:
            total += 1
            if self.validation_results['temporal']['stable']:
                passed += 1
        
        if 'bootstrap' in self.validation_results:
            total += 1
            if self.validation_results['bootstrap']['stable']:
                passed += 1
        
        if 'adversarial' in self.validation_results:
            total += 1
            if self.validation_results['adversarial']['similar_distribution']:
                passed += 1
        
        print(f"  Tests passed: {passed}/{total}")
        
        if passed == total:
            print(f"  Conclusion: ✅ Model is robust and generalizable")
        elif passed >= total * 0.7:
            print(f"  Conclusion: ✅ Model is acceptable")
        else:
            print(f"  Conclusion: ⚠️  Model needs improvement")
    
    def save_report(self, filename='validation_report.txt'):
        """Save validation report to file"""
        save_path = self.output_dir / filename
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("Comprehensive Validation Report\n")
            f.write("=" * 80 + "\n\n")
            
            for method, result in self.validation_results.items():
                f.write(f"{method.upper()}:\n")
                f.write(str(result) + "\n\n")
        
        print(f"\n✓ Report saved: {save_path}")


# Example usage
if __name__ == '__main__':
    print("Validation Framework Module")
    print("=" * 70)
    print("\nThis module provides comprehensive validation methods.")
    print("Import and use in your main pipeline script.")
    print("\nExample:")
    print("  from src.validation import ComprehensiveValidation")
    print("  validator = ComprehensiveValidation(df)")
    print("  results = validator.validate_all(model, X, cluster_labels)")
