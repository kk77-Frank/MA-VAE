import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib import gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUTPUT_DIR = Path('figures')
RESULTS_DIR = Path('results')
INPUT_FIG_DIR = Path('results/figures')


def set_nature_style():
    # Typography
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    # Sizes and weights
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titlesize'] = 13
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 11
    plt.rcParams['ytick.labelsize'] = 11
    plt.rcParams['legend.fontsize'] = 11
    plt.rcParams['figure.dpi'] = 120

    # Seaborn
    sns.set_style('white')
    sns.set_context('paper', font_scale=1.0)


def apply_axis_style(ax: plt.Axes):
    # Bold axis labels
    if ax.get_xlabel():
        ax.set_xlabel(ax.get_xlabel(), fontweight='bold')
    if ax.get_ylabel():
        ax.set_ylabel(ax.get_ylabel(), fontweight='bold')
    # Bold tick labels
    for label in ax.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax.get_yticklabels():
        label.set_fontweight('bold')
    # Thicker spines and ticks
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
    ax.tick_params(width=1.1)


def add_panel_label(ax, label: str):
    ax.text(
        -0.02, 1.02, label, transform=ax.transAxes,
        fontsize=14, fontweight='bold', va='bottom', ha='right'
    )


def export_figure(fig: plt.Figure, filename_stem: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{filename_stem}.png"
    pdf_path = OUTPUT_DIR / f"{filename_stem}.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def imshow_path(ax: plt.Axes, img_path: Path, title: Optional[str] = None):
    if not img_path.exists():
        ax.axis('off')
        ax.text(0.5, 0.5, f"Missing\n{img_path.name}", ha='center', va='center')
        return
    img = plt.imread(str(img_path))
    ax.imshow(img)
    ax.set_axis_off()
    if title:
        ax.set_title(title)


def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='utf-8-sig')


def figure1_overview():
    set_nature_style()
    fig = plt.figure(figsize=(10, 5.5))
    gs = gridspec.GridSpec(1, 1)
    ax = fig.add_subplot(gs[0])
    ax.set_axis_off()

    # Pipeline blocks
    blocks = [
        ('Raw follow-up data', (0.05, 0.55, 0.16, 0.25)),
        ('Preprocessing / Feature engineering', (0.25, 0.55, 0.18, 0.25)),
        ('Temporal representation\n(Multimodal VAE / LSTM)', (0.47, 0.55, 0.2, 0.25)),
        ('Unsupervised clustering', (0.70, 0.62, 0.12, 0.18)),
        ('Causal inference\n(PSM / ATE)', (0.70, 0.32, 0.12, 0.18)),
        ('Prediction model', (0.85, 0.47, 0.12, 0.18)),
    ]

    def draw_block(xywh, text):
        x, y, w, h = xywh
        box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01,rounding_size=0.02',
                             linewidth=1.2, edgecolor='#333333', facecolor='#F4F6F8')
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=11)

    for text, rect in blocks:
        draw_block(rect, text)

    def arrow(p, q, connectionstyle='arc3,rad=0.0'):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=12,
                                     color='#333333', linewidth=1.0,
                                     connectionstyle=connectionstyle))

    # Arrows between key modules
    arrow((0.21, 0.675), (0.25, 0.675))  # data -> preprocessing
    arrow((0.43, 0.675), (0.47, 0.675))  # preprocessing -> representation
    arrow((0.67, 0.675), (0.70, 0.675))  # representation -> clustering
    arrow((0.67, 0.675), (0.70, 0.41), connectionstyle='arc3,rad=-0.3')  # representation -> causal
    arrow((0.82, 0.675), (0.85, 0.56))  # clustering -> prediction
    arrow((0.82, 0.41), (0.85, 0.56))   # causal -> prediction

    # Side notes
    ax.text(0.05, 0.25, 'Outcomes: BP control / change rate\nFollow-up & adherence', fontsize=11)
    ax.text(0.47, 0.25, 'Embeddings / attention weights\nReconstruction error', fontsize=11)

    add_panel_label(ax, 'A')
    fig.suptitle('Study overview', y=0.98)
    export_figure(fig, 'fig1_overview')


def figure2_clustering_atlas():
    set_nature_style()
    fig = plt.figure(figsize=(11, 8))
    gs = gridspec.GridSpec(3, 3, height_ratios=[1, 1, 1])

    # A: PCA/嵌入 vs B: 层次聚类树状图 vs C: 最优K
    axA = fig.add_subplot(gs[0, 0])
    imshow_path(axA, INPUT_FIG_DIR / 'pca_clusters_kmeans_k5.png', 'PCA clusters (K=5, KMeans)')
    add_panel_label(axA, 'A')

    axB = fig.add_subplot(gs[0, 1])
    imshow_path(axB, INPUT_FIG_DIR / 'dendrogram.png', 'Hierarchical clustering dendrogram')
    add_panel_label(axB, 'B')

    axC = fig.add_subplot(gs[0, 2])
    imshow_path(axC, INPUT_FIG_DIR / 'optimal_k_kmeans.png', 'Choosing K (elbow / silhouette)')
    add_panel_label(axC, 'C')

    # D: 各簇样本量
    axD = fig.add_subplot(gs[1, :2])
    vae_clusters = safe_read_csv(RESULTS_DIR / 'vae_clusters.csv')
    if vae_clusters is not None and {'cluster'}.issubset(vae_clusters.columns):
        counts = vae_clusters['cluster'].value_counts().sort_index()
        sns.barplot(x=counts.index.astype(str), y=counts.values, ax=axD,
                    palette=sns.color_palette('Set3', len(counts)))
        axD.set_xlabel('Cluster')
        axD.set_ylabel('Patients')
        for i, v in enumerate(counts.values):
            axD.text(i, v, f"{v}", ha='center', va='bottom', fontsize=9)
        apply_axis_style(axD)
    else:
        axD.axis('off')
        axD.text(0.5, 0.5, 'Missing vae_clusters.csv', ha='center')
    add_panel_label(axD, 'D')
    axD.set_title('Cluster sizes')

    # E: 不同簇的血压变化
    axE = fig.add_subplot(gs[1, 2])
    cc = safe_read_csv(RESULTS_DIR / 'cluster_characteristics.csv')
    if cc is not None and {'cluster_id', 'sbp_change', 'dbp_change'}.issubset(cc.columns):
        cc_sorted = cc.sort_values('cluster_id')
        width = 0.4
        x = np.arange(len(cc_sorted))
        axE.bar(x - width/2, cc_sorted['sbp_change'], width=width, label='SBP change')
        axE.bar(x + width/2, cc_sorted['dbp_change'], width=width, label='DBP change')
        axE.axhline(0, color='k', linewidth=0.8)
        axE.set_xticks(x)
        axE.set_xticklabels(cc_sorted['cluster_id'].astype(str))
        axE.set_xlabel('Cluster')
        axE.set_ylabel('Change (mmHg)')
        axE.legend(frameon=False)
        apply_axis_style(axE)
    else:
        axE.axis('off')
        axE.text(0.5, 0.5, 'Missing cluster_characteristics.csv', ha='center')
    add_panel_label(axE, 'E')
    axE.set_title('BP change (baseline→final)')

    # F: GMM 或 层次/PCA 对比
    axF = fig.add_subplot(gs[2, :])
    imshow_path(axF, INPUT_FIG_DIR / 'pca_clusters_gmm_k5.png', 'PCA clusters (K=5, GMM)')
    add_panel_label(axF, 'F')

    fig.suptitle('Clustering atlas', y=0.98)
    export_figure(fig, 'fig2_clustering_atlas')


def figure3_trajectories():
    set_nature_style()
    fig = plt.figure(figsize=(11, 7.5))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1])

    axA = fig.add_subplot(gs[0, 0])
    imshow_path(axA, INPUT_FIG_DIR / 'cluster_trajectories.png', 'Cluster BP trajectory prototypes')
    add_panel_label(axA, 'A')

    axB = fig.add_subplot(gs[0, 1])
    imshow_path(axB, INPUT_FIG_DIR / 'trajectory_clusters_euclidean_k5.png', 'Trajectory clustering (Euclidean)')
    add_panel_label(axB, 'B')

    axC = fig.add_subplot(gs[1, :])
    cc = safe_read_csv(RESULTS_DIR / 'cluster_characteristics.csv')
    if cc is not None and {'cluster_id', 'sbp_baseline', 'sbp_final', 'sbp_change'}.issubset(cc.columns):
        cc_sorted = cc.sort_values('cluster_id')
        melted = cc_sorted.melt(
            id_vars=['cluster_id'],
            value_vars=['sbp_baseline', 'sbp_final'],
            var_name='time', value_name='SBP'
        )
        sns.lineplot(data=melted, x='time', y='SBP', hue='cluster_id', marker='o', ax=axC,
                     palette='Set2')
        axC.set_xlabel('Timepoint')
        axC.set_ylabel('SBP (mmHg)')
        axC.legend(title='Cluster', ncol=3, frameon=False)
        apply_axis_style(axC)
    else:
        axC.axis('off')
        axC.text(0.5, 0.5, 'Missing cluster_characteristics.csv', ha='center')
    add_panel_label(axC, 'C')
    axC.set_title('Baseline vs final SBP by cluster')

    fig.suptitle('BP trajectories and stratification', y=0.98)
    export_figure(fig, 'fig3_trajectories')


def figure4_importance_interactions():
    set_nature_style()
    fig = plt.figure(figsize=(11, 8))
    gs = gridspec.GridSpec(2, 2)

    # A: Random forest importance (Top 15)
    axA = fig.add_subplot(gs[0, 0])
    rf = safe_read_csv(RESULTS_DIR / 'feature_analysis' / 'feature_importance_rf.csv')
    if rf is not None and {'feature', 'importance'}.issubset(rf.columns):
        rf_top = rf.sort_values('importance', ascending=False).head(15)[::-1]
        sns.barplot(y='feature', x='importance', data=rf_top, ax=axA, color='#4C78A8')
        axA.set_xlabel('Importance')
        axA.set_ylabel('Feature')
        apply_axis_style(axA)
    else:
        imshow_path(axA, RESULTS_DIR / 'feature_analysis' / 'feature_importance_rf.png', 'Feature importance (RF)')
    add_panel_label(axA, 'A')

    # B: ANOVA importance (Top 15)
    axB = fig.add_subplot(gs[0, 1])
    anova = safe_read_csv(RESULTS_DIR / 'feature_analysis' / 'feature_importance_anova.csv')
    if anova is not None and {'feature', 'score'}.issubset(anova.columns):
        anova_top = anova.sort_values('score', ascending=False).head(15)[::-1]
        sns.barplot(y='feature', x='score', data=anova_top, ax=axB, color='#F58518')
        axB.set_xlabel('ANOVA score')
        axB.set_ylabel('Feature')
        apply_axis_style(axB)
    else:
        imshow_path(axB, RESULTS_DIR / 'feature_analysis' / 'feature_importance_anova.png', 'ANOVA importance')
    add_panel_label(axB, 'B')

    # C: Interaction heatmap
    axC = fig.add_subplot(gs[1, :])
    imshow_path(axC, RESULTS_DIR / 'feature_analysis' / 'interaction_heatmap.png', 'Feature interaction heatmap')
    add_panel_label(axC, 'C')

    fig.suptitle('Feature importance and interactions', y=0.98)
    export_figure(fig, 'fig4_importance_interactions')


def figure5_causal():
    set_nature_style()
    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1])

    # A: Existing causal overview
    axA = fig.add_subplot(gs[0, :])
    imshow_path(axA, INPUT_FIG_DIR / 'causal_effects.png', 'Causal effects overview of key interventions')
    add_panel_label(axA, 'A')

    # B: ATE forest plot (PSM)
    axB = fig.add_subplot(gs[1, :])
    cd = safe_read_csv(RESULTS_DIR / 'vae_causal_discovery.csv')
    if cd is not None and {'feature', 'method', 'ate', 'ci_lower', 'ci_upper'}.issubset(cd.columns):
        cd_psm = cd[cd['method'].str.upper() == 'PSM'].copy()
        cd_psm.sort_values('ate', inplace=True)
        y = np.arange(len(cd_psm))
        axB.hlines(y, cd_psm['ci_lower'], cd_psm['ci_upper'], color='#333333')
        axB.plot(cd_psm['ate'], y, 'o', color='#4C78A8')
        axB.axvline(0, color='k', linewidth=0.8)
        axB.set_yticks(y)
        axB.set_yticklabels(cd_psm['feature'])
        axB.set_xlabel('ATE (PSM)')
        axB.set_ylabel('Intervention feature')
        apply_axis_style(axB)
    else:
        axB.axis('off')
        axB.text(0.5, 0.5, 'Missing vae_causal_discovery.csv', ha='center')
    add_panel_label(axB, 'B')

    fig.suptitle('Causal inference results', y=0.98)
    export_figure(fig, 'fig5_causal')


def figure6_model_internals():
    set_nature_style()
    fig = plt.figure(figsize=(11, 7))
    gs = gridspec.GridSpec(2, 2)

    axA = fig.add_subplot(gs[0, 0])
    imshow_path(axA, INPUT_FIG_DIR / 'attention_analysis.png', 'Attention / weights visualization')
    add_panel_label(axA, 'A')

    axB = fig.add_subplot(gs[0, 1])
    imshow_path(axB, INPUT_FIG_DIR / 'vae_training_summary.png', 'VAE training & validation curves')
    add_panel_label(axB, 'B')

    axC = fig.add_subplot(gs[1, :])
    imshow_path(axC, INPUT_FIG_DIR / 'embedding_space.png', 'Embedding space (dimensionality reduction)')
    add_panel_label(axC, 'C')

    fig.suptitle('Model internals and representation learning', y=0.98)
    export_figure(fig, 'fig6_model_internals')


def main(selected: Optional[List[int]] = None):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        1: figure1_overview,
        2: figure2_clustering_atlas,
        3: figure3_trajectories,
        4: figure4_importance_interactions,
        5: figure5_causal,
        6: figure6_model_internals,
    }
    if selected is None:
        order = [1, 2, 3, 4, 5, 6]
    else:
        order = [i for i in selected if i in mapping]
    for i in order:
        print(f"Generating Figure {i}...")
        mapping[i]()


if __name__ == '__main__':
    # 支持通过环境变量 FIGS 选择生成的图编号（例如: FIGS=1,3,5）
    env = os.getenv('FIGS')
    figs = None
    if env:
        try:
            figs = [int(x.strip()) for x in env.split(',') if x.strip()]
        except Exception:
            figs = None
    main(figs)


