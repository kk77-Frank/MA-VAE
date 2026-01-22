"""
Multimodal Attention-based Variational Autoencoder
===================================================

This module extends the standard Attention-VAE with multimodal learning:
1. Time-series encoder: BiLSTM + Attention for blood pressure trajectories
2. Static encoder: Fully connected layers for baseline features
3. Fusion layer: Combines both modalities in latent space
4. Dual decoder: Reconstructs both time-series and static features

Architecture:
    Time-series → BiLSTM+Attention → Latent₁ (dim=10)
    Static → FC layers → Latent₂ (dim=6)
    Latent = concat(Latent₁, Latent₂) → dim=16
    Latent → Decoder₁ → Reconstructed time-series
    Latent → Decoder₂ → Reconstructed static features

Author: Research Team
Date: 2025-10
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import warnings
import random
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.backends import cudnn
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    jaccard_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def set_global_seed(seed: int):
    """Set random seeds across commonly used libraries for reproducible runs."""
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


class ClusterStabilityMonitor:
    """Tracks cluster probability drift via a chi-square style statistic."""

    def __init__(self, n_clusters: int, momentum: float = 0.25, eps: float = 1e-6):
        self.n_clusters = max(2, int(n_clusters))
        self.momentum = float(np.clip(momentum, 0.05, 0.8))
        self.eps = eps
        self.running_probs = None

    def reset(self):
        self.running_probs = None

    def __call__(self, probs: torch.Tensor, batch_size: int):
        """Return chi-square penalty measuring deviation from the running mean."""
        if probs is None:
            return None
        if self.running_probs is None:
            self.running_probs = probs.detach().clone()
            return probs.new_tensor(0.0)
        expected = torch.clamp(self.running_probs * batch_size, min=self.eps)
        observed = torch.clamp(probs * batch_size, min=self.eps)
        chi2_stat = torch.sum((observed - expected) ** 2 / expected)
        self.running_probs = (
            (1 - self.momentum) * self.running_probs +
            self.momentum * probs.detach()
        )
        return chi2_stat / (batch_size + self.eps)


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention Layer for feature importance learning"""
    
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.dropout = dropout
        
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x, return_attention_scores=True):
        attended, attention_weights = self.attention(
            x, x, x,
            need_weights=return_attention_scores,
            average_attn_weights=False
        )
        
        # Residual connection and layer norm
        output = self.layer_norm(x + attended)
        
        if return_attention_scores:
            return output, attention_weights
        return output


class TimeSeriesEncoder(nn.Module):
    """
    Encoder for time-series data (blood pressure trajectories)
    
    Parameters:
    -----------
    n_timesteps : int
        Number of time points
    n_features : int
        Number of features per time point
    latent_dim : int
        Dimension of latent representation
    lstm_units : int
        Number of LSTM units
    attention_heads : int
        Number of attention heads
    dropout : float
        Dropout rate
    """
    
    def __init__(self, n_timesteps, n_features, latent_dim=10, 
                 lstm_units=64, attention_heads=4, dropout=0.2):
        super(TimeSeriesEncoder, self).__init__()
        
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.latent_dim = latent_dim
        
        # BiLSTM layer
        self.bilstm = nn.LSTM(
            input_size=n_features,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )
        
        # Attention layer
        self.attention = MultiHeadAttention(
            embed_dim=lstm_units * 2,
            num_heads=attention_heads,
            dropout=dropout
        )
        
        # Second LSTM for final encoding
        self.lstm2 = nn.LSTM(
            input_size=lstm_units * 2,
            hidden_size=lstm_units // 2,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        
        # Dense layer
        self.fc = nn.Linear(lstm_units // 2, lstm_units)
        self.dropout = nn.Dropout(dropout)
        
        # Mean and log variance for VAE
        self.fc_mean = nn.Linear(lstm_units, latent_dim)
        self.fc_logvar = nn.Linear(lstm_units, latent_dim)
    
    def forward(self, x, return_attention=False):
        """
        Forward pass for time-series encoder
        
        Parameters:
        -----------
        x : tensor, shape (batch, n_timesteps, n_features)
            Time-series input
        
        Returns:
        --------
        z_mean : tensor, shape (batch, latent_dim)
        z_logvar : tensor, shape (batch, latent_dim)
        attention_weights : tensor (optional)
        """
        # BiLSTM
        x, _ = self.bilstm(x)  # (batch, seq, 128)
        
        # Attention
        x, attention_weights = self.attention(x)  # (batch, seq, 128)
        
        # Second LSTM (take last hidden state)
        x, (hn, _) = self.lstm2(x)  # (batch, seq, 32)
        x = hn[-1]  # (batch, 32)
        
        # Dense
        x = F.relu(self.fc(x))  # (batch, 64)
        x = self.dropout(x)
        
        # Mean and log variance
        z_mean = self.fc_mean(x)
        z_logvar = self.fc_logvar(x)
        
        if return_attention:
            return z_mean, z_logvar, attention_weights
        return z_mean, z_logvar


class StaticEncoder(nn.Module):
    """
    Encoder for static features (baseline patient characteristics)
    
    Parameters:
    -----------
    n_features : int
        Number of static features
    latent_dim : int
        Dimension of latent representation
    hidden_dims : list
        Hidden layer dimensions
    dropout : float
        Dropout rate
    """
    
    def __init__(self, n_features, latent_dim=6, 
                 hidden_dims=[64, 32], dropout=0.2):
        super(StaticEncoder, self).__init__()
        
        self.n_features = n_features
        self.latent_dim = latent_dim
        
        # Build fully connected layers
        layers = []
        input_dim = n_features
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        
        self.fc_layers = nn.Sequential(*layers)
        
        # Mean and log variance for VAE
        self.fc_mean = nn.Linear(input_dim, latent_dim)
        self.fc_logvar = nn.Linear(input_dim, latent_dim)
    
    def forward(self, x):
        """
        Forward pass for static encoder
        
        Parameters:
        -----------
        x : tensor, shape (batch, n_features)
            Static features input
        
        Returns:
        --------
        z_mean : tensor, shape (batch, latent_dim)
        z_logvar : tensor, shape (batch, latent_dim)
        """
        x = self.fc_layers(x)
        z_mean = self.fc_mean(x)
        z_logvar = self.fc_logvar(x)
        
        return z_mean, z_logvar


class TimeSeriesDecoder(nn.Module):
    """
    Decoder for time-series reconstruction
    
    Parameters:
    -----------
    latent_dim : int
        Dimension of latent representation
    n_timesteps : int
        Number of time points
    n_features : int
        Number of features per time point
    lstm_units : int
        Number of LSTM units
    """
    
    def __init__(self, latent_dim, n_timesteps, n_features, lstm_units=64):
        super(TimeSeriesDecoder, self).__init__()
        
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.latent_dim = latent_dim
        
        # Expand latent vector to sequence
        self.fc1 = nn.Linear(latent_dim, lstm_units // 2)
        self.fc2 = nn.Linear(lstm_units // 2, n_timesteps * lstm_units // 2)
        
        # LSTM decoder
        self.lstm = nn.LSTM(
            input_size=lstm_units // 2,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        
        # BiLSTM for refinement
        self.bilstm = nn.LSTM(
            input_size=lstm_units,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )
        
        # Output layer
        self.output_layer = nn.Linear(lstm_units * 2, n_features)
    
    def forward(self, z):
        """
        Forward pass for decoder
        
        Parameters:
        -----------
        z : tensor, shape (batch, latent_dim)
            Latent representation
        
        Returns:
        --------
        output : tensor, shape (batch, n_timesteps, n_features)
            Reconstructed time-series
        """
        # Expand to sequence
        x = F.relu(self.fc1(z))
        x = F.relu(self.fc2(x))
        x = x.view(-1, self.n_timesteps, x.size(1) // self.n_timesteps)
        
        # LSTM decoding
        x, _ = self.lstm(x)
        x, _ = self.bilstm(x)
        
        # Output
        output = self.output_layer(x)
        
        return output


class StaticDecoder(nn.Module):
    """
    Decoder for static features reconstruction
    
    Parameters:
    -----------
    latent_dim : int
        Dimension of latent representation
    n_features : int
        Number of static features
    hidden_dims : list
        Hidden layer dimensions
    """
    
    def __init__(self, latent_dim, n_features, hidden_dims=[32, 64]):
        super(StaticDecoder, self).__init__()
        
        layers = []
        input_dim = latent_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU()
            ])
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, n_features))
        
        self.fc_layers = nn.Sequential(*layers)
    
    def forward(self, z):
        """
        Forward pass for decoder
        
        Parameters:
        -----------
        z : tensor, shape (batch, latent_dim)
            Latent representation
        
        Returns:
        --------
        output : tensor, shape (batch, n_features)
            Reconstructed static features
        """
        return self.fc_layers(z)


class ClusteringLayer(nn.Module):
    """Clustering layer using Student's t-distribution with temperature"""
    
    def __init__(self, n_clusters, latent_dim, alpha=1.0, temperature=1.0):
        super(ClusteringLayer, self).__init__()
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.temperature = temperature
        self.clusters = nn.Parameter(torch.randn(n_clusters, latent_dim))
        
        # Initialize clusters with Xavier initialization
        nn.init.xavier_uniform_(self.clusters)
    
    def forward(self, z):
        """Compute soft cluster assignments with temperature"""
        # Euclidean distance
        dist = torch.sum((z.unsqueeze(1) - self.clusters) ** 2, dim=2)
        
        # Student's t-distribution kernel
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        
        # Apply temperature before normalization
        q = q / self.temperature
        q = torch.softmax(q, dim=1)  # More stable than manual normalization
        
        return q


class CrossModalFusionLayer(nn.Module):
    """
    Cross-modal fusion layer with attention mechanism
    
    Learns to combine time-series and static features adaptively
    """
    
    def __init__(self, ts_latent_dim, static_latent_dim, fused_latent_dim, dropout=0.2):
        super(CrossModalFusionLayer, self).__init__()
        
        self.ts_latent_dim = ts_latent_dim
        self.static_latent_dim = static_latent_dim
        self.fused_latent_dim = fused_latent_dim
        
        # Cross-attention: time-series attends to static
        self.ts_query = nn.Linear(ts_latent_dim, fused_latent_dim)
        self.static_key = nn.Linear(static_latent_dim, fused_latent_dim)
        self.static_value = nn.Linear(static_latent_dim, fused_latent_dim)
        
        # Cross-attention: static attends to time-series
        self.static_query = nn.Linear(static_latent_dim, fused_latent_dim)
        self.ts_key = nn.Linear(ts_latent_dim, fused_latent_dim)
        self.ts_value = nn.Linear(ts_latent_dim, fused_latent_dim)
        
        # Gated fusion
        self.gate = nn.Sequential(
            nn.Linear(ts_latent_dim + static_latent_dim, fused_latent_dim),
            nn.Sigmoid()
        )
        
        # Final projection
        self.fusion_proj = nn.Sequential(
            nn.Linear(fused_latent_dim * 2, fused_latent_dim),
            nn.LayerNorm(fused_latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_latent_dim, fused_latent_dim)
        )
        
    def forward(self, ts_z, static_z):
        """
        Fuse time-series and static latent representations
        
        Parameters:
        -----------
        ts_z : tensor, shape (batch, ts_latent_dim)
        static_z : tensor, shape (batch, static_latent_dim)
        
        Returns:
        --------
        fused_z : tensor, shape (batch, fused_latent_dim)
        """
        batch_size = ts_z.size(0)
        
        # Cross-attention: TS → Static
        Q_ts = self.ts_query(ts_z)  # (batch, fused_dim)
        K_static = self.static_key(static_z)  # (batch, fused_dim)
        V_static = self.static_value(static_z)  # (batch, fused_dim)
        
        # Attention scores
        attn_ts_static = torch.softmax(
            torch.sum(Q_ts * K_static, dim=1, keepdim=True) / np.sqrt(self.fused_latent_dim),
            dim=1
        )
        ts_attended = attn_ts_static * V_static
        
        # Cross-attention: Static → TS
        Q_static = self.static_query(static_z)  # (batch, fused_dim)
        K_ts = self.ts_key(ts_z)  # (batch, fused_dim)
        V_ts = self.ts_value(ts_z)  # (batch, fused_dim)
        
        attn_static_ts = torch.softmax(
            torch.sum(Q_static * K_ts, dim=1, keepdim=True) / np.sqrt(self.fused_latent_dim),
            dim=1
        )
        static_attended = attn_static_ts * V_ts
        
        # Gated fusion
        concat_z = torch.cat([ts_z, static_z], dim=1)
        gate = self.gate(concat_z)
        
        # Combine attended features
        fused = torch.cat([
            gate * ts_attended + (1 - gate) * static_attended,
            gate * static_attended + (1 - gate) * ts_attended
        ], dim=1)
        
        # Final projection
        fused_z = self.fusion_proj(fused)
        
        return fused_z


class MultimodalVAE(nn.Module):
    """
    Multimodal Variational Autoencoder combining time-series and static data
    
    Parameters:
    -----------
    n_timesteps : int
        Number of time points for time-series
    n_ts_features : int
        Number of features in time-series
    n_static_features : int
        Number of static features
    ts_latent_dim : int
        Latent dimension for time-series encoder
    static_latent_dim : int
        Latent dimension for static encoder
    n_clusters : int
        Number of clusters
    lstm_units : int
        LSTM hidden units
    attention_heads : int
        Number of attention heads
    dropout : float
        Dropout rate
    silhouette_target : float
        Target silhouette surrogate encouraged near convergence
    db_target : float
        Upper bound for the differentiable Davies-Bouldin surrogate
    stability_momentum : float
        Momentum for the chi-square style stability monitor
    """
    
    def __init__(self, n_timesteps, n_ts_features, n_static_features,
                 ts_latent_dim=12, static_latent_dim=4, n_clusters=5,
                 fused_latent_dim=16, lstm_units=64, attention_heads=4,
                 dropout=0.2, balance_strength=1.0,
                 silhouette_target=0.55, db_target=0.6,
                 stability_momentum=0.25):
        super(MultimodalVAE, self).__init__()
        
        self.n_timesteps = n_timesteps
        self.n_ts_features = n_ts_features
        self.n_static_features = n_static_features
        self.ts_latent_dim = ts_latent_dim
        self.static_latent_dim = static_latent_dim
        self.fused_latent_dim = fused_latent_dim
        self.n_clusters = n_clusters
        self.balance_strength = max(0.5, float(balance_strength))
        self.silhouette_target = float(np.clip(silhouette_target, 0.1, 0.95))
        self.db_target = float(np.clip(db_target, 0.2, 1.0))
        self.stability_monitor = ClusterStabilityMonitor(
            n_clusters=n_clusters,
            momentum=stability_momentum
        )
        
        # Encoders
        self.ts_encoder = TimeSeriesEncoder(
            n_timesteps=n_timesteps,
            n_features=n_ts_features,
            latent_dim=ts_latent_dim,
            lstm_units=lstm_units,
            attention_heads=attention_heads,
            dropout=dropout
        )
        
        self.static_encoder = StaticEncoder(
            n_features=n_static_features,
            latent_dim=static_latent_dim,
            hidden_dims=[32, 16],  # Reduced complexity
            dropout=dropout
        )
        
        # Cross-modal fusion layer (NEW!)
        self.fusion_layer = CrossModalFusionLayer(
            ts_latent_dim=ts_latent_dim,
            static_latent_dim=static_latent_dim,
            fused_latent_dim=self.fused_latent_dim,
            dropout=dropout
        )
        
        # Decoders (use fused latent dim)
        self.ts_decoder = TimeSeriesDecoder(
            latent_dim=self.fused_latent_dim,
            n_timesteps=n_timesteps,
            n_features=n_ts_features,
            lstm_units=lstm_units
        )
        
        self.static_decoder = StaticDecoder(
            latent_dim=self.fused_latent_dim,
            n_features=n_static_features,
            hidden_dims=[16, 32]
        )
        
        # Clustering layer (with temperature)
        self.clustering = ClusteringLayer(
            n_clusters=n_clusters,
            latent_dim=self.fused_latent_dim,
            alpha=1.0,
            temperature=1.0  # 降低温度从5.0到1.0，使聚类更清晰
        )
        
        # Move to GPU if available
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
        
        print(f"✓ Multimodal VAE built successfully on {self.device}")
        print(f"  - Time-series encoder parameters: {sum(p.numel() for p in self.ts_encoder.parameters()):,}")
        print(f"  - Static encoder parameters: {sum(p.numel() for p in self.static_encoder.parameters()):,}")
        print(f"  - Total encoder parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")
        print(f"  - Latent dims (ts/static/fused): {self.ts_latent_dim}/{self.static_latent_dim}/{self.fused_latent_dim}")
        print(f"  - Balance strength: {self.balance_strength:.2f}")
    
    def reparameterize(self, mean, logvar):
        """Reparameterization trick for VAE"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def forward(self, x_ts, x_static, return_attention=False):
        """
        Forward pass through multimodal VAE
        
        Parameters:
        -----------
        x_ts : tensor, shape (batch, n_timesteps, n_ts_features)
            Time-series input
        x_static : tensor, shape (batch, n_static_features)
            Static features input
        
        Returns:
        --------
        ts_recon : tensor
            Reconstructed time-series
        static_recon : tensor
            Reconstructed static features
        ts_mean, ts_logvar : tensor
            Time-series latent distribution
        static_mean, static_logvar : tensor
            Static latent distribution
        z : tensor
            Combined latent representation
        q : tensor
            Cluster assignments
        attention_weights : tensor (optional)
        """
        # Encode
        if return_attention:
            ts_mean, ts_logvar, attention_weights = self.ts_encoder(x_ts, return_attention=True)
        else:
            ts_mean, ts_logvar = self.ts_encoder(x_ts)
            attention_weights = None
        
        static_mean, static_logvar = self.static_encoder(x_static)
        
        # Reparameterize
        ts_z = self.reparameterize(ts_mean, ts_logvar)
        static_z = self.reparameterize(static_mean, static_logvar)
        
        # Fuse latent representations with cross-modal attention
        z = self.fusion_layer(ts_z, static_z)
        
        # Decode
        ts_recon = self.ts_decoder(z)
        static_recon = self.static_decoder(z)
        
        # Cluster
        q = self.clustering(z)
        
        if return_attention:
            return (
                ts_recon, static_recon,
                ts_mean, ts_logvar,
                static_mean, static_logvar,
                z, q,
                attention_weights
            )
        
        return ts_recon, static_recon, ts_mean, ts_logvar, static_mean, static_logvar, z, q
    
    def compute_loss(self, x_ts, x_static, ts_recon, static_recon,
                     ts_mean, ts_logvar, static_mean, static_logvar, z, q,
                     clustering_weight=0.0, cluster_progress=1.0):
        """
        Compute multimodal VAE loss
        
        Loss = MSE(ts_recon) + MSE(static_recon) + KL(ts) + KL(static) + clustering_loss
        """
        # Reconstruction losses
        ts_recon_loss = F.mse_loss(ts_recon, x_ts, reduction='sum') / x_ts.size(0)
        static_recon_loss = F.mse_loss(static_recon, x_static, reduction='sum') / x_static.size(0)
        
        # KL divergence
        ts_kl = -0.5 * torch.sum(1 + ts_logvar - ts_mean.pow(2) - ts_logvar.exp()) / x_ts.size(0)
        static_kl = -0.5 * torch.sum(1 + static_logvar - static_mean.pow(2) - static_logvar.exp()) / x_static.size(0)
        
        # Total VAE loss
        vae_loss = ts_recon_loss + static_recon_loss + ts_kl + static_kl
        
        # Clustering loss (if weight > 0)
        cluster_loss = torch.tensor(0.0, device=self.device)
        if clustering_weight > 0:
            cluster_loss = self.clustering_loss(
                z, q, debug=True, cluster_progress=cluster_progress
            )
        
        total_loss = vae_loss + clustering_weight * cluster_loss
        
        return total_loss, vae_loss, cluster_loss, ts_recon_loss, static_recon_loss, ts_kl, static_kl
    
    def clustering_loss(self, z, q, debug=False, cluster_progress=1.0):
        """
        Clustering regularization encouraging compact, separated and balanced clusters.
        """
        eps = 1e-8
        batch_size = q.size(0)
        n_clusters = self.n_clusters
        
        cluster_progress = float(cluster_progress)
        cluster_progress = max(0.0, min(1.0, cluster_progress))
        # Adaptive weights: stronger balance early, stronger compactness later
        balance_boost = self.balance_strength
        balance_weight = (3.0 + 2.5 * (1.0 - cluster_progress)) * balance_boost
        hard_balance_weight = (1.2 + 1.8 * (1.0 - cluster_progress)) * balance_boost
        occupancy_weight = (6.0 + 6.0 * (1.0 - cluster_progress)) * balance_boost
        compactness_weight = 0.6 + 1.8 * (cluster_progress ** 1.3)
        separation_weight = 0.4 + 0.4 * cluster_progress
        repulsion_weight = 0.35 + 0.35 * cluster_progress
        sharpen_weight = 0.2 + 0.2 * cluster_progress
        entropy_weight = 0.05 + 0.1 * cluster_progress
        collapse_guard_weight = 12.0 * (1.0 - cluster_progress) * balance_boost
        silhouette_weight = 0.25 + 0.75 * cluster_progress
        db_weight = 0.3 + 0.7 * cluster_progress
        stability_weight = 0.2 + 0.8 * (1.0 - cluster_progress)
        
        # Sharpen assignments via DEC-style target distribution
        with torch.no_grad():
            freq = torch.clamp(q.sum(dim=0, keepdim=True), min=eps)
            target = (q ** 2) / freq
            target = target / torch.clamp(target.sum(dim=1, keepdim=True), min=eps)
            target = target.detach()
        sharpen_loss = F.kl_div(torch.log(q + eps), target, reduction='batchmean')
        
        # Encourage confident assignments (low entropy per sample)
        sample_entropy = -torch.sum(q * torch.log(q + eps), dim=1).mean()
        
        # Cluster balance and occupancy (soft + hard assignments)
        cluster_probs = q.mean(dim=0)
        balance_loss = torch.mean((cluster_probs - 1.0 / n_clusters) ** 2)
        min_occupancy = 0.05
        occupancy_loss = torch.sum(torch.relu(min_occupancy - cluster_probs))
        collapse_guard = torch.sum(torch.relu(0.02 - cluster_probs))
        hard_assign = torch.argmax(q, dim=1)
        hard_one_hot = F.one_hot(hard_assign, num_classes=n_clusters).float()
        hard_st = hard_one_hot + (hard_one_hot - q).detach()
        hard_balance = torch.mean((hard_st.mean(dim=0) - 1.0 / n_clusters) ** 2)
        
        # Cluster means for compactness/separation (softly weighted by q)
        cluster_weights = torch.clamp(q.sum(dim=0, keepdim=True), min=eps)
        cluster_means = torch.matmul(q.t(), z) / cluster_weights.t()
        
        # Compactness: weighted distance to nearest soft center
        diff = z.unsqueeze(1) - cluster_means.unsqueeze(0)
        dist_sq = torch.sum(diff.pow(2), dim=2)
        compactness_loss = torch.sum(q * dist_sq) / batch_size
        per_sample_intra = torch.sum(q * dist_sq, dim=1)
        inter_weights = 1.0 - q
        per_sample_inter = torch.sum(inter_weights * dist_sq, dim=1) / torch.clamp(inter_weights.sum(dim=1), min=eps)
        per_sample_intra = per_sample_intra / torch.clamp(q.sum(dim=1), min=eps)
        silhouette_values = (per_sample_inter - per_sample_intra) / (per_sample_inter + per_sample_intra + eps)
        silhouette_values = torch.clamp(silhouette_values, -1.0, 1.0)
        target_silhouette = 0.3 + (self.silhouette_target - 0.3) * cluster_progress
        silhouette_loss = torch.relu(target_silhouette - silhouette_values).mean()
        
        # Separation: penalize small distances between cluster means
        center_dists = torch.cdist(cluster_means, cluster_means, p=2)
        mask = 1 - torch.eye(n_clusters, device=self.device)
        if mask.sum() > 0:
            separation_loss = torch.sum(torch.exp(-center_dists) * mask) / mask.sum()
            avg_inter = torch.sum(center_dists * mask) / mask.sum()
        else:
            separation_loss = torch.tensor(0.0, device=self.device)
            avg_inter = torch.tensor(0.0, device=self.device)
        margin = 0.8
        repulsion_loss = torch.mean(torch.relu(margin - center_dists) ** 2)
        per_cluster_scatter = torch.sum(q * dist_sq, dim=0) / torch.clamp(cluster_weights.squeeze(0), min=eps)
        avg_intra = per_cluster_scatter.mean()
        db_ratio = avg_intra / (avg_inter + eps)
        target_db = self.db_target + 0.25 * (1.0 - cluster_progress)
        db_loss = torch.relu(db_ratio - target_db)
        stability_penalty = torch.tensor(0.0, device=self.device)
        if getattr(self, 'stability_monitor', None) is not None:
            stability_penalty = self.stability_monitor(cluster_probs, batch_size)

        total_loss = (
            sharpen_weight * sharpen_loss +
            entropy_weight * sample_entropy +
            compactness_weight * compactness_loss +
            separation_weight * separation_loss +
            repulsion_weight * repulsion_loss +
            balance_weight * balance_loss +
            occupancy_weight * occupancy_loss +
            hard_balance_weight * hard_balance +
            collapse_guard_weight * collapse_guard +
            silhouette_weight * silhouette_loss +
            db_weight * db_loss +
            stability_weight * stability_penalty
        )
        
        if debug and torch.rand(1).item() < 0.01:
            print(f"\n    [Clustering Loss Debug]")
            print(f"      Sharpen: {sharpen_loss.item():.6f}")
            print(f"      Entropy: {sample_entropy.item():.6f}")
            print(f"      Compactness: {compactness_loss.item():.6f}")
            print(f"      Separation: {separation_loss.item():.6f}")
            print(f"      Balance: {balance_loss.item():.6f}")
            print(f"      Occupancy: {occupancy_loss.item():.6f}")
            print(f"      Hard balance: {hard_balance.item():.6f}")
            print(f"      Collapse guard: {collapse_guard.item():.6f}")
            print(f"      Silhouette proxy: {silhouette_loss.item():.6f}")
            print(f"      DB proxy: {db_loss.item():.6f}")
            print(f"      Stability penalty: {stability_penalty.item():.6f}")
            print(f"      Cluster progress: {cluster_progress:.2f}")
            print(f"      Total: {total_loss.item():.6f}")
            print(f"      Cluster sizes: {(cluster_probs * batch_size).detach().cpu().numpy()}")
        
        return total_loss
    
    def _determine_batch_size(self, requested_batch_size, n_samples):
        """Automatically choose a batch size that better utilizes available GPU memory."""
        if requested_batch_size is not None:
            size = max(1, min(int(requested_batch_size), n_samples))
            return size, "user-specified"
        
        base_size = min(512, n_samples)
        if self.device.type != 'cuda':
            return base_size, "auto (CPU default)"
        
        try:
            free_mem, total_mem = torch.cuda.mem_get_info()
            free_gb = free_mem / (1024 ** 3)
            total_gb = total_mem / (1024 ** 3)
        except Exception:
            total_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
            free_gb = total_gb * 0.8
        
        if free_gb >= 10:
            size = 4096
        elif free_gb >= 7:
            size = 3072
        elif free_gb >= 5:
            size = 2048
        elif free_gb >= 4:
            size = 1536
        elif free_gb >= 3:
            size = 1024
        else:
            size = 768 if free_gb > 2 else 512
        
        size = max(64, min(size, n_samples))
        desc = f"auto (free GPU {free_gb:.1f} GB / total {total_gb:.1f} GB)"
        return size, desc
    
    def train_model(self, X_ts, X_static, epochs=100, pretrain_epochs=30,
                    batch_size=None, learning_rate=0.001, clustering_weight=10.0,
                    cluster_weight_ramp_epochs=None, input_noise_std=0.0,
                    min_cluster_weight_ratio=0.1, verbose=True,
                    seed=None, early_stop_patience=30,
                    min_joint_epochs_before_es=10,
                    require_full_cluster_weight=False,
                    cluster_weight_stop_tolerance=0.05):
        """
        Train the multimodal VAE model
        
        Parameters:
        -----------
        X_ts : array, shape (n_samples, n_timesteps, n_features)
            Time-series data
        X_static : array, shape (n_samples, n_static_features)
            Static features
        epochs : int
            Total training epochs
        pretrain_epochs : int
            Epochs for VAE pretraining (no clustering)
        batch_size : int or None
            Training batch size (auto-selected if None)
        learning_rate : float
            Learning rate
        clustering_weight : float
            Weight for clustering loss
        cluster_weight_ramp_epochs : int or None
            Number of epochs to ramp clustering weight after pretraining
        input_noise_std : float
            Std of Gaussian noise injected into normalized trajectories (denoising effect)
        min_cluster_weight_ratio : float
            Minimum ratio (relative to max weight) used to start clustering weight ramp
        verbose : bool
            Print training progress
        seed : int or None
            Optional random seed for reproducible training
        early_stop_patience : int or None
            Patience for early stopping during joint training (<=0 disables)
        min_joint_epochs_before_es : int
            Minimum number of joint epochs processed before early stopping is evaluated
        require_full_cluster_weight : bool
            If True, blocks early stopping until the clustering weight has reached
            the max target (after ramp-up and stability adjustments)
        cluster_weight_stop_tolerance : float
            Allowed relative gap (0-1) between the current clustering weight and
            the max target when require_full_cluster_weight is True
        """
        n_samples = len(X_ts)

        if seed is not None:
            seed = int(seed)
            set_global_seed(seed)
            self.random_seed = seed
        else:
            self.random_seed = getattr(self, 'random_seed', None)
        
        # Convert to tensors
        X_ts_tensor = torch.FloatTensor(X_ts).to(self.device)
        X_static_tensor = torch.FloatTensor(X_static).to(self.device)
        
        dataset = TensorDataset(X_ts_tensor, X_static_tensor)
        
        batch_size, batch_desc = self._determine_batch_size(batch_size, n_samples)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        eval_batch_size = min(max(1024, batch_size * 2), 4096)
        eval_loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False)

        if getattr(self, 'stability_monitor', None) is not None:
            self.stability_monitor.reset()
        
        collapse_counter = 0
        collapse_patience = 2
        
        def refresh_cluster_centers():
            """Use MiniBatchKMeans on current embeddings to refresh cluster centers."""
            self.eval()
            print("\n    ⚠️ 检测到聚类坍缩，重新初始化聚类中心...")
            with torch.no_grad():
                embeddings = []
                for batch_ts_eval, batch_static_eval in eval_loader:
                    _, _, _, _, _, _, z_eval, _ = \
                        self(batch_ts_eval, batch_static_eval)
                    embeddings.append(z_eval.cpu().numpy())
                embeddings = np.vstack(embeddings)
                if len(embeddings) >= self.n_clusters:
                    mb_kmeans = MiniBatchKMeans(
                        n_clusters=self.n_clusters,
                        batch_size=min(4096, len(embeddings)),
                        n_init=5,
                        random_state=self.random_seed if self.random_seed is not None else 42,
                        max_no_improvement=20
                    )
                    mb_kmeans.fit(embeddings)
                    new_centers = torch.FloatTensor(mb_kmeans.cluster_centers_).to(self.device)
                    self.clustering.clusters.data = new_centers
                    print("    ✓ 聚类中心已刷新")
                else:
                    print("    ⚠️ 样本不足，跳过重新初始化")
            self.train()
        
        # Optimizer
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        
        # Training history
        history = {
            'loss': [], 'vae_loss': [], 'cluster_loss': [],
            'ts_recon_loss': [], 'static_recon_loss': [],
            'ts_kl': [], 'static_kl': []
        }
        
        print("\n" + "="*70)
        print("Training Multimodal Attention-VAE")
        print("="*70)
        print(f"Training samples: {n_samples:,}")
        joint_epochs = max(1, epochs - pretrain_epochs)
        print(f"Epochs: {epochs} total (pretrain: {pretrain_epochs}, joint: {joint_epochs})")
        print(f"Batch size: {batch_size} ({batch_desc})")
        print(f"Learning rate: {learning_rate}")
        if input_noise_std > 0:
            print(f"Input noise std: {input_noise_std}")
        if cluster_weight_ramp_epochs is None:
            cluster_weight_ramp_epochs = joint_epochs
        else:
            cluster_weight_ramp_epochs = max(1, cluster_weight_ramp_epochs)
        print(f"Clustering weight ramp epochs: {cluster_weight_ramp_epochs}")
        max_cluster_weight = clustering_weight
        min_cluster_weight = max(0.5, clustering_weight * float(min_cluster_weight_ratio))
        cluster_weight_target = min_cluster_weight
        max_ramp_extension = max(cluster_weight_ramp_epochs, int(joint_epochs * 1.5))
        print(f"  初始聚类权重目标: {cluster_weight_target:.2f} (上限 {max_cluster_weight:.2f})")
        min_joint_epochs_before_es = max(0, int(min_joint_epochs_before_es))
        tol = float(np.clip(cluster_weight_stop_tolerance, 0.0, 0.5))
        use_early_stop = early_stop_patience is not None and early_stop_patience > 0
        patience = int(early_stop_patience) if use_early_stop else 0
        es_desc = "disabled" if not use_early_stop else (
            f"patience={patience}, min joint epochs={min_joint_epochs_before_es}, "
            f"require_full_weight={'Yes' if require_full_cluster_weight else 'No'}"
        )
        print(f"Early stopping: {es_desc}")
        print("="*70)
        
        # Phase 1: Pretrain VAE
        if pretrain_epochs > 0:
            print(f"\nPhase 1: Pretraining VAE ({pretrain_epochs} epochs)...")
            for epoch in range(pretrain_epochs):
                self.train()
                epoch_loss = 0
                
                for batch_ts, batch_static in dataloader:
                    optimizer.zero_grad()
                    noisy_ts = batch_ts
                    if input_noise_std > 0:
                        noise = torch.randn_like(batch_ts) * input_noise_std
                        noisy_ts = torch.clamp(batch_ts + noise, -5.0, 5.0)
                    
                    # Forward pass
                    ts_recon, static_recon, ts_mean, ts_logvar, static_mean, static_logvar, z, q = \
                        self(noisy_ts, batch_static)
                    
                    # Loss (no clustering)
                    total_loss, vae_loss, _, _, _, _, _ = self.compute_loss(
                        batch_ts, batch_static, ts_recon, static_recon,
                        ts_mean, ts_logvar, static_mean, static_logvar, z, q,
                        clustering_weight=0.0
                    )
                    
                    # Backward pass
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    epoch_loss += total_loss.item()
                
                if verbose and (epoch + 1) % 5 == 0:
                    print(f"  Epoch {epoch+1}/{pretrain_epochs}, Loss: {epoch_loss/len(dataloader):.4f}")
            
            print("✓ Pretraining completed")
        
        # Phase 2: Initialize clusters
        print("\nPhase 2: Initializing cluster centers...")
        self.eval()
        with torch.no_grad():
            embeddings = []
            for batch_ts, batch_static in dataloader:
                _, _, ts_mean, _, static_mean, _, z, _ = self(batch_ts, batch_static)
                embeddings.append(z.cpu().numpy())
            embeddings = np.vstack(embeddings)
            
            # K-means initialization
            from sklearn.cluster import KMeans
            kmeans = KMeans(
                n_clusters=self.n_clusters,
                n_init=20,
                random_state=self.random_seed if self.random_seed is not None else 42
            )
            kmeans.fit(embeddings)
            
            # Set cluster centers
            self.clustering.clusters.data = torch.FloatTensor(kmeans.cluster_centers_).to(self.device)
        
        print("✓ Cluster centers initialized")
        
        # Phase 3: Joint training
        print(f"\nPhase 3: Joint training ({joint_epochs} epochs)...")
        print("  使用改进的渐进式聚类权重策略...")
        print(f"  初始化聚类损失目标已降低，将依据稳定性自适应提升")
        
        best_loss_overall = float('inf')
        best_loss_for_es = float('inf')
        patience_counter = 0
        
        # Track cluster distribution stability
        prev_cluster_dist = None
        cluster_stability_window = []
        
        stable_streak = 0
        cluster_pause_epochs = 0
        sample_size = min(5000, n_samples)
        stability_threshold = 0.02 * sample_size
        
        for epoch in range(joint_epochs):
            self.train()
            epoch_losses = {k: 0.0 for k in history.keys()}
            
            # Cosine warm-up for clustering weight (starts right after pretraining)
            warmup_progress = min(1.0, (epoch + 1) / cluster_weight_ramp_epochs)
            weight_phase = (1 - np.cos(warmup_progress * np.pi)) / 2
            current_clustering_weight = cluster_weight_target * weight_phase
            if max_cluster_weight > 0:
                cluster_progress = min(1.0, current_clustering_weight / max_cluster_weight)
            else:
                cluster_progress = 0.0
            cluster_paused = False
            if cluster_pause_epochs > 0:
                cluster_paused = True
                cluster_pause_epochs -= 1
                current_clustering_weight = 0.0
                cluster_progress = 0.0
            
            # Anneal clustering temperature alongside weight ramp
            temp_start, temp_end = 2.5, 0.7
            current_temperature = temp_start + (temp_end - temp_start) * warmup_progress
            self.clustering.temperature = max(current_temperature, 0.5)
            
            for batch_ts, batch_static in dataloader:
                optimizer.zero_grad()
                noisy_ts = batch_ts
                if input_noise_std > 0:
                    noise = torch.randn_like(batch_ts) * input_noise_std
                    noisy_ts = torch.clamp(batch_ts + noise, -5.0, 5.0)
                
                # Forward pass
                ts_recon, static_recon, ts_mean, ts_logvar, static_mean, static_logvar, z, q = \
                    self(noisy_ts, batch_static)
                
                # Loss
                total_loss, vae_loss, cluster_loss, ts_recon, static_recon, ts_kl, static_kl = \
                    self.compute_loss(
                        batch_ts, batch_static, ts_recon, static_recon,
                        ts_mean, ts_logvar, static_mean, static_logvar, z, q,
                        clustering_weight=current_clustering_weight,
                        cluster_progress=cluster_progress
                    )
                
                # Backward pass
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                optimizer.step()
                
                # Record losses
                epoch_losses['loss'] += total_loss.item()
                epoch_losses['vae_loss'] += vae_loss.item()
                epoch_losses['cluster_loss'] += cluster_loss.item()
                epoch_losses['ts_recon_loss'] += ts_recon.item()
                epoch_losses['static_recon_loss'] += static_recon.item()
                epoch_losses['ts_kl'] += ts_kl.item()
                epoch_losses['static_kl'] += static_kl.item()
            
            # Average losses
            for k in epoch_losses:
                epoch_losses[k] /= len(dataloader)
                history[k].append(epoch_losses[k])
            
            # Verbose output with stability monitoring
            if verbose and (epoch + 1) % 10 == 0:
                # Get cluster distribution on a random subset
                self.eval()
                with torch.no_grad():
                    sample_idx = torch.randperm(n_samples, device=self.device)[:sample_size]
                    sample_ts = X_ts_tensor[sample_idx]
                    sample_static = X_static_tensor[sample_idx]
                    
                    _, _, _, _, _, _, _, q = self(sample_ts, sample_static)
                    soft_cluster_probs = torch.mean(q, dim=0).detach().cpu().numpy()
                    expected_counts = (soft_cluster_probs * sample_size).astype(int)
                    cluster_dist = {i: int(expected_counts[i]) for i in range(self.n_clusters)}
                    hard_assignments = torch.argmax(q, dim=1).cpu().numpy()
                    hard_dist = {i: int(np.sum(hard_assignments == i)) for i in range(self.n_clusters)}
                    
                    # Calculate cluster stability (change from previous epoch)
                    if prev_cluster_dist is not None:
                        dist_change = sum(abs(cluster_dist.get(i, 0) - prev_cluster_dist.get(i, 0)) 
                                          for i in range(self.n_clusters))
                        cluster_stability_window.append(dist_change)
                        if len(cluster_stability_window) > 5:
                            cluster_stability_window.pop(0)
                        avg_stability = np.mean(cluster_stability_window)
                        stability_trend = "稳定" if avg_stability < (0.05 * sample_size) else "波动"
                    else:
                        avg_stability = 0
                        stability_trend = "初始"
                    
                    prev_cluster_dist = cluster_dist.copy()
                    
                    # Check for mode collapse based on soft assignments
                    soft_non_empty = sum(1 for prob in soft_cluster_probs if prob > 0.02)
                    mode_collapse_warning = ""
                    if soft_non_empty < self.n_clusters:
                        mode_collapse_warning = "⚠️ 警告: 聚类坍缩!"
                        collapse_counter += 1
                        stable_streak = 0
                        print(f"    ⚠️ 检测到软聚类占比不足 ({soft_non_empty}/{self.n_clusters})，计数 {collapse_counter}/{collapse_patience}")
                        if collapse_counter >= collapse_patience:
                            refresh_cluster_centers()
                            collapse_counter = 0
                            cluster_weight_target = max(min_cluster_weight, cluster_weight_target * 0.7)
                            cluster_weight_ramp_epochs = min(max_ramp_extension, int(cluster_weight_ramp_epochs * 1.2) + 1)
                            cluster_pause_epochs = max(cluster_pause_epochs, 3)
                            print(f"    ⚠️ 调整聚类权重目标为 {cluster_weight_target:.2f}, ramp={cluster_weight_ramp_epochs}，并临时暂停聚类损失")
                    else:
                        collapse_counter = 0
                        if avg_stability < stability_threshold:
                            stable_streak += 1
                            if stable_streak >= 3 and cluster_weight_target < max_cluster_weight:
                                new_target = min(max_cluster_weight, cluster_weight_target * 1.2 + 0.5)
                                if new_target > cluster_weight_target:
                                    cluster_weight_target = new_target
                                    print(f"    ✓ 聚类稳定，提升聚类权重目标至 {cluster_weight_target:.2f}")
                                stable_streak = 0
                        else:
                            stable_streak = 0
                
                # Calculate weighted cluster loss contribution
                weighted_cluster_loss = epoch_losses['cluster_loss'] * current_clustering_weight
                
                print(f"  Epoch {epoch+1}/{joint_epochs} - "
                      f"Total: {epoch_losses['loss']:.4f}, "
                      f"VAE: {epoch_losses['vae_loss']:.4f}, "
                      f"Cluster: {epoch_losses['cluster_loss']:.6f} (加权: {weighted_cluster_loss:.4f})")
                print(f"    软聚类分布 (期望样本数): {cluster_dist}")
                print(f"    硬聚类分布: {hard_dist} {mode_collapse_warning}")
                pause_note = " | 聚类损失暂停" if cluster_paused else ""
                soft_pct = ", ".join(f"{p*100:.1f}%" for p in soft_cluster_probs)
                print(f"    聚类权重: {current_clustering_weight:.2f} (目标 {cluster_weight_target:.2f}/{max_cluster_weight:.2f}) | 稳定性: {stability_trend} (变化={int(avg_stability)}){pause_note}")
                print(f"    软聚类占比: [{soft_pct}]")
                self.train()
            
            # Early stopping with optional gating
            best_loss_overall = min(best_loss_overall, epoch_losses['loss'])
            allow_es = False
            if use_early_stop:
                allow_es = (epoch + 1) >= min_joint_epochs_before_es
                if require_full_cluster_weight and max_cluster_weight > 0:
                    target_ready = cluster_weight_target >= max_cluster_weight * (1.0 - tol)
                    weight_ready = current_clustering_weight >= max_cluster_weight * (1.0 - tol)
                    allow_es = allow_es and target_ready and weight_ready
            
            if allow_es:
                if epoch_losses['loss'] < best_loss_for_es:
                    best_loss_for_es = epoch_losses['loss']
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n  早停触发！在 joint epoch {epoch+1} 停止训练")
                    print(f"  最佳损失: {best_loss_overall:.4f}")
                    break
            else:
                patience_counter = 0
        
        print("\n" + "="*70)
        print("✓ Training completed successfully!")
        print(f"  最佳总损失: {best_loss_overall:.4f}")
        print("="*70)
        
        return history
    
    def fine_tune_clusters(self, X_ts, X_static, epochs=10, batch_size=None,
                           learning_rate=1e-3, min_cluster_share=0.04,
                           balance_push=5.0, seed=None, verbose=True):
        """
        Optional post-training fine-tuning stage that freezes the VAE and
        optimizes only the clustering head to enforce balanced hard assignments.
        """
        if epochs <= 0:
            print("\n⚠️  Cluster-only fine-tuning skipped (epochs <= 0)")
            return None
        
        if seed is not None:
            set_global_seed(seed)
        
        n_samples = len(X_ts)
        X_ts_tensor = torch.FloatTensor(X_ts).to(self.device)
        X_static_tensor = torch.FloatTensor(X_static).to(self.device)
        dataset = TensorDataset(X_ts_tensor, X_static_tensor)
        batch_size, batch_desc = self._determine_batch_size(batch_size, n_samples)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        eval_batch = min(max(1024, batch_size), 4096)
        eval_loader = DataLoader(dataset, batch_size=eval_batch, shuffle=False)
        min_cluster_share = float(np.clip(min_cluster_share, 0.0, 0.25))
        balance_push = max(0.0, float(balance_push))
        learning_rate = float(learning_rate)
        print("\n" + "="*70)
        print("启动聚类头微调 (冻结VAE参数，仅优化聚类层)")
        print(f"  Epochs: {epochs}, batch size: {batch_size} ({batch_desc})")
        print(f"  目标最小软占比: {min_cluster_share*100:.1f}% | balance push: {balance_push:.2f}")
        print("="*70)
        
        # Freeze encoders/decoders
        frozen = []
        for name, param in self.named_parameters():
            if not name.startswith('clustering'):
                frozen.append(param)
                param.requires_grad_(False)
        for param in self.clustering.parameters():
            param.requires_grad_(True)
        optimizer = torch.optim.Adam(self.clustering.parameters(), lr=learning_rate)
        prev_mode = self.training
        self.eval()
        soft_before, hard_before = self._estimate_cluster_distribution(eval_loader)
        loss_history = []
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_ts, batch_static in dataloader:
                optimizer.zero_grad()
                _, _, _, _, _, _, z, q = self(batch_ts, batch_static)
                cluster_loss = self.clustering_loss(
                    z, q, debug=False, cluster_progress=1.0
                )
                cluster_probs = q.mean(dim=0)
                balance_penalty = torch.sum(torch.relu(min_cluster_share - cluster_probs))
                loss = cluster_loss + balance_push * balance_penalty
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            loss_history.append(epoch_loss / len(dataloader))
            if verbose:
                print(f"  [Fine-tune] Epoch {epoch+1}/{epochs} loss={loss_history[-1]:.6f}")
                if (epoch + 1) % max(1, epochs // 2) == 0 or epoch == epochs - 1:
                    soft_probs, hard_probs = self._estimate_cluster_distribution(eval_loader)
                    soft_desc = ", ".join(f"{p*100:.1f}%" for p in soft_probs)
                    hard_desc = ", ".join(f"{p*100:.1f}%" for p in hard_probs)
                    print(f"    软占比: [{soft_desc}] | 硬占比: [{hard_desc}]")
        soft_after, hard_after = self._estimate_cluster_distribution(eval_loader)
        print("✓ 聚类头微调完成")
        soft_desc = ", ".join(f"{p*100:.1f}%" for p in soft_after)
        hard_desc = ", ".join(f"{p*100:.1f}%" for p in hard_after)
        print(f"  最终软占比: [{soft_desc}] | 最终硬占比: [{hard_desc}]")
        # Restore grad flags and mode
        for param in frozen:
            param.requires_grad_(True)
        if prev_mode:
            self.train()
        return {
            'loss_history': loss_history,
            'soft_before': soft_before.tolist(),
            'soft_after': soft_after.tolist(),
            'hard_before': hard_before.tolist(),
            'hard_after': hard_after.tolist()
        }

    def _estimate_cluster_distribution(self, loader):
        """Utility to compute dataset-level soft/hard cluster occupancy."""
        total = 0
        soft_sum = torch.zeros(self.n_clusters, device=self.device)
        hard_sum = torch.zeros(self.n_clusters, device=self.device)
        with torch.no_grad():
            for batch_ts, batch_static in loader:
                outputs = self(batch_ts, batch_static)
                if isinstance(outputs, tuple):
                    q = outputs[-1]
                else:
                    raise RuntimeError("Unexpected model output when estimating cluster distribution")
                batch_size = q.size(0)
                total += batch_size
                soft_sum += q.sum(dim=0)
                hard_assign = torch.argmax(q, dim=1)
                hard_sum += torch.bincount(hard_assign, minlength=self.n_clusters).float()
        if total == 0:
            total = 1
        soft_probs = (soft_sum / total).detach().cpu().numpy()
        hard_probs = (hard_sum / total).detach().cpu().numpy()
        return soft_probs, hard_probs

    def get_embeddings(self, X_ts, X_static, batch_size=512):
        """Get fused latent embeddings for data (batch-processed to avoid OOM)"""
        self.eval()
        embeddings_list = []
        
        n_samples = len(X_ts)
        
        with torch.no_grad():
            for i in range(0, n_samples, batch_size):
                batch_end = min(i + batch_size, n_samples)
                
                X_ts_batch = torch.FloatTensor(X_ts[i:batch_end]).to(self.device)
                X_static_batch = torch.FloatTensor(X_static[i:batch_end]).to(self.device)
                
                _, _, _, _, _, _, z, _ = self(X_ts_batch, X_static_batch)
                embeddings_list.append(z.detach().cpu().numpy())
                
                # Clear cache
                del X_ts_batch, X_static_batch, z
                torch.cuda.empty_cache()
        
        return np.vstack(embeddings_list)
    
    def predict_clusters(self, X_ts, X_static, batch_size=512):
        """Predict cluster assignments (with batch processing to avoid OOM)"""
        self.eval()
        clusters_list = []
        
        n_samples = len(X_ts)
        
        with torch.no_grad():
            for i in range(0, n_samples, batch_size):
                batch_end = min(i + batch_size, n_samples)
                
                X_ts_batch = torch.FloatTensor(X_ts[i:batch_end]).to(self.device)
                X_static_batch = torch.FloatTensor(X_static[i:batch_end]).to(self.device)
                
                _, _, _, _, _, _, _, q = self(X_ts_batch, X_static_batch)
                clusters = torch.argmax(q, dim=1)
                clusters_list.append(clusters.cpu().numpy())
                
                # Clear cache
                del X_ts_batch, X_static_batch, q, clusters
                torch.cuda.empty_cache()
        
        return np.concatenate(clusters_list)
    
    def get_attention_weights(self, X_ts, X_static, batch_size=512):
        """Get attention weights for interpretability (with batch processing to avoid OOM)"""
        self.eval()
        attention_list = []
        
        n_samples = len(X_ts)
        
        with torch.no_grad():
            for i in range(0, n_samples, batch_size):
                batch_end = min(i + batch_size, n_samples)
                
                X_ts_batch = torch.FloatTensor(X_ts[i:batch_end]).to(self.device)
                X_static_batch = torch.FloatTensor(X_static[i:batch_end]).to(self.device)
                
                _, _, _, _, _, _, _, _, attention_weights = \
                    self(X_ts_batch, X_static_batch, return_attention=True)
                
                attention_list.append(attention_weights.cpu().numpy())
                
                # Clear cache
                del X_ts_batch, X_static_batch, attention_weights
                torch.cuda.empty_cache()
        
        return np.vstack(attention_list)


def evaluate_clustering(embeddings, labels, n_clusters=None,
                        reference_binary=None, reference_name=None,
                        reference_threshold=None):
    """Evaluate clustering quality"""
    if n_clusters is None:
        n_clusters = len(np.unique(labels))
    
    print("\n" + "="*80)
    print("Clustering Evaluation")
    print("="*80)
    
    print(f"\nEvaluating Multimodal VAE Embeddings + K-means clustering...")
    print(f"  Number of clusters: {n_clusters}")
    
    # Cluster distribution
    unique, counts = np.unique(labels, return_counts=True)
    cluster_dist = dict(zip(unique.astype(int), counts.astype(int)))
    print(f"  Cluster distribution: {cluster_dist}")
    
    # Check if we have enough clusters
    if n_clusters < 2:
        print("  ⚠️  警告: 只发现1个聚类，无法计算Silhouette等指标")
        return
    
    # Compute metrics
    silhouette = silhouette_score(embeddings, labels)
    davies_bouldin = davies_bouldin_score(embeddings, labels)
    calinski_harabasz = calinski_harabasz_score(embeddings, labels)
    
    print(f"  Silhouette Score:        {silhouette:.4f}")
    print(f"  Davies-Bouldin Index:    {davies_bouldin:.4f}")
    print(f"  Calinski-Harabasz Index: {calinski_harabasz:.2f}")
    
    if reference_binary is not None:
        reference_binary = np.asarray(reference_binary).astype(int)
        if len(reference_binary) != len(labels):
            print("\n  ⚠️  Reference labels length mismatch. Skipping Jaccard computation.")
            return
        
        if reference_name is None:
            reference_name = "reference outcome"
        
        print(f"\nJaccard Similarity vs {reference_name}:")
        global_rate = reference_binary.mean()
        print(f"  Positive prevalence: {global_rate*100:.1f}% "
              f"(threshold: {100*(reference_threshold if reference_threshold is not None else global_rate):.1f}%)")
        
        if reference_threshold is None:
            threshold = global_rate
        else:
            threshold = reference_threshold
        
        cluster_predictions = np.zeros_like(reference_binary)
        cluster_jaccards = {}
        best_cluster = None
        best_jaccard = -1.0
        
        for cluster_id in unique:
            cluster_mask = (labels == cluster_id)
            if not np.any(cluster_mask):
                continue
            
            binary_mask = cluster_mask.astype(int)
            jaccard = jaccard_score(reference_binary, binary_mask)
            positive_share = reference_binary[cluster_mask].mean()
            cluster_jaccards[int(cluster_id)] = (jaccard, positive_share)
            
            if positive_share >= threshold:
                cluster_predictions[cluster_mask] = 1
            
            if jaccard > best_jaccard:
                best_jaccard = jaccard
                best_cluster = int(cluster_id)
        
        for cluster_id in sorted(cluster_jaccards.keys()):
            jaccard, positive_share = cluster_jaccards[cluster_id]
            print(f"  Cluster {cluster_id}: Jaccard={jaccard:.4f} | "
                  f"Positive share={positive_share*100:.1f}%")
        
        overall_jaccard = jaccard_score(reference_binary, cluster_predictions)
        print(f"\n  Best matching cluster: {best_cluster} (Jaccard={best_jaccard:.4f})")
        print(f"  Cluster-informed prediction Jaccard: {overall_jaccard:.4f}")
