"""
Attention-based Variational Autoencoder for Patient Clustering
================================================================

This module implements a novel deep learning architecture combining:
1. Variational Autoencoder (VAE) for dimensionality reduction
2. Multi-head attention mechanism for interpretable feature importance
3. Deep clustering layer for patient stratification

Architecture:
    Input (time series) → BiLSTM → Attention → VAE → Clustering Layer

Key Features:
- End-to-end training of representation learning and clustering
- Interpretable attention weights reveal feature importance
- Probabilistic embedding for uncertainty quantification

References:
    - Kingma & Welling (2013). Auto-Encoding Variational Bayes. ICLR.
    - Xie et al. (2016). Unsupervised Deep Embedding for Clustering Analysis. ICML.
    
Author: Research Team
Date: 2025-10
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention Layer for feature importance learning.
    
    This layer computes attention weights for each feature at each time step,
    allowing the model to focus on the most relevant information.
    
    Parameters:
    -----------
    embed_dim : int
        Dimensionality of input features
    num_heads : int
        Number of attention heads (default: 4)
    dropout : float
        Dropout rate for attention weights
    """
    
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
        """
        Apply multi-head attention.
        
        Parameters:
        -----------
        x : tensor, shape (batch, seq_len, embed_dim)
            Input features
        
        Returns:
        --------
        output : tensor
            Attention-weighted features
        attention_weights : tensor (optional)
            Attention scores for interpretability
        """
        # Self-attention
        attended, attention_weights = self.attention(
            x, x, x,
            need_weights=return_attention_scores,
            average_attn_weights=False  # Get per-head weights
        )
        
        # Residual connection and normalization
        output = self.layer_norm(x + attended)
        
        if return_attention_scores:
            return output, attention_weights
        return output


class ClusteringLayer(nn.Module):
    """
    Soft clustering layer using Student's t-distribution.
    
    This layer learns cluster centers and assigns soft membership probabilities
    to each sample based on similarity to cluster centers.
    
    Parameters:
    -----------
    n_clusters : int
        Number of clusters
    latent_dim : int
        Dimensionality of latent space
    alpha : float
        Degrees of freedom for Student's t-distribution (default: 1.0)
    
    References:
    -----------
    Xie et al. (2016). Unsupervised Deep Embedding for Clustering Analysis.
    """
    
    def __init__(self, n_clusters, latent_dim, alpha=0.5):  # 降低alpha从1.0到0.5，使分布更尖锐
        super(ClusteringLayer, self).__init__()
        self.n_clusters = n_clusters
        self.latent_dim = latent_dim
        self.alpha = alpha
        
        # Initialize cluster centers
        self.clusters = nn.Parameter(
            torch.Tensor(n_clusters, latent_dim)
        )
        nn.init.xavier_uniform_(self.clusters)
    
    def forward(self, z):
        """
        Compute soft cluster assignments using Student's t-distribution.
        
        q_ij = (1 + ||z_i - μ_j||²/α)^(-(α+1)/2) / Σ_j(...)
        
        Parameters:
        -----------
        z : tensor, shape (batch_size, latent_dim)
            Latent representations
        
        Returns:
        --------
        q : tensor, shape (batch_size, n_clusters)
            Soft cluster assignment probabilities
        """
        # Compute squared Euclidean distance to each cluster
        # z: (batch_size, latent_dim)
        # clusters: (n_clusters, latent_dim)
        z_expanded = z.unsqueeze(1)  # (batch_size, 1, latent_dim)
        clusters_expanded = self.clusters.unsqueeze(0)  # (1, n_clusters, latent_dim)
        
        distances = torch.sum(
            (z_expanded - clusters_expanded) ** 2,
            dim=2
        )  # (batch_size, n_clusters)
        
        # Student's t-distribution kernel
        q = 1.0 / (1.0 + distances / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        q = q / q.sum(dim=1, keepdim=True)
        
        return q


class Encoder(nn.Module):
    """
    Encoder network: Input → BiLSTM → Attention → LSTM → Dense → (z_mean, z_log_var)
    """
    
    def __init__(self, n_timesteps, n_features, latent_dim, lstm_units=64, 
                 attention_heads=4, dropout=0.2):
        super(Encoder, self).__init__()
        
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.latent_dim = latent_dim
        
        # Bidirectional LSTM for temporal feature extraction
        self.bilstm1 = nn.LSTM(
            input_size=n_features,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        # Multi-head attention layer
        self.attention = MultiHeadAttention(
            embed_dim=lstm_units * 2,  # BiLSTM outputs 2*lstm_units
            num_heads=attention_heads,
            dropout=dropout
        )
        
        # Second LSTM layer
        self.lstm2 = nn.LSTM(
            input_size=lstm_units * 2,
            hidden_size=lstm_units // 2,
            num_layers=1,
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        # Dense layers before latent space
        self.fc1 = nn.Linear(lstm_units // 2, 64)
        self.dropout1 = nn.Dropout(dropout)
        
        # Latent distribution parameters
        self.fc_mean = nn.Linear(64, latent_dim)
        self.fc_log_var = nn.Linear(64, latent_dim)
    
    def forward(self, x):
        """
        Forward pass through encoder.
        
        Parameters:
        -----------
        x : tensor, shape (batch, n_timesteps, n_features)
        
        Returns:
        --------
        z_mean : tensor, shape (batch, latent_dim)
        z_log_var : tensor, shape (batch, latent_dim)
        z : tensor, shape (batch, latent_dim) - sampled latent vector
        attention_weights : tensor - attention scores
        """
        # BiLSTM
        x, _ = self.bilstm1(x)  # (batch, n_timesteps, lstm_units*2)
        
        # Attention
        x, attention_weights = self.attention(x, return_attention_scores=True)
        
        # Second LSTM
        x, (h_n, _) = self.lstm2(x)
        x = h_n[-1]  # Take last hidden state (batch, lstm_units//2)
        
        # Dense layers
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        
        # Latent parameters
        z_mean = self.fc_mean(x)
        z_log_var = self.fc_log_var(x)
        
        # Reparameterization trick
        z = self.reparameterize(z_mean, z_log_var)
        
        return z_mean, z_log_var, z, attention_weights
    
    def reparameterize(self, mean, log_var):
        """
        Reparameterization trick: z = μ + σ * ε, where ε ~ N(0, 1)
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std


class Decoder(nn.Module):
    """
    Decoder network: z → Dense → Reshape → LSTM → BiLSTM → Output
    """
    
    def __init__(self, n_timesteps, n_features, latent_dim, lstm_units=64, dropout=0.2):
        super(Decoder, self).__init__()
        
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.lstm_units = lstm_units
        
        # Expand from latent space
        self.fc1 = nn.Linear(latent_dim, 32)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, n_timesteps * (lstm_units // 2))
        
        # LSTM layers for temporal reconstruction
        self.lstm = nn.LSTM(
            input_size=lstm_units // 2,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        self.bilstm = nn.LSTM(
            input_size=lstm_units,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        # Output layer
        self.fc_out = nn.Linear(lstm_units * 2, n_features)
    
    def forward(self, z):
        """
        Forward pass through decoder.
        
        Parameters:
        -----------
        z : tensor, shape (batch, latent_dim)
        
        Returns:
        --------
        reconstructed : tensor, shape (batch, n_timesteps, n_features)
        """
        batch_size = z.size(0)
        
        # Expand to sequence
        x = F.relu(self.fc1(z))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = x.view(batch_size, self.n_timesteps, self.lstm_units // 2)
        
        # LSTM layers
        x, _ = self.lstm(x)
        x, _ = self.bilstm(x)
        
        # Output projection
        reconstructed = self.fc_out(x)
        
        return reconstructed


class AttentionVAE(nn.Module):
    """
    Attention-based Variational Autoencoder for temporal clustering.
    
    This class implements a complete VAE architecture with:
    - BiLSTM encoder for temporal feature extraction
    - Multi-head attention for interpretable feature selection
    - Variational latent space for robust representations
    - Soft clustering layer for patient stratification
    
    Parameters:
    -----------
    n_timesteps : int
        Number of time steps in the input sequence
    n_features : int
        Number of features per time step
    latent_dim : int
        Dimensionality of the latent space
    n_clusters : int
        Number of clusters for patient stratification
    lstm_units : int
        Number of units in LSTM layers
    attention_heads : int
        Number of attention heads
    
    Example:
    --------
    >>> model = AttentionVAE(n_timesteps=10, n_features=12, n_clusters=5)
    >>> history = model.train(train_loader, epochs=100)
    >>> clusters = model.predict_clusters(X_test)
    """
    
    def __init__(
        self,
        n_timesteps=10,
        n_features=12,
        latent_dim=16,
        n_clusters=5,
        lstm_units=64,
        attention_heads=4,
        dropout=0.2,
        device=None
    ):
        super(AttentionVAE, self).__init__()
        
        self.n_timesteps = n_timesteps
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        self.lstm_units = lstm_units
        self.attention_heads = attention_heads
        self.dropout = dropout
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # Build model
        self.encoder = Encoder(
            n_timesteps=n_timesteps,
            n_features=n_features,
            latent_dim=latent_dim,
            lstm_units=lstm_units,
            attention_heads=attention_heads,
            dropout=dropout
        )
        
        self.decoder = Decoder(
            n_timesteps=n_timesteps,
            n_features=n_features,
            latent_dim=latent_dim,
            lstm_units=lstm_units,
            dropout=dropout
        )
        
        self.clustering_layer = ClusteringLayer(
            n_clusters=n_clusters,
            latent_dim=latent_dim
        )
        
        self.to(self.device)
        self.history = None
        
        # Print model info
        total_params = sum(p.numel() for p in self.parameters())
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        decoder_params = sum(p.numel() for p in self.decoder.parameters())
        
        print(f"✓ Model built successfully on {self.device}")
        print(f"  - Encoder parameters: {encoder_params:,}")
        print(f"  - Decoder parameters: {decoder_params:,}")
        print(f"  - Total parameters: {total_params:,}")
    
    def forward(self, x):
        """
        Forward pass through complete model.
        
        Returns:
        --------
        reconstructed : reconstructed input
        cluster_prob : soft cluster probabilities
        z_mean : latent mean
        z_log_var : latent log variance
        attention_weights : attention scores
        """
        z_mean, z_log_var, z, attention_weights = self.encoder(x)
        reconstructed = self.decoder(z)
        cluster_prob = self.clustering_layer(z_mean)
        
        return reconstructed, cluster_prob, z_mean, z_log_var, attention_weights
    
    def vae_loss(self, x, x_recon, z_mean, z_log_var):
        """
        Compute VAE loss = Reconstruction loss + KL divergence.
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(x_recon, x, reduction='sum') / x.size(0)
        
        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + z_log_var - z_mean.pow(2) - z_log_var.exp())
        kl_loss = kl_loss / x.size(0)
        
        return recon_loss + kl_loss, recon_loss, kl_loss
    
    def clustering_loss(self, q):
        """
        Compute clustering loss using KL divergence with target distribution.
        
        Target distribution emphasizes high confidence assignments:
        p_ij = q_ij² / Σ_i q_ij² / Σ_j (...)
        """
        # 数值稳定性改进
        eps = 1e-8
        
        # Clip q to avoid numerical issues
        q = torch.clamp(q, min=eps, max=1.0)
        
        # Target distribution - 使用平方
        weight = q ** 2 / (q.sum(dim=0, keepdim=True) + eps)
        p = weight / (weight.sum(dim=1, keepdim=True) + eps)
        
        # Clip p as well
        p = torch.clamp(p, min=eps, max=1.0)
        
        # KL divergence: KL(p||q) = Σ p * log(p/q)
        kl_div = torch.sum(p * torch.log(p / q), dim=1).mean()
        
        # Ensure non-negative
        kl_div = torch.clamp(kl_div, min=0.0)
        
        return kl_div

    
    def train_model(
        self,
        X_train,
        epochs=100,
        batch_size=256,
        learning_rate=0.001,
        clustering_weight=0.1,
        pretrain_epochs=20,
        verbose=True
    ):
        """
        Train the Attention-VAE model.
        
        Training strategy:
        1. Pretrain VAE without clustering (pretrain_epochs)
        2. Initialize cluster centers using k-means
        3. Joint training of VAE and clustering
        
        Parameters:
        -----------
        X_train : array, shape (n_samples, n_timesteps, n_features)
            Training data
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        learning_rate : float
            Learning rate for Adam optimizer
        clustering_weight : float
            Weight for clustering loss (default: 0.1)
        pretrain_epochs : int
            Epochs for VAE pretraining
        verbose : bool
            Print training progress
        
        Returns:
        --------
        history : dict
            Training history with losses
        """
        print("\n" + "="*70)
        print("Training Attention-VAE")
        print("="*70)
        print(f"Training samples: {len(X_train):,}")
        print(f"Epochs: {epochs} (pretrain: {pretrain_epochs})")
        print(f"Batch size: {batch_size}")
        print(f"Learning rate: {learning_rate}")
        print("="*70 + "\n")
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        dataset = TensorDataset(X_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Optimizer
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        
        # Training history
        history = {
            'total_loss': [],
            'vae_loss': [],
            'cluster_loss': [],
            'reconstruction_loss': [],
            'kl_loss': []
        }
        
        # Phase 1: Pretrain VAE
        if pretrain_epochs > 0:
            print(f"Phase 1: Pretraining VAE ({pretrain_epochs} epochs)...")
            self.train()
            
            for epoch in range(pretrain_epochs):
                epoch_losses = []
                
                for batch in dataloader:
                    x = batch[0]
                    
                    optimizer.zero_grad()
                    
                    # Forward pass
                    recon, _, z_mean, z_log_var, _ = self(x)
                    
                    # Only VAE loss during pretraining
                    loss, recon_loss, kl_loss = self.vae_loss(x, recon, z_mean, z_log_var)
                    
                    # Backward pass
                    loss.backward()
                    optimizer.step()
                    
                    epoch_losses.append(loss.item())
                
                if verbose and (epoch + 1) % 5 == 0:
                    print(f"  Epoch {epoch+1}/{pretrain_epochs}, Loss: {np.mean(epoch_losses):.4f}")
            
            print("✓ Pretraining completed\n")
        
        # Phase 2: Initialize cluster centers using k-means
        print("Phase 2: Initializing cluster centers...")
        
        self.eval()
        with torch.no_grad():
            _, _, z_mean_init, _, _ = self(X_tensor)
            z_mean_np = z_mean_init.cpu().numpy()
        
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=20)
        kmeans.fit(z_mean_np)
        
        # Set initial cluster centers
        self.clustering_layer.clusters.data = torch.FloatTensor(
            kmeans.cluster_centers_
        ).to(self.device)
        
        print("✓ Cluster centers initialized\n")
        
        # Phase 3: Joint training with progressive clustering weight
        print(f"Phase 3: Joint training ({epochs} epochs)...")
        print(f"  使用渐进式聚类权重策略...")
        self.train()
        
        # 早停参数
        best_loss = float('inf')
        patience = 30
        patience_counter = 0
        
        for epoch in range(epochs):
            epoch_total_loss = []
            epoch_vae_loss = []
            epoch_cluster_loss = []
            epoch_recon_loss = []
            epoch_kl_loss = []
            
            # 渐进式聚类权重：从0.1逐渐增加到目标值
            # 前50个epoch线性增加，之后保持不变
            if epoch < 50:
                current_clustering_weight = clustering_weight * (epoch + 1) / 50.0
            else:
                current_clustering_weight = clustering_weight
            
            for batch in dataloader:
                x = batch[0]
                
                optimizer.zero_grad()
                
                # Forward pass
                recon, cluster_prob, z_mean, z_log_var, _ = self(x)
                
                # VAE loss
                vae_loss_val, recon_loss, kl_loss = self.vae_loss(x, recon, z_mean, z_log_var)
                
                # Clustering loss
                cluster_loss_val = self.clustering_loss(cluster_prob)
                
                # Total loss - 使用当前的聚类权重
                total_loss = vae_loss_val + current_clustering_weight * cluster_loss_val
                
                # Backward pass
                total_loss.backward()
                
                # 梯度裁剪防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                epoch_total_loss.append(total_loss.item())
                epoch_vae_loss.append(vae_loss_val.item())
                epoch_cluster_loss.append(cluster_loss_val.item())
                epoch_recon_loss.append(recon_loss.item())
                epoch_kl_loss.append(kl_loss.item())
            
            # Record history
            history['total_loss'].append(np.mean(epoch_total_loss))
            history['vae_loss'].append(np.mean(epoch_vae_loss))
            history['cluster_loss'].append(np.mean(epoch_cluster_loss))
            history['reconstruction_loss'].append(np.mean(epoch_recon_loss))
            history['kl_loss'].append(np.mean(epoch_kl_loss))
            
            if verbose and (epoch + 1) % 10 == 0:
                # 获取当前聚类分布
                self.eval()
                with torch.no_grad():
                    _, cluster_prob_eval, _, _, _ = self(X_tensor[:1000])  # 采样1000个
                    cluster_pred = cluster_prob_eval.argmax(dim=1).cpu().numpy()
                    unique, counts = np.unique(cluster_pred, return_counts=True)
                    cluster_dist = {int(k): int(v) for k, v in zip(unique, counts)}
                self.train()
                
                print(f"  Epoch {epoch+1}/{epochs} - "
                      f"Total: {history['total_loss'][-1]:.4f}, "
                      f"VAE: {history['vae_loss'][-1]:.4f}, "
                      f"Cluster: {history['cluster_loss'][-1]:.6f}, "
                      f"Recon: {history['reconstruction_loss'][-1]:.4f}, "
                      f"KL: {history['kl_loss'][-1]:.4f}")
                print(f"    聚类分布 (样本1000): {cluster_dist}")
                print(f"    当前聚类权重: {current_clustering_weight:.2f}, "
                      f"损失贡献: {history['cluster_loss'][-1] * current_clustering_weight:.4f}")
            
            # 早停检查
            current_loss = history['total_loss'][-1]
            if current_loss < best_loss:
                best_loss = current_loss
                patience_counter = 0
                # 保存最佳模型状态
                best_model_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\n  早停触发！在 epoch {epoch+1} 停止训练")
                print(f"  最佳损失: {best_loss:.4f}")
                # 恢复最佳模型
                self.load_state_dict({k: v.to(self.device) for k, v in best_model_state.items()})
                break
        
        print("\n" + "="*70)
        print("✓ Training completed successfully!")
        print(f"  最佳总损失: {best_loss:.4f}")
        print("="*70 + "\n")
        
        self.history = history
        return history
    
    def predict_clusters(self, X):
        """
        Predict cluster assignments for new data.
        
        Parameters:
        -----------
        X : array, shape (n_samples, n_timesteps, n_features)
            Input data
        
        Returns:
        --------
        clusters : array, shape (n_samples,)
            Hard cluster assignments
        probabilities : array, shape (n_samples, n_clusters)
            Soft cluster probabilities
        """
        self.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            _, cluster_prob, _, _, _ = self(X_tensor)
            
            clusters = cluster_prob.argmax(dim=1).cpu().numpy()
            probabilities = cluster_prob.cpu().numpy()
        
        return clusters, probabilities
    
    def get_embeddings(self, X):
        """
        Extract latent embeddings for visualization or downstream tasks.
        
        Parameters:
        -----------
        X : array, shape (n_samples, n_timesteps, n_features)
            Input data
        
        Returns:
        --------
        embeddings : array, shape (n_samples, latent_dim)
            Latent space representations
        """
        self.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            z_mean, _, _, _ = self.encoder(X_tensor)
            return z_mean.cpu().numpy()
    
    def get_attention_weights(self, X):
        """
        Extract attention weights for interpretability.
        
        Parameters:
        -----------
        X : array, shape (n_samples, n_timesteps, n_features)
            Input data
        
        Returns:
        --------
        attention_weights : array
            Attention weights showing feature importance
        """
        self.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            _, _, _, _, attention_weights = self(X_tensor)
            return attention_weights.cpu().numpy()
    
    def save(self, filepath):
        """Save model to disk"""
        filepath = Path(filepath)
        filepath.mkdir(parents=True, exist_ok=True)
        
        # Save model state
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'n_timesteps': self.n_timesteps,
                'n_features': self.n_features,
                'latent_dim': self.latent_dim,
                'n_clusters': self.n_clusters,
                'lstm_units': self.lstm_units,
                'attention_heads': self.attention_heads,
                'dropout': self.dropout,
                'history': self.history
            }
        }, filepath / 'vae_model.pt')
        
        print(f"✓ Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath, device=None):
        """Load model from disk"""
        filepath = Path(filepath)
        
        # Load checkpoint
        checkpoint = torch.load(
            filepath / 'vae_model.pt',
            map_location='cpu' if device is None else device
        )
        
        config = checkpoint['config']
        
        # Create model
        model = cls(
            n_timesteps=config['n_timesteps'],
            n_features=config['n_features'],
            latent_dim=config['latent_dim'],
            n_clusters=config['n_clusters'],
            lstm_units=config['lstm_units'],
            attention_heads=config['attention_heads'],
            dropout=config['dropout'],
            device=device
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.history = config['history']
        
        print(f"✓ Model loaded from {filepath}")
        return model


def evaluate_clustering(X, labels, name="Attention-VAE"):
    """
    Evaluate clustering quality using multiple metrics.
    
    Parameters:
    -----------
    X : array
        Feature matrix
    labels : array
        Cluster assignments
    name : str
        Name for display
    
    Returns:
    --------
    metrics : dict
        Dictionary of evaluation metrics
    """
    print(f"\nEvaluating {name} clustering...")
    
    # Reshape X for metrics if needed
    if len(X.shape) == 3:
        X_flat = X.reshape(X.shape[0], -1)
    else:
        X_flat = X
    
    metrics = {}
    
    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    metrics['cluster_sizes'] = dict(zip(unique, counts))
    n_clusters = len(unique)
    
    print(f"  Number of clusters: {n_clusters}")
    print(f"  Cluster distribution: {metrics['cluster_sizes']}")
    
    # Only compute metrics if we have at least 2 clusters
    if n_clusters >= 2:
        # Silhouette score
        metrics['silhouette'] = silhouette_score(X_flat, labels)
        
        # Davies-Bouldin index
        metrics['davies_bouldin'] = davies_bouldin_score(X_flat, labels)
        
        # Calinski-Harabasz index
        metrics['calinski_harabasz'] = calinski_harabasz_score(X_flat, labels)
        
        print(f"  Silhouette Score:        {metrics['silhouette']:.4f}")
        print(f"  Davies-Bouldin Index:    {metrics['davies_bouldin']:.4f}")
        print(f"  Calinski-Harabasz Index: {metrics['calinski_harabasz']:.2f}")
    else:
        print(f"  ⚠️ Only {n_clusters} cluster(s) found - clustering failed!")
        print(f"  Skipping silhouette and other metrics...")
        metrics['silhouette'] = None
        metrics['davies_bouldin'] = None
        metrics['calinski_harabasz'] = None
    
    return metrics


# Example usage
if __name__ == '__main__':
    # This is a demonstration - actual data should be loaded from processed files
    print("Attention-VAE Model Module (PyTorch)")
    print("=" * 70)
    print("\nThis module provides the Attention-VAE architecture using PyTorch.")
    print("Import and use in your main pipeline script.")
    print("\nExample:")
    print("  from src.attention_vae import AttentionVAE")
    print("  model = AttentionVAE(n_timesteps=10, n_features=2, n_clusters=5)")
    print("  history = model.train_model(X_train, epochs=100)")
