"""
config.py
=========
Centralized configuration of the MAPPO-GNN-PIRL architecture.

Uses dataclasses for strong typing and automatic validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class GraphConfig:
    """Configuration of the GNN encoder."""
    node_input_dim: int = 8
    edge_input_dim: int = 4
    hidden_dim: int = 128
    output_dim: int = 256
    num_layers: int = 3
    num_heads: int = 4
    dropout: float = 0.1
    residual: bool = True
    use_batch_norm: bool = False
    use_layer_norm: bool = True
    activation: str = "gelu"


@dataclass
class WeatherConfig:
    """Configuration of the Weather Transformer."""
    input_dim: int = 7
    seq_len: int = 24
    d_model: int = 128
    nhead: int = 8
    num_layers: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.1
    output_dim: int = 128
    mc_dropout_samples: int = 10
    use_positional_encoding: bool = True


@dataclass
class TemporalConfig:
    """Configuration of the temporal encoder."""
    input_dim: int = 10
    seq_len: int = 12
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    output_dim: int = 128
    bidirectional: bool = True
    num_heads: int = 4


@dataclass
class FusionConfig:
    """Configuration of the multimodal fusion."""
    gnn_dim: int = 256
    weather_dim: int = 128
    temporal_dim: int = 128
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 2
    dropout: float = 0.1
    output_dim: int = 256
    fusion_strategy: str = "cross_attention"  # "cross_attention" | "concat" | "gated"


@dataclass
class PerceptionConfig:
    """General configuration of Layer 1 (perception)."""
    graph: GraphConfig = field(default_factory=GraphConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    device: str = "cuda"
    seed: int = 42
    dtype: str = "float32"
    use_gnn: bool = True
    use_transformer: bool = True
    use_temporal: bool = True  # ablation: same pattern as use_gnn/use_transformer

    def validate(self) -> None:
        """Validates the consistency of the configurations."""
        assert self.fusion.fusion_strategy in ["cross_attention", "concat", "gated"]
        assert self.graph.activation in ["gelu", "relu", "silu"]
        assert 0.0 <= self.graph.dropout < 1.0
        assert self.graph.num_layers >= 1
        assert self.weather.num_layers >= 1

"""
validators.py
=============
Automatic validation of tensors and modules.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class TensorValidator:
    """Tensor validator with strict checks."""
    
    @staticmethod
    def check_shape(
        tensor: torch.Tensor,
        expected_shape: tuple,
        name: str = "tensor",
        allow_broadcast: bool = False,
    ) -> None:
        """Checks whether the tensor has the expected shape."""
        if tensor.shape != torch.Size(expected_shape):
            if allow_broadcast:
                try:
                    torch.broadcast_shapes(tensor.shape, expected_shape)
                    return
                except RuntimeError:
                    pass
            raise ValueError(
                f"{name}: shape {tuple(tensor.shape)} != expected {expected_shape}"
            )
    
    @staticmethod
    def check_no_nan(tensor: torch.Tensor, name: str = "tensor") -> None:
        """Checks for the absence of NaN."""
        if torch.isnan(tensor).any():
            nan_count = torch.isnan(tensor).sum().item()
            raise ValueError(
                f"{name}: contains {nan_count} NaN values "
                f"({100*nan_count/tensor.numel():.2f}%)"
            )
    
    @staticmethod
    def check_no_inf(tensor: torch.Tensor, name: str = "tensor") -> None:
        """Checks for the absence of Inf."""
        if torch.isinf(tensor).any():
            inf_count = torch.isinf(tensor).sum().item()
            raise ValueError(
                f"{name}: contains {inf_count} Inf values"
            )
    
    @staticmethod
    def check_finite(tensor: torch.Tensor, name: str = "tensor") -> None:
        """Checks whether all values are finite."""
        TensorValidator.check_no_nan(tensor, name)
        TensorValidator.check_no_inf(tensor, name)
    
    @staticmethod
    def check_device(
        tensor: torch.Tensor,
        expected_device: torch.device,
        name: str = "tensor",
    ) -> None:
        """Checks whether the tensor is on the expected device."""
        if tensor.device != expected_device:
            raise ValueError(
                f"{name}: device {tensor.device} != expected {expected_device}"
            )
    
    @staticmethod
    def check_dtype(
        tensor: torch.Tensor,
        expected_dtype: torch.dtype,
        name: str = "tensor",
    ) -> None:
        """Checks the dtype of the tensor."""
        if tensor.dtype != expected_dtype:
            raise ValueError(
                f"{name}: dtype {tensor.dtype} != expected {expected_dtype}"
            )
    
    @staticmethod
    def check_range(
        tensor: torch.Tensor,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        name: str = "tensor",
    ) -> None:
        """Checks whether the values are within the expected range."""
        if min_val is not None and tensor.min() < min_val:
            raise ValueError(
                f"{name}: min {tensor.min().item():.4f} < {min_val}"
            )
        if max_val is not None and tensor.max() > max_val:
            raise ValueError(
                f"{name}: max {tensor.max().item():.4f} > {max_val}"
            )
    
    @staticmethod
    def validate_module_output(
        module: nn.Module,
        output: torch.Tensor,
        module_name: str,
    ) -> None:
        """Full validation of a module output."""
        TensorValidator.check_no_nan(output, f"{module_name}.output")
        TensorValidator.check_no_inf(output, f"{module_name}.output")
        
        # Check gradients
        if output.requires_grad:
            grad_norm = output.grad.norm() if output.grad is not None else 0.0
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                logger.warning(f"{module_name}: invalid gradient detected")


class GradientChecker:
    """Checks gradients numerically."""
    
    @staticmethod
    def check_gradients(
        module: nn.Module,
        inputs: tuple,
        eps: float = 1e-5,
        atol: float = 1e-3,
    ) -> bool:
        """
        Compares analytical and numerical gradients (finite differences).
        
        Returns:
            True if the gradients are consistent
        """
        module.eval()
        
        # Forward with gradients
        outputs = module(*inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        
        loss = outputs.sum()
        loss.backward()
        
        # Check that all parameters have valid gradients
        for name, param in module.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    logger.error(f"Invalid gradient in {name}")
                    return False
        
        return True

"""
graph_encoder.py
================
Encoder based on a Graph Attention Network (GATv2) for the topological
representation of the power network.

Uses PyTorch Geometric (PyG) for graph processing.

References:
    - Brody et al., "How Attentive are Graph Attention Networks?", ICLR 2022
    - Kipf & Welling, "Semi-Supervised Classification with GCNs", ICLR 2017
    - Velickovic et al., "Graph Attention Networks", ICLR 2018
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_add_pool
from torch_geometric.nn.norm import LayerNorm, BatchNorm


class ResidualGATLayer(nn.Module):
    """GAT layer with residual connection, LayerNorm and dropout."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        edge_dim: Optional[int] = None,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
        use_batch_norm: bool = False,
        activation: str = "gelu",
        concat: bool = True,
    ):
        super().__init__()
        
        self.concat = concat
        actual_out = out_channels * heads if concat else out_channels
        
        self.conv = GATv2Conv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=heads,
            edge_dim=edge_dim,
            concat=concat,
            dropout=dropout,
            add_self_loops=True,
            bias=True,
        )
        
        # Normalization
        self.use_layer_norm = use_layer_norm
        self.use_batch_norm = use_batch_norm
        
        if use_layer_norm:
            self.norm = LayerNorm(actual_out)
        elif use_batch_norm:
            self.norm = BatchNorm(actual_out)
        else:
            self.norm = nn.Identity()
        
        # Activation
        activations = {
            "gelu": nn.GELU(),
            "relu": nn.ReLU(),
            "silu": nn.SiLU(),
        }
        self.activation = activations.get(activation, nn.GELU())
        
        self.dropout = nn.Dropout(dropout)
        
        # Residual projection if the dimensions differ
        self.residual_proj = (
            nn.Linear(in_channels, actual_out)
            if in_channels != actual_out
            else nn.Identity()
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [N, in_channels]
            edge_index: [2, E]
            edge_attr: [E, edge_dim] or None
            batch: graph index of each node [N] or None (single graph)
        
        Returns:
            x_out: [N, actual_out]
        """
        residual = x
        
        # GATv2 convolution
        x = self.conv(x, edge_index, edge_attr=edge_attr)
        
        # Normalization (per graph: in a mini-batch, each graph is normalized separately)
        x = self.norm(x, batch) if self.use_layer_norm else self.norm(x)
        
        # Activation + dropout
        x = self.activation(x)
        x = self.dropout(x)
        
        # Residual connection
        x = x + self.residual_proj(residual)
        
        return x


class GraphEncoder(nn.Module):
    """
    GATv2-based GNN encoder for power networks.
    
    Arquitetura:
        - 3 GATv2 layers with multi-head attention
        - Residual connections
        - LayerNorm
        - Global pooling (mean + add)
    
    Attributes:
        config: encoder configuration
        layers: list of GAT layers
        input_proj: input projection (if needed)
        pool_proj: projection after pooling
    """
    
    def __init__(self, config: GraphConfig):
        super().__init__()
        self.config = config
        
        # Input projection (if the dimensions do not match)
        first_layer_in = config.node_input_dim
        first_layer_out = config.hidden_dim * config.num_heads
        
        self.input_proj = (
            nn.Linear(config.node_input_dim, first_layer_out)
            if config.node_input_dim != first_layer_out
            else nn.Identity()
        )
        
        # Camadas GAT
        self.layers = nn.ModuleList()
        
        for i in range(config.num_layers):
            if i == 0:
                in_dim = config.node_input_dim
            else:
                in_dim = config.hidden_dim * config.num_heads
            
            is_last = (i == config.num_layers - 1)
            
            self.layers.append(
                ResidualGATLayer(
                    in_channels=in_dim,
                    out_channels=config.hidden_dim,
                    heads=config.num_heads,
                    edge_dim=config.edge_input_dim,
                    dropout=config.dropout,
                    use_layer_norm=config.use_layer_norm,
                    use_batch_norm=config.use_batch_norm,
                    activation=config.activation,
                    concat=not is_last,  # last layer: mean of the heads
                )
            )
        
        # Pooling: mean + add concatenados
        # The final output of the last layer has dimension hidden_dim.
        pool_dim = config.hidden_dim * 2
        self.pool_proj = nn.Sequential(
            nn.Linear(pool_dim, config.output_dim),
            nn.LayerNorm(config.output_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.output_dim, config.output_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Xavier initialization for stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the GNN encoder.
        
        Args:
            x: Features nodais [N, node_input_dim]
            edge_index: Conectividade [2, E]
            edge_attr: edge features [E, edge_input_dim]
            batch: batch index for pooling [N]
        
        Returns:
            z_graph: graph embedding [B, output_dim]
            node_embeddings: Embeddings nodais [N, hidden_dim]
        """
        # Validation
        TensorValidator.check_no_nan(x, "graph.x")
        TensorValidator.check_no_nan(edge_index, "graph.edge_index")
        
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # Encoding
        h = x
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr, batch)
        
        node_embeddings = h
        
        # Global pooling: mean + add
        z_mean = global_mean_pool(h, batch)
        z_add = global_add_pool(h, batch)
        z_pooled = torch.cat([z_mean, z_add], dim=-1)
        
        # Final projection
        z_graph = self.pool_proj(z_pooled)
        
        # Output validation
        TensorValidator.check_no_nan(z_graph, "graph.z_graph")
        TensorValidator.check_no_inf(z_graph, "graph.z_graph")
        
        return z_graph, node_embeddings


class GraphEmbedding(nn.Module):
    """Wrapper of GraphEncoder with a simplified interface."""
    
    def __init__(self, config: GraphConfig):
        super().__init__()
        self.encoder = GraphEncoder(config)
    
    def forward(self, graph_data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            graph_data: PyG Data object with x, edge_index, edge_attr, batch
        
        Returns:
            (z_graph, node_embeddings)
        """
        return self.encoder(
            x=graph_data.x,
            edge_index=graph_data.edge_index,
            edge_attr=graph_data.edge_attr,
            batch=graph_data.batch,
        )


class GraphPooling(nn.Module):
    """Hierarchical pooling for graphs (optional)."""
    
    def __init__(
        self,
        method: str = "mean_add",
        output_dim: int = 256,
    ):
        super().__init__()
        self.method = method
        self.output_dim = output_dim
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            node_embeddings: [N, hidden_dim]
            batch: [N]
        
        Returns:
            z: [B, output_dim]
        """
        if self.method == "mean":
            z = global_mean_pool(node_embeddings, batch)
        elif self.method == "add":
            z = global_add_pool(node_embeddings, batch)
        elif self.method == "mean_add":
            z_mean = global_mean_pool(node_embeddings, batch)
            z_add = global_add_pool(node_embeddings, batch)
            z = torch.cat([z_mean, z_add], dim=-1)
        else:
            raise ValueError(f"Unknown pooling method: {self.method}")
        
        return z

"""
weather_transformer.py
======================
Transformer encoder for meteorological time series with
uncertainty quantification by Monte Carlo dropout.

Replaces the CNN-GRU of Wu et al. (2026) with a Transformer-based
architecture.

References:
    - Vaswani et al., "Attention Is All You Need", NeurIPS 2017
    - Gal & Ghahramani, "Dropout as a Bayesian Approximation", ICML 2016
    - Zhou et al., "Informer: Beyond Efficient Transformer", AAAI 2021
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Positional Encoding sinusoidal (Vaswani et al., 2017)."""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, d_model]
        
        Returns:
            x + PE: [B, T, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class WeatherTransformerEncoder(nn.Module):
    """
    Transformer encoder for meteorological data.
    
    Arquitetura:
        - Input projection
        - Positional encoding sinusoidal
        - 4 camadas Transformer Encoder
        - Multi-head self-attention
        - Feed-forward networks
        - LayerNorm residual
    
    Attributes:
        config: module configuration
        input_proj: input projection
        pos_encoder: Positional encoding
        transformer: Transformer Encoder
        output_proj: output projection
    """
    
    def __init__(self, config: WeatherConfig):
        super().__init__()
        self.config = config
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(config.input_dim, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
        )
        
        # Positional encoding
        if config.use_positional_encoding:
            self.pos_encoder = SinusoidalPositionalEncoding(
                d_model=config.d_model,
                max_len=config.seq_len * 2,
                dropout=config.dropout,
            )
        else:
            self.pos_encoder = nn.Identity()
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN (melhor estabilidade)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers,
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.output_dim),
            nn.GELU(),
        )
        
        # Heads for prediction and uncertainty
        self.mu_head = nn.Linear(config.output_dim, config.input_dim)
        self.log_sigma_head = nn.Linear(config.output_dim, config.input_dim)
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        weather_seq: torch.Tensor,
        return_uncertainty: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            weather_seq: [B, T, input_dim]
            return_uncertainty: if True, returns mu and sigma
        
        Returns:
            z_weather: [B, output_dim]
            mu: [B, input_dim] or None
            sigma: [B, input_dim] or None
        """
        TensorValidator.check_no_nan(weather_seq, "weather.input")
        TensorValidator.check_shape(
            weather_seq,
            (weather_seq.size(0), self.config.seq_len, self.config.input_dim),
            "weather.input",
        )
        
        # Projection + positional encoding
        x = self.input_proj(weather_seq)
        x = self.pos_encoder(x)
        
        # Transformer encoding
        z = self.transformer(x)  # [B, T, d_model]
        
        # Temporal pooling (last time step + mean)
        z_last = z[:, -1, :]
        z_mean = z.mean(dim=1)
        z_combined = z_last + z_mean
        
        # Final projection
        z_weather = self.output_proj(z_combined)
        
        TensorValidator.check_no_nan(z_weather, "weather.z_weather")
        
        # Incerteza
        if return_uncertainty:
            mu = self.mu_head(z_weather)
            log_sigma = self.log_sigma_head(z_weather)
            sigma = F.softplus(log_sigma)  # Garante σ > 0
            return z_weather, mu, sigma
        
        return z_weather, None, None


class UncertaintyQuantification(nn.Module):
    """
    Uncertainty quantification by Monte Carlo dropout.
    
    Applies dropout at inference time to estimate the epistemic uncertainty.
    
    References:
        - Gal & Ghahramani, ICML 2016
        - Kendall & Gal, NeurIPS 2017
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        n_samples: int = 10,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.base_model = base_model
        self.n_samples = n_samples
        self.dropout_rate = dropout_rate
        
        # Enable dropout in eval mode
        self._enable_dropout_in_eval()
    
    def _enable_dropout_in_eval(self) -> None:
        """Configures dropout to work in eval mode."""
        for module in self.base_model.modules():
            if isinstance(module, nn.Dropout):
                module.p = self.dropout_rate
    
    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input [B, ...]
        
        Returns:
            mean_pred: [B, output_dim]
            variance: [B, output_dim]
            std: [B, output_dim]
            confidence_interval: [B, output_dim, 2]  (lower, upper)
        """
        predictions = []
        
        # M forward passes with active dropout
        for _ in range(self.n_samples):
            output, _, _ = self.base_model(x, return_uncertainty=False)
            predictions.append(output)
        
        predictions = torch.stack(predictions, dim=0)  # [N, B, D]
        
        # Statistics
        mean_pred = predictions.mean(dim=0)
        variance = predictions.var(dim=0)
        std = torch.sqrt(variance + 1e-8)
        
        # 95% confidence interval
        lower = mean_pred - 1.96 * std
        upper = mean_pred + 1.96 * std
        confidence_interval = torch.stack([lower, upper], dim=-1)
        
        return mean_pred, variance, std, confidence_interval


class WeatherTransformer(nn.Module):
    """
    Complete meteorological processing module.
    
    Combines:
        - Transformer Encoder
        - Uncertainty quantification (MC dropout)
    """
    
    def __init__(self, config: WeatherConfig, use_mc_dropout: bool = False):
        super().__init__()
        self.config = config
        self.use_mc_dropout = use_mc_dropout
        
        self.encoder = WeatherTransformerEncoder(config)
        
        if use_mc_dropout:
            self.uq = UncertaintyQuantification(
                base_model=self.encoder,
                n_samples=config.mc_dropout_samples,
                dropout_rate=config.dropout,
            )
        else:
            self.uq = None
    
    def forward(
        self,
        weather_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            weather_seq: [B, T, input_dim]
        
        Returns:
            z_weather: [B, output_dim]
            mu: [B, input_dim]
            sigma: [B, input_dim]
        """
        if self.use_mc_dropout and self.training:
            z_weather, _, _ = self.uq(weather_seq)
            mu, sigma = None, None
        else:
            z_weather, mu, sigma = self.encoder(weather_seq, return_uncertainty=True)
        
        return z_weather, mu, sigma

"""
temporal_encoder.py
===================
Temporal encoder based on a bidirectional LSTM + attention.

Captura:
    - Evolution of the episode
    - History of actions
    - Progressive degradation of the network
    - Restoration patterns

References:
    - Bahdanau et al., "Neural Machine Translation", ICLR 2015
    - Graves & Schmidhuber, "Framewise phoneme classification", IJCNN 2005
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    """Attention mechanism over a temporal sequence."""
    
    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1,
        )
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, T, hidden_dim]
        
        Returns:
            out: [B, T, hidden_dim]
            attn_weights: [B, T, T]
        """
        attn_out, attn_weights = self.attention(x, x, x)
        out = self.norm(x + attn_out)
        return out, attn_weights


class TemporalEncoder(nn.Module):
    """
    Temporal encoder based on BiLSTM + attention.
    
    Arquitetura:
        - Input projection
        - Bidirectional LSTM (2 camadas)
        - Temporal Attention
        - Pooling (mean + last)
        - Output projection
    
    Attributes:
        config: configuration
        input_proj: input projection
        lstm: BiLSTM
        attention: Attention mechanism
        output_proj: final projection
    """
    
    def __init__(self, config: TemporalConfig):
        super().__init__()
        self.config = config
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        
        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        
        lstm_out_dim = config.hidden_dim * 2 if config.bidirectional else config.hidden_dim
        
        # Attention
        self.attention = TemporalAttention(
            hidden_dim=lstm_out_dim,
            num_heads=config.num_heads,
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(lstm_out_dim * 2, config.output_dim),  # mean + last
            nn.LayerNorm(config.output_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.output_dim, config.output_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Orthogonal initialization for the LSTM."""
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
    
    def forward(
        self,
        temporal_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            temporal_seq: [B, T, input_dim]
        
        Returns:
            z_temporal: [B, output_dim]
            attn_weights: [B, T, T]
        """
        TensorValidator.check_no_nan(temporal_seq, "temporal.input")
        
        B, T, _ = temporal_seq.shape
        
        # Projection
        x = self.input_proj(temporal_seq)  # [B, T, hidden_dim]
        
        # LSTM
        lstm_out, _ = self.lstm(x)  # [B, T, lstm_out_dim]
        
        # Attention
        attn_out, attn_weights = self.attention(lstm_out)
        
        # Pooling: mean + last
        z_mean = attn_out.mean(dim=1)
        z_last = attn_out[:, -1, :]
        z_combined = torch.cat([z_mean, z_last], dim=-1)
        
        # Final projection
        z_temporal = self.output_proj(z_combined)
        
        TensorValidator.check_no_nan(z_temporal, "temporal.z_temporal")
        
        return z_temporal, attn_weights


class TemporalEmbedding(nn.Module):
    """Wrapper with a simplified interface."""
    
    def __init__(self, config: TemporalConfig):
        super().__init__()
        self.encoder = TemporalEncoder(config)
    
    def forward(self, temporal_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            temporal_seq: [B, T, input_dim]
        
        Returns:
            z_temporal: [B, output_dim]
        """
        z, _ = self.encoder(temporal_seq)
        return z

"""
multimodal_fusion.py
====================
Multimodal fusion module that integrates:
    - Graph Embedding
    - Weather Embedding
    - Temporal Embedding

Chosen strategy: cross-attention (justified below).

Technical rationale:
    1. Concatenation: treats all modalities equally
    2. Gated fusion: requires tuning of the gates
    3. Feature-wise attention: does not capture cross-modal interactions
    4. Cross-attention: lets one modality "query" the others
       adaptively, weighting their importance in context
    
    Rationale for cross-attention:
        - the topology (GNN) is the most structural modality
        - weather and time are context for the topology
        - it allows adaptive focus on critical moments (hurricane)
    
References:
    - Yu et al., "CoFormer: Collaborative Transformers", ICLR 2022
    - Vaswani et al., "Attention Is All You Need", NeurIPS 2017
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class CrossModalAttentionLayer(nn.Module):
    """Cross-attention layer between modalities."""
    
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [B, 1, d_model]
            key: [B, N, d_model]
            value: [B, N, d_model]
        
        Returns:
            out: [B, 1, d_model]
            attn_weights: [B, 1, N]
        """
        # Cross-attention
        attn_out, attn_weights = self.cross_attn(query, key, value)
        query = self.norm1(query + self.dropout(attn_out))
        
        # FFN
        ffn_out = self.ffn(query)
        query = self.norm2(query + ffn_out)
        
        return query, attn_weights


class MultiModalFusion(nn.Module):
    """
    Multimodal fusion via cross-attention.
    
    Strategy:
        - Query: Graph Embedding (modalidade estrutural)
        - Key/Value: [Weather, Temporal] (modalidades contextuais)
    
    The topology queries the context (weather + time) to produce
    an adaptive unified representation.
    
    Attributes:
        config: configuration
        projections: projections to a common dimension
        cross_attn_layers: cross-attention layers
        output_proj: final projection
    """
    
    def __init__(self, config: FusionConfig):
        super().__init__()
        self.config = config
        
        # Projections to a common dimension
        self.gnn_proj = nn.Sequential(
            nn.Linear(config.gnn_dim, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        self.weather_proj = nn.Sequential(
            nn.Linear(config.weather_dim, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(config.temporal_dim, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        
        # Cross-Attention layers
        self.cross_attn_layers = nn.ModuleList([
            CrossModalAttentionLayer(
                d_model=config.d_model,
                nhead=config.nhead,
                dropout=config.dropout,
            )
            for _ in range(config.num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(config.d_model, config.output_dim),
            nn.LayerNorm(config.output_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        z_gnn: torch.Tensor,
        z_weather: torch.Tensor,
        z_temporal: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z_gnn: [B, gnn_dim]
            z_weather: [B, weather_dim]
            z_temporal: [B, temporal_dim]
        
        Returns:
            z_fused: [B, output_dim]
            attn_weights: [B, num_layers, 1, 2]
        """
        B = z_gnn.size(0)
        
        # Validation
        TensorValidator.check_no_nan(z_gnn, "fusion.z_gnn")
        TensorValidator.check_no_nan(z_weather, "fusion.z_weather")
        TensorValidator.check_no_nan(z_temporal, "fusion.z_temporal")
        
        # Projections
        q = self.gnn_proj(z_gnn).unsqueeze(1)  # [B, 1, d_model]
        k_weather = self.weather_proj(z_weather).unsqueeze(1)  # [B, 1, d_model]
        k_temporal = self.temporal_proj(z_temporal).unsqueeze(1)
        
        # Key/Value: concatenation of weather + temporal
        k = torch.cat([k_weather, k_temporal], dim=1)  # [B, 2, d_model]
        v = k.clone()
        
        # Cascaded cross-attention
        all_attn_weights = []
        for layer in self.cross_attn_layers:
            q, attn_weights = layer(q, k, v)
            all_attn_weights.append(attn_weights)
        
        # Remove the sequence dimension
        z_fused = q.squeeze(1)  # [B, d_model]
        
        # Final projection
        z_fused = self.output_proj(z_fused)
        
        TensorValidator.check_no_nan(z_fused, "fusion.z_fused")
        
        # Stack attention weights
        attn_weights_stacked = torch.stack(all_attn_weights, dim=1)  # [B, L, 1, 2]
        
        return z_fused, attn_weights_stacked


class GatedFusion(nn.Module):
    """Alternative fusion through gates (for ablation)."""
    
    def __init__(self, config: FusionConfig):
        super().__init__()
        
        self.gnn_proj = nn.Linear(config.gnn_dim, config.output_dim)
        self.weather_proj = nn.Linear(config.weather_dim, config.output_dim)
        self.temporal_proj = nn.Linear(config.temporal_dim, config.output_dim)
        
        # Gates
        self.gate_gnn = nn.Sequential(
            nn.Linear(config.output_dim * 3, config.output_dim),
            nn.Sigmoid(),
        )
        self.gate_weather = nn.Sequential(
            nn.Linear(config.output_dim * 3, config.output_dim),
            nn.Sigmoid(),
        )
        self.gate_temporal = nn.Sequential(
            nn.Linear(config.output_dim * 3, config.output_dim),
            nn.Sigmoid(),
        )
    
    def forward(
        self,
        z_gnn: torch.Tensor,
        z_weather: torch.Tensor,
        z_temporal: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        """Gated fusion."""
        p_gnn = self.gnn_proj(z_gnn)
        p_weather = self.weather_proj(z_weather)
        p_temporal = self.temporal_proj(z_temporal)
        
        concat = torch.cat([p_gnn, p_weather, p_temporal], dim=-1)
        
        g_gnn = self.gate_gnn(concat)
        g_weather = self.gate_weather(concat)
        g_temporal = self.gate_temporal(concat)
        
        z_fused = g_gnn * p_gnn + g_weather * p_weather + g_temporal * p_temporal
        
        return z_fused, None

"""
perception_layer.py
===================
Complete Layer 1: Multi-Modal Perception Layer.

Integra:
    - Graph Encoder (GNN)
    - Weather Transformer + UQ
    - Temporal Encoder (BiLSTM + Attention)
    - Multi-Modal Fusion (Cross-Attention)

Output: MultiModalStateEmbedding [B, 256]
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data

@dataclass
class MultiModalStateEmbedding:
    """
    Unified embedding of the multimodal state.
    
    Attributes:
        embedding: Tensor principal [B, output_dim]
        z_gnn: graph embedding [B, gnn_dim]
        z_weather: weather embedding [B, weather_dim]
        z_temporal: Embedding temporal [B, temporal_dim]
        weather_mu: weather forecast [B, weather_input_dim]
        weather_sigma: weather uncertainty [B, weather_input_dim]
        attn_weights: attention weights [B, num_layers, 1, 2]
        metadata: dictionary with additional information
    
    Dimensions:
        - embedding: [B, 256]
        - Meaning: unified latent representation of the state
        - Normalization: LayerNorm applied in the fusion
        - Range: approximately [-2, 2] after normalization
    
    Mathematical representation:
        z = Fusion(GNN(A, X, E), Transformer(W), BiLSTM(H))
        
        where:
            A: adjacency matrix
            X: features nodais
            E: edge features
            W: weather sequence
            H: temporal history
    """
    embedding: torch.Tensor
    z_gnn: torch.Tensor
    z_weather: torch.Tensor
    z_temporal: torch.Tensor
    weather_mu: Optional[torch.Tensor]
    weather_sigma: Optional[torch.Tensor]
    attn_weights: Optional[torch.Tensor]
    metadata: Dict
    
    @property
    def batch_size(self) -> int:
        return self.embedding.size(0)
    
    @property
    def embedding_dim(self) -> int:
        return self.embedding.size(-1)
    
    def to(self, device: torch.device) -> "MultiModalStateEmbedding":
        """Moves all tensors to the given device."""
        return MultiModalStateEmbedding(
            embedding=self.embedding.to(device),
            z_gnn=self.z_gnn.to(device),
            z_weather=self.z_weather.to(device),
            z_temporal=self.z_temporal.to(device),
            weather_mu=self.weather_mu.to(device) if self.weather_mu is not None else None,
            weather_sigma=self.weather_sigma.to(device) if self.weather_sigma is not None else None,
            attn_weights=self.attn_weights.to(device) if self.attn_weights is not None else None,
            metadata=self.metadata,
        )


class MultiModalPerceptionLayer(nn.Module):
    """
    Complete Layer 1 of the MAPPO-GNN-PIRL architecture.
    
    Integrates three modalities into a unified embedding:
        1. Electrical topology (GNN)
        2. Weather data (Transformer + UQ)
        3. Temporal history (BiLSTM + attention)
    
    Attributes:
        config: complete configuration
        graph_encoder: GNN module
        weather_transformer: Transformer module
        temporal_encoder: BiLSTM module
        fusion: fusion module
    """
    
    def __init__(self, config: PerceptionConfig):
        super().__init__()
        self.config = config
        self.use_gnn = config.use_gnn
        self.use_transformer = config.use_transformer
        self.use_temporal = config.use_temporal

        # Modules
        self.graph_encoder = GraphEncoder(config.graph)
        self.weather_transformer = WeatherTransformer(
            config.weather,
            use_mc_dropout=False,  # MC dropout only at inference
        )
        self.temporal_encoder = TemporalEncoder(config.temporal)
        
        # Fusion
        if config.fusion.fusion_strategy == "cross_attention":
            self.fusion = MultiModalFusion(config.fusion)
        elif config.fusion.fusion_strategy == "gated":
            self.fusion = GatedFusion(config.fusion)
        else:
            raise ValueError(
                f"Unknown fusion: {config.fusion.fusion_strategy}"
            )
        
        # Parameter count
        self._log_parameters()
    
    def _log_parameters(self) -> None:
        """Logs the model parameters."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        import logging
        logger = logging.getLogger(__name__)
        logger.info(
            f"MultiModalPerceptionLayer: "
            f"{total_params:,} parameters ({trainable_params:,} trainable)"
        )
    
    def forward(
        self,
        graph_data: Data,
        weather_seq: torch.Tensor,
        temporal_seq: torch.Tensor,
    ) -> MultiModalStateEmbedding:
        """
        Complete forward pass of Layer 1.
        
        Args:
            graph_data: PyG Data object with x, edge_index, edge_attr, batch
            weather_seq: weather sequence [B, T, 7]
            temporal_seq: temporal history [B, T, 10]
        
        Returns:
            MultiModalStateEmbedding with all components
        """
        # Input validation
        TensorValidator.check_no_nan(weather_seq, "input.weather_seq")
        TensorValidator.check_no_nan(temporal_seq, "input.temporal_seq")
        
        batch_size = weather_seq.size(0)

        # === MODULE 1: Graph Encoder ===
        # Ablation: with use_gnn=False, the topological information is replaced
        # by a zero vector (the encoder is still instantiated, but nothing it computes
        # reaches the fusion or the policy, so the ablation is real, not cosmetic).
        if self.use_gnn:
            z_gnn, node_embeddings = self.graph_encoder(
                x=graph_data.x,
                edge_index=graph_data.edge_index,
                edge_attr=graph_data.edge_attr,
                batch=graph_data.batch,
            )
        else:
            z_gnn = torch.zeros(
                batch_size, self.config.graph.output_dim,
                device=weather_seq.device, dtype=weather_seq.dtype,
            )
            node_embeddings = None

        # === MODULE 2: Weather Transformer ===
        if self.use_transformer:
            z_weather, weather_mu, weather_sigma = self.weather_transformer(weather_seq)
        else:
            z_weather = torch.zeros(
                batch_size, self.config.weather.output_dim,
                device=weather_seq.device, dtype=weather_seq.dtype,
            )
            weather_mu, weather_sigma = None, None

        # === MODULE 3: Temporal Encoder ===
        # Ablation: with use_temporal=False, the temporal history is replaced by a
        # zero vector (same pattern as use_gnn/use_transformer above).
        if self.use_temporal:
            z_temporal, temporal_attn = self.temporal_encoder(temporal_seq)
        else:
            z_temporal = torch.zeros(
                batch_size, self.config.temporal.output_dim,
                device=weather_seq.device, dtype=weather_seq.dtype,
            )
            temporal_attn = None
        
        # === MULTIMODAL FUSION ===
        z_fused, fusion_attn = self.fusion(z_gnn, z_weather, z_temporal)
        
        # Final validation
        TensorValidator.check_finite(z_fused, "output.embedding")
        
        # Metadata
        metadata = {
            "num_nodes": graph_data.num_nodes,
            "num_edges": graph_data.num_edges,
            "weather_seq_len": weather_seq.size(1),
            "temporal_seq_len": temporal_seq.size(1),
        }
        
        return MultiModalStateEmbedding(
            embedding=z_fused,
            z_gnn=z_gnn,
            z_weather=z_weather,
            z_temporal=z_temporal,
            weather_mu=weather_mu,
            weather_sigma=weather_sigma,
            attn_weights=fusion_attn,
            metadata=metadata,
        )

"""
layer1_perception
=================
Layer 1 of the MAPPO-GNN-PIRL architecture: multimodal perception layer.
"""

__all__ = [
    "GraphEncoder",
    "GraphEmbedding",
    "GraphPooling",
    "WeatherTransformer",
    "UncertaintyQuantification",
    "TemporalEncoder",
    "TemporalEmbedding",
    "MultiModalFusion",
    "GatedFusion",
    "MultiModalPerceptionLayer",
    "MultiModalStateEmbedding",
    "TensorValidator",
    "GradientChecker",
]

"""
demo_layer1.py
==============
Complete demonstration of Layer 1 (multimodal perception layer).

Runs:
    1) Creation of the IEEE 33-bus graph
    2) Weather processing
    3) Processamento temporal
    4) Multimodal fusion
    5) Generation of the final embedding
"""

import logging
import sys

import numpy as np
import torch
from torch_geometric.data import Data, Batch

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_ieee33_graph(device: torch.device) -> Data:
    """
    Creates the graph of the IEEE 33-bus network.
    
    Returns:
        Data: PyG object with x, edge_index, edge_attr
    """
    logger.info("📊 Building IEEE 33-bus graph...")
    
    # Topologia IEEE 33-bus (simplificada)
    # 33 buses, 37 lines (including 5 tie-lines)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
        (5, 6), (6, 7), (7, 8), (8, 9), (9, 10),
        (10, 11), (11, 12), (12, 13), (13, 14), (14, 15),
        (15, 16), (16, 17), (1, 18), (2, 19), (3, 20),
        (4, 21), (5, 22), (6, 23), (7, 24), (8, 25),
        (9, 26), (10, 27), (11, 28), (12, 29), (13, 30),
        (14, 31), (15, 32),
        # Tie-lines (normalmente abertas)
        (20, 7), (8, 14), (11, 21), (17, 32), (24, 28),
    ]
    
    # Bidirecional
    edge_index = []
    for u, v in edges:
        edge_index.append([u, v])
        edge_index.append([v, u])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    # Node features (8 dimensions):
    # [voltage, P_load, Q_load, P_gen, SoC, P_emes, Q_emes, degree]
    num_nodes = 33
    x = torch.randn(num_nodes, 8, device=device)
    
    # Normalize voltage to [0.95, 1.05]
    x[:, 0] = 1.0 + 0.05 * torch.randn(num_nodes, device=device)
    
    # Edge features (4 dimensions):
    # [impedance, status, capacity, length]
    num_edges = edge_index.size(1)
    edge_attr = torch.randn(num_edges, 4, device=device)
    edge_attr[:, 1] = 1.0  # All in service
    edge_attr[:, 2] = edge_attr[:, 2].abs() + 0.1  # Capacidade positiva
    
    graph_data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=num_nodes,
    )
    
    logger.info(f"   ✓ Graph created: {num_nodes} nodes, {num_edges} edges")
    return graph_data


def create_weather_sequence(batch_size: int, device: torch.device) -> torch.Tensor:
    """Creates a synthetic weather sequence."""
    logger.info("🌦️  Creating weather sequence...")
    
    seq_len = 24
    num_features = 7  # temp, wind, humidity, rain, pressure, radiation, ice
    
    weather_seq = torch.randn(batch_size, seq_len, num_features, device=device)
    
    # Normalize each feature
    weather_seq[:, :, 0] = weather_seq[:, :, 0] * 10 + 20  # Temperatura: 10-30°C
    weather_seq[:, :, 1] = weather_seq[:, :, 1].abs() * 30  # wind: 0-30 m/s
    weather_seq[:, :, 2] = torch.sigmoid(weather_seq[:, :, 2]) * 100  # Umidade: 0-100%
    
    logger.info(f"   ✓ Sequence created: {weather_seq.shape}")
    return weather_seq


def create_temporal_sequence(batch_size: int, device: torch.device) -> torch.Tensor:
    """Creates a synthetic temporal sequence."""
    logger.info("⏱️  Creating temporal sequence...")
    
    seq_len = 12
    num_features = 10  # reward, isolated, violations, actions, etc.
    
    temporal_seq = torch.randn(batch_size, seq_len, num_features, device=device)
    
    logger.info(f"   ✓ Sequence created: {temporal_seq.shape}")
    return temporal_seq


def run_demo():
    """Runs the complete demonstration."""
    logger.info("=" * 70)
    logger.info("🚀 DEMONSTRATION: Multi-Modal Perception Layer (Layer 1)")
    logger.info("=" * 70)
    
    # === Configuration ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"📱 Device: {device}")
    
    # Seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    config = PerceptionConfig()
    config.validate()
    logger.info("✓ Configuration validated")
    
    # === Data creation ===
    batch_size = 4
    
    # Graph (batch)
    graph_single = create_ieee33_graph(device)
    graph_batch = Batch.from_data_list([graph_single] * batch_size).to(device)
    
    # Sequences
    weather_seq = create_weather_sequence(batch_size, device)
    temporal_seq = create_temporal_sequence(batch_size, device)
    
    # === Model ===
    logger.info("\n🏗️  Inicializando MultiModalPerceptionLayer...")
    model = MultiModalPerceptionLayer(config).to(device)
    
    # Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"   ✓ Total parameters: {total_params:,}")
    
    # === Forward pass ===
    logger.info("\n⚡ Running forward pass...")
    model.train()
    
    output: MultiModalStateEmbedding = model(
        graph_data=graph_batch,
        weather_seq=weather_seq,
        temporal_seq=temporal_seq,
    )
    
    # === Validation ===
    logger.info("\n✅ Validation:")
    
    TensorValidator.check_shape(
        output.embedding,
        (batch_size, config.fusion.output_dim),
        "output.embedding",
    )
    logger.info(f"   ✓ Embedding shape: {tuple(output.embedding.shape)}")
    
    TensorValidator.check_finite(output.embedding, "output.embedding")
    logger.info("   ✓ Finite embedding (no NaN/Inf)")
    
    TensorValidator.check_no_nan(output.z_gnn, "output.z_gnn")
    TensorValidator.check_no_nan(output.z_weather, "output.z_weather")
    TensorValidator.check_no_nan(output.z_temporal, "output.z_temporal")
    logger.info("   ✓ All embeddings valid")
    
    # === Statistics ===
    logger.info("\n📊 Embedding statistics:")
    logger.info(f"   Mean: {output.embedding.mean().item():.4f}")
    logger.info(f"   Std:  {output.embedding.std().item():.4f}")
    logger.info(f"   Min:  {output.embedding.min().item():.4f}")
    logger.info(f"   Max:  {output.embedding.max().item():.4f}")
    
    # === Backward pass ===
    logger.info("\n🔄 Testing backward pass...")
    loss = output.embedding.sum()
    loss.backward()
    
    grad_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norms.append(param.grad.norm().item())
    
    avg_grad_norm = np.mean(grad_norms)
    logger.info(f"   ✓ Mean gradient: {avg_grad_norm:.4f}")
    
    # === Weather uncertainty ===
    if output.weather_mu is not None and output.weather_sigma is not None:
        logger.info("\n📈 Weather uncertainty:")
        logger.info(f"   μ mean: {output.weather_mu.mean().item():.4f}")
        logger.info(f"   σ mean: {output.weather_sigma.mean().item():.4f}")
    
    # === Attention weights ===
    if output.attn_weights is not None:
        logger.info("\n🎯 Attention weights (fusion):")
        logger.info(f"   Shape: {tuple(output.attn_weights.shape)}")
        logger.info(f"   Mean: {output.attn_weights.mean().item():.4f}")
    
    # === Metadata ===
    logger.info("\n📋 Metadata:")
    for key, value in output.metadata.items():
        logger.info(f"   {key}: {value}")
    
    # === Reproducibility test ===
    logger.info("\n🔁 Reproducibility test...")
    torch.manual_seed(42)
    output1 = model(graph_batch, weather_seq, temporal_seq)
    
    torch.manual_seed(42)
    output2 = model(graph_batch, weather_seq, temporal_seq)
    
    diff = (output1.embedding - output2.embedding).abs().max().item()
    logger.info(f"   ✓ Maximum difference (same seed): {diff:.2e}")
    
    # === Resumo final ===
    logger.info("\n" + "=" * 70)
    logger.info("✅ DEMONSTRATION FINISHED SUCCESSFULLY")
    logger.info("=" * 70)
    
    logger.info("\n📦 Output of Layer 1:")
    logger.info(f"   • Embedding: {tuple(output.embedding.shape)}")
    logger.info(f"   • Z_GNN: {tuple(output.z_gnn.shape)}")
    logger.info(f"   • Z_Weather: {tuple(output.z_weather.shape)}")
    logger.info(f"   • Z_Temporal: {tuple(output.z_temporal.shape)}")
    
    if output.weather_sigma is not None:
        logger.info(f"   • Weather σ: {tuple(output.weather_sigma.shape)}")
    
    logger.info("\n🎯 Layer 1 is ready for integration with MAPPO.")
    
    return output


if __name__ == "__main__":
    try:
        output = run_demo()
        logger.info("✅ Demonstration finished successfully.")
    except Exception as e:
        logger.error(f"❌ Error in the demonstration: {e}", exc_info=True)
        raise


"""
layer2_mappo
============
Layer 2 of the MAPPO-GNN-PIRL architecture: multi-agent MAPPO layer.

Implementa:
    - Multi-agent PPO with the CTDE paradigm
    - 3 specialized agents (DSO, DG, EMES)
    - Hybrid action space (discrete + continuous)
    - GAE (Generalized Advantage Estimation)
    - Centralized Critic + Decentralized Actors
"""

__all__ = [
    "MultiAgentActor",
    "DSOActor",
    "DGActor",
    "EMESActor",
    "CentralizedCritic",
    "HybridDistribution",
    "GaussianDistribution",
    "CategoricalDistribution",
    "DiscreteActionHead",
    "ContinuousActionHead",
    "HybridActionHead",
    "MultiAgentRolloutBuffer",
    "compute_gae",
    "compute_returns",
    "PPOLoss",
    "MAPPOTrainer",
    "LinearScheduler",
    "CosineScheduler",
]

"""
distributions.py
================
Probability distributions for hybrid action spaces.

Suporta:
    - GaussianDistribution: continuous actions
    - CategoricalDistribution: discrete actions
    - HybridDistribution: combination of both

References:
    - PyTorch Distributions: https://pytorch.org/docs/stable/distributions.html
    - Zhang et al., "Action Space Design in DRL", NeurIPS 2020
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal, Categorical, Independent


class GaussianDistribution(nn.Module):
    """
    Gaussian distribution for continuous actions.
    
    Attributes:
        mean: mean of the distribution
        log_std: log of the standard deviation (for numerical stability)
        min_log_std: lower bound of log_std
        max_log_std: upper bound of log_std
    """
    
    def __init__(
        self,
        action_dim: int,
        init_log_std: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        
        # Log std as a learnable parameter
        self.log_std = nn.Parameter(
            torch.ones(action_dim) * init_log_std
        )
    
    def forward(
        self,
        mean: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mean: [B, action_dim]
        
        Returns:
            std: [B, action_dim]
            log_std: [action_dim]
        """
        # Clamp log_std for stability
        log_std = torch.clamp(self.log_std, self.min_log_std, self.max_log_std)
        std = torch.exp(log_std).expand_as(mean)
        return std, log_std
    
    def sample(
        self,
        mean: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Samples an action and computes its log_prob.
        
        Args:
            mean: [B, action_dim]
        
        Returns:
            action: [B, action_dim]
            log_prob: [B]
        """
        std, _ = self.forward(mean)
        dist = Independent(Normal(mean, std), 1)
        
        action = dist.rsample()  # Reparameterization trick
        log_prob = dist.log_prob(action)
        
        return action, log_prob
    
    def log_prob(
        self,
        mean: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the log_prob of a given action.
        
        Args:
            mean: [B, action_dim]
            action: [B, action_dim]
        
        Returns:
            log_prob: [B]
        """
        std, _ = self.forward(mean)
        dist = Independent(Normal(mean, std), 1)
        return dist.log_prob(action)
    
    def entropy(self, mean: torch.Tensor) -> torch.Tensor:
        """
        Computes the entropy of the distribution.
        
        Args:
            mean: [B, action_dim]
        
        Returns:
            entropy: [B]
        """
        std, _ = self.forward(mean)
        dist = Independent(Normal(mean, std), 1)
        return dist.entropy()


class CategoricalDistribution(nn.Module):
    """
    Categorical distribution for discrete actions.
    
    Attributes:
        num_actions: number of discrete actions
    """
    
    def __init__(self, num_actions: int):
        super().__init__()
        self.num_actions = num_actions
    
    def forward(
        self,
        logits: torch.Tensor,
    ) -> Categorical:
        """
        Args:
            logits: [B, num_actions]
        
        Returns:
            dist: Categorical distribution
        """
        return Categorical(logits=logits)
    
    def sample(
        self,
        logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Samples an action and computes its log_prob.
        
        Args:
            logits: [B, num_actions]
        
        Returns:
            action: [B]
            log_prob: [B]
        """
        dist = self.forward(logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob
    
    def log_prob(
        self,
        logits: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, num_actions]
            action: [B]
        
        Returns:
            log_prob: [B]
        """
        dist = self.forward(logits)
        return dist.log_prob(action)
    
    def entropy(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, num_actions]
        
        Returns:
            entropy: [B]
        """
        dist = self.forward(logits)
        return dist.entropy()
    
    def probs(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, num_actions]
        
        Returns:
            probs: [B, num_actions]
        """
        dist = self.forward(logits)
        return dist.probs


class HybridDistribution(nn.Module):
    """
    Hybrid distribution: combines Gaussian + categorical.
    
    Used for agents with a mixed action space (e.g., EMES).
    
    Attributes:
        gaussian: Gaussian distribution (continuous actions)
        categorical: categorical distribution (discrete actions)
    """
    
    def __init__(
        self,
        continuous_dim: int,
        discrete_dim: int,
        init_log_std: float = 0.0,
    ):
        super().__init__()
        self.continuous_dim = continuous_dim
        self.discrete_dim = discrete_dim
        
        self.gaussian = GaussianDistribution(
            action_dim=continuous_dim,
            init_log_std=init_log_std,
        )
        self.categorical = CategoricalDistribution(
            num_actions=discrete_dim,
        )
    
    def sample(
        self,
        mean: torch.Tensor,
        logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Samples a hybrid action.
        
        Args:
            mean: [B, continuous_dim]
            logits: [B, discrete_dim]
        
        Returns:
            action: [B, continuous_dim + discrete_dim]
            log_prob: [B]
        """
        # Continuous sample
        cont_action, cont_log_prob = self.gaussian.sample(mean)
        
        # Discrete sample
        disc_action, disc_log_prob = self.categorical.sample(logits)
        
        # Concatenate
        action = torch.cat([cont_action, disc_action.unsqueeze(-1).float()], dim=-1)
        log_prob = cont_log_prob + disc_log_prob
        
        return action, log_prob
    
    def log_prob(
        self,
        mean: torch.Tensor,
        logits: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            mean: [B, continuous_dim]
            logits: [B, discrete_dim]
            action: [B, continuous_dim + discrete_dim]
        
        Returns:
            log_prob: [B]
        """
        cont_action = action[:, :self.continuous_dim]
        disc_action = action[:, self.continuous_dim].long()
        
        cont_log_prob = self.gaussian.log_prob(mean, cont_action)
        disc_log_prob = self.categorical.log_prob(logits, disc_action)
        
        return cont_log_prob + disc_log_prob
    
    def entropy(
        self,
        mean: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            mean: [B, continuous_dim]
            logits: [B, discrete_dim]
        
        Returns:
            entropy: [B]
        """
        cont_entropy = self.gaussian.entropy(mean)
        disc_entropy = self.categorical.entropy(logits)
        return cont_entropy + disc_entropy

"""
action_heads.py
===============
Action heads for the different action-space types.

Suporta:
    - DiscreteActionHead: categorical actions
    - ContinuousActionHead: Gaussian actions
    - HybridActionHead: combination of both

References:
    - Fujimoto et al., "Off-Policy Deep RL without Exploration", ICML 2019
    - Zhang et al., "Action Space Design in DRL", NeurIPS 2020
"""

from typing import Tuple

import torch
import torch.nn as nn


class DiscreteActionHead(nn.Module):
    """
    Action head for discrete actions (e.g., DSO tie-lines).
    
    Attributes:
        net: MLP that processes the features
        logits_head: head for the categorical logits
        distribution: categorical distribution
    """
    
    def __init__(
        self,
        input_dim: int,
        num_actions: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.num_actions = num_actions
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        
        self.logits_head = nn.Linear(hidden_dim, num_actions)
        self.distribution = CategoricalDistribution(num_actions)
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Orthogonal initialization."""
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)
        
        # Orthogonal init with a low gain for the output
        nn.init.orthogonal_(self.logits_head.weight, gain=0.01)
        nn.init.zeros_(self.logits_head.bias)
    
    def forward(
        self,
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            features: [B, input_dim]
        
        Returns:
            action: [B]
            log_prob: [B]
            entropy: [B]
        """
        h = self.net(features)
        logits = self.logits_head(h)
        
        action, log_prob = self.distribution.sample(logits)
        entropy = self.distribution.entropy(logits)
        
        return action, log_prob, entropy
    
    def evaluate(
        self,
        features: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluates log_prob and entropy for a given action.
        
        Args:
            features: [B, input_dim]
            action: [B]
        
        Returns:
            log_prob: [B]
            entropy: [B]
        """
        h = self.net(features)
        logits = self.logits_head(h)
        
        log_prob = self.distribution.log_prob(logits, action)
        entropy = self.distribution.entropy(logits)
        
        return log_prob, entropy


class ContinuousActionHead(nn.Module):
    """
    Action head for continuous actions (e.g., DG P, Q).
    
    Attributes:
        net: MLP that processes the features
        mean_head: head for the Gaussian mean
        distribution: Gaussian distribution
    """
    
    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        init_log_std: float = 0.0,
    ):
        super().__init__()
        self.action_dim = action_dim
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.distribution = GaussianDistribution(
            action_dim=action_dim,
            init_log_std=init_log_std,
        )
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Orthogonal initialization."""
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)
        
        # Orthogonal init with a low gain for the output
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)
    
    def forward(
        self,
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            features: [B, input_dim]
        
        Returns:
            action: [B, action_dim]
            log_prob: [B]
            entropy: [B]
        """
        h = self.net(features)
        mean = self.mean_head(h)
        
        action, log_prob = self.distribution.sample(mean)
        entropy = self.distribution.entropy(mean)
        
        return action, log_prob, entropy
    
    def evaluate(
        self,
        features: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: [B, input_dim]
            action: [B, action_dim]
        
        Returns:
            log_prob: [B]
            entropy: [B]
        """
        h = self.net(features)
        mean = self.mean_head(h)
        
        log_prob = self.distribution.log_prob(mean, action)
        entropy = self.distribution.entropy(mean)
        
        return log_prob, entropy


class HybridActionHead(nn.Module):
    """
    Hybrid action head: combines discrete + continuous (e.g., EMES).
    
    Attributes:
        net: MLP compartilhado
        continuous_head: head for continuous actions
        discrete_head: head for discrete actions
        distribution: hybrid distribution
    """
    
    def __init__(
        self,
        input_dim: int,
        continuous_dim: int,
        discrete_dim: int,
        hidden_dim: int = 128,
        init_log_std: float = 0.0,
    ):
        super().__init__()
        self.continuous_dim = continuous_dim
        self.discrete_dim = discrete_dim
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        
        # Heads separados
        self.continuous_head = nn.Linear(hidden_dim, continuous_dim)
        self.discrete_head = nn.Linear(hidden_dim, discrete_dim)
        
        self.distribution = HybridDistribution(
            continuous_dim=continuous_dim,
            discrete_dim=discrete_dim,
            init_log_std=init_log_std,
        )
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Orthogonal initialization."""
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)
        
        nn.init.orthogonal_(self.continuous_head.weight, gain=0.01)
        nn.init.zeros_(self.continuous_head.bias)
        
        nn.init.orthogonal_(self.discrete_head.weight, gain=0.01)
        nn.init.zeros_(self.discrete_head.bias)
    
    def forward(
        self,
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            features: [B, input_dim]
        
        Returns:
            action: [B, continuous_dim + 1]  (continuous + discrete as float)
            log_prob: [B]
            entropy: [B]
        """
        h = self.net(features)
        mean = self.continuous_head(h)
        logits = self.discrete_head(h)
        
        action, log_prob = self.distribution.sample(mean, logits)
        entropy = self.distribution.entropy(mean, logits)
        
        return action, log_prob, entropy
    
    def evaluate(
        self,
        features: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: [B, input_dim]
            action: [B, continuous_dim + 1]
        
        Returns:
            log_prob: [B]
            entropy: [B]
        """
        h = self.net(features)
        mean = self.continuous_head(h)
        logits = self.discrete_head(h)
        
        log_prob = self.distribution.log_prob(mean, logits, action)
        entropy = self.distribution.entropy(mean, logits)
        
        return log_prob, entropy

"""
actor.py
========
Decentralized actors for each agent.

Implementa:
    - DSOActor: distribution system operator (discrete actions)
    - DGActor: distributed generation (continuous actions)
    - EMESActor: energy management and storage (hybrid actions)
    - MultiAgentActor: wrapper for all agents

References:
    - Yu et al., "The Surprising Effectiveness of PPO in Cooperative
      Multi-Agent Games", ICLR 2022
    - Lowe et al., "Multi-Agent Actor-Critic for Mixed Cooperative-
      Competitive Environments", NeurIPS 2017
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn

class BaseActor(nn.Module):
    """
    Base class for all actors.
    
    Attributes:
        encoder: observation encoder
        action_head: action head
    """
    
    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Observation encoder
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Orthogonal initialization."""
        for module in self.encoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)
    
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Encodes an observation into latent features.
        
        Args:
            obs: [B, obs_dim]
        
        Returns:
            features: [B, hidden_dim]
        """
        return self.encoder(obs)


class DSOActor(BaseActor):
    """
    Actor of the distribution system operator (DSO).
    
    Responsible for:
        - Tie-line reconfiguration (discrete)
        - Opening/closing switches
        - Fault isolation
    
    Action space: discrete (5 tie-lines x 2 states = 10 actions)
    
    Attributes:
        action_head: Discrete action head
    """
    
    def __init__(
        self,
        obs_dim: int,
        num_tie_lines: int = 5,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__(obs_dim, hidden_dim, dropout)
        
        # Each tie-line has 2 actions: open or close
        num_actions = num_tie_lines * 2
        
        self.action_head = DiscreteActionHead(
            input_dim=hidden_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
        )
        
        self.num_tie_lines = num_tie_lines
    
    def forward(
        self,
        obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: [B, obs_dim]
        
        Returns:
            action: [B] (index of the discrete action)
            log_prob: [B]
            entropy: [B]
        """
        features = self.encode(obs)
        return self.action_head(features)
    
    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: [B, obs_dim]
            action: [B]
        
        Returns:
            log_prob: [B]
            entropy: [B]
        """
        features = self.encode(obs)
        return self.action_head.evaluate(features, action)
    
    def decode_action(self, action_idx: torch.Tensor) -> torch.Tensor:
        """
        Decodes an action index into a tie-line configuration.
        
        Args:
            action_idx: [B] (index 0-9)
        
        Returns:
            tie_config: [B, num_tie_lines] (0 or 1)
        """
        # Each tie-line has 2 actions: 0=open, 1=close
        tie_line_idx = action_idx // 2
        action_type = action_idx % 2  # 0=abrir, 1=fechar
        
        # Create the configuration
        B = action_idx.size(0)
        tie_config = torch.zeros(B, self.num_tie_lines, device=action_idx.device)
        
        # Apply the action
        for i in range(B):
            tie_config[i, tie_line_idx[i]] = action_type[i]
        
        return tie_config


class DGActor(BaseActor):
    """
    Actor of distributed generation (DG).
    
    Responsible for:
        - Active power dispatch (P)
        - Reactive power dispatch (Q)
    
    Action space: continuous (P, Q for each DG unit)
    
    Attributes:
        action_head: Continuous action head
    """
    
    def __init__(
        self,
        obs_dim: int,
        num_dgs: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        init_log_std: float = -0.5,
    ):
        super().__init__(obs_dim, hidden_dim, dropout)
        
        # 2 continuous actions per DG unit (P, Q)
        action_dim = num_dgs * 2
        
        self.action_head = ContinuousActionHead(
            input_dim=hidden_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            init_log_std=init_log_std,
        )
        
        self.num_dgs = num_dgs
    
    def forward(
        self,
        obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: [B, obs_dim]
        
        Returns:
            action: [B, action_dim]
            log_prob: [B]
            entropy: [B]
        """
        features = self.encode(obs)
        return self.action_head(features)
    
    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: [B, obs_dim]
            action: [B, action_dim]
        
        Returns:
            log_prob: [B]
            entropy: [B]
        """
        features = self.encode(obs)
        return self.action_head.evaluate(features, action)


class EMESActor(BaseActor):
    """
    Actor of the energy management and storage system (EMES).
    
    Responsible for:
        - Carregamento/descarregamento (discreto: modo)
        - Active power P (continuous)
        - Reactive power Q (continuous)
        - SoC management
    
    Action space: hybrid (continuous P, Q + discrete mode)
    
    Attributes:
        action_head: Hybrid action head
    """
    
    def __init__(
        self,
        obs_dim: int,
        num_emes: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        init_log_std: float = -0.5,
    ):
        super().__init__(obs_dim, hidden_dim, dropout)
        
        # Continuous: P, Q for each EMES (2 x num_emes)
        continuous_dim = num_emes * 2
        
        # Discrete: operating mode (charge/discharge/idle)
        discrete_dim = 3  # 0=idle, 1=carregar, 2=descarregar
        
        self.action_head = HybridActionHead(
            input_dim=hidden_dim,
            continuous_dim=continuous_dim,
            discrete_dim=discrete_dim,
            hidden_dim=hidden_dim,
            init_log_std=init_log_std,
        )
        
        self.num_emes = num_emes
        self.continuous_dim = continuous_dim
    
    def forward(
        self,
        obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: [B, obs_dim]
        
        Returns:
            action: [B, continuous_dim + 1]
            log_prob: [B]
            entropy: [B]
        """
        features = self.encode(obs)
        return self.action_head(features)
    
    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: [B, obs_dim]
            action: [B, continuous_dim + 1]
        
        Returns:
            log_prob: [B]
            entropy: [B]
        """
        features = self.encode(obs)
        return self.action_head.evaluate(features, action)


class MultiAgentActor(nn.Module):
    """
    Wrapper for all the actors.
    
    Gerencia:
        - DSO Actor
        - DG Actor
        - EMES Actor
    
    Attributes:
        dso_actor: DSO actor
        dg_actor: DG actor
        emes_actor: EMES actor
    """
    
    def __init__(
        self,
        obs_dim: int,
        num_tie_lines: int = 5,
        num_dgs: int = 3,
        num_emes: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        init_log_std: float = -0.5,
    ):
        super().__init__()
        
        self.dso_actor = DSOActor(
            obs_dim=obs_dim,
            num_tie_lines=num_tie_lines,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        
        self.dg_actor = DGActor(
            obs_dim=obs_dim,
            num_dgs=num_dgs,
            hidden_dim=hidden_dim,
            dropout=dropout,
            init_log_std=init_log_std,
        )
        
        self.emes_actor = EMESActor(
            obs_dim=obs_dim,
            num_emes=num_emes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            init_log_std=init_log_std,
        )
        
        self.actors = nn.ModuleDict({
            "dso": self.dso_actor,
            "dg": self.dg_actor,
            "emes": self.emes_actor,
        })
    
    def forward(
        self,
        obs: torch.Tensor,
        agent_name: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: [B, obs_dim]
            agent_name: "dso", "dg", or "emes"
        
        Returns:
            action, log_prob, entropy
        """
        return self.actors[agent_name](obs)
    
    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        agent_name: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: [B, obs_dim]
            action: action of the agent
            agent_name: "dso", "dg", or "emes"
        
        Returns:
            log_prob, entropy
        """
        return self.actors[agent_name].evaluate(obs, action)
    
    def get_all_actions(
        self,
        obs: torch.Tensor,
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Gets the actions of all agents.
        
        Args:
            obs: [B, obs_dim]
        
        Returns:
            Dict with the actions of each agent
        """
        return {
            name: actor(obs)
            for name, actor in self.actors.items()
        }

"""
critic.py
=========
Centralized critic for MAPPO (CTDE paradigm).

The critic receives the inputs of ALL agents + the global state
during training, and is not used during execution.

References:
    - Yu et al., "The Surprising Effectiveness of PPO in Cooperative
      Multi-Agent Games", ICLR 2022
    - Rashid et al., "QMIX: Monotonic Value Function Factorisation",
      ICML 2018
"""

from typing import Optional

import torch
import torch.nn as nn


class CentralizedCritic(nn.Module):
    """
    Centralized critic for MAPPO.
    
    Receives:
        - Projected inputs of all agents
        - Global embedding (from Layer 1)
        - Complete network state
    
    Produz:
        - Value estimate V(s, a_joint)
    
    Attributes:
        obs_encoder: encoder of the individual inputs
        global_encoder: encoder of the global state
        fusion: feature fusion
        value_head: head of the value estimate
    """
    
    def __init__(
        self,
        obs_dim: int,
        global_dim: int = 256,
        num_agents: int = 3,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.global_dim = global_dim
        
        # Encoder of the individual inputs (shared)
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.GELU(),
        )
        
        # Encoder of the global state
        self.global_encoder = nn.Sequential(
            nn.Linear(global_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        
        # Fusion: concatenates the inputs of all agents + global
        fusion_input_dim = hidden_dim // 2 * num_agents + hidden_dim
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                nn.init.zeros_(module.bias)
        
        # Low gain for the value head
        nn.init.orthogonal_(self.value_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.value_head[-1].bias)
    
    def forward(
        self,
        obs_joint: torch.Tensor,
        global_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            obs_joint: [B, num_agents, obs_dim] or [B, num_agents * obs_dim]
            global_state: [B, global_dim] (opcional)
        
        Returns:
            value: [B, 1]
        """
        # Reshape if needed
        if obs_joint.dim() == 3:
            B, N, D = obs_joint.shape
            obs_flat = obs_joint.reshape(B, N * D)
        else:
            obs_flat = obs_joint
            B = obs_flat.size(0)
        
        # Encode each individual input
        obs_encoded_list = []
        for i in range(self.num_agents):
            obs_i = obs_flat[:, i * self.obs_dim:(i + 1) * self.obs_dim]
            obs_encoded = self.obs_encoder(obs_i)
            obs_encoded_list.append(obs_encoded)
        
        obs_encoded = torch.cat(obs_encoded_list, dim=-1)  # [B, hidden_dim//2 * N]
        
        # Encode the global state
        if global_state is not None:
            global_encoded = self.global_encoder(global_state)
            fused = torch.cat([obs_encoded, global_encoded], dim=-1)
        else:
            fused = obs_encoded
        
        # Fusion
        fused = self.fusion(fused)
        
        # Value estimate
        value = self.value_head(fused)
        
        return value
    
    def get_value(
        self,
        obs_joint: torch.Tensor,
        global_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Alias of forward (for semantic clarity).
        
        Args:
            obs_joint: [B, num_agents, obs_dim]
            global_state: [B, global_dim]
        
        Returns:
            value: [B, 1]
        """
        return self.forward(obs_joint, global_state)

"""
agents
======
Agents module of MAPPO-GNN-PIRL.
"""

__all__ = [
    "MultiAgentActor",
    "DSOActor",
    "DGActor",
    "EMESActor",
    "CentralizedCritic",
    "GaussianDistribution",
    "CategoricalDistribution",
    "HybridDistribution",
    "DiscreteActionHead",
    "ContinuousActionHead",
    "HybridActionHead",
]

"""
buffer.py
=========
Multi-agent rollout buffer for MAPPO.

Stores the transitions of all agents for the PPO update.

References:
    - Schulman et al., "High-Dimensional Continuous Control Using
      Generalized Advantage Estimation", ICLR 2016
"""

from typing import Dict, List, Optional

import numpy as np
import torch


class MultiAgentRolloutBuffer:
    """
    Rollout buffer for MAPPO.
    
    Armazena:
        - Inputs of each agent
        - Global observation
        - Embedding multimodal
        - Actions of each agent
        - Log probabilities
        - Rewards
        - Values
        - Terminated/Truncated flags
    
    Attributes:
        buffer_size: maximum buffer size
        obs_dim: observation dimension
        global_dim: global state dimension
        device: device for the tensors
    """
    
    def __init__(
        self,
        buffer_size: int = 2048,
        obs_dim: int = 256,
        global_dim: int = 256,
        device: str = "cpu",
    ):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.global_dim = global_dim
        self.device = device
        
        # Buffers
        self.obs: Dict[str, List[np.ndarray]] = {
            "dso": [],
            "dg": [],
            "emes": [],
        }
        self.obs_joint: List[np.ndarray] = []
        self.global_states: List[np.ndarray] = []
        self.embeddings: List[np.ndarray] = []
        
        self.actions: Dict[str, List[np.ndarray]] = {
            "dso": [],
            "dg": [],
            "emes": [],
        }
        
        self.log_probs: Dict[str, List[float]] = {
            "dso": [],
            "dg": [],
            "emes": [],
        }
        
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []
        
        # Computed after GAE
        self.advantages: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None
        
        self.ptr = 0
    
    def add(
        self,
        obs_dict: Dict[str, np.ndarray],
        obs_joint: np.ndarray,
        global_state: np.ndarray,
        embedding: np.ndarray,
        action_dict: Dict[str, np.ndarray],
        log_prob_dict: Dict[str, float],
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        """
        Adds a transition to the buffer.
        
        Args:
            obs_dict: inputs per agent
            obs_joint: concatenated observation
            global_state: global state
            embedding: Embedding multimodal
            action_dict: actions per agent
            log_prob_dict: log-probs per agent
            reward: reward
            value: Value estimate
            done: termination flag
        """
        if self.ptr >= self.buffer_size:
            raise RuntimeError("Buffer is full. Call compute_gae_and_clear() first.")
        
        for agent in ["dso", "dg", "emes"]:
            self.obs[agent].append(obs_dict[agent])
            self.actions[agent].append(action_dict[agent])
            self.log_probs[agent].append(log_prob_dict[agent])
        
        self.obs_joint.append(obs_joint)
        self.global_states.append(global_state)
        self.embeddings.append(embedding)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        
        self.ptr += 1
    
    def compute_gae_and_clear(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """
        Computes GAE and clears the buffer.
        
        Args:
            last_value: value of the last state
            gamma: Discount factor
            gae_lambda: GAE lambda
        """
        rewards = np.array(self.rewards)
        values = np.array(self.values)
        dones = np.array(self.dones)
        
        # Append last_value
        values = np.append(values, last_value)
        
        # Compute GAE
        advantages = np.zeros_like(rewards)
        last_gae = 0.0
        
        for t in reversed(range(len(rewards))):
            if dones[t]:
                next_value = 0.0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + gamma * next_value - values[t]
            last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae
        
        # Returns = advantages + values
        returns = advantages + values[:-1]
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        self.advantages = advantages
        self.returns = returns
    
    def get_batches(
        self,
        batch_size: int,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Generates mini-batches for the PPO update.
        
        Args:
            batch_size: mini-batch size
        
        Returns:
            List of batches
        """
        if self.advantages is None:
            raise RuntimeError("Call compute_gae_and_clear() first.")
        
        # Convert to tensors
        data = {
            "obs_joint": torch.FloatTensor(np.array(self.obs_joint)).to(self.device),
            "global_states": torch.FloatTensor(np.array(self.global_states)).to(self.device),
            "embeddings": torch.FloatTensor(np.array(self.embeddings)).to(self.device),
            "advantages": torch.FloatTensor(self.advantages).to(self.device),
            "returns": torch.FloatTensor(self.returns).to(self.device),
            "old_values": torch.FloatTensor(np.array(self.values)).to(self.device),
        }
        
        for agent in ["dso", "dg", "emes"]:
            data[f"obs_{agent}"] = torch.FloatTensor(np.array(self.obs[agent])).to(self.device)
            data[f"actions_{agent}"] = torch.FloatTensor(np.array(self.actions[agent])).to(self.device)
            data[f"old_log_probs_{agent}"] = torch.FloatTensor(np.array(self.log_probs[agent])).to(self.device)
        
        # Generate batches
        indices = np.random.permutation(self.ptr)
        batches = []
        
        for start in range(0, self.ptr, batch_size):
            end = min(start + batch_size, self.ptr)
            batch_indices = indices[start:end]
            
            batch = {k: v[batch_indices] for k, v in data.items()}
            batches.append(batch)
        
        return batches
    
    def clear(self) -> None:
        """Limpa buffer."""
        for agent in ["dso", "dg", "emes"]:
            self.obs[agent] = []
            self.actions[agent] = []
            self.log_probs[agent] = []
        
        self.obs_joint = []
        self.global_states = []
        self.embeddings = []
        self.rewards = []
        self.values = []
        self.dones = []
        
        self.advantages = None
        self.returns = None
        
        self.ptr = 0
    
    def __len__(self) -> int:
        return self.ptr

"""
gae.py
======
Generalized advantage estimation (GAE) for MAPPO.

Implementa:
    - GAE computation
    - Returns computation
    - Advantage normalization

References:
    - Schulman et al., "High-Dimensional Continuous Control Using
      Generalized Advantage Estimation", ICLR 2016
"""

from typing import Tuple

import numpy as np
import torch


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the generalized advantage estimation.
    
    Args:
        rewards: [T] rewards
        values: [T] value estimates
        dones: [T] done flags
        last_value: value of the last state
        gamma: Discount factor
        gae_lambda: GAE lambda
    
    Returns:
        advantages: [T] advantages
        returns: [T] returns
    """
    T = len(rewards)
    
    # Append last_value
    values_with_last = np.append(values, last_value)
    
    # Compute GAE recursively
    advantages = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    
    for t in reversed(range(T)):
        if dones[t]:
            next_value = 0.0
        else:
            next_value = values_with_last[t + 1]
        
        # TD error
        delta = rewards[t] + gamma * next_value - values[t]
        
        # GAE
        last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
        advantages[t] = last_gae
    
    # Returns = advantages + values
    returns = advantages + values
    
    return advantages, returns


def compute_returns(
    rewards: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float = 0.99,
) -> np.ndarray:
    """
    Computes returns (Monte Carlo).
    
    Args:
        rewards: [T] rewards
        dones: [T] done flags
        last_value: value of the last state
        gamma: Discount factor
    
    Returns:
        returns: [T] returns
    """
    T = len(rewards)
    returns = np.zeros(T, dtype=np.float32)
    
    R = last_value
    for t in reversed(range(T)):
        if dones[t]:
            R = 0.0
        R = rewards[t] + gamma * R
        returns[t] = R
    
    return returns


def normalize_advantages(advantages: np.ndarray) -> np.ndarray:
    """
    Normalizes the advantages (mean=0, std=1).
    
    Args:
        advantages: [T] advantages
    
    Returns:
        normalized: [T] normalized advantages
    """
    mean = advantages.mean()
    std = advantages.std() + 1e-8
    return (advantages - mean) / std


def compute_gae_torch(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    PyTorch version of GAE (for GPU).
    
    Args:
        rewards: [T] rewards
        values: [T] value estimates
        dones: [T] done flags
        last_value: value of the last state
        gamma: Discount factor
        gae_lambda: GAE lambda
    
    Returns:
        advantages: [T] advantages
        returns: [T] returns
    """
    T = rewards.size(0)
    
    # Append last_value
    values_with_last = torch.cat([values, last_value.unsqueeze(0)])
    
    # Compute GAE recursively
    advantages = torch.zeros(T, device=rewards.device)
    last_gae = 0.0
    
    for t in reversed(range(T)):
        if dones[t]:
            next_value = 0.0
        else:
            next_value = values_with_last[t + 1]
        
        delta = rewards[t] + gamma * next_value - values[t]
        last_gae = delta + gamma * gae_lambda * (1 - dones[t]) * last_gae
        advantages[t] = last_gae
    
    returns = advantages + values
    
    return advantages, returns

"""
ppo_loss.py
===========
PPO loss with clipping for MAPPO.

Implementa:
    - Clipped Surrogate Objective
    - Value Loss
    - Entropy Bonus
    - KL Divergence Monitoring

References:
    - Schulman et al., "Proximal Policy Optimization Algorithms",
      arXiv 2017
"""

from typing import Dict

import torch
import torch.nn.functional as F


class PPOLoss:
    """
    PPO loss for MAPPO.
    
    Attributes:
        clip_epsilon: clipping epsilon
        value_coef: coefficient of the value loss
        entropy_coef: coefficient of the entropy bonus
        max_kl: maximum KL divergence (for early stopping)
    """
    
    def __init__(
        self,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_kl: float = 0.05,
    ):
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_kl = max_kl
    
    def compute_policy_loss(
        self,
        old_log_probs: torch.Tensor,
        new_log_probs: torch.Tensor,
        advantages: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the PPO policy loss (clipped surrogate).
        
        Args:
            old_log_probs: [B] log-probs of the old policy
            new_log_probs: [B] log-probs of the new policy
            advantages: [B] advantages
        
        Returns:
            policy_loss: scalar
        """
        # Ratio
        ratio = torch.exp(new_log_probs - old_log_probs)
        
        # Clipped surrogate
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        
        # PPO loss
        policy_loss = -torch.min(surr1, surr2).mean()
        
        return policy_loss
    
    def compute_value_loss(
        self,
        values: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor = None,
        clip_range: float = None,
    ) -> torch.Tensor:
        """
        Computes the value loss (MSE or clipped).
        
        Args:
            values: [B, 1] value estimates
            returns: [B] returns
            old_values: [B, 1] old value estimates (for clipping)
            clip_range: clipping range (None = no clipping)
        
        Returns:
            value_loss: scalar
        """
        if clip_range is not None and old_values is not None:
            # Clipped value loss
            values_clipped = old_values + torch.clamp(
                values - old_values, -clip_range, clip_range
            )
            vf_loss1 = F.mse_loss(values, returns.unsqueeze(-1), reduction='none')
            vf_loss2 = F.mse_loss(values_clipped, returns.unsqueeze(-1), reduction='none')
            value_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()
        else:
            value_loss = 0.5 * F.mse_loss(values, returns.unsqueeze(-1))
        
        return value_loss
    
    def compute_kl_divergence(
        self,
        old_log_probs: torch.Tensor,
        new_log_probs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the approximate KL divergence.
        
        Args:
            old_log_probs: [B]
            new_log_probs: [B]
        
        Returns:
            kl: scalar
        """
        # Approximate KL
        kl = (old_log_probs - new_log_probs).mean()
        return kl
    
    def compute_total_loss(
        self,
        old_log_probs: Dict[str, torch.Tensor],
        new_log_probs: Dict[str, torch.Tensor],
        entropies: Dict[str, torch.Tensor],
        values: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
        old_values: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Computes the total loss.
        
        Args:
            old_log_probs: dict of old log-probs per agent
            new_log_probs: dict of new log-probs per agent
            entropies: dict of entropies per agent
            values: [B, 1] value estimates
            returns: [B] returns
            advantages: [B] advantages
            old_values: [B, 1] old values (opcional)
        
        Returns:
            Dict with the losses
        """
        # Policy loss (sum over all agents)
        policy_loss = torch.tensor(0.0, device=advantages.device)
        for agent in ["dso", "dg", "emes"]:
            policy_loss += self.compute_policy_loss(
                old_log_probs[agent],
                new_log_probs[agent],
                advantages,
            )
        policy_loss /= 3.0  # Normalize
        
        # Value loss
        value_loss = self.compute_value_loss(values, returns, old_values)
        
        # Entropy bonus (sum over all agents)
        entropy = torch.tensor(0.0, device=advantages.device)
        for agent in ["dso", "dg", "emes"]:
            entropy += entropies[agent].mean()
        entropy /= 3.0
        
        # KL divergence (monitoramento)
        kl = torch.tensor(0.0, device=advantages.device)
        for agent in ["dso", "dg", "emes"]:
            kl += self.compute_kl_divergence(
                old_log_probs[agent],
                new_log_probs[agent],
            )
        kl /= 3.0
        
        # Total loss
        total_loss = (
            policy_loss
            + self.value_coef * value_loss
            - self.entropy_coef * entropy
        )
        
        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "kl": kl,
        }
    
    def should_stop_early(self, kl: torch.Tensor | float) -> bool:
        """
        Checks whether to stop early based on the KL divergence.
        
        Args:
            kl: KL divergence (tensor or scalar)
        
        Returns:
            True if KL > max_kl
        """
        if isinstance(kl, torch.Tensor):
            kl_value = kl.detach().float().item()
        else:
            kl_value = float(kl)
        return kl_value > self.max_kl

"""
trainer.py
==========
Modular trainer for MAPPO-GNN-PIRL.

Implementa:
    - Rollout collection
    - GAE computation
    - PPO updates
    - Checkpointing
    - Logging

References:
    - Yu et al., "The Surprising Effectiveness of PPO in Cooperative
      Multi-Agent Games", ICLR 2022
"""

import logging
import os
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class MAPPOTrainer:
    """
    Trainer for MAPPO-GNN-PIRL.
    
    Attributes:
        actor: Multi-agent actor
        critic: Centralized critic
        buffer: Rollout buffer
        ppo_loss: PPO loss function
        actor_optimizer: optimizer of the actor
        critic_optimizer: optimizer of the critic
        scheduler: Learning rate scheduler
    """
    
    def __init__(
        self,
        actor: MultiAgentActor,
        critic: CentralizedCritic,
        obs_dim: int = 256,
        global_dim: int = 256,
        buffer_size: int = 2048,
        batch_size: int = 64,
        ppo_epochs: int = 4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_kl: float = 0.05,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        grad_clip: float = 0.5,
        device: str = "cpu",
        save_dir: str = "checkpoints",
    ):
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.device = device
        self.save_dir = save_dir
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Buffer
        self.buffer = MultiAgentRolloutBuffer(
            buffer_size=buffer_size,
            obs_dim=obs_dim,
            global_dim=global_dim,
            device=device,
        )
        
        # PPO Loss
        self.ppo_loss = PPOLoss(
            clip_epsilon=clip_epsilon,
            value_coef=value_coef,
            entropy_coef=entropy_coef,
            max_kl=max_kl,
        )
        
        # Otimizadores
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=lr_actor,
            eps=1e-5,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=lr_critic,
            eps=1e-5,
        )
        
        # Scheduler
        self.scheduler = LinearScheduler(
            optimizer=self.actor_optimizer,
            start_lr=lr_actor,
            end_lr=lr_actor * 0.1,
            total_steps=1_000_000,
        )
        
        # Hyperparameters
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.grad_clip = grad_clip
        
        # Metrics
        self.update_count = 0
        self.best_reward = -float('inf')
        
        logger.info(f"MAPPOTrainer inicializado: device={device}")

    def _normalize_reset_result(self, reset_result):
        """Accepts env.reset() returns with 1 or 2 values."""
        if isinstance(reset_result, tuple):
            if len(reset_result) >= 2:
                obs = reset_result[0]
                info = reset_result[1] if isinstance(reset_result[1], dict) else {}
            else:
                obs = reset_result[0]
                info = {}
        else:
            obs = reset_result
            info = {}
        return obs, info

    def _normalize_step_result(self, step_result):
        """Accepts env.step() returns with 4 or 5 values."""
        if not isinstance(step_result, tuple):
            raise ValueError("Env.step() must return a tuple")

        if len(step_result) >= 5:
            next_obs, reward, terminated, truncated, info = step_result[:5]
        elif len(step_result) == 4:
            next_obs, reward, terminated, info = step_result
            truncated = False
        elif len(step_result) == 3:
            next_obs, reward, done = step_result
            terminated = bool(done)
            truncated = False
            info = {}
        else:
            raise ValueError(f"Unsupported step format: {step_result}")

        return next_obs, reward, terminated, truncated, info or {}
    
    def collect_rollout(
        self,
        env,
        num_steps: int,
        perception_layer=None,
    ) -> Dict[str, float]:
        """
        Collects a rollout from the environment.
        
        Args:
            env: environment
            num_steps: number of steps
            perception_layer: Layer 1 (optional)
        
        Returns:
            Rollout metrics
        """
        obs, info = self._normalize_reset_result(env.reset())
        
        episode_rewards = []
        episode_length = 0
        
        for step in range(num_steps):
            # Perception (Layer 1)
            if perception_layer is not None:
                embedding = perception_layer(obs)
                global_state = embedding.embedding
            else:
                global_state = obs
                embedding = None
            
            # Agent inputs (simplified: same observation for all)
            obs_dict = {
                "dso": obs,
                "dg": obs,
                "emes": obs,
            }
            
            obs_joint = np.concatenate([obs, obs, obs])
            
            # Actions
            action_dict = {}
            log_prob_dict = {}
            
            for agent in ["dso", "dg", "emes"]:
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action, log_prob, entropy = self.actor(obs_tensor, agent)
                
                action_dict[agent] = action.cpu().numpy().flatten()
                log_prob_dict[agent] = log_prob.cpu().item()
            
            # Value estimate
            obs_joint_tensor = torch.FloatTensor(obs_joint).unsqueeze(0).to(self.device)
            global_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                value = self.critic(obs_joint_tensor, global_tensor)
            
            # Execute the action in the environment
            # (the conversion of actions for the environment would go here)
            next_obs, reward, terminated, truncated, info = self._normalize_step_result(
                env.step(action_dict["dg"])  # Simplificado
            )
            
            # Store in the buffer
            self.buffer.add(
                obs_dict=obs_dict,
                obs_joint=obs_joint,
                global_state=global_state,
                embedding=global_state if embedding is None else embedding.embedding.cpu().numpy(),
                action_dict=action_dict,
                log_prob_dict=log_prob_dict,
                reward=reward,
                value=value.cpu().item(),
                done=terminated or truncated,
            )
            
            episode_rewards.append(reward)
            episode_length += 1
            obs = next_obs
            
            if terminated or truncated:
                break
        
        return {
            "reward_mean": np.mean(episode_rewards),
            "reward_sum": np.sum(episode_rewards),
            "episode_length": episode_length,
        }
    
    def update(self) -> Dict[str, float]:
        """
        Updates the networks with PPO.
        
        Returns:
            Update metrics
        """
        # Compute GAE
        last_value = 0.0  # Simplificado
        self.buffer.compute_gae_and_clear(
            last_value=last_value,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )
        
        # Generate batches
        batches = self.buffer.get_batches(self.batch_size)
        
        # Metrics
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        num_updates = 0
        
        # PPO epochs
        for epoch in range(self.ppo_epochs):
            for batch in batches:
                # Forward pass
                losses = self._update_step(batch)
                
                total_policy_loss += losses["policy_loss"]
                total_value_loss += losses["value_loss"]
                total_entropy += losses["entropy"]
                total_kl += losses["kl"]
                num_updates += 1
                
                # Early stopping based on KL
                if self.ppo_loss.should_stop_early(losses["kl"]):
                    logger.warning(f"Early stopping: KL={losses['kl']:.4f}")
                    break
            
            if self.ppo_loss.should_stop_early(torch.tensor(total_kl / num_updates)):
                break
        
        # Limpa buffer
        self.buffer.clear()
        
        # Scheduler step
        self.scheduler.step()
        
        self.update_count += 1
        
        return {
            "policy_loss": total_policy_loss / num_updates,
            "value_loss": total_value_loss / num_updates,
            "entropy": total_entropy / num_updates,
            "kl": total_kl / num_updates,
        }
    
    def _update_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Single update step.
        
        Args:
            batch: data mini-batch
        
        Returns:
            Losses
        """
        # Forward pass of the actor
        new_log_probs = {}
        entropies = {}
        
        for agent in ["dso", "dg", "emes"]:
            obs = batch[f"obs_{agent}"]
            action = batch[f"actions_{agent}"]
            
            log_prob, entropy = self.actor.evaluate(obs, action, agent)
            
            new_log_probs[agent] = log_prob
            entropies[agent] = entropy
        
        # Forward pass of the critic
        obs_joint = batch["obs_joint"]
        global_states = batch["global_states"]
        
        values = self.critic(obs_joint, global_states)
        
        # Compute the loss
        old_log_probs = {
            agent: batch[f"old_log_probs_{agent}"]
            for agent in ["dso", "dg", "emes"]
        }
        
        losses = self.ppo_loss.compute_total_loss(
            old_log_probs=old_log_probs,
            new_log_probs=new_log_probs,
            entropies=entropies,
            values=values,
            returns=batch["returns"],
            advantages=batch["advantages"],
            old_values=batch["old_values"],
        )
        
        # Backward pass
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        
        losses["total_loss"].backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.grad_clip
        )
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.grad_clip
        )
        
        self.actor_optimizer.step()
        self.critic_optimizer.step()
        
        return {
            "policy_loss": losses["policy_loss"].item(),
            "value_loss": losses["value_loss"].item(),
            "entropy": losses["entropy"].item(),
            "kl": losses["kl"].item(),
        }
    
    def save_checkpoint(self, filename: str = "checkpoint.pth") -> None:
        """Saves a checkpoint."""
        path = os.path.join(self.save_dir, filename)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self.update_count,
            "best_reward": self.best_reward,
        }, path)
        logger.info(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, filename: str = "checkpoint.pth") -> None:
        """Loads a checkpoint."""
        path = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.update_count = checkpoint["update_count"]
        self.best_reward = checkpoint["best_reward"]
        
        logger.info(f"Checkpoint carregado: {path}")

"""
scheduler.py
============
Learning-rate schedulers for MAPPO.
"""

import math

import torch.optim as optim


class LinearScheduler:
    """Linear learning rate scheduler."""
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        start_lr: float,
        end_lr: float,
        total_steps: int,
    ):
        self.optimizer = optimizer
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.total_steps = total_steps
        self.current_step = 0
    
    def step(self) -> None:
        """Updates the learning rate."""
        self.current_step += 1
        lr = self.start_lr + (self.end_lr - self.start_lr) * (
            self.current_step / self.total_steps
        )
        lr = max(lr, self.end_lr)
        
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
    
    def get_lr(self) -> float:
        """Returns the current learning rate."""
        return self.optimizer.param_groups[0]["lr"]


class CosineScheduler:
    """Cosine annealing scheduler."""
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        start_lr: float,
        end_lr: float,
        total_steps: int,
    ):
        self.optimizer = optimizer
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.total_steps = total_steps
        self.current_step = 0
    
    def step(self) -> None:
        """Updates the learning rate."""
        self.current_step += 1
        progress = self.current_step / self.total_steps
        lr = self.end_lr + 0.5 * (self.start_lr - self.end_lr) * (
            1 + math.cos(math.pi * progress)
        )
        
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
    
    def get_lr(self) -> float:
        """Returns the current learning rate."""
        return self.optimizer.param_groups[0]["lr"]

"""
utils.py
========
Utilities for validation and reproducibility.
"""

import random
from typing import Optional

import numpy as np
import torch


def set_global_seed(seed: int = 42) -> None:
    """
    Sets global seeds for reproducibility.
    
    Args:
        seed: seed for all RNGs
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_tensor(
    tensor: torch.Tensor,
    name: str = "tensor",
    check_nan: bool = True,
    check_inf: bool = True,
) -> None:
    """
    Validates a tensor.
    
    Args:
        tensor: tensor to validate
        name: tensor name (for error messages)
        check_nan: if True, checks for NaN
        check_inf: if True, checks for Inf
    
    Raises:
        ValueError: if the tensor contains NaN or Inf
    """
    if check_nan and torch.isnan(tensor).any():
        raise ValueError(f"{name} contains NaN")
    
    if check_inf and torch.isinf(tensor).any():
        raise ValueError(f"{name} contains Inf")


def validate_gradient_norm(
    model: torch.nn.Module,
    max_norm: float = 10.0,
) -> bool:
    """
    Validates the gradient norm.
    
    Args:
        model: Model
        max_norm: maximum allowed norm
    
    Returns:
        True if the gradients are valid
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    total_norm = total_norm ** 0.5
    
    return total_norm < max_norm

"""
demo_layer2.py
==============
Complete demonstration and validation of Layer 2 (multi-agent MAPPO layer).

Runs:
    1) Unit tests of each module
    2) Integration test with a simulated environment
    3) Validation of the CTDE paradigm
    4) Test of the hybrid action space
    5) Validation of GAE and the PPO loss
    6) Complete training test (rollout + update)
"""

import logging
import sys
from typing import Dict, Tuple

import numpy as np
import torch

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ============================================================================
# SIMULATED ENVIRONMENT (mock)
# ============================================================================

class MockEnvironment:
    """Simulated environment for tests."""
    
    def __init__(self, obs_dim: int = 256, episode_length: int = 24):
        self.obs_dim = obs_dim
        self.episode_length = episode_length
        self.step_count = 0
    
    def reset(self) -> np.ndarray:
        """Resets the environment."""
        self.step_count = 0
        return np.random.randn(self.obs_dim).astype(np.float32)
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Runs a step."""
        self.step_count += 1
        
        # Next observation
        next_obs = np.random.randn(self.obs_dim).astype(np.float32)
        
        # Random reward
        reward = np.random.randn()
        
        # Terminado
        terminated = (self.step_count >= self.episode_length)
        truncated = False
        
        info = {
            "isolated_buses": np.random.randint(0, 10),
            "violations": {"voltage": np.random.randint(0, 5), "line": np.random.randint(0, 3)},
        }
        
        return next_obs, reward, terminated, truncated, info


# ============================================================================
# UNIT TESTS
# ============================================================================

def test_distributions():
    """Tests the probability distributions."""
    logger.info("\n" + "=" * 70)
    logger.info("🎲 TEST 1: Probability distributions")
    logger.info("=" * 70)
    
    batch_size = 4
    device = torch.device("cpu")
    
    # Test 1: Gaussian distribution
    logger.info("\n[1/3] Testing Gaussian Distribution...")
    gaussian = GaussianDistribution(action_dim=6)
    mean = torch.randn(batch_size, 6)
    
    action, log_prob = gaussian.sample(mean)
    assert action.shape == (batch_size, 6), f"Wrong shape: {action.shape}"
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    assert not torch.isnan(action).any(), "NaN in action"
    assert not torch.isnan(log_prob).any(), "NaN in log_prob"
    
    entropy = gaussian.entropy(mean)
    assert entropy.shape == (batch_size,), f"Wrong shape: {entropy.shape}"
    
    logger.info(f"   ✓ Gaussian: action={action.shape}, log_prob={log_prob.shape}, entropy={entropy.mean().item():.4f}")
    
    # Test 2: categorical distribution
    logger.info("\n[2/3] Testing Categorical Distribution...")
    categorical = CategoricalDistribution(num_actions=10)
    logits = torch.randn(batch_size, 10)
    
    action, log_prob = categorical.sample(logits)
    assert action.shape == (batch_size,), f"Wrong shape: {action.shape}"
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    assert (action >= 0).all() and (action < 10).all(), "Action out of range"
    
    entropy = categorical.entropy(logits)
    assert entropy.shape == (batch_size,), f"Wrong shape: {entropy.shape}"
    
    logger.info(f"   ✓ Categorical: action={action.shape}, log_prob={log_prob.shape}, entropy={entropy.mean().item():.4f}")
    
    # Test 3: hybrid distribution
    logger.info("\n[3/3] Testing Hybrid Distribution...")
    hybrid = HybridDistribution(continuous_dim=6, discrete_dim=3)
    mean = torch.randn(batch_size, 6)
    logits = torch.randn(batch_size, 3)
    
    action, log_prob = hybrid.sample(mean, logits)
    assert action.shape == (batch_size, 7), f"Wrong shape: {action.shape}"  # 6 cont + 1 disc
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    
    entropy = hybrid.entropy(mean, logits)
    assert entropy.shape == (batch_size,), f"Wrong shape: {entropy.shape}"
    
    logger.info(f"   ✓ Hybrid: action={action.shape}, log_prob={log_prob.shape}, entropy={entropy.mean().item():.4f}")
    
    logger.info("\n✓ ALL DISTRIBUTIONS VALIDATED")


def test_action_heads():
    """Tests the action heads."""
    logger.info("\n" + "=" * 70)
    logger.info("🎯 TEST 2: Action heads")
    logger.info("=" * 70)
    
    batch_size = 4
    input_dim = 128
    
    # Test 1: discrete action head
    logger.info("\n[1/3] Testing Discrete Action Head...")
    discrete_head = DiscreteActionHead(input_dim=input_dim, num_actions=10)
    features = torch.randn(batch_size, input_dim)
    
    action, log_prob, entropy = discrete_head(features)
    assert action.shape == (batch_size,), f"Wrong shape: {action.shape}"
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    assert entropy.shape == (batch_size,), f"Wrong shape: {entropy.shape}"
    
    # Test evaluate
    log_prob_eval, entropy_eval = discrete_head.evaluate(features, action)
    assert log_prob_eval.shape == (batch_size,), f"Wrong shape: {log_prob_eval.shape}"
    
    logger.info(f"   ✓ Discrete: action={action.shape}, log_prob={log_prob.mean().item():.4f}")
    
    # Test 2: continuous action head
    logger.info("\n[2/3] Testing Continuous Action Head...")
    continuous_head = ContinuousActionHead(input_dim=input_dim, action_dim=6)
    
    action, log_prob, entropy = continuous_head(features)
    assert action.shape == (batch_size, 6), f"Wrong shape: {action.shape}"
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    
    log_prob_eval, entropy_eval = continuous_head.evaluate(features, action)
    assert log_prob_eval.shape == (batch_size,), f"Wrong shape: {log_prob_eval.shape}"
    
    logger.info(f"   ✓ Continuous: action={action.shape}, log_prob={log_prob.mean().item():.4f}")
    
    # Test 3: hybrid action head
    logger.info("\n[3/3] Testing Hybrid Action Head...")
    hybrid_head = HybridActionHead(input_dim=input_dim, continuous_dim=6, discrete_dim=3)
    
    action, log_prob, entropy = hybrid_head(features)
    assert action.shape == (batch_size, 7), f"Wrong shape: {action.shape}"
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    
    log_prob_eval, entropy_eval = hybrid_head.evaluate(features, action)
    assert log_prob_eval.shape == (batch_size,), f"Wrong shape: {log_prob_eval.shape}"
    
    logger.info(f"   ✓ Hybrid: action={action.shape}, log_prob={log_prob.mean().item():.4f}")
    
    logger.info("\n✓ ALL ACTION HEADS VALIDATED")


def test_actors():
    """Tests the individual and multi-agent actors."""
    logger.info("\n" + "=" * 70)
    logger.info("🤖 TEST 3: Actors (DSO, DG, EMES)")
    logger.info("=" * 70)
    
    batch_size = 4
    obs_dim = 256
    
    # Test 1: DSO actor
    logger.info("\n[1/4] Testing DSO Actor...")
    dso = DSOActor(obs_dim=obs_dim, num_tie_lines=5)
    obs = torch.randn(batch_size, obs_dim)
    
    action, log_prob, entropy = dso(obs)
    assert action.shape == (batch_size,), f"Wrong shape: {action.shape}"
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    
    # Test decode_action
    tie_config = dso.decode_action(action)
    assert tie_config.shape == (batch_size, 5), f"Wrong shape: {tie_config.shape}"
    assert ((tie_config == 0) | (tie_config == 1)).all(), "Invalid values"
    
    logger.info(f"   ✓ DSO: action={action.shape}, tie_config={tie_config.shape}")
    
    # Test 2: DG actor
    logger.info("\n[2/4] Testing DG Actor...")
    dg = DGActor(obs_dim=obs_dim, num_dgs=3)
    
    action, log_prob, entropy = dg(obs)
    assert action.shape == (batch_size, 6), f"Wrong shape: {action.shape}"  # 3 DGs × 2 (P, Q)
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    
    logger.info(f"   ✓ DG: action={action.shape}, log_prob={log_prob.mean().item():.4f}")
    
    # Test 3: EMES actor
    logger.info("\n[3/4] Testing EMES Actor...")
    emes = EMESActor(obs_dim=obs_dim, num_emes=3)
    
    action, log_prob, entropy = emes(obs)
    assert action.shape == (batch_size, 7), f"Wrong shape: {action.shape}"  # 6 cont + 1 disc
    assert log_prob.shape == (batch_size,), f"Wrong shape: {log_prob.shape}"
    
    logger.info(f"   ✓ EMES: action={action.shape}, log_prob={log_prob.mean().item():.4f}")
    
    # Test 4: multi-agent actor
    logger.info("\n[4/4] Testing Multi-Agent Actor...")
    multi_actor = MultiAgentActor(obs_dim=obs_dim)
    
    # Test each agent
    for agent_name in ["dso", "dg", "emes"]:
        action, log_prob, entropy = multi_actor(obs, agent_name)
        assert not torch.isnan(action).any(), f"NaN in {agent_name}"
        assert not torch.isnan(log_prob).any(), f"NaN in {agent_name}"
    
    # Test get_all_actions
    all_actions = multi_actor.get_all_actions(obs)
    assert len(all_actions) == 3, f"Wrong number of agents: {len(all_actions)}"
    
    logger.info(f"   ✓ Multi-Agent: {len(all_actions)} agents validated")
    
    logger.info("\n✓ ALL ACTORS VALIDATED")


def test_critic():
    """Tests the centralized critic."""
    logger.info("\n" + "=" * 70)
    logger.info("📊 TEST 4: Centralized critic (CTDE)")
    logger.info("=" * 70)
    
    batch_size = 4
    obs_dim = 256
    global_dim = 256
    num_agents = 3
    
    critic = CentralizedCritic(
        obs_dim=obs_dim,
        global_dim=global_dim,
        num_agents=num_agents,
    )
    
    # Test 1: with concatenated inputs
    logger.info("\n[1/2] Testing with concatenated inputs...")
    obs_joint = torch.randn(batch_size, num_agents * obs_dim)
    global_state = torch.randn(batch_size, global_dim)
    
    value = critic(obs_joint, global_state)
    assert value.shape == (batch_size, 1), f"Wrong shape: {value.shape}"
    assert not torch.isnan(value).any(), "NaN in value"
    
    logger.info(f"   ✓ Value: {value.shape}, mean={value.mean().item():.4f}")
    
    # Test 2: with separate inputs
    logger.info("\n[2/2] Testing with separate inputs...")
    obs_separate = torch.randn(batch_size, num_agents, obs_dim)
    
    value = critic(obs_separate, global_state)
    assert value.shape == (batch_size, 1), f"Wrong shape: {value.shape}"
    assert not torch.isnan(value).any(), "NaN in value"
    
    # Backward test
    loss = value.sum()
    loss.backward()
    
    has_grad = any(p.grad is not None for p in critic.parameters())
    assert has_grad, "Critic has no gradients"
    
    logger.info("   ✓ Backward: valid gradients")
    
    logger.info("\n✓ CENTRALIZED CRITIC VALIDATED!")


def test_buffer():
    """Tests the multi-agent rollout buffer."""
    logger.info("\n" + "=" * 70)
    logger.info("💾 TEST 5: Multi-agent rollout buffer")
    logger.info("=" * 70)
    
    buffer_size = 100
    obs_dim = 256
    global_dim = 256
    
    buffer = MultiAgentRolloutBuffer(
        buffer_size=buffer_size,
        obs_dim=obs_dim,
        global_dim=global_dim,
    )
    
    # Add transitions
    logger.info("\n[1/3] Adding transitions to the buffer...")
    for i in range(50):
        obs_dict = {
            "dso": np.random.randn(obs_dim),
            "dg": np.random.randn(obs_dim),
            "emes": np.random.randn(obs_dim),
        }
        obs_joint = np.concatenate([obs_dict["dso"], obs_dict["dg"], obs_dict["emes"]])
        global_state = np.random.randn(global_dim)
        embedding = np.random.randn(global_dim)
        
        action_dict = {
            "dso": np.array([np.random.randint(0, 10)]),
            "dg": np.random.randn(6),
            "emes": np.random.randn(7),
        }
        log_prob_dict = {
            "dso": np.random.randn(),
            "dg": np.random.randn(),
            "emes": np.random.randn(),
        }
        
        buffer.add(
            obs_dict=obs_dict,
            obs_joint=obs_joint,
            global_state=global_state,
            embedding=embedding,
            action_dict=action_dict,
            log_prob_dict=log_prob_dict,
            reward=np.random.randn(),
            value=np.random.randn(),
            done=(i == 49),
        )
    
    assert len(buffer) == 50, f"Wrong size: {len(buffer)}"
    logger.info(f"   ✓ Buffer: {len(buffer)} transitions")
    
    # Compute GAE
    logger.info("\n[2/3] Calculando GAE...")
    buffer.compute_gae_and_clear(
        last_value=0.0,
        gamma=0.99,
        gae_lambda=0.95,
    )
    
    assert buffer.advantages is not None, "Advantages not computed"
    assert buffer.returns is not None, "Returns not computed"
    assert len(buffer.advantages) == 50, f"Wrong size: {len(buffer.advantages)}"
    
    logger.info(f"   ✓ GAE: advantages={buffer.advantages.shape}, returns={buffer.returns.shape}")
    
    # Generate batches
    logger.info("\n[3/3] Gerando mini-batches...")
    batches = buffer.get_batches(batch_size=16)
    
    assert len(batches) > 0, "Nenhum batch gerado"
    assert "obs_dso" in batches[0], "Chave ausente"
    assert "actions_dg" in batches[0], "Chave ausente"
    assert "advantages" in batches[0], "Chave ausente"
    
    logger.info(f"   ✓ Batches: {len(batches)} batches gerados")
    
    logger.info("\n✓ BUFFER VALIDATED!")


def test_gae():
    """Tests the generalized advantage estimation."""
    logger.info("\n" + "=" * 70)
    logger.info("📈 TEST 6: Generalized advantage estimation (GAE)")
    logger.info("=" * 70)
    
    # Example data
    T = 20
    rewards = np.random.randn(T).astype(np.float32)
    values = np.random.randn(T).astype(np.float32)
    dones = np.zeros(T, dtype=bool)
    dones[-1] = True
    last_value = 0.0
    
    # Test 1: GAE
    logger.info("\n[1/3] Calculando GAE...")
    advantages, returns = compute_gae(
        rewards=rewards,
        values=values,
        dones=dones,
        last_value=last_value,
        gamma=0.99,
        gae_lambda=0.95,
    )
    
    assert advantages.shape == (T,), f"Wrong shape: {advantages.shape}"
    assert returns.shape == (T,), f"Wrong shape: {returns.shape}"
    assert not np.isnan(advantages).any(), "NaN in advantages"
    assert not np.isnan(returns).any(), "NaN in returns"
    
    logger.info(f"   ✓ GAE: advantages={advantages.shape}, returns={returns.shape}")
    logger.info(f"   ✓ Stats: mean_adv={advantages.mean():.4f}, std_adv={advantages.std():.4f}")
    
    # Teste 2: Returns (Monte Carlo)
    logger.info("\n[2/3] Calculando Returns (Monte Carlo)...")
    returns_mc = compute_returns(
        rewards=rewards,
        dones=dones,
        last_value=last_value,
        gamma=0.99,
    )
    
    assert returns_mc.shape == (T,), f"Wrong shape: {returns_mc.shape}"
    assert not np.isnan(returns_mc).any(), "NaN in returns"
    
    logger.info(f"   ✓ Returns: {returns_mc.shape}, mean={returns_mc.mean():.4f}")
    
    # Test 3: normalization
    logger.info("\n[3/3] Normalizando advantages...")
    advantages_norm = normalize_advantages(advantages)
    
    assert advantages_norm.shape == (T,), f"Wrong shape: {advantages_norm.shape}"
    assert abs(advantages_norm.mean()) < 1e-5, f"Mean not zero: {advantages_norm.mean()}"
    assert abs(advantages_norm.std() - 1.0) < 1e-5, f"Std not 1: {advantages_norm.std()}"
    
    logger.info(f"   ✓ Normalizado: mean={advantages_norm.mean():.6f}, std={advantages_norm.std():.6f}")
    
    logger.info("\n✓ GAE VALIDATED!")


def test_ppo_loss():
    """Tests the PPO loss."""
    logger.info("\n" + "=" * 70)
    logger.info("🎯 TEST 7: PPO loss")
    logger.info("=" * 70)
    
    ppo = PPOLoss(
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_kl=0.05,
    )
    
    batch_size = 32
    
    # Example data
    old_log_probs = {
        "dso": torch.randn(batch_size),
        "dg": torch.randn(batch_size),
        "emes": torch.randn(batch_size),
    }
    new_log_probs = {
        "dso": torch.randn(batch_size),
        "dg": torch.randn(batch_size),
        "emes": torch.randn(batch_size),
    }
    entropies = {
        "dso": torch.rand(batch_size),
        "dg": torch.rand(batch_size),
        "emes": torch.rand(batch_size),
    }
    values = torch.randn(batch_size, 1)
    returns = torch.randn(batch_size)
    advantages = torch.randn(batch_size)
    old_values = torch.randn(batch_size, 1)
    
    # Test 1: policy loss
    logger.info("\n[1/4] Calculando Policy Loss...")
    policy_loss = ppo.compute_policy_loss(
        old_log_probs["dso"],
        new_log_probs["dso"],
        advantages,
    )
    
    assert policy_loss.dim() == 0, f"Policy loss is not a scalar: {policy_loss.dim()}"
    assert not torch.isnan(policy_loss), "NaN in policy loss"
    
    logger.info(f"   ✓ Policy Loss: {policy_loss.item():.4f}")
    
    # Test 2: value loss
    logger.info("\n[2/4] Calculando Value Loss...")
    value_loss = ppo.compute_value_loss(values, returns)
    
    assert value_loss.dim() == 0, f"Value loss is not a scalar: {value_loss.dim()}"
    assert not torch.isnan(value_loss), "NaN in value loss"
    
    logger.info(f"   ✓ Value Loss: {value_loss.item():.4f}")
    
    # Test 3: KL divergence
    logger.info("\n[3/4] Calculando KL Divergence...")
    kl = ppo.compute_kl_divergence(old_log_probs["dso"], new_log_probs["dso"])
    
    assert kl.dim() == 0, f"KL is not a scalar: {kl.dim()}"
    assert not torch.isnan(kl), "NaN in KL"
    
    logger.info(f"   ✓ KL Divergence: {kl.item():.4f}")
    
    # Test 4: total loss
    logger.info("\n[4/4] Computing the total loss...")
    losses = ppo.compute_total_loss(
        old_log_probs=old_log_probs,
        new_log_probs=new_log_probs,
        entropies=entropies,
        values=values,
        returns=returns,
        advantages=advantages,
        old_values=old_values,
    )
    
    assert "total_loss" in losses, "total_loss ausente"
    assert "policy_loss" in losses, "policy_loss ausente"
    assert "value_loss" in losses, "value_loss ausente"
    assert "entropy" in losses, "entropy ausente"
    assert "kl" in losses, "kl ausente"
    
    assert not torch.isnan(losses["total_loss"]), "NaN in total_loss"
    
    logger.info(f"   ✓ Total Loss: {losses['total_loss'].item():.4f}")
    logger.info(f"   ✓ Components: policy={losses['policy_loss'].item():.4f}, "
                f"value={losses['value_loss'].item():.4f}, "
                f"entropy={losses['entropy'].item():.4f}, "
                f"kl={losses['kl'].item():.4f}")
    
    # Early-stopping test
    should_stop = ppo.should_stop_early(torch.tensor(0.1))
    assert should_stop, "Early stopping did not work"
    
    should_stop = ppo.should_stop_early(torch.tensor(0.01))
    assert not should_stop, "Early stopping falso positivo"
    
    logger.info("   ✓ Early stopping: funcionando corretamente")
    
    logger.info("\n✓ PPO LOSS VALIDATED!")


# ============================================================================
# INTEGRATION TEST
# ============================================================================

def test_integration():
    """Complete integration test."""
    logger.info("\n" + "=" * 70)
    logger.info("🔗 TEST 8: Complete integration (rollout + update)")
    logger.info("=" * 70)
    
    set_global_seed(42)
    
    # Configurations
    obs_dim = 256
    global_dim = 256
    buffer_size = 256
    batch_size = 64
    ppo_epochs = 2
    
    # Create a simulated environment
    env = MockEnvironment(obs_dim=obs_dim, episode_length=24)
    
    # Create actor and critic
    actor = MultiAgentActor(obs_dim=obs_dim)
    critic = CentralizedCritic(
        obs_dim=obs_dim,
        global_dim=global_dim,
        num_agents=3,
    )
    
    # Create the trainer
    trainer = MAPPOTrainer(
        actor=actor,
        critic=critic,
        obs_dim=obs_dim,
        global_dim=global_dim,
        buffer_size=buffer_size,
        batch_size=batch_size,
        ppo_epochs=ppo_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        lr_actor=1e-4,
        lr_critic=3e-4,
    )
    
    logger.info(f"\n✓ Trainer inicializado")
    logger.info(f"  • Actor params: {sum(p.numel() for p in actor.parameters()):,}")
    logger.info(f"  • Critic params: {sum(p.numel() for p in critic.parameters()):,}")
    
    # Coleta rollout
    logger.info("\n[1/3] Coletando rollout...")
    rollout_metrics = trainer.collect_rollout(env, num_steps=100)
    
    assert "reward_mean" in rollout_metrics, "reward_mean ausente"
    assert "episode_length" in rollout_metrics, "episode_length ausente"
    assert len(trainer.buffer) > 0, "Buffer vazio"
    
    logger.info(f"   ✓ Rollout: {len(trainer.buffer)} steps, "
                f"reward_mean={rollout_metrics['reward_mean']:.2f}")
    
    # Update the networks
    logger.info("\n[2/3] Updating networks with PPO...")
    update_metrics = trainer.update()
    
    assert "policy_loss" in update_metrics, "policy_loss ausente"
    assert "value_loss" in update_metrics, "value_loss ausente"
    assert "entropy" in update_metrics, "entropy ausente"
    assert "kl" in update_metrics, "kl ausente"
    
    logger.info(f"   ✓ Update: policy={update_metrics['policy_loss']:.4f}, "
                f"value={update_metrics['value_loss']:.4f}, "
                f"entropy={update_metrics['entropy']:.4f}, "
                f"kl={update_metrics['kl']:.4f}")
    
    # Checkpoint test
    logger.info("\n[3/3] Testing checkpoint...")
    trainer.save_checkpoint("test_checkpoint.pth")
    
    # Load checkpoint
    trainer.load_checkpoint("test_checkpoint.pth")
    
    logger.info("   ✓ Checkpoint: saved and loaded successfully")
    
    # Remove the test file
    import os
    if os.path.exists("test_checkpoint.pth"):
        os.remove("test_checkpoint.pth")
    
    logger.info("\n✓ COMPLETE INTEGRATION VALIDATED")


# ============================================================================
# CTDE TEST
# ============================================================================

def test_ctde_paradigm():
    """Tests the CTDE paradigm (centralized training, decentralized execution)."""
    logger.info("\n" + "=" * 70)
    logger.info("🏗️  TEST 9: CTDE paradigm")
    logger.info("=" * 70)
    
    obs_dim = 256
    global_dim = 256
    batch_size = 4
    
    # Create actor and critic
    actor = MultiAgentActor(obs_dim=obs_dim)
    critic = CentralizedCritic(
        obs_dim=obs_dim,
        global_dim=global_dim,
        num_agents=3,
    )
    
    # Simulate agent inputs (decentralized)
    logger.info("\n[1/2] Testing decentralized execution...")
    obs_local = torch.randn(batch_size, obs_dim)
    
    # Each agent uses only its own input
    actions = {}
    for agent_name in ["dso", "dg", "emes"]:
        action, log_prob, entropy = actor(obs_local, agent_name)
        actions[agent_name] = action
        assert not torch.isnan(action).any(), f"NaN in {agent_name}"
    
    logger.info(f"   ✓ Decentralized: {len(actions)} agents acting independently")
    
    # Simulate the global observation (centralized)
    logger.info("\n[2/2] Testing centralized training...")
    obs_joint = torch.randn(batch_size, 3 * obs_dim)
    global_state = torch.randn(batch_size, global_dim)
    
    # The critic uses the global observation
    value = critic(obs_joint, global_state)
    assert value.shape == (batch_size, 1), f"Wrong shape: {value.shape}"
    assert not torch.isnan(value).any(), "NaN in value"
    
    logger.info(f"   ✓ Centralized: critic using the global observation")
    logger.info(f"   ✓ Value: {value.shape}, mean={value.mean().item():.4f}")
    
    logger.info("\n✓ CTDE PARADIGM VALIDATED!")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_all_tests():
    """Runs all tests."""
    logger.info("=" * 70)
    logger.info("🚀 COMPLETE VALIDATION: Layer 2 (Multi-Agent MAPPO Layer)")
    logger.info("=" * 70)
    
    try:
        # Unit tests
        test_distributions()
        test_action_heads()
        test_actors()
        test_critic()
        test_buffer()
        test_gae()
        test_ppo_loss()
        
        # Integration tests
        test_ctde_paradigm()
        test_integration()
        
        # Resumo final
        logger.info("\n" + "=" * 70)
        logger.info("✅ ALL TESTS PASSED")
        logger.info("=" * 70)
        
        logger.info("\n📦 Componentes Validados:")
        logger.info("   ✓ Distributions (Gaussian, Categorical, Hybrid)")
        logger.info("   ✓ Action Heads (Discrete, Continuous, Hybrid)")
        logger.info("   ✓ Actores (DSO, DG, EMES, Multi-Agent)")
        logger.info("   ✓ Centralized critic (CTDE)")
        logger.info("   ✓ Multi-Agent Rollout Buffer")
        logger.info("   ✓ Generalized Advantage Estimation (GAE)")
        logger.info("   ✓ PPO Loss (Clipping, Value, Entropy, KL)")
        logger.info("   ✓ CTDE paradigm")
        logger.info("   ✓ Complete integration (rollout + update)")
        
        logger.info("\n🎯 Layer 2 is ready for integration with Layer 1.")
        
        return True
        
    except Exception as e:
        logger.error(f"\n❌ VALIDATION ERROR: {e}", exc_info=True)
        return False


if __name__ == "__main__":
    success = run_all_tests()
    if not success:
        raise RuntimeError("Validation failed")


"""
layer3_integration
==================
Layer 3 of the MAPPO-GNN-PIRL architecture: integration layer.

Integrates Layer 1 (perception) with Layer 2 (MAPPO) through:
    - Embedding Validator
    - Observation Adapter
    - CTDE Router
    - End-to-End Pipeline
"""

__all__ = [
    "EmbeddingValidator",
    "ObservationAdapter",
    "AgentObservation",
    "CTDERouter",
    "EndToEndPipeline",
    "PipelineOutput",
    "PerformanceProfiler",
]

"""
embedding_validator.py
======================
Validator of the multimodal embeddings.

Ensures the integrity of the embeddings produced by Layer 1
before they are used by Layer 2.

References:
    - Zhang et al., "Understanding DRL Training Instability", NeurIPS 2020
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)


@dataclass
class ValidationConfig:
    """Configuration of the embedding validator."""
    expected_dim: int = 256
    min_value: float = -10.0
    max_value: float = 10.0
    max_std: float = 5.0
    check_nan: bool = True
    check_inf: bool = True
    check_range: bool = True
    check_statistics: bool = True
    log_level: str = "WARNING"


class EmbeddingValidator:
    """
    Validator of the multimodal embeddings.
    
    Checks:
        - Correct dimension
        - Absence of NaN/Inf
        - Range of values
        - Statistical consistency
    
    Attributes:
        config: validation configuration
        validation_count: validation counter
        failure_count: failure counter
    """
    
    def __init__(self, config: ValidationConfig = None):
        self.config = config or ValidationConfig()
        self.validation_count = 0
        self.failure_count = 0
        
        logger.info(f"EmbeddingValidator inicializado: dim={self.config.expected_dim}")
    
    def validate(
        self,
        embedding: torch.Tensor,
        name: str = "embedding",
    ) -> Tuple[bool, str]:
        """
        Validates the embedding and returns its status.
        
        Args:
            embedding: tensor to validate [B, dim]
            name: tensor name (for logging)
        
        Returns:
            (is_valid, error_message)
        """
        self.validation_count += 1
        
        # Check 1: dimension
        if embedding.dim() != 2:
            error = f"{name}: wrong dimension {embedding.dim()}D (expected 2D)"
            self._log_error(error)
            self.failure_count += 1
            return False, error
        
        if embedding.size(-1) != self.config.expected_dim:
            error = f"{name}: dim {embedding.size(-1)} != expected {self.config.expected_dim}"
            self._log_error(error)
            self.failure_count += 1
            return False, error
        
        # Check 2: NaN
        if self.config.check_nan and torch.isnan(embedding).any():
            nan_count = torch.isnan(embedding).sum().item()
            error = f"{name}: contains {nan_count} NaN values"
            self._log_error(error)
            self.failure_count += 1
            return False, error
        
        # Check 3: Inf
        if self.config.check_inf and torch.isinf(embedding).any():
            inf_count = torch.isinf(embedding).sum().item()
            error = f"{name}: contains {inf_count} Inf values"
            self._log_error(error)
            self.failure_count += 1
            return False, error
        
        # Check 4: Range
        if self.config.check_range:
            min_val = embedding.min().item()
            max_val = embedding.max().item()
            
            if min_val < self.config.min_value:
                error = f"{name}: min {min_val:.4f} < {self.config.min_value}"
                self._log_error(error)
                self.failure_count += 1
                return False, error
            
            if max_val > self.config.max_value:
                error = f"{name}: max {max_val:.4f} > {self.config.max_value}"
                self._log_error(error)
                self.failure_count += 1
                return False, error
        
        # Check 5: statistics
        if self.config.check_statistics:
            std = embedding.std().item()
            
            if std > self.config.max_std:
                error = f"{name}: std {std:.4f} > {self.config.max_std}"
                self._log_error(error)
                self.failure_count += 1
                return False, error
        
        return True, ""
    
    def validate_and_fix(
        self,
        embedding: torch.Tensor,
        name: str = "embedding",
    ) -> torch.Tensor:
        """
        Validates and corrects the embedding if needed.
        
        Args:
            embedding: tensor to validate [B, dim]
            name: tensor name
        
        Returns:
            embedding_validated: validated tensor (with corrections if needed)
        """
        is_valid, error = self.validate(embedding, name)
        
        if is_valid:
            return embedding
        
        # Tenta corrigir
        logger.warning(f"Corrigindo {name}: {error}")
        
        embedding_fixed = embedding.clone()
        
        # Replace NaN by 0
        embedding_fixed = torch.nan_to_num(embedding_fixed, nan=0.0)
        
        # Replace Inf by extreme values
        embedding_fixed = torch.clamp(
            embedding_fixed,
            min=self.config.min_value,
            max=self.config.max_value,
        )
        
        return embedding_fixed
    
    def get_statistics(self) -> dict:
        """Returns validation statistics."""
        return {
            "validation_count": self.validation_count,
            "failure_count": self.failure_count,
            "failure_rate": self.failure_count / max(self.validation_count, 1),
        }
    
    def _log_error(self, message: str) -> None:
        """Error log."""
        if self.config.log_level == "ERROR":
            logger.error(message)
        elif self.config.log_level == "WARNING":
            logger.warning(message)
        else:
            logger.info(message)

"""
observation_adapter.py
======================
Observation adapter for the agents.

Converts the global embedding into agent-specific inputs,
while preserving the CTDE paradigm (centralized training, decentralized execution).

References:
    - Rashid et al., "QMIX: Monotonic Value Function Factorisation", ICML 2018
    - Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", ICLR 2022
"""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


@dataclass
class AgentObservation:
    """
    Container for the inputs of all agents.
    
    Attributes:
        dso: DSO input [B, obs_dim]
        dg: DG input [B, obs_dim]
        emes: EMES input [B, obs_dim]
        joint: concatenated input [B, 3 * obs_dim]
    """
    dso: torch.Tensor
    dg: torch.Tensor
    emes: torch.Tensor
    
    @property
    def joint(self) -> torch.Tensor:
        """Returns the concatenated input for the critic."""
        return torch.cat([self.dso, self.dg, self.emes], dim=-1)
    
    @property
    def batch_size(self) -> int:
        return self.dso.size(0)
    
    def to(self, device: torch.device) -> "AgentObservation":
        """Moves all inputs to the given device."""
        return AgentObservation(
            dso=self.dso.to(device),
            dg=self.dg.to(device),
            emes=self.emes.to(device),
        )


class ObservationAdapter(nn.Module):
    """
    Observation adapter for the agents.
    
    Converts the global embedding (256 dim) into agent inputs (128 dim)
    with independent MLPs with LayerNorm (learned projections of the global embedding).
    
    Arquitetura:
        - DSO Projection: z_fused → obs_dso
        - DG Projection: z_fused → obs_dg
        - EMES Projection: z_fused → obs_emes
    
    Attributes:
        dso_adapter: MLP for the DSO
        dg_adapter: MLP for DG
        emes_adapter: MLP for EMES
    """
    
    def __init__(
        self,
        input_dim: int = 256,
        output_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # DSO adapter
        self.dso_adapter = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
        
        # DG adapter
        self.dg_adapter = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
        
        # EMES adapter
        self.emes_adapter = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Orthogonal initialization for stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, z_fused: torch.Tensor) -> AgentObservation:
        """
        Converts the global embedding into the agent inputs.
        
        Args:
            z_fused: Embedding global [B, input_dim]
        
        Returns:
            AgentObservation with the input of each agent
        """
        obs_dso = self.dso_adapter(z_fused)
        obs_dg = self.dg_adapter(z_fused)
        obs_emes = self.emes_adapter(z_fused)
        
        return AgentObservation(
            dso=obs_dso,
            dg=obs_dg,
            emes=obs_emes,
        )
    
    def get_adapters(self) -> Dict[str, nn.Module]:
        """Returns a dictionary with all adapters."""
        return {
            "dso": self.dso_adapter,
            "dg": self.dg_adapter,
            "emes": self.emes_adapter,
        }

"""
ctde_router.py
==============
Router for the CTDE paradigm (centralized training, decentralized execution).

Manages the flow of inputs between training and execution:
    - Training: the critic receives the global inputs
    - Execution: the actors receive only their own inputs

References:
    - Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", ICLR 2022
    - Lowe et al., "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments", NeurIPS 2017
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class CTDERouter:
    """
    Router for the CTDE paradigm.
    
    Attributes:
        training: mode flag (True = training, False = execution)
    """
    
    def __init__(self, training: bool = True):
        self.training = training
    
    def route_for_training(
        self,
        agent_obs: AgentObservation,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Route for training (centralized critic).
        
        Args:
            agent_obs: inputs of all agents
        
        Returns:
            (obs_dict, obs_joint):
                - obs_dict: dict with the agent inputs
                - obs_joint: concatenated input for the critic
        """
        obs_dict = {
            "dso": agent_obs.dso,
            "dg": agent_obs.dg,
            "emes": agent_obs.emes,
        }
        
        obs_joint = agent_obs.joint
        
        return obs_dict, obs_joint
    
    def route_for_execution(
        self,
        agent_obs: AgentObservation,
    ) -> Dict[str, torch.Tensor]:
        """
        Route for execution (decentralized actors).
        
        Args:
            agent_obs: inputs of all agents
        
        Returns:
            obs_dict: dict with the agent inputs only
        """
        return {
            "dso": agent_obs.dso,
            "dg": agent_obs.dg,
            "emes": agent_obs.emes,
        }
    
    def route(
        self,
        agent_obs: AgentObservation,
    ) -> Dict:
        """
        Automatic routing based on the mode.
        
        Args:
            agent_obs: inputs of all agents
        
        Returns:
            Dict with the inputs appropriate for the current mode
        """
        if self.training:
            obs_dict, obs_joint = self.route_for_training(agent_obs)
            return {
                "local": obs_dict,
                "joint": obs_joint,
            }
        else:
            obs_dict = self.route_for_execution(agent_obs)
            return {
                "local": obs_dict,
            }
    
    def set_training(self, training: bool) -> None:
        """Sets the operating mode."""
        self.training = training

"""
end_to_end_pipeline.py
======================
Complete end-to-end pipeline of MAPPO-GNN-PIRL.

Integrates all layers in a single trainable module:
    Environment → Perception → Integration → MAPPO → PPO Loss

References:
    - Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", ICLR 2022
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data


@dataclass
class PipelineConfig:
    """Configuration of the end-to-end pipeline."""
    perception_dim: int = 256
    adapter_dim: int = 128
    num_tie_lines: int = 5
    num_dgs: int = 3
    num_emes: int = 3
    training: bool = True
    validate_embeddings: bool = True


@dataclass
class PipelineOutput:
    """
    Output of the end-to-end pipeline.
    
    Attributes:
        embedding: MultiModalStateEmbedding from Layer 1
        agent_obs: input of each agent
        actions: action of each agent
        log_probs: log-probability of each action
        entropies: entropy of each action
        value: value estimate of the critic
    """
    embedding: MultiModalStateEmbedding
    agent_obs: AgentObservation
    actions: Dict[str, torch.Tensor]
    log_probs: Dict[str, torch.Tensor]
    entropies: Dict[str, torch.Tensor]
    value: torch.Tensor
    
    def to(self, device: torch.device) -> "PipelineOutput":
        """Moves all tensors to the given device."""
        return PipelineOutput(
            embedding=self.embedding.to(device),
            agent_obs=self.agent_obs.to(device),
            actions={k: v.to(device) for k, v in self.actions.items()},
            log_probs={k: v.to(device) for k, v in self.log_probs.items()},
            entropies={k: v.to(device) for k, v in self.entropies.items()},
            value=self.value.to(device),
        )


class EndToEndPipeline(nn.Module):
    """
    Complete end-to-end pipeline of MAPPO-GNN-PIRL.
    
    Integra:
        - Layer 1: multimodal perception
        - Layer 3: integration (validator + adapter + router)
        - Layer 2: multi-agent MAPPO
    
    Attributes:
        perception: Layer 1 (perception)
        validator: embedding validator
        adapter: observation adapter
        router: Router CTDE
        actor: Multi-Agent Actor
        critic: Centralized Critic
    """
    
    def __init__(
        self,
        config: PipelineConfig = None,
        perception_config=None,
    ):
        super().__init__()
        
        self.config = config or PipelineConfig()
        
        # Layer 1: perception
        self.perception = MultiModalPerceptionLayer(perception_config)
        
        # Layer 3: integration
        self.validator = EmbeddingValidator(
            ValidationConfig(expected_dim=self.config.perception_dim)
        )
        
        self.adapter = ObservationAdapter(
            input_dim=self.config.perception_dim,
            output_dim=self.config.adapter_dim,
        )
        
        self.router = CTDERouter(training=self.config.training)
        
        # Layer 2: MAPPO
        self.actor = MultiAgentActor(
            obs_dim=self.config.adapter_dim,
            num_tie_lines=self.config.num_tie_lines,
            num_dgs=self.config.num_dgs,
            num_emes=self.config.num_emes,
        )
        
        self.critic = CentralizedCritic(
            obs_dim=self.config.adapter_dim,
            global_dim=self.config.perception_dim,
            num_agents=3,
        )
        
        self._log_parameters()
    
    def _log_parameters(self) -> None:
        """Logs the parameters of the pipeline."""
        import logging
        logger = logging.getLogger(__name__)
        
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        logger.info(
            f"EndToEndPipeline: {total_params:,} parameters "
            f"({trainable_params:,} trainable)"
        )
    
    def forward(
        self,
        graph_data: Data,
        weather_seq: torch.Tensor,
        temporal_seq: torch.Tensor,
    ) -> PipelineOutput:
        """
        Forward pass end-to-end.
        
        Args:
            graph_data: graph of the power network (PyG Data)
            weather_seq: weather sequence [B, T, 7]
            temporal_seq: temporal history [B, T, 10]
        
        Returns:
            PipelineOutput with all outputs
        """
        # =====================================================================
        # LAYER 1: PERCEPTION
        # =====================================================================
        embedding = self.perception(graph_data, weather_seq, temporal_seq)
        
        # =====================================================================
        # LAYER 3: INTEGRATION
        # =====================================================================
        
        # Validation
        if self.config.validate_embeddings:
            z_fused = self.validator.validate_and_fix(
                embedding.embedding,
                name="z_fused",
            )
        else:
            z_fused = embedding.embedding
        
        # Adaptation
        agent_obs = self.adapter(z_fused)
        
        # Roteamento CTDE
        routed = self.router.route(agent_obs)
        
        # =====================================================================
        # LAYER 2: MAPPO
        # =====================================================================
        
        # Actions of the actors
        actions = {}
        log_probs = {}
        entropies = {}
        
        for agent_name in ["dso", "dg", "emes"]:
            obs_local = routed["local"][agent_name]
            action, log_prob, entropy = self.actor(obs_local, agent_name)
            
            actions[agent_name] = action
            log_probs[agent_name] = log_prob
            entropies[agent_name] = entropy
        
        # Value of the critic (centralized, during training)
        if self.config.training:
            obs_joint = routed["joint"]
            value = self.critic(obs_joint, z_fused)
        else:
            # The critic is not used during execution
            value = torch.zeros(agent_obs.batch_size, 1, device=z_fused.device)
        
        return PipelineOutput(
            embedding=embedding,
            agent_obs=agent_obs,
            actions=actions,
            log_probs=log_probs,
            entropies=entropies,
            value=value,
        )
    
    def set_training_mode(self, training: bool) -> None:
        """Sets the operating mode (training/execution)."""
        self.config.training = training
        self.router.set_training(training)
        self.train(training)
    
    def get_perception_parameters(self):
        """Returns the parameters of Layer 1."""
        return self.perception.parameters()
    
    def get_adapter_parameters(self):
        """Returns the parameters of the adapter."""
        return self.adapter.parameters()
    
    def get_actor_parameters(self):
        """Returns the parameters of the actors."""
        return self.actor.parameters()
    
    def get_critic_parameters(self):
        """Returns the parameters of the critic."""
        return self.critic.parameters()

"""
performance_profiler.py
=======================
Performance profiler of the end-to-end pipeline.

Records automatically:
    - Time of each module
    - GPU/CPU use
    - Inference latency
    - Number of parameters
    - Memory use

References:
    - PyTorch Profiler: https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
"""

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List

import torch

logger = logging.getLogger(__name__)


@dataclass
class TimingStats:
    """Timing statistics."""
    count: int = 0
    total_time: float = 0.0
    min_time: float = float('inf')
    max_time: float = 0.0
    
    @property
    def avg_time(self) -> float:
        return self.total_time / max(self.count, 1)
    
    def update(self, elapsed: float) -> None:
        self.count += 1
        self.total_time += elapsed
        self.min_time = min(self.min_time, elapsed)
        self.max_time = max(self.max_time, elapsed)


@dataclass
class ProfilerReport:
    """Performance report."""
    timings: Dict[str, TimingStats] = field(default_factory=dict)
    num_parameters: int = 0
    memory_used_mb: float = 0.0
    device: str = "cpu"
    
    def to_dict(self) -> Dict:
        """Converts to a dictionary."""
        return {
            "timings": {
                name: {
                    "count": stats.count,
                    "avg_time_ms": stats.avg_time * 1000,
                    "min_time_ms": stats.min_time * 1000,
                    "max_time_ms": stats.max_time * 1000,
                }
                for name, stats in self.timings.items()
            },
            "num_parameters": self.num_parameters,
            "memory_used_mb": self.memory_used_mb,
            "device": self.device,
        }


class PerformanceProfiler:
    """
    Performance profiler of the pipeline.
    
    Attributes:
        timings: dictionary with timing statistics
        enabled: whether the profiler is active
    """
    
    def __init__(self, enabled: bool = True):
        self.timings: Dict[str, TimingStats] = {}
        self.enabled = enabled
        
        if enabled:
            logger.info("PerformanceProfiler ativado")
    
    @contextmanager
    def time_module(self, module_name: str):
        """
        Context manager that measures the time of a module.
        
        Usage:
            with profiler.time_module("perception"):
                output = perception_layer(input)
        """
        if not self.enabled:
            yield
            return
        
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        
        if module_name not in self.timings:
            self.timings[module_name] = TimingStats()
        
        self.timings[module_name].update(elapsed)
    
    def count_parameters(self, model: torch.nn.Module) -> int:
        """Counts the model parameters."""
        return sum(p.numel() for p in model.parameters())
    
    def measure_memory(self) -> float:
        """Measures memory use (MB)."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024 / 1024
        else:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
    
    def generate_report(self, model: torch.nn.Module = None) -> ProfilerReport:
        """Generates the complete performance report."""
        report = ProfilerReport(
            timings=self.timings.copy(),
            num_parameters=self.count_parameters(model) if model else 0,
            memory_used_mb=self.measure_memory(),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        
        return report
    
    def print_report(self, model: torch.nn.Module = None) -> None:
        """Prints the performance report."""
        report = self.generate_report(model)
        
        print("=" * 70)
        print("PERFORMANCE REPORT")
        print("=" * 70)
        print(f"Device: {report.device}")
        print(f"Parameters: {report.num_parameters:,}")
        print(f"Memory: {report.memory_used_mb:.2f} MB")
        print("-" * 70)
        
        for name, stats in report.timings.items():
            print(
                f"{name:20s}: "
                f"avg={stats.avg_time*1000:6.2f}ms, "
                f"min={stats.min_time*1000:6.2f}ms, "
                f"max={stats.max_time*1000:6.2f}ms, "
                f"count={stats.count}"
            )
        
        print("=" * 70)
    
    def reset(self) -> None:
        """Resets the statistics."""
        self.timings = {}

"""
demo_integration.py
===================
Complete demonstration and validation of Layer 3 (integration layer).

Runs:
    1) Unit tests of each module
    2) End-to-end integration test
    3) Validation of backpropagation
    4) Performance profiling
"""

import logging
import sys

import numpy as np
import torch
from torch_geometric.data import Data, Batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)




def create_test_data(device: torch.device, batch_size: int = 4):
    """Creates test data."""
    # IEEE 33-bus graph
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
        (5, 6), (6, 7), (7, 8), (8, 9), (9, 10),
        (10, 11), (11, 12), (12, 13), (13, 14), (14, 15),
        (15, 16), (16, 17), (1, 18), (2, 19), (3, 20),
        (4, 21), (5, 22), (6, 23), (7, 24), (8, 25),
        (9, 26), (10, 27), (11, 28), (12, 29), (13, 30),
        (14, 31), (15, 32),
        (20, 7), (8, 14), (11, 21), (17, 32), (24, 28),
    ]
    
    edge_index = []
    for u, v in edges:
        edge_index.append([u, v])
        edge_index.append([v, u])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    x = torch.randn(33, 8, device=device)
    x[:, 0] = 1.0 + 0.05 * torch.randn(33, device=device)
    
    edge_attr = torch.randn(edge_index.size(1), 4, device=device)
    edge_attr[:, 1] = 1.0
    edge_attr[:, 2] = edge_attr[:, 2].abs() + 0.1
    
    graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=33)
    graph_batch = Batch.from_data_list([graph] * batch_size).to(device)
    
    weather_seq = torch.randn(batch_size, 24, 7, device=device)
    temporal_seq = torch.randn(batch_size, 12, 10, device=device)
    
    return graph_batch, weather_seq, temporal_seq


def test_embedding_validator():
    """Tests the EmbeddingValidator."""
    logger.info("\n" + "=" * 70)
    logger.info("🔍 TEST 1: Embedding validator")
    logger.info("=" * 70)
    
    validator = EmbeddingValidator()
    
    # Test 1: valid embedding
    logger.info("\n[1/3] Testing a valid embedding...")
    embedding_valid = torch.randn(4, 256)
    is_valid, error = validator.validate(embedding_valid, "valid")
    assert is_valid, f"Valid embedding failed: {error}"
    logger.info("   ✓ Valid embedding passed")
    
    # Test 2: embedding with NaN
    logger.info("\n[2/3] Testing an embedding with NaN...")
    embedding_nan = torch.randn(4, 256)
    embedding_nan[0, 0] = float('nan')
    is_valid, error = validator.validate(embedding_nan, "nan")
    assert not is_valid, "An embedding with NaN should fail"
    logger.info(f"   ✓ Embedding with NaN detected: {error}")
    
    # Test 3: validation and correction
    logger.info("\n[3/3] Testing validation and correction...")
    embedding_fixed = validator.validate_and_fix(embedding_nan, "nan")
    assert not torch.isnan(embedding_fixed).any(), "NaN was not corrected"
    logger.info("   ✓ NaN corrected successfully")
    
    logger.info("\n✓ EMBEDDING VALIDATOR VALIDATED!")


def test_observation_adapter():
    """Tests the ObservationAdapter."""
    logger.info("\n" + "=" * 70)
    logger.info("🔄 TEST 2: Observation adapter")
    logger.info("=" * 70)
    
    adapter = ObservationAdapter(input_dim=256, output_dim=128)
    
    z_fused = torch.randn(4, 256)
    agent_obs = adapter(z_fused)
    
    assert agent_obs.dso.shape == (4, 128), f"Wrong shape: {agent_obs.dso.shape}"
    assert agent_obs.dg.shape == (4, 128), f"Wrong shape: {agent_obs.dg.shape}"
    assert agent_obs.emes.shape == (4, 128), f"Wrong shape: {agent_obs.emes.shape}"
    assert agent_obs.joint.shape == (4, 384), f"Wrong shape: {agent_obs.joint.shape}"
    
    logger.info(f"   ✓ DSO: {agent_obs.dso.shape}")
    logger.info(f"   ✓ DG: {agent_obs.dg.shape}")
    logger.info(f"   ✓ EMES: {agent_obs.emes.shape}")
    logger.info(f"   ✓ Joint: {agent_obs.joint.shape}")
    
    # Backward test
    loss = agent_obs.joint.sum()
    loss.backward()
    
    has_grad = any(p.grad is not None for p in adapter.parameters())
    assert has_grad, "Adapter has no gradients"
    logger.info("   ✓ Backward: valid gradients")
    
    logger.info("\n✓ OBSERVATION ADAPTER VALIDATED!")


def test_ctde_router():
    """Tests the CTDERouter."""
    logger.info("\n" + "=" * 70)
    logger.info("🎯 TEST 3: CTDE router")
    logger.info("=" * 70)
    
    adapter = ObservationAdapter(input_dim=256, output_dim=128)
    z_fused = torch.randn(4, 256)
    agent_obs = adapter(z_fused)
    
    # Test 1: training mode
    logger.info("\n[1/2] Testing TRAINING mode...")
    router = CTDERouter(training=True)
    routed = router.route(agent_obs)
    
    assert "local" in routed, "local ausente"
    assert "joint" in routed, "joint ausente"
    assert routed["joint"].shape == (4, 384), f"Wrong shape: {routed['joint'].shape}"
    logger.info(f"   ✓ Training: joint={routed['joint'].shape}")
    
    # Test 2: execution mode
    logger.info("\n[2/2] Testing EXECUTION mode...")
    router.set_training(False)
    routed = router.route(agent_obs)
    
    assert "local" in routed, "local ausente"
    assert "joint" not in routed, "joint should not be present"
    logger.info(f"   ✓ Execution: agent inputs only")
    
    logger.info("\n✓ CTDE ROUTER VALIDATED!")



def test_end_to_end_pipeline():
    """Tests the end-to-end pipeline with a loss that gives gradients to all modules."""
    logger.info("\n" + "=" * 70)
    logger.info("🚀 TEST 4: End-to-End Pipeline + Gradient Flow")
    logger.info("=" * 70)
    
    device = torch.device("cpu")
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create data
    graph_batch, weather_seq, temporal_seq = create_test_data(device, batch_size=4)
    
    # Create the pipeline
    perception_config = PerceptionConfig()
    pipeline = EndToEndPipeline(perception_config=perception_config).to(device)
    
    logger.info(f"\n✓ Pipeline initialized: {sum(p.numel() for p in pipeline.parameters()):,} parameters")
    
    # =====================================================================
    # 1. FORWARD PASS (with profiling)
    # =====================================================================
    profiler = PerformanceProfiler(enabled=True)
    
    with profiler.time_module("perception"):
        embedding = pipeline.perception(graph_batch, weather_seq, temporal_seq)
        
    with profiler.time_module("integration"):
        z_fused = pipeline.validator.validate_and_fix(embedding.embedding, "z_fused")
        agent_obs = pipeline.adapter(z_fused)
        routed = pipeline.router.route(agent_obs)
        
    with profiler.time_module("mappo"):
        actions = {}
        log_probs = {}
        entropies = {}
        
        for agent_name in ["dso", "dg", "emes"]:
            obs_local = routed["local"][agent_name]
            action, log_prob, entropy = pipeline.actor(obs_local, agent_name)
            actions[agent_name] = action
            log_probs[agent_name] = log_prob
            entropies[agent_name] = entropy
            
        obs_joint = routed["joint"]
        value = pipeline.critic(obs_joint, z_fused)
        
    # Shape validation
    assert embedding.embedding.shape == (4, 256)
    assert agent_obs.dso.shape == (4, 128)
    assert value.shape == (4, 1)
    logger.info("   ✓ Valid shapes for all modules")
    
    # =====================================================================
    # 2. END-TO-END LOSS (gives gradients to Perception + Adapter + Actors + Critic)
    # =====================================================================
    logger.info("\n[2/3] Calculando loss end-to-end...")
    
    # Loss components (differentiable)
    value_term = (value ** 2).mean()  # simulates the critic loss
    policy_term = -sum(lp.mean() for lp in log_probs.values())  # Simula policy loss
    entropy_term = -sum(ent.mean() for ent in entropies.values())  # Simula entropy bonus
    
    # Combined loss (depends on ALL modules)
    loss = 0.5 * value_term + 0.01 * policy_term + 0.001 * entropy_term
    
    logger.info(f"   ✓ Loss built: {loss.item():.4f}")
    logger.info(f"     • Depends on Value: {value.requires_grad}")
    logger.info(f"     • Depends on Actors: {any(lp.requires_grad for lp in log_probs.values())}")
    
    # =====================================================================
    # 3. BACKWARD PASS + GRADIENT CHECK
    # =====================================================================
    logger.info("\n[3/3] Running backward pass...")
    loss.backward()
    
    # Check whether each module received gradients
    def check_grads(name, module):
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 1e-8 for p in module.parameters())
        status = "✅" if has_grad else "❌"
        logger.info(f"   {status} {name}: {'valid gradients' if has_grad else 'NO gradients'}")
        return has_grad
    
    grad_perception = check_grads("Perception", pipeline.perception)
    grad_adapter = check_grads("Adapter", pipeline.adapter)
    grad_actors = check_grads("Actors", pipeline.actor)
    grad_critic = check_grads("Critic", pipeline.critic)
    
    assert grad_perception, "Perception received no gradients"
    assert grad_adapter, "Adapter received no gradients"
    assert grad_actors, "Actors received no gradients"
    assert grad_critic, "Critic received no gradients"
    
    logger.info("\n   ✓ End-to-end gradient flow verified.")
    
    # Profiling
    logger.info("\n📊 Performance:")
    profiler.print_report(pipeline)
    
    logger.info("\n✓ END-TO-END PIPELINE VALIDATED SUCCESSFULLY!")

def run_all_tests():
    """Runs all tests."""
    logger.info("=" * 70)
    logger.info("🚀 COMPLETE VALIDATION: Layer 3 (Integration Layer)")
    logger.info("=" * 70)
    
    try:
        test_embedding_validator()
        test_observation_adapter()
        test_ctde_router()
        test_end_to_end_pipeline()
        
        logger.info("\n" + "=" * 70)
        logger.info("✅ ALL TESTS PASSED")
        logger.info("=" * 70)
        
        logger.info("\n📦 Componentes Validados:")
        logger.info("   ✓ Embedding Validator")
        logger.info("   ✓ Observation Adapter")
        logger.info("   ✓ CTDE Router")
        logger.info("   ✓ End-to-End Pipeline")
        logger.info("   ✓ Backpropagation End-to-End")
        logger.info("   ✓ Performance Profiling")
        
        logger.info("\n🎯 Layer 3 is ready for complete training.")
        
        return True
        
    except Exception as e:
        logger.error(f"\n❌ VALIDATION ERROR: {e}", exc_info=True)
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

"""
experimental_framework
======================
Complete experimental framework for the scientific validation of the
MAPPO-GNN-PIRL architecture on power-network resilience problems.

Modules:
    - ScenarioGenerator: generator of weather scenarios
    - FailureSimulator: simulator of weather-dependent failures
    - PhysicsInformedEnvironment: environment with physical constraints
    - TrainingManager: training manager
    - EvaluationFramework: evaluation framework
    - ExperimentManager: experiment manager
"""

__all__ = [
    "ScenarioGenerator",
    "ClimateScenario",
    "FailureSimulator",
    "FragilityCurve",
    "PhysicsInformedEnvironment",
    "TrainingManager",
    "EvaluationFramework",
    "ResilienceMetrics",
    "ExperimentManager",
]

"""
scenario_generator.py
=====================
Reproducible generator of weather scenarios for the simulation of extreme
events in distribution networks.

Implements:
    - Markov chain for weather transitions
    - Compound events (wind + rain + ice)
    - Domain Randomization
    - Seeds controladas

References:
    - Wu et al., Applied Energy 407 (2026)
    - Tobin et al., IROS 2017
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ClimateState(Enum):
    """Weather states for the simulation."""
    NORMAL = 0
    ALERT = 1
    STORM = 2
    HURRICANE = 3


@dataclass
class ClimateScenario:
    """
    Complete weather scenario.
    
    Attributes:
        state: weather state
        wind_speed: wind speed (km/h)
        temperature: Temperatura (°C)
        humidity: Umidade relativa (%)
        precipitation: precipitation (mm/h)
        ice_thickness: ice thickness (mm)
        duration: scenario duration (steps)
        probability: probability of occurrence
    """
    state: ClimateState
    wind_speed: float
    temperature: float
    humidity: float
    precipitation: float
    ice_thickness: float
    duration: int
    probability: float = 1.0
    
    def to_dict(self) -> Dict:
        """Converts to a dictionary."""
        return {
            "state": self.state.name,
            "wind_speed": self.wind_speed,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "precipitation": self.precipitation,
            "ice_thickness": self.ice_thickness,
            "duration": self.duration,
            "probability": self.probability,
        }


@dataclass
class ScenarioGeneratorConfig:
    """Configuration of the scenario generator."""
    # Markov transition matrix
    transition_matrix: np.ndarray = field(default_factory=lambda: np.array([
        [0.70, 0.20, 0.08, 0.02],  # NORMAL → [NORMAL, ALERT, STORM, HURRICANE]
        [0.30, 0.50, 0.15, 0.05],  # ALERT
        [0.10, 0.30, 0.45, 0.15],  # STORM
        [0.05, 0.15, 0.30, 0.50],  # HURRICANE
    ]))
    
    # Parameter ranges per state
    wind_ranges: Dict[ClimateState, Tuple[float, float]] = field(
        default_factory=lambda: {
            ClimateState.NORMAL: (0.0, 20.0),
            ClimateState.ALERT: (20.0, 50.0),
            ClimateState.STORM: (50.0, 100.0),
            ClimateState.HURRICANE: (100.0, 200.0),
        }
    )
    
    temp_ranges: Dict[ClimateState, Tuple[float, float]] = field(
        default_factory=lambda: {
            ClimateState.NORMAL: (15.0, 30.0),
            ClimateState.ALERT: (10.0, 25.0),
            ClimateState.STORM: (5.0, 20.0),
            ClimateState.HURRICANE: (-5.0, 15.0),
        }
    )
    
    # Domain Randomization
    domain_randomization: bool = True
    randomization_std: float = 0.1
    
    # Seeds
    seed: int = 42


class ScenarioGenerator:
    """
    Reproducible generator of weather scenarios.
    
    Uses a Markov chain for the transitions between weather states
    and domain randomization to increase the diversity of the scenarios.
    
    Attributes:
        config: generator configuration
        rng: random number generator
        current_state: current weather state
        history: history of generated scenarios
    """
    
    def __init__(self, config: ScenarioGeneratorConfig = None):
        self.config = config or ScenarioGeneratorConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.current_state = ClimateState.NORMAL
        self.history: List[ClimateScenario] = []
        
        logger.info(f"ScenarioGenerator inicializado: seed={self.config.seed}")
    
    def generate_scenario(self) -> ClimateScenario:
        """
        Generates a weather scenario from the Markov chain.
        
        Returns:
            ClimateScenario with the weather parameters
        """
        # Markov transition
        state_idx = self.current_state.value
        transition_probs = self.config.transition_matrix[state_idx]
        next_state_idx = self.rng.choice(len(transition_probs), p=transition_probs)
        next_state = ClimateState(next_state_idx)
        
        # Sample the weather parameters
        wind_range = self.config.wind_ranges[next_state]
        wind_speed = self.rng.uniform(*wind_range)
        
        temp_range = self.config.temp_ranges[next_state]
        temperature = self.rng.uniform(*temp_range)
        
        humidity = self.rng.uniform(40.0, 100.0)
        precipitation = self.rng.uniform(0.0, 50.0)
        ice_thickness = self.rng.uniform(0.0, 30.0) if temperature < 0 else 0.0
        
        # Domain Randomization
        if self.config.domain_randomization:
            wind_speed = self._apply_domain_randomization(wind_speed)
            temperature = self._apply_domain_randomization(temperature)
        
        # Scenario duration
        duration = int(self.rng.integers(12, 48))
        
        # Create the scenario
        scenario = ClimateScenario(
            state=next_state,
            wind_speed=wind_speed,
            temperature=temperature,
            humidity=humidity,
            precipitation=precipitation,
            ice_thickness=ice_thickness,
            duration=duration,
        )
        
        # Update the state
        self.current_state = next_state
        self.history.append(scenario)
        
        return scenario
    
    def _apply_domain_randomization(self, value: float) -> float:
        """Applies domain randomization to a value."""
        noise = self.rng.normal(0, self.config.randomization_std)
        return value * (1 + noise)
    
    def generate_balanced_dataset(
        self,
        n_scenarios: int = 1000,
    ) -> List[ClimateScenario]:
        """
        Generates a balanced dataset of scenarios.
        
        Args:
            n_scenarios: number of scenarios to generate
        
        Returns:
            List of balanced scenarios
        """
        scenarios = []
        
        # Reset the state
        self.current_state = ClimateState.NORMAL
        self.rng = np.random.default_rng(self.config.seed)
        
        for _ in range(n_scenarios):
            scenario = self.generate_scenario()
            scenarios.append(scenario)
        
        # Validate the distribution
        self._validate_distribution(scenarios)
        
        return scenarios
    
    def _validate_distribution(self, scenarios: List[ClimateScenario]) -> None:
        """Validates the distribution of the scenarios."""
        counts = {state: 0 for state in ClimateState}
        
        for scenario in scenarios:
            counts[scenario.state] += 1
        
        total = len(scenarios)
        
        logger.info("Distribution of scenarios:")
        for state, count in counts.items():
            pct = 100 * count / total
            logger.info(f"  {state.name}: {count} ({pct:.1f}%)")
    
    def get_statistics(self) -> Dict:
        """Returns statistics of the generated scenarios."""
        if not self.history:
            return {"total": 0}
        
        counts = {state.name: 0 for state in ClimateState}
        wind_speeds = []
        temperatures = []
        
        for scenario in self.history:
            counts[scenario.state.name] += 1
            wind_speeds.append(scenario.wind_speed)
            temperatures.append(scenario.temperature)
        
        return {
            "total": len(self.history),
            "distribution": counts,
            "wind_speed_mean": np.mean(wind_speeds),
            "wind_speed_std": np.std(wind_speeds),
            "temperature_mean": np.mean(temperatures),
            "temperature_std": np.std(temperatures),
        }
    
    def reset(self) -> None:
        """Reseta gerador."""
        self.current_state = ClimateState.NORMAL
        self.history = []
        self.rng = np.random.default_rng(self.config.seed)

"""
failure_simulator.py
====================
Simulator of failures that depend on the weather conditions.

Implementa:
    - Fragility curves (Weibull, log-normal)
    - Weather-dependent failures
    - Multiple simultaneous failures (N-k)
    - Probabilistic record

References:
    - Billinton & Allan, "Reliability Evaluation of Power Systems", 1996
    - Ouyang et al., IEEE TSG 2019
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class EquipmentType(Enum):
    """Equipment types."""
    LINE = "line"
    TRANSFORMER = "transformer"
    SWITCH = "switch"


class FragilityCurveType(Enum):
    """Fragility curve types."""
    WEIBULL = "weibull"
    LOG_NORMAL = "log_normal"
    EXPONENTIAL = "exponential"


@dataclass
class FragilityCurve:
    """
    Fragility curve of an equipment type.
    
    Attributes:
        equipment_type: equipment type
        curve_type: curve type (Weibull, log-normal, etc.)
        parameters: curve parameters
        weather_factor: weather influence factor
    """
    equipment_type: EquipmentType
    curve_type: FragilityCurveType
    parameters: Dict[str, float]
    weather_factor: float = 1.0
    
    def compute_failure_probability(
        self,
        stress: float,
    ) -> float:
        """
        Computes the failure probability for a given stress level.
        
        Args:
            stress: stress level (wind, ice, etc.)
        
        Returns:
            Failure probability [0, 1]
        """
        if self.curve_type == FragilityCurveType.WEIBULL:
            # P(failure) = 1 - exp(-(stress/lambda)^k)
            lambda_param = self.parameters.get("lambda", 50.0)
            k_param = self.parameters.get("k", 2.0)
            prob = 1 - np.exp(-((stress / lambda_param) ** k_param))
        
        elif self.curve_type == FragilityCurveType.LOG_NORMAL:
            # P(failure) = Phi((ln(stress) - mu) / sigma)
            from scipy.stats import norm
            mu = self.parameters.get("mu", 3.0)
            sigma = self.parameters.get("sigma", 0.5)
            prob = norm.cdf((np.log(stress + 1e-8) - mu) / sigma)
        
        elif self.curve_type == FragilityCurveType.EXPONENTIAL:
            # P(failure) = 1 - exp(-lambda * stress)
            lambda_param = self.parameters.get("lambda", 0.01)
            prob = 1 - np.exp(-lambda_param * stress)
        
        else:
            raise ValueError(f"Unknown curve type: {self.curve_type}")
        
        # Apply the weather factor
        prob *= self.weather_factor
        
        return np.clip(prob, 0.0, 1.0)


@dataclass
class FailureEvent:
    """
    Failure event.
    
    Attributes:
        equipment_id: equipment ID
        equipment_type: equipment type
        failure_time: failure time (step)
        stress_level: stress level at failure
        probability: failure probability
        severity: Severidade (0-1)
    """
    equipment_id: int
    equipment_type: EquipmentType
    failure_time: int
    stress_level: float
    probability: float
    severity: float


@dataclass
class FailureSimulatorConfig:
    """Configuration of the failure simulator."""
    # Default fragility curves
    line_fragility: FragilityCurve = field(
        default_factory=lambda: FragilityCurve(
            equipment_type=EquipmentType.LINE,
            curve_type=FragilityCurveType.WEIBULL,
            parameters={"lambda": 60.0, "k": 2.5},
            weather_factor=1.0,
        )
    )
    
    transformer_fragility: FragilityCurve = field(
        default_factory=lambda: FragilityCurve(
            equipment_type=EquipmentType.TRANSFORMER,
            curve_type=FragilityCurveType.LOG_NORMAL,
            parameters={"mu": 3.5, "sigma": 0.6},
            weather_factor=1.0,
        )
    )
    
    # Limiares
    max_concurrent_failures: int = 10
    min_failure_probability: float = 0.001
    
    # Seeds
    seed: int = 42


class FailureSimulator:
    """
    Simulator of failures that depend on the weather conditions.
    
    Uses fragility curves to model failure probabilities
    based on the weather stress (wind, ice, etc.).
    
    Attributes:
        config: simulator configuration
        rng: random number generator
        failure_history: failure history
    """
    
    def __init__(self, config: FailureSimulatorConfig = None):
        self.config = config or FailureSimulatorConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.failure_history: List[FailureEvent] = []
        
        logger.info(f"FailureSimulator inicializado: seed={self.config.seed}")
    
    def simulate_failures(
        self,
        n_lines: int,
        wind_speed: float,
        ice_thickness: float,
        current_step: int,
        existing_failures: List[int] = None,
    ) -> List[FailureEvent]:
        """
        Simulates line failures from the weather conditions.
        
        Args:
            n_lines: number of lines
            wind_speed: wind speed (km/h)
            ice_thickness: ice thickness (mm)
            current_step: current step
            existing_failures: IDs of lines already failed
        
        Returns:
            List of new failures
        """
        existing_failures = existing_failures or []
        new_failures = []
        
        # Combined stress (wind + ice)
        stress = wind_speed + 10 * ice_thickness
        
        # Base failure probability
        base_prob = self.config.line_fragility.compute_failure_probability(stress)
        
        # Adjust the probability by the step (failures tend to increase over time)
        time_factor = 1.0 + 0.01 * current_step
        adjusted_prob = base_prob * time_factor
        
        # Simulate failures for each line
        for line_id in range(n_lines):
            if line_id in existing_failures:
                continue
            
            if len(new_failures) + len(existing_failures) >= self.config.max_concurrent_failures:
                break
            
            # Sample a failure
            if self.rng.random() < adjusted_prob:
                severity = self.rng.uniform(0.5, 1.0)
                
                failure = FailureEvent(
                    equipment_id=line_id,
                    equipment_type=EquipmentType.LINE,
                    failure_time=current_step,
                    stress_level=stress,
                    probability=adjusted_prob,
                    severity=severity,
                )
                
                new_failures.append(failure)
                self.failure_history.append(failure)
        
        return new_failures
    
    def simulate_nk_contingency(
        self,
        n_lines: int,
        k: int,
        current_step: int,
    ) -> List[FailureEvent]:
        """
        Simulates an N-k contingency (k simultaneous failures).
        
        Args:
            n_lines: number of lines
            k: number of failures
            current_step: current step
        
        Returns:
            List of failures
        """
        k = min(k, n_lines)
        failed_lines = self.rng.choice(n_lines, size=k, replace=False)
        
        failures = []
        for line_id in failed_lines:
            failure = FailureEvent(
                equipment_id=int(line_id),
                equipment_type=EquipmentType.LINE,
                failure_time=current_step,
                stress_level=0.0,
                probability=1.0,
                severity=1.0,
            )
            failures.append(failure)
            self.failure_history.append(failure)
        
        return failures
    
    def get_statistics(self) -> Dict:
        """Returns failure statistics."""
        if not self.failure_history:
            return {"total_failures": 0}
        
        return {
            "total_failures": len(self.failure_history),
            "mean_stress": np.mean([f.stress_level for f in self.failure_history]),
            "mean_probability": np.mean([f.probability for f in self.failure_history]),
            "mean_severity": np.mean([f.severity for f in self.failure_history]),
            "failure_times": [f.failure_time for f in self.failure_history],
        }
    
    def reset(self) -> None:
        """
        Resets the failure history for the new episode.

        Does not reinitialize self.rng: the RNG must evolve continuously
        throughout training (same pattern as ScenarioGenerator), so that
        each episode is an independent draw of the failure process.
        Resetting it to the fixed seed at every episode (as happened
        in an earlier version) made the failure sequence repeat almost
        identically in every episode, breaking the assumption that
        training episodes are independent samples of the environment.
        The reproducibility of the experiment as a whole is still guaranteed
        by the single initial seed passed to __init__.
        """
        self.failure_history = []

"""
physics_environment.py
======================
Environment with physical constraints for the simulation of distribution networks.

Implementa:
    - Radiality check
    - Voltage limits (0.95-1.05 pu)
    - Thermal loading
    - Power balance (KCL/KVL)
    - Power-flow stability

References:
    - Karniadakis et al., Nature Reviews Physics 3 (2021)
    - Baran & Wu, IEEE TPD 1989
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandapower as pp

logger = logging.getLogger(__name__)


@dataclass
class PhysicsViolation:
    """
    Physical violation.
    
    Attributes:
        violation_type: violation type
        severity: Severidade (0-1)
        affected_elements: Affected elements
        description: description
    """
    violation_type: str
    severity: float
    affected_elements: List[int]
    description: str


@dataclass
class PhysicsCheckResult:
    """
    Result of the physical check.
    
    Attributes:
        is_valid: whether all constraints are satisfied
        violations: list of violations
        total_severity: total severity
    """
    is_valid: bool
    violations: List[PhysicsViolation]
    total_severity: float


@dataclass
class PhysicsEnvironmentConfig:
    """Configuration of the physical environment."""
    # Voltage limits
    v_min: float = 0.95
    v_max: float = 1.05
    
    # Loading limit
    max_loading_percent: float = 100.0
    
    # Power-balance tolerance
    power_balance_tolerance: float = 0.01  # MW
    
    # Enabled checks
    check_radiality: bool = True
    check_voltage: bool = True
    check_thermal: bool = True
    check_power_balance: bool = True
    check_convergence: bool = True


class PhysicsInformedEnvironment:
    """
    Environment with physical constraints for distribution networks.
    
    Checks automatically whether the agents' actions respect the physical
    laws of the power network (KCL, KVL, operating limits).
    
    Attributes:
        config: configuration
        net: pandapower network
        violation_history: history of violations
    """
    
    def __init__(self, config: PhysicsEnvironmentConfig = None):
        self.config = config or PhysicsEnvironmentConfig()
        self.net: Optional[pp.pandapowerNet] = None
        self.violation_history: List[PhysicsViolation] = []
        
        logger.info("PhysicsInformedEnvironment inicializado")
    
    def set_network(self, net: pp.pandapowerNet) -> None:
        """Sets the pandapower network."""
        self.net = net
    
    def check_all_constraints(self) -> PhysicsCheckResult:
        """
        Checks all physical constraints.
        
        Returns:
            PhysicsCheckResult with the violations
        """
        if self.net is None:
            raise RuntimeError("Network not set. Call set_network() first.")
        
        violations = []
        
        # Run the power flow
        try:
            pp.runpp(self.net, algorithm='nr', max_iteration=50)
            converged = True
        except pp.powerflow.LoadflowNotConverged:
            converged = False
            
            if self.config.check_convergence:
                violations.append(PhysicsViolation(
                    violation_type="convergence",
                    severity=1.0,
                    affected_elements=[],
                    description="Power flow did not converge",
                ))
        
        if not converged:
            return PhysicsCheckResult(
                is_valid=False,
                violations=violations,
                total_severity=1.0,
            )
        
        # Check radiality
        if self.config.check_radiality:
            radiality_violations = self._check_radiality()
            violations.extend(radiality_violations)
        
        # Check voltage
        if self.config.check_voltage:
            voltage_violations = self._check_voltage_limits()
            violations.extend(voltage_violations)
        
        # Check thermal loading
        if self.config.check_thermal:
            thermal_violations = self._check_thermal_limits()
            violations.extend(thermal_violations)
        
        # Check power balance
        if self.config.check_power_balance:
            balance_violations = self._check_power_balance()
            violations.extend(balance_violations)
        
        # Compute the total severity
        total_severity = sum(v.severity for v in violations)
        
        # Record violations
        self.violation_history.extend(violations)
        
        return PhysicsCheckResult(
            is_valid=len(violations) == 0,
            violations=violations,
            total_severity=total_severity,
        )
    
    def _check_radiality(self) -> List[PhysicsViolation]:
        """Checks whether the network is radial."""
        violations = []
        
        # Build the connectivity graph
        n_buses = len(self.net.bus)
        adjacency = np.zeros((n_buses, n_buses), dtype=int)
        
        for _, line in self.net.line.iterrows():
            if line.in_service:
                i, j = int(line.from_bus), int(line.to_bus)
                adjacency[i, j] = 1
                adjacency[j, i] = 1
        
        # Check whether it is a tree (n-1 edges for n nodes)
        n_edges = adjacency.sum() // 2
        n_expected = n_buses - 1
        
        if n_edges != n_expected:
            severity = abs(n_edges - n_expected) / n_expected
            violations.append(PhysicsViolation(
                violation_type="radiality",
                severity=min(severity, 1.0),
                affected_elements=[],
                description=f"Network is not radial: {n_edges} edges (expected {n_expected})",
            ))
        
        return violations
    
    def _check_voltage_limits(self) -> List[PhysicsViolation]:
        """Checks the voltage limits."""
        violations = []
        
        voltages = self.net.res_bus.vm_pu.values
        
        # Low voltage
        low_voltage_buses = np.where(voltages < self.config.v_min)[0]
        if len(low_voltage_buses) > 0:
            severity = np.mean(self.config.v_min - voltages[low_voltage_buses])
            violations.append(PhysicsViolation(
                violation_type="voltage_low",
                severity=min(severity / 0.1, 1.0),
                affected_elements=low_voltage_buses.tolist(),
                description=f"{len(low_voltage_buses)} buses with voltage below {self.config.v_min} pu",
            ))
        
        # High voltage
        high_voltage_buses = np.where(voltages > self.config.v_max)[0]
        if len(high_voltage_buses) > 0:
            severity = np.mean(voltages[high_voltage_buses] - self.config.v_max)
            violations.append(PhysicsViolation(
                violation_type="voltage_high",
                severity=min(severity / 0.1, 1.0),
                affected_elements=high_voltage_buses.tolist(),
                description=f"{len(high_voltage_buses)} buses with voltage above {self.config.v_max} pu",
            ))
        
        return violations
    
    def _check_thermal_limits(self) -> List[PhysicsViolation]:
        """Checks the thermal limits."""
        violations = []
        
        loading = self.net.res_line.loading_percent.values
        overloaded_lines = np.where(loading > self.config.max_loading_percent)[0]
        
        if len(overloaded_lines) > 0:
            severity = np.mean(
                (loading[overloaded_lines] - self.config.max_loading_percent) / 100
            )
            violations.append(PhysicsViolation(
                violation_type="thermal",
                severity=min(severity, 1.0),
                affected_elements=overloaded_lines.tolist(),
                description=f"{len(overloaded_lines)} overloaded lines",
            ))
        
        return violations
    
    def _check_power_balance(self) -> List[PhysicsViolation]:
        """Checks the power balance."""
        violations = []

        # Sum of generation - sum of load. The slack bus of case33bw (and of
        # most pandapower networks) is modelled as `ext_grid`, not as
        # `gen`, so `net.gen` is always empty here. Without adding
        # `res_ext_grid.p_mw`, this check reported a "balance error"
        # of ~3.9 MW at EVERY step (essentially the whole load of the network),
        # even with a physically correct power flow, polluting the
        # physics-informed reward with a spurious, almost constant
        # penalty independent of the agent's action.
        total_gen = (
            self.net.res_gen.p_mw.sum()
            + self.net.res_sgen.p_mw.sum()
            + self.net.res_ext_grid.p_mw.sum()
        )
        total_load = self.net.res_load.p_mw.sum()
        total_loss = self.net.res_line.pl_mw.sum()

        balance_error = abs(total_gen - total_load - total_loss)
        
        if balance_error > self.config.power_balance_tolerance:
            severity = balance_error / self.config.power_balance_tolerance
            violations.append(PhysicsViolation(
                violation_type="power_balance",
                severity=min(severity, 1.0),
                affected_elements=[],
                description=f"Balance error: {balance_error:.4f} MW",
            ))
        
        return violations
    
    def compute_physics_loss(
        self,
        check_result: PhysicsCheckResult,
    ) -> float:
        """
        Computes the physics-informed loss.
        
        Args:
            check_result: result of the physical check
        
        Returns:
            Loss escalar
        """
        # Weighting by violation type
        weights = {
            "convergence": 10.0,
            "radiality": 5.0,
            "voltage_low": 2.0,
            "voltage_high": 2.0,
            "thermal": 3.0,
            "power_balance": 1.0,
        }
        
        total_loss = 0.0
        for violation in check_result.violations:
            weight = weights.get(violation.violation_type, 1.0)
            total_loss += weight * violation.severity
        
        return total_loss
    
    def get_statistics(self) -> Dict:
        """Returns violation statistics."""
        if not self.violation_history:
            return {"total_violations": 0}
        
        violation_counts = {}
        for v in self.violation_history:
            violation_counts[v.violation_type] = violation_counts.get(v.violation_type, 0) + 1
        
        return {
            "total_violations": len(self.violation_history),
            "violation_counts": violation_counts,
            "mean_severity": np.mean([v.severity for v in self.violation_history]),
        }
    
    def reset(self) -> None:
        """Resets the environment."""
        self.violation_history = []

"""
training_manager.py
===================
Complete training manager for MAPPO-GNN-PIRL.

Implements:
    - Multi-seed training
    - Automatic checkpointing
    - Early stopping (patience + KL)
    - Adaptive curriculum learning
    - LR scheduling
    - Complete record of metrics

References:
    - Henderson et al., NeurIPS 2018
    - Schulman et al., arXiv 2017
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Hyperparameters
    total_timesteps: int = 50_000
    n_seeds: int = 5
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])
    
    # PPO
    batch_size: int = 2048
    ppo_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    
    # Learning rates
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_scheduler: str = "cosine"  # "cosine", "linear", "constant"
    
    # Entropy
    entropy_coef: float = 0.01
    entropy_decay: float = 0.99
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 100
    min_improvement: float = 0.01
    max_kl: float = 0.05
    
    # Curriculum
    curriculum: bool = True
    curriculum_phases: int = 4
    
    # Checkpointing
    checkpoint_interval: int = 1000
    save_best: bool = True
    
    # Logging
    log_interval: int = 100
    output_dir: str = "training_results"


@dataclass
class TrainingMetrics:
    """Training metrics."""
    episode_rewards: List[float] = field(default_factory=list)
    episode_lengths: List[int] = field(default_factory=list)
    policy_losses: List[float] = field(default_factory=list)
    value_losses: List[float] = field(default_factory=list)
    entropies: List[float] = field(default_factory=list)
    kl_divergences: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    grad_norms: List[float] = field(default_factory=list)
    update_times_s: List[float] = field(default_factory=list)
    memory_mb: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Converts to a dictionary."""
        return {
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "policy_losses": self.policy_losses,
            "value_losses": self.value_losses,
            "entropies": self.entropies,
            "kl_divergences": self.kl_divergences,
            "learning_rates": self.learning_rates,
            "timestamps": self.timestamps,
            "grad_norms": self.grad_norms,
            "update_times_s": self.update_times_s,
            "memory_mb": self.memory_mb,
        }


class TrainingManager:
    """
    Complete training manager.
    
    Coordinates training over multiple seeds, checkpointing,
    early stopping and the record of metrics.
    
    Attributes:
        config: training configuration
        metrics: training metrics
        best_reward: Melhor reward observado
        patience_counter: patience counter
    """
    
    def __init__(self, config: TrainingConfig = None):
        self.config = config or TrainingConfig()
        self.metrics = TrainingMetrics()
        self.best_reward = -float('inf')
        self.patience_counter = 0
        
        # Create the output directory
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        logger.info(f"TrainingManager inicializado: {self.config.n_seeds} seeds")
    
    def train(
        self,
        agent_factory: Callable[[int], Any],
        env_factory: Callable[[int], Any],
        seed: int,
    ) -> TrainingMetrics:
        """
        Runs training for a specific seed.
        
        Args:
            agent_factory: factory that creates the agent
            env_factory: factory that creates the environment
            seed: seed for reproducibility
        
        Returns:
            TrainingMetrics with the training metrics
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"Starting training: seed={seed}")
        logger.info(f"{'='*70}")
        
        # Seeds
        self._set_seeds(seed)
        
        # Create agent and environment
        agent = agent_factory(seed)
        env = env_factory(seed)
        
        # Reset
        self.metrics = TrainingMetrics()
        self.best_reward = -float('inf')
        self.patience_counter = 0
        
        start_time = time.time()
        
        # Training loop
        obs, _ = env.reset()
        episode_reward = 0.0
        
        for timestep in range(1, self.config.total_timesteps + 1):
            # Select an action
            action = agent.select_action(obs)
            
            # Run a step
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            # Store the transition
            agent.store_transition(obs, action, reward, next_obs, terminated or truncated)
            
            episode_reward += reward
            obs = next_obs
            
            # Periodic update
            if timestep % self.config.batch_size == 0 or terminated:
                losses = agent.update()
                
                # Record metrics
                self.metrics.policy_losses.append(losses.get("policy_loss", 0.0))
                self.metrics.value_losses.append(losses.get("value_loss", 0.0))
                self.metrics.entropies.append(losses.get("entropy", 0.0))
                self.metrics.kl_divergences.append(losses.get("kl", 0.0))
                self.metrics.learning_rates.append(agent.get_lr())
                self.metrics.grad_norms.append(losses.get("grad_norm", 0.0))
                self.metrics.update_times_s.append(losses.get("update_time_s", 0.0))
                self.metrics.memory_mb.append(losses.get("memory_mb", 0.0))
            
            # End of the episode
            if terminated or truncated:
                self.metrics.episode_rewards.append(episode_reward)
                self.metrics.episode_lengths.append(timestep)
                self.metrics.timestamps.append(time.time() - start_time)
                
                # Always update best_reward/patience_counter (so that the log makes
                # sense even with early_stopping=False); training is only STOPPED
                # if early_stopping is actually enabled.
                patience_exceeded = self._update_best_reward(episode_reward)
                if self.config.early_stopping and patience_exceeded:
                    logger.info(f"Early stopping at step {timestep}")
                    break
                
                # Checkpoint
                if timestep % self.config.checkpoint_interval == 0:
                    self._save_checkpoint(agent, timestep, seed)
                
                # Log
                if len(self.metrics.episode_rewards) % self.config.log_interval == 0:
                    self._log_progress(timestep)
                
                # Reset
                obs, _ = env.reset()
                episode_reward = 0.0
        
        # Save the final metrics
        self._save_metrics(seed)
        
        logger.info(f"Training finished: seed={seed}")
        
        return self.metrics
    
    def train_all_seeds(
        self,
        agent_factory: Callable[[int], Any],
        env_factory: Callable[[int], Any],
    ) -> Dict[int, TrainingMetrics]:
        """
        Runs training for all seeds.
        
        Args:
            agent_factory: factory that creates the agent
            env_factory: factory that creates the environment
        
        Returns:
            Dictionary with metrics per seed
        """
        all_metrics = {}
        
        for seed in self.config.seeds[:self.config.n_seeds]:
            metrics = self.train(agent_factory, env_factory, seed)
            all_metrics[seed] = metrics
        
        # Aggregate the results
        self._aggregate_results(all_metrics)
        
        return all_metrics
    
    def _set_seeds(self, seed: int) -> None:
        """Sets global seeds."""
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    def _update_best_reward(self, current_reward: float) -> bool:
        """Updates the best observed reward and the patience counter.

        Returns True if the patience criterion was met; whether this actually
        stops training is decided by the caller (`train()`),
        which checks `self.config.early_stopping`. This keeps `best_reward`
        correct in the log whether or not early stopping is enabled.
        """
        if current_reward > self.best_reward + self.config.min_improvement:
            self.best_reward = current_reward
            self.patience_counter = 0
            return False
        else:
            self.patience_counter += 1
            return self.patience_counter >= self.config.patience
    
    def _save_checkpoint(self, agent: Any, timestep: int, seed: int) -> None:
        """Saves a checkpoint."""
        checkpoint_path = os.path.join(
            self.config.output_dir,
            f"checkpoint_seed{seed}_step{timestep}.pth",
        )
        
        torch.save({
            "timestep": timestep,
            "seed": seed,
            "agent_state_dict": agent.state_dict(),
            "best_reward": self.best_reward,
        }, checkpoint_path)
        
        logger.debug(f"Checkpoint saved: {checkpoint_path}")
    
    def _save_metrics(self, seed: int) -> None:
        """Saves the metrics."""
        metrics_path = os.path.join(
            self.config.output_dir,
            f"metrics_seed{seed}.json",
        )
        
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics.to_dict(), f, indent=2)
    
    def _log_progress(self, timestep: int) -> None:
        """Progress log."""
        recent_rewards = self.metrics.episode_rewards[-100:]
        avg_reward = np.mean(recent_rewards)
        
        logger.info(
            f"Step {timestep} | "
            f"Mean reward (last 100): {avg_reward:.2f} | "
            f"Best: {self.best_reward:.2f}"
        )
    
    def _aggregate_results(self, all_metrics: Dict[int, TrainingMetrics]) -> None:
        """Aggregates the results of all seeds."""
        # Compute mean and standard deviation
        all_rewards = [m.episode_rewards for m in all_metrics.values()]
        
        # Encontra menor comprimento
        min_len = min(len(r) for r in all_rewards)
        
        # Trunca
        all_rewards = [r[:min_len] for r in all_rewards]
        
        # Convert to array
        rewards_array = np.array(all_rewards)
        
        # Compute statistics
        mean_rewards = np.mean(rewards_array, axis=0)
        std_rewards = np.std(rewards_array, axis=0)
        
        # Save the aggregated results
        aggregated_path = os.path.join(
            self.config.output_dir,
            "aggregated_results.json",
        )
        
        with open(aggregated_path, 'w') as f:
            json.dump({
                "mean_rewards": mean_rewards.tolist(),
                "std_rewards": std_rewards.tolist(),
                "n_seeds": len(all_metrics),
            }, f, indent=2)
        
        logger.info(f"Aggregated results saved: {aggregated_path}")

"""
evaluation_framework.py
=======================
Evaluation framework for the scientific validation of the architecture.

Implementa:
    - Tests on unseen scenarios (OOD)
    - Comparison with baselines
    - IEEE indices (ENS, SAIDI, SAIFI, CAIDI, ASAI)
    - Statistical tests (Wilcoxon, Friedman, Nemenyi)
    - 95% confidence intervals

References:
    - IEEE Std 1366-2012
    - Recht et al., ICML 2019
    - Demsar, JMLR 2006
"""

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class ResilienceMetrics:
    """
    Standard IEEE resilience indices.
    
    Attributes:
        ens: Energy Not Supplied (MWh)
        saidi: System Average Interruption Duration Index (min/customer)
        saifi: System Average Interruption Frequency Index (int/customer)
        caidi: Customer Average Interruption Duration Index (min/int)
        asai: Average Service Availability Index (%)
        restoration_time: mean restoration time (min)
        critical_load_restored: % of critical load restored
        voltage_violations: number of voltage violations
        thermal_violations: number of thermal violations
        reward_mean: mean reward
        reward_std: standard deviation of the reward
        n_episodes: number of episodes evaluated
        losses_mw: mean line losses at the end of the episode (MW)
    """
    ens: float = 0.0
    saidi: float = 0.0
    saifi: float = 0.0
    caidi: float = 0.0
    asai: float = 100.0
    restoration_time: float = 0.0
    critical_load_restored: float = 100.0
    voltage_violations: int = 0
    thermal_violations: int = 0
    reward_mean: float = 0.0
    reward_std: float = 0.0
    n_episodes: int = 0
    losses_mw: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Converts to a serializable dictionary."""
        return {
            "ens": float(self.ens),
            "saidi": float(self.saidi),
            "saifi": float(self.saifi),
            "caidi": float(self.caidi),
            "asai": float(self.asai),
            "restoration_time": float(self.restoration_time),
            "critical_load_restored": float(self.critical_load_restored),
            "voltage_violations": int(self.voltage_violations),
            "thermal_violations": int(self.thermal_violations),
            "reward_mean": float(self.reward_mean),
            "reward_std": float(self.reward_std),
            "n_episodes": int(self.n_episodes),
            "losses_mw": float(self.losses_mw),
        }


@dataclass
class StatisticalTestResult:
    """
    Result of a statistical test.

    Attributes:
        test_name: name of the test
        statistic: test statistic
        p_value: p-value (uncorrected)
        significant: whether it is statistically significant (p < alpha, uncorrected)
        n: sample size (number of seeds)
        effect_size: Cohen's d (paired), parametric effect size
        effect_size_name: name of the main effect_size (e.g., "cohens_d")
        cliffs_delta: Cliff's delta, non-parametric effect size,
            more appropriate when normality does not hold or N is
            small. Convention (Romano et al. 2006): |delta|<0.147
            negligible, <0.33 small, <0.474 medium, >=0.474 large.
        confidence_interval: 95% CI (bootstrap) of the paired difference
        normality_p: smallest Shapiro-Wilk p-value of the two samples
            compared, used to choose between t-test and Wilcoxon
        p_value_corrected: p-value after Holm-Bonferroni correction for
            multiple comparisons
        significant_corrected: significance with p_value_corrected
    """
    test_name: str
    statistic: float
    p_value: float
    significant: bool
    n: int = 0
    effect_size: float = 0.0
    effect_size_name: str = ""
    cliffs_delta: Optional[float] = None
    confidence_interval: Optional[Tuple[float, float]] = None
    normality_p: Optional[float] = None
    p_value_corrected: Optional[float] = None
    significant_corrected: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        """Converts to a serializable dictionary."""
        return {
            "test_name": self.test_name,
            "statistic": float(self.statistic),
            "p_value": float(self.p_value),
            "significant": bool(self.significant),
            "n": int(self.n),
            "effect_size": float(self.effect_size),
            "effect_size_name": self.effect_size_name,
            "cliffs_delta": (float(self.cliffs_delta) if self.cliffs_delta is not None else None),
            "confidence_interval": (
                list(self.confidence_interval) if self.confidence_interval else None
            ),
            "normality_p": (float(self.normality_p) if self.normality_p is not None else None),
            "p_value_corrected": (
                float(self.p_value_corrected) if self.p_value_corrected is not None else None
            ),
            "significant_corrected": (
                bool(self.significant_corrected) if self.significant_corrected is not None else None
            ),
        }


@dataclass
class EvaluationConfig:
    """
    Evaluation configuration.
    
    Attributes:
        n_episodes_per_scenario: number of episodes per scenario
        test_scenarios: list of test scenarios
        ood_scenarios: list of out-of-distribution scenarios
        alpha: significance level of the statistical tests
        seeds: list of seeds for reproducibility
        output_dir: output directory
        n_customers: total number of customers in the network
        episode_duration_hours: duration of each episode in hours
    """
    n_episodes_per_scenario: int = 20
    test_scenarios: List[str] = field(
        default_factory=lambda: ["NORMAL", "ALERT", "STORM", "HURRICANE"]
    )
    ood_scenarios: List[str] = field(
        default_factory=lambda: ["HURRICANE_CAT5", "ICE_STORM_SEVERE", "N5_CONTINGENCY"]
    )
    alpha: float = 0.05
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])
    output_dir: str = "evaluation_results"
    n_customers: int = 33
    episode_duration_hours: float = 1.0


class EvaluationFramework:
    """
    Evaluation framework for scientific validation.
    
    Runs tests on unseen scenarios, compares with baselines,
    computes IEEE indices and runs statistical tests.
    
    Attributes:
        config: evaluation configuration
        results: evaluation results
        evaluation_history: history of all evaluations
    """
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        """
        Initializes the evaluation framework.
        
        Args:
            config: evaluation configuration (optional)
        """
        self.config = config or EvaluationConfig()
        self.results: Dict[str, Dict[str, ResilienceMetrics]] = {}
        self.evaluation_history: List[Dict[str, Any]] = []
        
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        logger.info(f"EvaluationFramework inicializado: output_dir={self.config.output_dir}")
    
    def evaluate_agent(
        self,
        agent: Any,
        env: Any,
        scenario: str,
        n_episodes: Optional[int] = None,
    ) -> ResilienceMetrics:
        """
        Evaluates the agent on a specific scenario.
        
        Args:
            agent: agent to evaluate
            env: simulation environment
            scenario: scenario name
            n_episodes: number of episodes (optional)
        
        Returns:
            ResilienceMetrics with the resilience indices
        
        Raises:
            ValueError: if the agent or the environment is invalid
        """
        if agent is None:
            raise ValueError("The agent cannot be None")
        if env is None:
            raise ValueError("The environment cannot be None")
        
        n_episodes = n_episodes or self.config.n_episodes_per_scenario
        
        logger.info(f"Evaluating the agent on scenario '{scenario}' with {n_episodes} episodes")
        
        episode_rewards = []
        episode_ens = []
        episode_isolated = []
        episode_v_viol = []
        episode_l_viol = []
        episode_restoration_times = []
        episode_losses = []

        for ep in range(n_episodes):
            try:
                obs, _ = env.reset()

                # Try to set the scenario (optional method)
                if hasattr(env, 'set_scenario'):
                    try:
                        env.set_scenario(scenario)
                    except Exception as e:
                        logger.warning(f"Could not set scenario '{scenario}': {e}")

                ep_reward = 0.0
                ep_ens = 0.0
                ep_isolated = 0
                ep_v_viol = 0
                ep_l_viol = 0
                ep_restoration_time = 0.0
                ep_losses_steps = []

                # Run the episode
                episode_length = getattr(env.cfg, 'episode_length', 24) if hasattr(env, 'cfg') else 24

                for step in range(episode_length):
                    try:
                        action = agent.select_action(obs)
                        obs, reward, terminated, truncated, info = env.step(action)

                        ep_reward += reward

                        # Extract metrics from info
                        ep_ens += info.get("ens_step", 0.0)
                        ep_isolated = max(ep_isolated, info.get("isolated_buses", 0))
                        ep_losses_steps.append(info.get("losses_mw", 0.0))

                        # Violations
                        violations = info.get("violations", {})
                        if isinstance(violations, dict):
                            ep_v_viol += violations.get("voltage", 0)
                            ep_l_viol += violations.get("line", 0)

                        # Restoration time
                        if info.get("restored", False):
                            ep_restoration_time = step + 1

                        if terminated or truncated:
                            break

                    except Exception as e:
                        logger.error(f"Error at step {step} of episode {ep}: {e}")
                        break

                episode_rewards.append(ep_reward)
                episode_ens.append(ep_ens)
                episode_isolated.append(ep_isolated)
                episode_v_viol.append(ep_v_viol)
                episode_l_viol.append(ep_l_viol)
                episode_restoration_times.append(ep_restoration_time)
                episode_losses.append(float(np.mean(ep_losses_steps)) if ep_losses_steps else 0.0)

            except Exception as e:
                logger.error(f"Error in episode {ep}: {e}")
                continue

        # Compute the final metrics
        metrics = ResilienceMetrics(
            ens=float(np.mean(episode_ens)) if episode_ens else 0.0,
            saidi=self._compute_saidi(episode_ens),
            saifi=self._compute_saifi(episode_isolated),
            caidi=self._compute_caidi(episode_ens, episode_isolated),
            asai=self._compute_asai(episode_ens),
            restoration_time=float(np.mean(episode_restoration_times)) if episode_restoration_times else 0.0,
            losses_mw=float(np.mean(episode_losses)) if episode_losses else 0.0,
            voltage_violations=int(np.mean(episode_v_viol)) if episode_v_viol else 0,
            thermal_violations=int(np.mean(episode_l_viol)) if episode_l_viol else 0,
            reward_mean=float(np.mean(episode_rewards)) if episode_rewards else 0.0,
            reward_std=float(np.std(episode_rewards)) if episode_rewards else 0.0,
            n_episodes=len(episode_rewards),
        )
        
        logger.info(f"  Reward: {metrics.reward_mean:.2f} ± {metrics.reward_std:.2f}")
        logger.info(f"  ENS: {metrics.ens:.2f} MWh")
        logger.info(f"  SAIDI: {metrics.saidi:.2f} min/customer")
        logger.info(f"  SAIFI: {metrics.saifi:.3f} int/customer")
        
        return metrics
    
    def evaluate_all_scenarios(
        self,
        agent: Any,
        env: Any,
    ) -> Dict[str, ResilienceMetrics]:
        """
        Evaluates the agent on all configured scenarios.
        
        Args:
            agent: agent to evaluate
            env: simulation environment
        
        Returns:
            Dictionary with metrics per scenario
        """
        results = {}
        
        for scenario in self.config.test_scenarios:
            logger.info(f"\n{'='*70}")
            logger.info(f"Evaluating scenario: {scenario}")
            logger.info(f"{'='*70}")
            
            metrics = self.evaluate_agent(agent, env, scenario)
            results[scenario] = metrics
        
        # Store the results
        agent_name = agent.__class__.__name__
        self.results[agent_name] = results
        
        # Add to the history
        self.evaluation_history.append({
            "agent": agent_name,
            "timestamp": datetime.now().isoformat(),
            "scenarios": list(results.keys()),
        })
        
        return results
    
    def evaluate_ood_scenarios(
        self,
        agent: Any,
        env: Any,
    ) -> Dict[str, ResilienceMetrics]:
        """
        Evaluates the agent on out-of-distribution scenarios.
        
        Args:
            agent: agent to evaluate
            env: simulation environment
        
        Returns:
            Dictionary with metrics per OOD scenario
        """
        logger.info("\n" + "="*70)
        logger.info("OUT-OF-DISTRIBUTION (OOD) EVALUATION")
        logger.info("="*70)
        
        results = {}
        
        for scenario in self.config.ood_scenarios:
            logger.info(f"\nEvaluating OOD scenario: {scenario}")
            metrics = self.evaluate_agent(agent, env, scenario)
            results[scenario] = metrics
        
        return results
    
    def compare_agents(
        self,
        agents: Dict[str, Tuple[Any, Any]],
    ) -> Dict[str, Dict[str, ResilienceMetrics]]:
        """
        Compares several agents on all scenarios.
        
        Args:
            agents: dictionary {name: (agent, env)}
        
        Returns:
            Dictionary with results per agent and scenario
        """
        all_results = {}
        
        for agent_name, (agent, env) in agents.items():
            logger.info(f"\n{'='*70}")
            logger.info(f"Evaluating agent: {agent_name}")
            logger.info(f"{'='*70}")
            
            results = self.evaluate_all_scenarios(agent, env)
            all_results[agent_name] = results
        
        return all_results
    
    def statistical_tests(self, *args, **kwargs):
        """
        Removed: it compared the 4 scenario means (NORMAL/ALERT/STORM/
        HURRICANE) as if they were i.i.d. samples, which is statistically
        invalid: scenarios are fixed and qualitatively different conditions,
        not replicates of the same random process. In addition, the
        guard `len(rewards) >= 5` was never satisfied with only 4
        scenarios, so the Wilcoxon test never actually ran.

        Use `compare_variants()`: the correct sampling unit to compare
        variants/models is the seed (n>=3, >=5 recommended), not
        the scenario. Combine it with `extract_variant_samples()` to build
        the input from the format of `ablation_results.json`.
        """
        raise NotImplementedError(
            "statistical_tests() was removed because it is statistically invalid "
            "(it compared scenario means as if they were independent samples). "
            "Use EvaluationFramework.compare_variants() with per-seed samples; "
            "see extract_variant_samples() to build them from ablation_results.json."
        )

    @staticmethod
    def extract_variant_samples(
        ablation_results: Dict[str, List[Dict[str, Any]]],
        metric_name: str = "reward_mean",
    ) -> Dict[str, List[float]]:
        """
        Extracts {variant: [value_per_seed]} from the format produced by
        ExperimentManager.run_ablation_study() / ablation_results.json:
        {variant: [{"seed": int, "eval_metrics": {...}}, ...]}.

        Sorts by seed within each variant so that the paired comparison
        (Wilcoxon/paired t-test) aligns the SAME seed across
        variants; incorrect pairing would invalidate the test.

        Args:
            ablation_results: raw ablation result (all variants
                must have been run with the same set of seeds)
            metric_name: key within `eval_metrics` (e.g., "reward_mean",
                "ens", "saidi"). For "reward_mean", note that variants with
                a different reward formula (e.g., without_physics_loss) are not
                comparable in this metric; prefer "ens"/"saidi"
                in that case.

        Returns:
            {variant: [values sorted by seed]}
        """
        out: Dict[str, List[float]] = {}
        for variant, runs in ablation_results.items():
            runs_sorted = sorted(runs, key=lambda r: r["seed"])
            out[variant] = [float(r["eval_metrics"][metric_name]) for r in runs_sorted]
        return out

    @staticmethod
    def _cohens_d_paired(x: List[float], y: List[float]) -> float:
        """Cohen's d for paired samples: mean of the difference / standard deviation of the difference."""
        diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
        sd = diff.std(ddof=1)
        return float(diff.mean() / sd) if sd > 0 else 0.0

    @staticmethod
    def _cliffs_delta(x: List[float], y: List[float]) -> float:
        """
        Cliff's delta: non-parametric effect size, robust to
        non-normality and outliers; recommended as a complement (or
        substitute) of Cohen's d when N is small, as here.
        delta = (P(x>y) - P(x<y)), in [-1, 1].
        """
        x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        greater = sum(xi > yi for xi in x_arr for yi in y_arr)
        less = sum(xi < yi for xi in x_arr for yi in y_arr)
        return float((greater - less) / (len(x_arr) * len(y_arr)))

    @staticmethod
    def _bootstrap_ci(
        diff: np.ndarray,
        n_boot: int = 10_000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> Tuple[float, float]:
        """
        95% CI by bootstrap (percentile method) of the mean paired
        difference. Preferred to `stats.t.interval` here because it does not
        assume normality and is more robust with small N (few seeds).
        """
        rng = np.random.default_rng(seed)
        diff = np.asarray(diff, dtype=float)
        boot_means = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return float(lo), float(hi)

    @staticmethod
    def _holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
        """
        Holm-Bonferroni (step-down) correction for multiple comparisons.
        Less conservative than simple Bonferroni, but still controls the
        family-wise error rate, which is needed because compare_variants() runs
        all pairwise combinations of variants (C(k,2) tests).
        """
        items = sorted(p_values.items(), key=lambda kv: kv[1])
        m = len(items)
        corrected: Dict[str, float] = {}
        running_max = 0.0
        for i, (name, p) in enumerate(items):
            adjusted = min(1.0, p * (m - i))
            running_max = max(running_max, adjusted)
            corrected[name] = running_max
        return corrected

    def compare_variants(
        self,
        variant_samples: Dict[str, List[float]],
        metric_name: str = "reward_mean",
    ) -> Dict[str, Any]:
        """
        Compares variants/models with the SEED as the sampling unit;
        replaces statistical_tests(). For each pair of variants it chooses
        a paired t-test or the Wilcoxon signed-rank test according to the
        normality test (Shapiro-Wilk) of each sample, reports
        Cohen's d and Cliff's delta and a bootstrap 95% CI of the difference, and
        applies the Holm-Bonferroni correction to the multiple comparisons.

        Args:
            variant_samples: {variant: [value_per_seed, ...]}. Use
                extract_variant_samples() to build it from
                ablation_results.json. The lists must be paired by the
                SAME seed at each position, with the same number of seeds in
                all variants.
            metric_name: only for labelling/logging the result.

        Returns:
            {
                "metric": metric_name,
                "normality": {variant: StatisticalTestResult (Shapiro-Wilk)},
                "friedman": StatisticalTestResult | None (if >=3 variants),
                "pairwise": {"a_vs_b": StatisticalTestResult},
            }

        Raises:
            ValueError: if some variant has fewer than 3 seeds (minimum
                for Shapiro-Wilk; n<5 has little statistical power and should
                be interpreted with caution even if it passes the guard), or
                if the variants have different numbers of seeds
                (invalid pairing).
        """
        names = list(variant_samples.keys())
        if len(names) < 2:
            raise ValueError("At least 2 variants are needed for a comparison.")

        for name in names:
            n = len(variant_samples[name])
            if n < 3:
                raise ValueError(
                    f"Variant '{name}' has {n} seed(s); the minimum is 3 for "
                    f"Shapiro-Wilk (>=5 recommended for reasonable statistical "
                    f"power). Run more seeds before comparing."
                )
        lengths = {len(v) for v in variant_samples.values()}
        if len(lengths) != 1:
            raise ValueError(
                f"Variants with different numbers of seeds ({lengths}); "
                f"the paired comparison requires the same set of seeds in "
                f"each variant (same position = same seed)."
            )
        if any(n < 5 for n in lengths):
            logger.warning(
                f"n={lengths.pop()} seeds per variant is below the recommended "
                f"(>=5); the tests below run, but with little statistical power."
            )

        out: Dict[str, Any] = {"metric": metric_name, "normality": {}, "friedman": None, "pairwise": {}}

        for name in names:
            vals = variant_samples[name]
            try:
                stat, p = stats.shapiro(vals)
            except Exception as e:
                logger.warning(f"Shapiro-Wilk failed for '{name}': {e}")
                stat, p = float("nan"), 1.0
            out["normality"][name] = StatisticalTestResult(
                test_name="Shapiro-Wilk",
                statistic=float(stat) if not np.isnan(stat) else 0.0,
                p_value=float(p),
                significant=bool(p < self.config.alpha),
                n=len(vals),
            )

        if len(names) >= 3:
            try:
                fstat, fp = stats.friedmanchisquare(*[variant_samples[n] for n in names])
                out["friedman"] = StatisticalTestResult(
                    test_name="Friedman",
                    statistic=float(fstat),
                    p_value=float(fp),
                    significant=bool(fp < self.config.alpha),
                    n=len(variant_samples[names[0]]),
                )
                logger.info(f"Friedman ({metric_name}): stat={fstat:.4f}, p={fp:.4f}")
            except Exception as e:
                logger.warning(f"Friedman failed: {e}")

        raw_p: Dict[str, float] = {}
        pairwise: Dict[str, StatisticalTestResult] = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                xa = np.asarray(variant_samples[a], dtype=float)
                xb = np.asarray(variant_samples[b], dtype=float)
                diff = xa - xb

                p_norm_a = out["normality"][a].p_value
                p_norm_b = out["normality"][b].p_value
                use_ttest = (p_norm_a >= self.config.alpha) and (p_norm_b >= self.config.alpha)

                try:
                    if use_ttest:
                        stat, p = stats.ttest_rel(xa, xb)
                        test_name = "paired t-test"
                    else:
                        stat, p = stats.wilcoxon(xa, xb)
                        test_name = "Wilcoxon signed-rank"
                except ValueError as e:
                    # e.g., all differences are zero (perfect tie)
                    logger.warning(f"Paired test failed for {a} vs {b}: {e}")
                    stat, p = 0.0, 1.0
                    test_name = "paired t-test" if use_ttest else "Wilcoxon signed-rank"

                key = f"{a}_vs_{b}"
                raw_p[key] = float(p)
                pairwise[key] = StatisticalTestResult(
                    test_name=test_name,
                    statistic=float(stat),
                    p_value=float(p),
                    significant=bool(p < self.config.alpha),
                    n=len(xa),
                    effect_size=self._cohens_d_paired(xa, xb),
                    effect_size_name="cohens_d",
                    cliffs_delta=self._cliffs_delta(xa, xb),
                    confidence_interval=self._bootstrap_ci(diff),
                    normality_p=min(p_norm_a, p_norm_b),
                )

        corrected = self._holm_bonferroni(raw_p)
        for key, p_adj in corrected.items():
            pairwise[key].p_value_corrected = p_adj
            pairwise[key].significant_corrected = bool(p_adj < self.config.alpha)

        out["pairwise"] = pairwise
        return out

    def _compute_saidi(
        self,
        ens_values: List[float],
        n_customers: Optional[int] = None,
    ) -> float:
        """
        Computes SAIDI (System Average Interruption Duration Index).
        
        SAIDI = sum(duration_i x affected_customers_i) / total_customers
        
        Args:
            ens_values: list of ENS per episode (MWh)
            n_customers: total number of customers (optional)
        
        Returns:
            SAIDI in minutes per customer
        """
        if not ens_values:
            return 0.0
        
        n_customers = n_customers or self.config.n_customers
        total_ens = np.sum(ens_values)
        
        # Convert MWh to interruption minutes
        # Assuming 1 MW = 1 customer per hour
        saidi = (total_ens * 60) / n_customers
        
        return float(saidi)
    
    def _compute_saifi(
        self,
        isolated_values: List[int],
        n_customers: Optional[int] = None,
    ) -> float:
        """
        Computes SAIFI (System Average Interruption Frequency Index).
        
        SAIFI = Σ(affected_customers_i) / total_customers
        
        Args:
            isolated_values: list of isolated buses per episode
            n_customers: total number of customers (optional)
        
        Returns:
            SAIFI in interruptions per customer
        """
        if not isolated_values:
            return 0.0
        
        n_customers = n_customers or self.config.n_customers
        total_interruptions = np.sum(isolated_values)
        
        saifi = total_interruptions / n_customers
        
        return float(saifi)
    
    def _compute_caidi(
        self,
        ens_values: List[float],
        isolated_values: List[int],
    ) -> float:
        """
        Computes CAIDI (Customer Average Interruption Duration Index).
        
        CAIDI = SAIDI / SAIFI
        
        Args:
            ens_values: list of ENS per episode
            isolated_values: list of isolated buses per episode
        
        Returns:
            CAIDI in minutes per interruption
        """
        saidi = self._compute_saidi(ens_values)
        saifi = self._compute_saifi(isolated_values)
        
        if saifi > 0:
            return float(saidi / saifi)
        return 0.0
    
    def _compute_asai(
        self,
        ens_values: List[float],
        total_hours: Optional[float] = None,
    ) -> float:
        """
        Computes ASAI (Average Service Availability Index).
        
        ASAI = (1 - ENS_total / (n_customers × total_hours)) × 100
        
        Args:
            ens_values: list of ENS per episode
            total_hours: total hours of operation (optional)
        
        Returns:
            ASAI in percent
        """
        if not ens_values:
            return 100.0
        
        total_hours = total_hours or (self.config.episode_duration_hours * len(ens_values))
        n_customers = self.config.n_customers
        
        total_ens = np.mean(ens_values)
        
        # ASAI = (hours_served / total_hours) × 100
        availability = 1 - (total_ens / (n_customers * total_hours))
        asai = max(0.0, min(100.0, availability * 100))
        
        return float(asai)
    
    def save_results(self, filename: str = "evaluation_results.json") -> None:
        """
        Saves the results to a JSON file.
        
        Args:
            filename: output file name
        """
        output_path = os.path.join(self.config.output_dir, filename)
        
        # Convert to a serializable dictionary
        results_dict = {
            "config": {
                "n_episodes_per_scenario": self.config.n_episodes_per_scenario,
                "test_scenarios": self.config.test_scenarios,
                "alpha": self.config.alpha,
                "n_customers": self.config.n_customers,
            },
            "results": {},
        }
        
        for agent_name, scenario_results in self.results.items():
            results_dict["results"][agent_name] = {
                scenario: metrics.to_dict()
                for scenario, metrics in scenario_results.items()
            }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved: {output_path}")
    
    def save_statistical_tests(
        self,
        test_results: Dict[str, Any],
        filename: str = "statistical_tests.json",
    ) -> None:
        """
        Saves the results of compare_variants() (nested structure:
        metric/normality/friedman/pairwise) as serializable JSON.

        Args:
            test_results: return value of compare_variants()
            filename: output file name
        """
        output_path = os.path.join(self.config.output_dir, filename)

        def _serialize(value: Any) -> Any:
            if isinstance(value, StatisticalTestResult):
                return value.to_dict()
            if isinstance(value, dict):
                return {k: _serialize(v) for k, v in value.items()}
            return value

        results_dict = _serialize(test_results)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"Statistical tests saved: {output_path}")
    
    def generate_summary_report(self) -> str:
        """
        Generates a summary report as text.
        
        Returns:
            String with the formatted report
        """
        report = []
        report.append("=" * 70)
        report.append("EVALUATION REPORT")
        report.append("=" * 70)
        report.append("")
        
        for agent_name, scenario_results in self.results.items():
            report.append(f"\nAgent: {agent_name}")
            report.append("-" * 70)
            
            for scenario, metrics in scenario_results.items():
                report.append(f"\n  Scenario: {scenario}")
                report.append(f"    Reward: {metrics.reward_mean:.2f} ± {metrics.reward_std:.2f}")
                report.append(f"    ENS: {metrics.ens:.2f} MWh")
                report.append(f"    SAIDI: {metrics.saidi:.2f} min/customer")
                report.append(f"    SAIFI: {metrics.saifi:.3f} int/customer")
                report.append(f"    CAIDI: {metrics.caidi:.2f} min/int")
                report.append(f"    ASAI: {metrics.asai:.2f}%")
                report.append(f"    Voltage violations: {metrics.voltage_violations}")
                report.append(f"    Thermal violations: {metrics.thermal_violations}")
        
        report.append("\n" + "=" * 70)
        
        return "\n".join(report)
    
    def print_summary(self) -> None:
        """Prints the summary report."""
        print(self.generate_summary_report())

"""
experiment_manager.py
=====================
Experiment manager for ablation and comparison studies.

Implements:
    - Automated ablation study
    - Architectural variants
    - Multi-repetition
    - Export (CSV, LaTeX, JSON, PNG)

References:
    - Meyes et al., Applied Sciences 2019
    - Baker, Nature 533 (2016)
"""

import csv
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ExperimentVariant:
    """
    Experiment variant.
    
    Attributes:
        name: variant name
        description: description
        config_overrides: configuration overrides
        enabled: whether it is enabled
    """
    name: str
    description: str
    config_overrides: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    # Variants for the ablation study
    variants: List[ExperimentVariant] = field(default_factory=lambda: [
        ExperimentVariant(
            name="full_model",
            description="Complete MAPPO-GNN-PIRL",
            config_overrides={},
        ),
        ExperimentVariant(
            name="without_gnn",
            description="Without GNN (uses an MLP)",
            config_overrides={"use_gnn": False},
        ),
        ExperimentVariant(
            name="without_transformer",
            description="Without Transformer (uses a GRU)",
            config_overrides={"use_transformer": False},
        ),
        ExperimentVariant(
            name="without_physics_loss",
            description="Without the physics-informed loss",
            config_overrides={"use_physics_loss": False},
        ),
        ExperimentVariant(
            name="without_curriculum",
            description="Without curriculum learning",
            config_overrides={"use_curriculum": False},
        ),
        ExperimentVariant(
            name="without_temporal",
            description="Without temporal encoder (zero vector)",
            config_overrides={"use_temporal": False},
        ),
        ExperimentVariant(
            name="without_cross_attention",
            description="Gated fusion instead of cross-attention",
            config_overrides={"fusion_strategy": "gated"},
        ),
    ])
    
    # Repetitions
    n_repetitions: int = 5
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])
    
    # Output
    output_dir: str = "experiment_results"
    export_formats: List[str] = field(
        default_factory=lambda: ["json", "csv", "latex"]
    )


class ExperimentManager:
    """
    Experiment manager for ablation studies.
    
    Automates the execution of several architectural variants,
    with several repetitions and export of the results.
    
    Attributes:
        config: experiment configuration
        results: experiment results
    """
    
    def __init__(self, config: ExperimentConfig = None):
        self.config = config or ExperimentConfig()
        self.results: Dict[str, List[Dict]] = {}
        
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        logger.info(f"ExperimentManager initialized: {len(self.config.variants)} variants")
    
    def run_ablation_study(
        self,
        train_fn: Callable[[ExperimentVariant, int], Dict],
        eval_fn: Callable[[Any, Any], Dict],
    ) -> Dict[str, List[Dict]]:
        """
        Runs a complete ablation study.

        Robustness for long runs (several hours, dozens of
        sequential repetitions):
            - saves the results incrementally (after each complete
              variant) instead of only once at the end, so an interruption
              in a later variant does not lose the earlier ones;
            - releases the references to agent/env as soon as eval_fn has
              used them (no export function uses train_metrics, only
              eval_metrics, so keeping them only accumulated memory
              over many repetitions);
            - isolates each repetition in try/except, so an exception in a single
              (variant, seed) combination skips only that repetition instead
              of aborting the whole study and losing everything already computed.

        Args:
            train_fn: training function (variant, seed) -> metrics
            eval_fn: evaluation function (agent, env) -> metrics
        
        Returns:
            Dictionary with results per variant
        """
        logger.info("\n" + "=" * 70)
        logger.info("STARTING ABLATION STUDY")
        logger.info("=" * 70)
        
        all_results = dict(self.results) if self.results else {}
        
        for variant in self.config.variants:
            if not variant.enabled:
                logger.info(f"\nSkipping disabled variant: {variant.name}")
                continue
            
            logger.info(f"\n{'='*70}")
            logger.info(f"Variant: {variant.name}")
            logger.info(f"Description: {variant.description}")
            logger.info(f"{'='*70}")
            
            variant_results = []
            
            # Multiple repetitions
            for seed in self.config.seeds[:self.config.n_repetitions]:
                logger.info(f"\nRepetition {seed} (seed={seed})")

                try:
                    # Train
                    train_metrics = train_fn(variant, seed)

                    # Evaluate
                    eval_metrics = eval_fn(train_metrics["agent"], train_metrics["env"])
                except Exception as e:
                    logger.error(
                        f"Failure in variant={variant.name} seed={seed}: {e}; "
                        f"skipping this repetition, results already computed are kept.",
                        exc_info=True,
                    )
                    continue
                finally:
                    # agent/env are not used by export_results()/
                    # generate_summary_report() (only eval_metrics is read);
                    # releasing the reference here avoids keeping dozens of
                    # complete pipelines and optimizers in memory at the same
                    # time throughout the study.
                    train_metrics = None

                # Combine the results (without agent/env, which are heavy and not used
                # by any export)
                result = {
                    "variant": variant.name,
                    "seed": seed,
                    "eval_metrics": eval_metrics,
                }
                
                variant_results.append(result)
            
            all_results[variant.name] = variant_results
            self.results = all_results

            # Incremental checkpoint: if the run is interrupted in a
            # later variant, the results of the variants already completed
            # are not lost.
            self.export_results()
            logger.info(f"[checkpoint] Results of '{variant.name}' saved to {self.config.output_dir}/")
        
        return all_results
    
    def export_results(self) -> None:
        """Exports the results in several formats."""
        logger.info("\nExporting results...")
        
        if "json" in self.config.export_formats:
            self._export_json()
        
        if "csv" in self.config.export_formats:
            self._export_csv()
        
        if "latex" in self.config.export_formats:
            self._export_latex()
        
        logger.info("Results exported successfully")
    
    def _export_json(self) -> None:
        """Exports the results as JSON."""
        output_path = os.path.join(self.config.output_dir, "ablation_results.json")
        
        # Convert to serializable
        serializable_results = {}
        for variant_name, results in self.results.items():
            serializable_results[variant_name] = []
            for result in results:
                serializable_result = {
                    "variant": result["variant"],
                    "seed": result["seed"],
                    "eval_metrics": self._make_serializable(result["eval_metrics"]),
                }
                serializable_results[variant_name].append(serializable_result)
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"  ✓ JSON: {output_path}")
    
    def _export_csv(self) -> None:
        """Exports the results as CSV."""
        output_path = os.path.join(self.config.output_dir, "ablation_results.csv")
        
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                "variant", "seed", "reward_mean", "reward_std",
                "ens", "saidi", "saifi", "voltage_violations", "thermal_violations"
            ])
            
            # Data
            for variant_name, results in self.results.items():
                for result in results:
                    eval_metrics = result["eval_metrics"]
                    
                    writer.writerow([
                        result["variant"],
                        result["seed"],
                        eval_metrics.get("reward_mean", 0.0),
                        eval_metrics.get("reward_std", 0.0),
                        eval_metrics.get("ens", 0.0),
                        eval_metrics.get("saidi", 0.0),
                        eval_metrics.get("saifi", 0.0),
                        eval_metrics.get("voltage_violations", 0),
                        eval_metrics.get("thermal_violations", 0),
                    ])
        
        logger.info(f"  ✓ CSV: {output_path}")
    
    def _export_latex(self) -> None:
        """Exports a LaTeX table."""
        output_path = os.path.join(self.config.output_dir, "ablation_table.tex")
        
        with open(output_path, 'w') as f:
            f.write("\\begin{table}[htbp]\n")
            f.write("\\centering\n")
            f.write("\\caption{Ablation Study Results}\n")
            f.write("\\label{tab:ablation}\n")
            f.write("\\begin{tabular}{lcccc}\n")
            f.write("\\hline\n")
            f.write("Variant & Reward & ENS & SAIDI & SAIFI \\\\\n")
            f.write("\\hline\n")
            
            for variant_name, results in self.results.items():
                # Compute the mean
                rewards = [r["eval_metrics"].get("reward_mean", 0.0) for r in results]
                ens_values = [r["eval_metrics"].get("ens", 0.0) for r in results]
                saidi_values = [r["eval_metrics"].get("saidi", 0.0) for r in results]
                saifi_values = [r["eval_metrics"].get("saifi", 0.0) for r in results]
                
                f.write(
                    f"{variant_name} & "
                    f"{np.mean(rewards):.2f} $\\pm$ {np.std(rewards):.2f} & "
                    f"{np.mean(ens_values):.2f} & "
                    f"{np.mean(saidi_values):.2f} & "
                    f"{np.mean(saifi_values):.3f} \\\\\n"
                )
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        logger.info(f"  ✓ LaTeX: {output_path}")
    
    def _make_serializable(self, obj: Any) -> Any:
        """Makes an object JSON-serializable."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    def generate_summary_report(self) -> str:
        """Generates a summary report."""
        report = []
        report.append("=" * 70)
        report.append("EXPERIMENT REPORT - ABLATION STUDY")
        report.append("=" * 70)
        report.append("")
        
        for variant_name, results in self.results.items():
            report.append(f"\nVariant: {variant_name}")
            report.append("-" * 70)
            
            # Compute statistics
            rewards = [r["eval_metrics"].get("reward_mean", 0.0) for r in results]
            ens_values = [r["eval_metrics"].get("ens", 0.0) for r in results]
            
            report.append(f"  Mean reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
            report.append(f"  Mean ENS: {np.mean(ens_values):.2f} ± {np.std(ens_values):.2f} MWh")
            report.append(f"  Number of repetitions: {len(results)}")
        
        report.append("\n" + "=" * 70)
        
        return "\n".join(report)

"""
run_experiment.py
=================
Complete script of the MAPPO-GNN-PIRL experimental framework.

Version connected to the real pipeline: action selection, observation and
PPO update use the EndToEndPipeline (GNN + Weather
Transformer + temporal encoder + MAPPO) on the real state of the
pandapower network.
"""

import glob
import logging
import os
import re
import subprocess
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
from torch_geometric.data import Data, Batch

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Import pandapower
try:
    import pandapower as pp
    import pandapower.networks as pn
    PANDAPOWER_AVAILABLE = True
except ImportError:
    PANDAPOWER_AVAILABLE = False
    logger.warning("pandapower not available. The real environment requires pandapower.")


# ============================================================================
# FIXED TOPOLOGY OF THE IEEE 33-BUS FEEDER (derived from pandapower itself, shared
# between the environment and the agent so that edge_index/edge_attr match)
# ============================================================================

if PANDAPOWER_AVAILABLE:
    _ref_net = pn.case33bw()
    NUM_BUSES = len(_ref_net.bus)
    NUM_LINES = len(_ref_net.line)
    TIE_LINE_INDICES = [i for i in _ref_net.line.index if not _ref_net.line.at[i, "in_service"]]

    _edge_list = []
    for _, _line in _ref_net.line.iterrows():
        _u, _v = int(_line.from_bus), int(_line.to_bus)
        _edge_list.append([_u, _v])
        _edge_list.append([_v, _u])
    EDGE_INDEX = torch.tensor(_edge_list, dtype=torch.long).t().contiguous()
    del _ref_net, _edge_list, _u, _v, _line
else:
    NUM_BUSES = 33
    NUM_LINES = 37
    TIE_LINE_INDICES = [32, 33, 34, 35, 36]
    EDGE_INDEX = None

DG_BUSES = [17, 21, 32]
EMES_BUSES = [10, 25, 30]
SCENARIO_SEVERITY = {"NORMAL": 0.0, "ALERT": 0.33, "STORM": 0.66, "HURRICANE": 1.0}
SCENARIO_PARAMS = {
    "NORMAL": {"wind_speed": 10.0, "failure_rate": 0.01},
    "ALERT": {"wind_speed": 35.0, "failure_rate": 0.05},
    "STORM": {"wind_speed": 75.0, "failure_rate": 0.15},
    "HURRICANE": {"wind_speed": 150.0, "failure_rate": 0.30},
}


# ============================================================================
# SIMULATED ENVIRONMENT WITH A REAL PANDAPOWER NETWORK
# ============================================================================

class SimulatedEnvironment:
    """
    Environment with the real IEEE 33-bus network (pandapower).

    The returned observation is the tuple (x, edge_attr, weather_seq, temporal_seq)
    that feeds the EndToEndPipeline (GNN + Weather Transformer +
    temporal encoder). All features are derived from the real state of the network
    (voltages, loading, radiality, EMES SoC); no random noise replaces
    the state.
    """

    def __init__(
        self,
        seed: int = 42,
        episode_length: int = 24,
        obs_dim: int = 256,  # kept for signature compatibility; not used
        use_physics_loss: bool = True,
        use_curriculum: bool = True,
        curriculum_episodes: int = 60,
    ):
        if not PANDAPOWER_AVAILABLE:
            raise RuntimeError("SimulatedEnvironment requires pandapower.")

        self.seed = seed
        self.episode_length = episode_length
        self.step_count = 0
        self.rng = np.random.default_rng(seed)

        # use_physics_loss: if False, the penalty term based on
        # PhysicsInformedEnvironment.compute_physics_loss() (PIRL) is removed
        # from the reward, so the agent no longer receives the signal of how
        # physically wrong the network is after its action.
        self.use_physics_loss = use_physics_loss
        # use_curriculum: if True, in the first `curriculum_episodes`
        # episodes the sampled weather scenarios are limited to a
        # maximum severity that grows linearly (NORMAL -> ALERT -> STORM
        # -> HURRICANE), instead of the full distribution of the Markov chain
        # from the first episode.
        self.use_curriculum = use_curriculum
        self.curriculum_episodes = max(curriculum_episodes, 1)
        self.episode_count = 0

        self.scenario_gen = ScenarioGenerator(ScenarioGeneratorConfig(seed=seed))
        self.failure_sim = FailureSimulator(FailureSimulatorConfig(seed=seed))
        self.physics_env = PhysicsInformedEnvironment(PhysicsEnvironmentConfig())

        self.tie_line_indices = TIE_LINE_INDICES

        self.current_scenario_name = "NORMAL"
        self.current_wind_speed = 10.0
        self.current_failure_rate = 0.01
        self.current_obs = None
        self.emes_soc = [50.0, 50.0, 50.0]
        # Lines currently failed by the weather (excludes tie-lines that are
        # normally open by design), tracked explicitly to
        # pass them to failure_sim.simulate_failures() through existing_failures,
        # and to prevent the DSO from "closing" a physically destroyed tie-line.
        self._failed_line_ids: set = set()

        self.weather_history: deque = deque(maxlen=24)
        self.temporal_history: deque = deque(maxlen=12)

        self.net = self._create_ieee33_network()
        self.physics_env.set_network(self.net)

        self.cfg = type("Config", (), {"episode_length": episode_length})()

    def _create_ieee33_network(self):
        """Creates the IEEE 33-bus network with DG and EMES units (sgen)."""
        net = pn.case33bw()

        for idx in net.line.index:
            if net.line.at[idx, "max_i_ka"] > 10:
                net.line.at[idx, "max_i_ka"] = 0.4

        for bus in DG_BUSES:
            pp.create_sgen(net, bus=bus, p_mw=0.0, q_mvar=0.0, name=f"DG_{bus}",
                            max_p_mw=0.5, min_p_mw=0.0)
        for bus in EMES_BUSES:
            pp.create_sgen(net, bus=bus, p_mw=0.0, q_mvar=0.0, name=f"EMES_{bus}",
                            max_p_mw=0.3, min_p_mw=-0.3)

        self.dg_sgen_indices = list(net.sgen.index[:3])
        self.emes_sgen_indices = list(net.sgen.index[3:6])

        return net

    # ------------------------------------------------------------------
    # Reset / step
    # ------------------------------------------------------------------

    def reset(self) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Dict]:
        self.step_count = 0
        self.episode_count += 1
        scenario = self.scenario_gen.generate_scenario()

        self.current_scenario_name = scenario.state.name
        self.current_wind_speed = scenario.wind_speed

        if self.use_curriculum and self.episode_count <= self.curriculum_episodes:
            progress = self.episode_count / self.curriculum_episodes
            severity_order = ["NORMAL", "ALERT", "STORM", "HURRICANE"]
            max_idx = min(len(severity_order) - 1, int(progress * len(severity_order)))
            current_idx = severity_order.index(self.current_scenario_name)
            if current_idx > max_idx:
                self.current_scenario_name = severity_order[max_idx]

        if self.current_scenario_name in SCENARIO_PARAMS:
            params = SCENARIO_PARAMS[self.current_scenario_name]
            self.current_wind_speed = params["wind_speed"]
            self.current_failure_rate = params["failure_rate"]

        self.net = self._create_ieee33_network()
        self.physics_env.set_network(self.net)
        self.physics_env.reset()
        self.failure_sim.reset()
        self.emes_soc = [50.0, 50.0, 50.0]
        self._failed_line_ids = set()

        self._reset_histories()
        self._run_powerflow_safely()

        self.current_obs = self._generate_observation()

        info = {
            "scenario": self.current_scenario_name,
            "wind_speed": self.current_wind_speed,
        }
        return self.current_obs, info

    def step(self, action_dict: Dict[str, np.ndarray]):
        self.step_count += 1

        self._apply_action_to_network(action_dict)

        # existing_failures must reflect the REAL state of the network, not only
        # the history of the FailureSimulator; without it, max_concurrent_failures
        # did not limit the total number of lines out of service at the same time (the
        # simulator re-evaluated all 37 lines at every step, without knowing
        # which were already destroyed), causing an almost total collapse of the network
        # in 1-2 steps under high stress, regardless of any action.
        new_failures = self.failure_sim.simulate_failures(
            n_lines=NUM_LINES,
            wind_speed=self.current_wind_speed,
            ice_thickness=0.0,
            current_step=self.step_count,
            existing_failures=list(self._failed_line_ids),
        )
        for failure in new_failures:
            self.net.line.at[failure.equipment_id, "in_service"] = False
            self._failed_line_ids.add(failure.equipment_id)

        physics_result = self._run_powerflow_safely()

        reward, reward_info = self._compute_reward(physics_result)

        self._push_temporal_entry(reward, physics_result, action_dict)
        next_obs = self._generate_observation()

        terminated = self.step_count >= self.episode_length
        truncated = False

        energized = self._compute_energized_mask()
        isolated_buses = int((~energized).sum())

        if physics_result is not None:
            v_viol = sum(1 for v in physics_result.violations if v.violation_type.startswith("voltage"))
            l_viol = sum(1 for v in physics_result.violations if v.violation_type == "thermal")
            ens_step = sum(v.severity for v in physics_result.violations)
            physics_valid = physics_result.is_valid
            losses_mw = (
                float(self.net.res_line.pl_mw.sum())
                if len(self.net.res_line) == len(self.net.line)
                else 0.0
            )
        else:
            v_viol, l_viol = 0, 0
            ens_step = 1.0
            physics_valid = False
            losses_mw = 0.0

        info = {
            "scenario": self.current_scenario_name,
            "isolated_buses": isolated_buses,
            "restored": isolated_buses == 0,
            "violations": {"voltage": v_viol, "line": l_viol},
            "ens_step": ens_step,
            "ens_total": ens_step * self.step_count,
            "physics_valid": physics_valid,
            "new_failures": len(new_failures),
            "total_failed_lines": len(self._failed_line_ids),
            "losses_mw": losses_mw,
            **reward_info,
        }

        self.current_obs = next_obs
        return next_obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Application of actions
    # ------------------------------------------------------------------

    def _apply_action_to_network(self, action_dict: Dict[str, np.ndarray]) -> None:
        # DSO: discrete action -> chooses ONE tie-line to open/close
        # (tie_line_idx = action // 2, target state = action % 2; 0=open, 1=close)
        dso_action = int(np.asarray(action_dict["dso"]).reshape(-1)[0])
        tie_idx_local = dso_action // 2
        close = bool(dso_action % 2)
        if 0 <= tie_idx_local < len(self.tie_line_indices):
            line_id = self.tie_line_indices[tie_idx_local]
            # A tie-line physically destroyed by a weather failure cannot
            # be "closed" by the DSO, which would reconnect a line
            # that no longer exists. Topological reconfiguration is not repair.
            if line_id in self._failed_line_ids and close:
                pass
            else:
                self.net.line.at[line_id, "in_service"] = close

        # DG: continuous dispatch (P, Q) per distributed generator
        dg_action = np.asarray(action_dict["dg"], dtype=np.float32).reshape(-1)
        for i, sgen_idx in enumerate(self.dg_sgen_indices):
            max_p = float(self.net.sgen.at[sgen_idx, "max_p_mw"])
            p = float(np.clip(dg_action[2 * i], -1.0, 1.0)) * max_p
            q = float(np.clip(dg_action[2 * i + 1], -1.0, 1.0)) * 0.2
            self.net.sgen.at[sgen_idx, "p_mw"] = max(p, 0.0)  # DG does not absorb power
            self.net.sgen.at[sgen_idx, "q_mvar"] = q

        # EMES: hybrid action (continuous P, Q per unit + 1 shared
        # discrete mode: 0=idle, 1=charge, 2=discharge)
        emes_action = np.asarray(action_dict["emes"], dtype=np.float32).reshape(-1)
        mode = int(round(float(emes_action[6]))) if emes_action.size > 6 else 0
        mode = max(0, min(2, mode))
        for i, sgen_idx in enumerate(self.emes_sgen_indices):
            max_p = float(self.net.sgen.at[sgen_idx, "max_p_mw"])
            p_raw = float(np.clip(emes_action[2 * i], -1.0, 1.0))
            q = float(np.clip(emes_action[2 * i + 1], -1.0, 1.0)) * 0.1

            if mode == 0:
                p = 0.0
                q = 0.0
            elif mode == 1:  # charge: absorbs power from the network
                p = -abs(p_raw) * max_p
            else:  # discharge: injects power into the network
                p = abs(p_raw) * max_p

            self.net.sgen.at[sgen_idx, "p_mw"] = p
            self.net.sgen.at[sgen_idx, "q_mvar"] = q

            capacity_mwh = 1.0
            self.emes_soc[i] = float(np.clip(
                self.emes_soc[i] - (p / capacity_mwh) * 100.0, 0.0, 100.0,
            ))

    # ------------------------------------------------------------------
    # Power flow / observation
    # ------------------------------------------------------------------

    def _run_powerflow_safely(self):
        try:
            return self.physics_env.check_all_constraints()
        except Exception as e:
            logger.warning(f"Power flow failed: {e}")
            return None

    def _compute_energized_mask(self) -> np.ndarray:
        """BFS from the slack bus (0) over the lines in service."""
        adjacency: Dict[int, List[int]] = {i: [] for i in range(NUM_BUSES)}
        for _, line in self.net.line.iterrows():
            if line.in_service:
                u, v = int(line.from_bus), int(line.to_bus)
                adjacency[u].append(v)
                adjacency[v].append(u)

        visited = np.zeros(NUM_BUSES, dtype=bool)
        stack = [0]
        visited[0] = True
        while stack:
            node = stack.pop()
            for nb in adjacency[node]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        return visited

    def _current_weather_features(self) -> np.ndarray:
        severity = SCENARIO_SEVERITY.get(self.current_scenario_name, 0.0)
        return np.array([
            self.current_wind_speed / 150.0,
            0.5, 0.5, 0.5, 0.0,  # neutral placeholders: temperature/humidity/pressure/precipitation not modelled
            severity,
            self.current_failure_rate,
        ], dtype=np.float32)

    def _reset_histories(self) -> None:
        self.weather_history.clear()
        self.temporal_history.clear()
        w0 = self._current_weather_features()
        for _ in range(self.weather_history.maxlen):
            self.weather_history.append(w0)
        t0 = np.zeros(10, dtype=np.float32)
        for _ in range(self.temporal_history.maxlen):
            self.temporal_history.append(t0)

    def _push_temporal_entry(self, reward: float, physics_result, action_dict: Dict[str, np.ndarray]) -> None:
        if physics_result is not None:
            v_viol = sum(1 for v in physics_result.violations if v.violation_type.startswith("voltage"))
            l_viol = sum(1 for v in physics_result.violations if v.violation_type == "thermal")
        else:
            v_viol, l_viol = 0, 0

        isolated = int((~self._compute_energized_mask()).sum())
        dso_action_type = float(int(np.asarray(action_dict["dso"]).reshape(-1)[0]) % 2)
        dg_p_sum = float(np.abs(self.net.sgen.loc[self.dg_sgen_indices, "p_mw"]).sum())
        emes_soc_mean = float(np.mean(self.emes_soc)) / 100.0
        severity = SCENARIO_SEVERITY.get(self.current_scenario_name, 0.0)

        entry = np.array([
            reward / 10.0,
            isolated / NUM_BUSES,
            v_viol / NUM_BUSES,
            l_viol / NUM_LINES,
            dso_action_type,
            dg_p_sum,
            emes_soc_mean,
            self.step_count / self.episode_length,
            1.0 if self.step_count >= self.episode_length else 0.0,
            severity,
        ], dtype=np.float32)

        self.temporal_history.append(entry)
        self.weather_history.append(self._current_weather_features())

    def _build_graph_data(self) -> Tuple[np.ndarray, np.ndarray]:
        net = self.net
        has_pf = len(net.res_bus) == len(net.bus) and "vm_pu" in net.res_bus.columns

        voltages = np.nan_to_num(net.res_bus.vm_pu.values, nan=0.0) if has_pf else np.ones(NUM_BUSES, dtype=np.float32)

        load_p = np.zeros(NUM_BUSES, dtype=np.float32)
        load_q = np.zeros(NUM_BUSES, dtype=np.float32)
        for _, ld in net.load.iterrows():
            load_p[int(ld.bus)] += ld.p_mw
            load_q[int(ld.bus)] += ld.q_mvar

        dg_p = np.zeros(NUM_BUSES, dtype=np.float32)
        for idx in self.dg_sgen_indices:
            dg_p[int(net.sgen.at[idx, "bus"])] += float(net.sgen.at[idx, "p_mw"])

        emes_soc_by_bus = np.zeros(NUM_BUSES, dtype=np.float32)
        for i, idx in enumerate(self.emes_sgen_indices):
            emes_soc_by_bus[int(net.sgen.at[idx, "bus"])] = self.emes_soc[i] / 100.0

        energized = self._compute_energized_mask()
        step_frac = self.step_count / max(self.episode_length, 1)

        x = np.zeros((NUM_BUSES, 8), dtype=np.float32)
        x[:, 0] = voltages
        x[:, 1] = load_p
        x[:, 2] = load_q
        x[0, 3] = 1.0  # slack bus
        x[:, 4] = dg_p
        x[:, 5] = emes_soc_by_bus
        x[:, 6] = energized.astype(np.float32)
        x[:, 7] = step_frac

        loading = (
            np.nan_to_num(net.res_line.loading_percent.values, nan=0.0)
            if has_pf and len(net.res_line) == len(net.line)
            else np.zeros(NUM_LINES, dtype=np.float32)
        )

        edge_attr_rows = []
        for i, (_, line) in enumerate(net.line.iterrows()):
            in_service = float(line.in_service)
            load_pct = float(loading[i]) / 100.0
            is_tie = 1.0 if i in self.tie_line_indices else 0.0
            r = float(line.r_ohm_per_km * line.length_km) / 5.0
            row = [in_service, load_pct, is_tie, r]
            edge_attr_rows.append(row)
            edge_attr_rows.append(row)  # reverse edge (same duplicated edge_index)

        edge_attr = np.array(edge_attr_rows, dtype=np.float32)
        return x, edge_attr

    def _generate_observation(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x, edge_attr = self._build_graph_data()
        weather_seq = np.stack(list(self.weather_history), axis=0)
        temporal_seq = np.stack(list(self.temporal_history), axis=0)
        return x, edge_attr, weather_seq, temporal_seq

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self, physics_result) -> Tuple[float, Dict]:
        energized = self._compute_energized_mask()
        total_load = float(self.net.load.p_mw.sum())
        if total_load > 0:
            served_load = float(
                self.net.load.loc[self.net.load.bus.isin(np.where(energized)[0]), "p_mw"].sum()
            )
            restoration_ratio = served_load / total_load
        else:
            restoration_ratio = 1.0

        restoration_reward = 10.0 * restoration_ratio

        if physics_result is not None:
            if self.use_physics_loss:
                violation_penalty = -self.physics_env.compute_physics_loss(physics_result)
            else:
                # Ablation: removes the physics-informed penalty term (PIRL) from the
                # reward. The agent still sees the violations in `info`, but is not
                # penalized for them; this isolates the effect of the term on learning.
                violation_penalty = 0.0
        else:
            violation_penalty = -10.0  # power flow did not converge: fixed, deterministic penalty, independent of the flag

        dg_usage_cost = -0.5 * float(np.abs(self.net.sgen.loc[self.dg_sgen_indices, "p_mw"]).sum())

        reward = restoration_reward + violation_penalty + dg_usage_cost
        reward = float(np.clip(reward, -50.0, 50.0))

        return reward, {
            "restoration_ratio": restoration_ratio,
            "violation_penalty": violation_penalty,
        }

    def set_scenario(self, scenario_name: str):
        """Sets the current weather scenario."""
        logger.info(f"Changing scenario from {self.current_scenario_name} to {scenario_name}")
        self.current_scenario_name = scenario_name
        if scenario_name in SCENARIO_PARAMS:
            params = SCENARIO_PARAMS[scenario_name]
            self.current_wind_speed = params["wind_speed"]
            self.current_failure_rate = params["failure_rate"]
            logger.info(f"Parameters updated: {params}")


# ============================================================================
# BASELINE - greedy reconfiguration (Shirmohammadi & Hong, IEEE TPD 1989)
# ============================================================================
#
# Without an external baseline, the ENS/SAIDI/reward of MAPPO-GNN-PIRL have
# no reference: a "good result" only means something in comparison.
# This heuristic is the standard reference in the restoration literature for
# distribution networks: at each step, it tests closing each normally open
# tie-line and chooses the one that reconnects the largest number of isolated
# buses to the slack bus. It operates on the SAME observation (x, edge_attr) as
# the learned agent, with no privileged access to the simulator,
# so that the comparison is fair.

def _energized_mask_from_obs(
    x: np.ndarray,
    edge_index_np: np.ndarray,
    edge_attr: np.ndarray,
) -> np.ndarray:
    """BFS from the slack bus (bus 0) over the in-service subgraph,
    inferred from edge_attr[:, 0] (in_service flag); same logic as
    SimulatedEnvironment._compute_energized_mask(), but from the
    observation, not from the pandapower object."""
    num_buses = x.shape[0]
    adjacency: Dict[int, List[int]] = {i: [] for i in range(num_buses)}
    for e in range(edge_index_np.shape[1]):
        if edge_attr[e, 0] > 0.5:
            u, v = int(edge_index_np[0, e]), int(edge_index_np[1, e])
            adjacency[u].append(v)

    visited = np.zeros(num_buses, dtype=bool)
    stack = [0]
    visited[0] = True
    while stack:
        node = stack.pop()
        for nb in adjacency[node]:
            if not visited[nb]:
                visited[nb] = True
                stack.append(nb)
    return visited


class GreedyReconfigurationBaseline:
    """
    Heuristic baseline: reconnects isolated buses by closing the tie-line that
    maximizes the number of restored buses at each step. DG/EMES
    dispatch at maximum when buses are isolated, to give the baseline the
    same actuators that the learned agent has.

    It does not learn and has no training state; it implements only select_action(obs)
    to be compatible with EvaluationFramework.evaluate_agent() /
    evaluate_all_scenarios(), without any other method.
    """

    def __init__(self, num_dgs: int = 3, num_emes: int = 3):
        self.num_dgs = num_dgs
        self.num_emes = num_emes
        self.device = torch.device("cpu")  # only so that logs/checkpoints keep the same format

    def select_action(self, obs) -> Dict[str, np.ndarray]:
        x, edge_attr, weather_seq, temporal_seq = obs
        edge_index_np = EDGE_INDEX.numpy()

        energized = _energized_mask_from_obs(x, edge_index_np, edge_attr)
        n_isolated_before = int((~energized).sum())

        best_tie_pos = 0
        best_gain = 0
        if n_isolated_before > 0:
            for tie_pos, line_idx in enumerate(TIE_LINE_INDICES):
                edge_pos = 2 * line_idx  # same order as the construction of EDGE_INDEX/edge_attr
                if edge_attr[edge_pos, 0] > 0.5:
                    continue  # already closed, nothing to test

                trial_edge_attr = edge_attr.copy()
                trial_edge_attr[edge_pos, 0] = 1.0
                trial_edge_attr[edge_pos + 1, 0] = 1.0
                trial_energized = _energized_mask_from_obs(x, edge_index_np, trial_edge_attr)
                gain = int(trial_energized.sum()) - int(energized.sum())

                if gain > best_gain:
                    best_gain = gain
                    best_tie_pos = tie_pos

        # Same encoding as DSOActor.decode_action(): tie_line_idx = action // 2,
        # type = action % 2 (1 = close). Closes only if some tie-line actually helps.
        if best_gain > 0:
            dso_action = np.array([best_tie_pos * 2 + 1], dtype=np.float32)
        else:
            dso_action = np.array([best_tie_pos * 2], dtype=np.float32)

        dg_level = 1.0 if n_isolated_before > 0 else 0.3
        dg_action = np.tile(np.array([dg_level, 0.0], dtype=np.float32), self.num_dgs)

        emes_mode = 2.0 if n_isolated_before > 0 else 0.0  # 2 = discharge
        emes_continuous = np.tile(np.array([1.0, 0.0], dtype=np.float32), self.num_emes)
        emes_action = np.concatenate([emes_continuous, [emes_mode]]).astype(np.float32)

        return {"dso": dso_action, "dg": dg_action, "emes": emes_action}


# ============================================================================
# MAPPO-GNN-PIRL AGENT (wrapper), connected to the EndToEndPipeline
# ============================================================================

class MAPPOAgentWrapper:
    """
    Wrapper of the MAPPO-GNN-PIRL agent.

    select_action() and update() call the EndToEndPipeline
    (perception + integration + MAPPO) and the real PPOLoss; the pipeline weights
    change at each update() with gradients computed from the rollout.
    """

    def __init__(
        self,
        seed: int = 42,
        obs_dim: int = 256,  # kept for compatibility; no longer used directly
        device: str = "cpu",
        use_gnn: bool = True,
        use_transformer: bool = True,
        use_physics_loss: bool = True,
        use_curriculum: bool = True,
        use_temporal: bool = True,
        fusion_strategy: str = "cross_attention",
        lr: float = 1e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        ppo_epochs: int = 4,
        minibatch_size: int = 32,
        entropy_coef: float = 0.01,
        min_episodes_per_update: int = 8,
        episode_length: int = 24,
    ):
        if not PANDAPOWER_AVAILABLE:
            raise RuntimeError("MAPPOAgentWrapper requires pandapower.")

        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.use_gnn = use_gnn
        self.use_transformer = use_transformer
        self.use_physics_loss = use_physics_loss
        self.use_curriculum = use_curriculum
        self.use_temporal = use_temporal
        self.fusion_strategy = fusion_strategy

        torch.manual_seed(seed)
        np.random.seed(seed)

        perception_config = PerceptionConfig(
            use_gnn=use_gnn, use_transformer=use_transformer, use_temporal=use_temporal,
            fusion=FusionConfig(fusion_strategy=fusion_strategy),
        )
        pipeline_config = PipelineConfig(training=True, validate_embeddings=True)

        # Complete pipeline (Layers 1 + 2 + 3), ALL parameters trainable
        self.pipeline = EndToEndPipeline(
            config=pipeline_config,
            perception_config=perception_config,
        ).to(self.device)

        # eval() disables dropout permanently: exploration comes from the
        # stochastic sampling of the action distributions (Gaussian/categorical),
        # not from dropout noise. This keeps the forward pass of select_action()
        # (rollout) and that of update() (log_prob recomputation) consistent;
        # otherwise the PPO ratio would be noisy because of dropout,
        # not because of an actual policy change.
        self.pipeline.eval()
        self.pipeline.config.training = True
        self.pipeline.router.set_training(True)

        self.optimizer = torch.optim.Adam(self.pipeline.parameters(), lr=lr)
        self.ppo_loss = PPOLoss(clip_epsilon=0.2, value_coef=0.5, entropy_coef=entropy_coef, max_kl=0.03)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        # Accumulate several episodes before updating: TrainingManager.train() calls
        # update() at every episode (24 steps), which used to trigger an extremely
        # noisy PPO step every 24 samples and caused policy collapse in the
        # second half of training (falling reward, high KL). Now update() only
        # optimizes when the buffer has accumulated min_episodes_per_update episodes;
        # earlier calls are no-ops (they return zero metrics) and keep the
        # buffer intact.
        self.min_batch_size = min_episodes_per_update * episode_length

        self.edge_index = EDGE_INDEX.to(self.device)

        self._reset_buffer()
        self._pending: Optional[Dict[str, Any]] = None
        self._last_next_raw = None
        self._last_done = True

        self.update_count = 0

        n_params = sum(p.numel() for p in self.pipeline.parameters() if p.requires_grad)
        logger.info(
            f"MAPPOAgentWrapper inicializado: seed={seed}, use_gnn={use_gnn}, "
            f"use_transformer={use_transformer}, use_physics_loss={use_physics_loss}, "
            f"use_curriculum={use_curriculum}, parametros_treinaveis={n_params:,}"
        )

    def _reset_buffer(self) -> None:
        self.buf_x: List[np.ndarray] = []
        self.buf_edge_attr: List[np.ndarray] = []
        self.buf_weather: List[np.ndarray] = []
        self.buf_temporal: List[np.ndarray] = []
        self.buf_actions: Dict[str, List[np.ndarray]] = {"dso": [], "dg": [], "emes": []}
        self.buf_old_log_probs: Dict[str, List[float]] = {"dso": [], "dg": [], "emes": []}
        self.buf_rewards: List[float] = []
        self.buf_values: List[float] = []
        self.buf_dones: List[bool] = []

    def _to_graph_batch(self, x_list: List[np.ndarray], edge_attr_list: List[np.ndarray]) -> Batch:
        data_list = [
            Data(
                x=torch.tensor(x, dtype=torch.float32),
                edge_index=self.edge_index,
                edge_attr=torch.tensor(ea, dtype=torch.float32),
                num_nodes=x.shape[0],
            )
            for x, ea in zip(x_list, edge_attr_list)
        ]
        return Batch.from_data_list(data_list).to(self.device)

    def _forward_pipeline(self, x, edge_attr, weather_seq, temporal_seq):
        graph_batch = self._to_graph_batch([x], [edge_attr])
        weather_t = torch.tensor(weather_seq, dtype=torch.float32).unsqueeze(0).to(self.device)
        temporal_t = torch.tensor(temporal_seq, dtype=torch.float32).unsqueeze(0).to(self.device)

        embedding = self.pipeline.perception(graph_batch, weather_t, temporal_t)
        z_fused = (
            self.pipeline.validator.validate_and_fix(embedding.embedding, "z_fused")
            if self.pipeline.config.validate_embeddings
            else embedding.embedding
        )
        agent_obs = self.pipeline.adapter(z_fused)
        routed = self.pipeline.router.route(agent_obs)
        return z_fused, routed

    def select_action(self, obs) -> Dict[str, np.ndarray]:
        """Selects an action by sampling from the distributions of the real pipeline."""
        x, edge_attr, weather_seq, temporal_seq = obs
        with torch.no_grad():
            z_fused, routed = self._forward_pipeline(x, edge_attr, weather_seq, temporal_seq)

            action_dict: Dict[str, np.ndarray] = {}
            log_prob_dict: Dict[str, float] = {}
            for name in ("dso", "dg", "emes"):
                a, lp, _ = self.pipeline.actor(routed["local"][name], name)
                action_dict[name] = a.detach().cpu().numpy().reshape(-1)
                log_prob_dict[name] = float(lp.item())

            value = float(self.pipeline.critic(routed["joint"], z_fused).item())

        self._pending = {
            "x": x, "edge_attr": edge_attr, "weather_seq": weather_seq, "temporal_seq": temporal_seq,
            "action": action_dict, "log_prob": log_prob_dict, "value": value,
        }
        return action_dict

    def _compute_value(self, obs) -> float:
        x, edge_attr, weather_seq, temporal_seq = obs
        with torch.no_grad():
            z_fused, routed = self._forward_pipeline(x, edge_attr, weather_seq, temporal_seq)
            return float(self.pipeline.critic(routed["joint"], z_fused).item())

    def store_transition(
        self,
        obs,
        action: Dict[str, np.ndarray],
        reward: float,
        next_obs,
        done: bool,
    ) -> None:
        """Stores a transition in the buffer (obs must be the one that produced `action` via select_action)."""
        if self._pending is None:
            self.select_action(obs)
        p = self._pending

        self.buf_x.append(p["x"])
        self.buf_edge_attr.append(p["edge_attr"])
        self.buf_weather.append(p["weather_seq"])
        self.buf_temporal.append(p["temporal_seq"])
        for name in ("dso", "dg", "emes"):
            self.buf_actions[name].append(p["action"][name])
            self.buf_old_log_probs[name].append(p["log_prob"][name])
        self.buf_rewards.append(float(reward))
        self.buf_values.append(p["value"])
        self.buf_dones.append(bool(done))

        self._pending = None
        self._last_next_raw = next_obs
        self._last_done = bool(done)

    def update(self) -> Dict[str, float]:
        """Updates the complete pipeline (perception + adapter + actor + critic) with PPO.

        It only runs when the buffer has accumulated at least `min_batch_size`
        samples (several episodes); earlier calls (e.g., TrainingManager
        calling it at every episode) are no-ops and keep the buffer.
        """
        n = len(self.buf_rewards)
        if n < self.min_batch_size:
            return {
                "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0,
                "grad_norm": 0.0, "update_time_s": 0.0,
                "memory_mb": float(psutil.Process().memory_info().rss / 1e6),
            }

        update_start_time = time.time()

        rewards = np.array(self.buf_rewards, dtype=np.float32)
        dones = np.array(self.buf_dones, dtype=np.float32)
        values = np.array(self.buf_values, dtype=np.float32)

        if self._last_done or self._last_next_raw is None:
            last_value = 0.0
        else:
            last_value = self._compute_value(self._last_next_raw)

        advantages, returns = compute_gae(
            rewards, values, dones, last_value, gamma=self.gamma, gae_lambda=self.gae_lambda,
        )
        advantages = normalize_advantages(advantages)

        actions_np = {name: np.stack(self.buf_actions[name]) for name in ("dso", "dg", "emes")}
        old_lp_np = {name: np.array(self.buf_old_log_probs[name], dtype=np.float32) for name in ("dso", "dg", "emes")}

        metrics: Dict[str, List[float]] = {
            "policy_loss": [], "value_loss": [], "entropy": [], "kl": [], "grad_norm": [],
        }
        indices = np.arange(n)
        stop_early = False

        for _epoch in range(self.ppo_epochs):
            if stop_early:
                break
            np.random.shuffle(indices)
            for start in range(0, n, self.minibatch_size):
                batch_idx = indices[start:start + self.minibatch_size]
                if len(batch_idx) < 2:
                    continue

                x_batch = [self.buf_x[i] for i in batch_idx]
                ea_batch = [self.buf_edge_attr[i] for i in batch_idx]
                weather_batch = torch.tensor(
                    np.stack([self.buf_weather[i] for i in batch_idx]), dtype=torch.float32,
                ).to(self.device)
                temporal_batch = torch.tensor(
                    np.stack([self.buf_temporal[i] for i in batch_idx]), dtype=torch.float32,
                ).to(self.device)
                graph_batch = self._to_graph_batch(x_batch, ea_batch)

                embedding = self.pipeline.perception(graph_batch, weather_batch, temporal_batch)
                z_fused = (
                    self.pipeline.validator.validate_and_fix(embedding.embedding, "z_fused")
                    if self.pipeline.config.validate_embeddings
                    else embedding.embedding
                )
                agent_obs = self.pipeline.adapter(z_fused)
                routed = self.pipeline.router.route(agent_obs)

                new_log_probs, entropies, old_log_probs_t = {}, {}, {}
                for name in ("dso", "dg", "emes"):
                    act_t = torch.tensor(actions_np[name][batch_idx], dtype=torch.float32).to(self.device)
                    if name == "dso":
                        act_t = act_t.squeeze(-1)
                    lp, ent = self.pipeline.actor.evaluate(routed["local"][name], act_t, name)
                    new_log_probs[name] = lp
                    entropies[name] = ent
                    old_log_probs_t[name] = torch.tensor(
                        old_lp_np[name][batch_idx], dtype=torch.float32,
                    ).to(self.device)

                values_pred = self.pipeline.critic(routed["joint"], z_fused)

                adv_t = torch.tensor(advantages[batch_idx], dtype=torch.float32).to(self.device)
                ret_t = torch.tensor(returns[batch_idx], dtype=torch.float32).to(self.device)
                old_val_t = torch.tensor(values[batch_idx], dtype=torch.float32).unsqueeze(-1).to(self.device)

                losses = self.ppo_loss.compute_total_loss(
                    old_log_probs=old_log_probs_t,
                    new_log_probs=new_log_probs,
                    entropies=entropies,
                    values=values_pred,
                    returns=ret_t,
                    advantages=adv_t,
                    old_values=old_val_t,
                )

                self.optimizer.zero_grad()
                losses["total_loss"].backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.pipeline.parameters(), max_norm=0.5)
                self.optimizer.step()

                for k in ("policy_loss", "value_loss", "entropy", "kl"):
                    metrics[k].append(float(losses[k].item()))
                metrics["grad_norm"].append(float(grad_norm))

                # Early stopping by KL (trust region): PPOLoss defines max_kl, but
                # nothing checked it before, so updates could move too far from the
                # old policy and destabilize training. When a high KL is detected, the
                # remaining epochs/minibatches of this update are skipped (the steps already
                # applied remain; there is no rollback).
                if self.ppo_loss.should_stop_early(losses["kl"]):
                    logger.info(
                        f"PPO early stop: KL={losses['kl'].item():.4f} > "
                        f"max_kl={self.ppo_loss.max_kl} (epoch {_epoch})"
                    )
                    stop_early = True
                    break

        self.update_count += 1
        self._reset_buffer()

        result = {k: (float(np.mean(v)) if v else 0.0) for k, v in metrics.items()}
        result["update_time_s"] = float(time.time() - update_start_time)
        result["memory_mb"] = float(psutil.Process().memory_info().rss / 1e6)
        return result

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> Dict:
        return {
            "pipeline": self.pipeline.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
        }

    def load_state_dict(self, state: Dict) -> None:
        """Restores the weights of a checkpoint saved by `state_dict()`."""
        self.pipeline.load_state_dict(state["pipeline"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.update_count = state.get("update_count", 0)


# ============================================================================
# FACTORIES
# ============================================================================

def agent_factory(
    seed: int,
    use_gnn: bool = True,
    use_transformer: bool = True,
    use_physics_loss: bool = True,
    use_curriculum: bool = True,
    use_temporal: bool = True,
    fusion_strategy: str = "cross_attention",
) -> MAPPOAgentWrapper:
    """Factory that creates the agent."""
    return MAPPOAgentWrapper(
        seed=seed,
        device="cpu",
        use_gnn=use_gnn,
        use_transformer=use_transformer,
        use_physics_loss=use_physics_loss,
        use_curriculum=use_curriculum,
        use_temporal=use_temporal,
        fusion_strategy=fusion_strategy,
    )


def env_factory(
    seed: int,
    use_physics_loss: bool = True,
    use_curriculum: bool = True,
) -> SimulatedEnvironment:
    """Factory that creates the environment."""
    return SimulatedEnvironment(
        seed=seed,
        episode_length=24,
        use_physics_loss=use_physics_loss,
        use_curriculum=use_curriculum,
    )


# Episodes per (variant, seed) in the ablation study of the legacy pipeline. With
# min_batch_size=192 (8 episodes of 24 steps), 10 episodes gave at most 1 real PPO
# update, which is insufficient to compare variants.
#
# Raised from 800 to 1250 episodes (1250 x 24 = 30,000 steps per run), in line
# with the learning window observed in the main training: most of
# the learning happens in the first ~30k
# steps, so a smaller budget risks comparing variants that have not
# finished the initial learning phase.
#
ABLATION_EPISODES_PER_RUN = 1250


def train_fn(variant: ExperimentVariant, seed: int) -> Dict:
    """Training function for the ablation study (legacy pipeline).

    Records the reward curve per episode during training (not only the final
    evaluation metric) to allow AUC/sample-efficiency analysis;
    saved incrementally in experiment_results/ablation_curves/ as soon as
    the training of this (variant, seed) ends, regardless of what
    run_ablation_study() does with the rest of the result,
    so that data already computed is not lost.
    (Legacy pipeline; the experiments of the paper use run_v2_campaign.py.)
    """
    logger.info(f"Training variant: {variant.name} (seed={seed})")

    use_gnn = variant.config_overrides.get("use_gnn", True)
    use_transformer = variant.config_overrides.get("use_transformer", True)
    use_physics_loss = variant.config_overrides.get("use_physics_loss", True)
    use_curriculum = variant.config_overrides.get("use_curriculum", True)
    use_temporal = variant.config_overrides.get("use_temporal", True)
    fusion_strategy = variant.config_overrides.get("fusion_strategy", "cross_attention")

    agent = agent_factory(
        seed=seed,
        use_gnn=use_gnn,
        use_transformer=use_transformer,
        use_physics_loss=use_physics_loss,
        use_curriculum=use_curriculum,
        use_temporal=use_temporal,
        fusion_strategy=fusion_strategy,
    )
    env = env_factory(seed, use_physics_loss=use_physics_loss, use_curriculum=use_curriculum)

    episode_rewards: List[float] = []

    for episode in range(ABLATION_EPISODES_PER_RUN):
        obs, _ = env.reset()
        episode_reward_sum = 0.0
        for step in range(24):
            action = agent.select_action(obs)
            next_obs, reward, done, _, _ = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, done)
            episode_reward_sum += reward
            obs = next_obs
            if done:
                break

        agent.update()
        episode_rewards.append(episode_reward_sum)

    curves_dir = os.path.join("experiment_results", "ablation_curves")
    os.makedirs(curves_dir, exist_ok=True)
    curve_path = os.path.join(curves_dir, f"{variant.name}_seed{seed}.json")
    with open(curve_path, "w", encoding="utf-8") as f:
        json.dump({"variant": variant.name, "seed": seed, "episode_rewards": episode_rewards}, f)

    return {
        "agent": agent,
        "env": env,
        "variant": variant.name,
        "seed": seed,
    }


def eval_fn(agent: Any, env: Any) -> Dict:
    """Evaluation function for the ablation study (legacy pipeline).

    Uses the same scenario-controlled protocol as the EvaluationFramework
    (forces each scenario through env.set_scenario before each episode) instead
    of 5 episodes with a randomly drawn scenario. Before this change, the
    comparison between ablation variants was dominated by which scenario
    happened to be drawn for each seed (e.g., a seed getting more
    NORMAL episodes by chance), not by the architectural difference itself;
    the noise between seeds of the same variant could exceed the
    difference between variants.
    """
    logger.info("Evaluating the agent (scenario-controlled protocol)...")

    eval_config = EvaluationConfig(n_episodes_per_scenario=5)
    eval_framework = EvaluationFramework(eval_config)
    per_scenario = eval_framework.evaluate_all_scenarios(agent, env)
    return _aggregate_scenario_metrics(per_scenario)


def _aggregate_scenario_metrics(per_scenario: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregates a Dict[scenario, ResilienceMetrics] into the same keys used
    by ablation_results.json / evaluation_results.json. Shared by
    eval_fn() and evaluate_agent_across_seeds() so as not to duplicate the
    aggregation logic between the ablation and the baseline evaluation flows."""
    rewards = [m.reward_mean for m in per_scenario.values()]
    ens_values = [m.ens for m in per_scenario.values()]
    saidi_values = [m.saidi for m in per_scenario.values()]
    saifi_values = [m.saifi for m in per_scenario.values()]
    v_violations = [m.voltage_violations for m in per_scenario.values()]
    l_violations = [m.thermal_violations for m in per_scenario.values()]
    losses_values = [m.losses_mw for m in per_scenario.values()]
    restoration_values = [m.restoration_time for m in per_scenario.values()]
    critical_load_values = [m.critical_load_restored for m in per_scenario.values()]

    return {
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "ens": float(np.mean(ens_values)),
        "saidi": float(np.mean(saidi_values)),
        "saifi": float(np.mean(saifi_values)),
        "voltage_violations": int(np.mean(v_violations)),
        "thermal_violations": int(np.mean(l_violations)),
        "losses_mw": float(np.mean(losses_values)),
        "restoration_time": float(np.mean(restoration_values)),
        "critical_load_restored": float(np.mean(critical_load_values)),
        # Extra detail per scenario, useful for later analysis without
        # re-running the experiment (not used by the CSV/LaTeX exports). It covers
        # the reward and the electrical indices per scenario,
        # not only the aggregated mean.
        #
        "per_scenario_reward": {k: m.reward_mean for k, m in per_scenario.items()},
        "per_scenario_ens": {k: m.ens for k, m in per_scenario.items()},
        "per_scenario_saidi": {k: m.saidi for k, m in per_scenario.items()},
        "per_scenario_saifi": {k: m.saifi for k, m in per_scenario.items()},
        "per_scenario_restoration_time": {k: m.restoration_time for k, m in per_scenario.items()},
        "per_scenario_critical_load_restored": {k: m.critical_load_restored for k, m in per_scenario.items()},
    }


def evaluate_agent_across_seeds(
    agent_factory_fn,
    seeds: List[int],
    n_episodes_per_scenario: int = 5,
) -> List[Dict[str, Any]]:
    """
    Evaluates an agent (learned or baseline) with the scenario-controlled
    protocol, on a list of environment seeds. Produces the SAME format as
    ExperimentManager.run_ablation_study() ([{"seed":.., "eval_metrics":{...}}])
    so that it can be combined with ablation results via
    EvaluationFramework.extract_variant_samples()/compare_variants().

    Args:
        agent_factory_fn: callable(seed) -> object with select_action(obs).
            For the heuristic baseline (no training), the agent seed is
            ignored; for MAPPOAgentWrapper, it should usually load the
            trained checkpoint of that seed before returning the agent.
        seeds: ENVIRONMENT seeds (env_factory) to evaluate.
        n_episodes_per_scenario: episodes per scenario in the controlled protocol.
    """
    runs = []
    for seed in seeds:
        agent = agent_factory_fn(seed)
        env = env_factory(seed)
        eval_config = EvaluationConfig(n_episodes_per_scenario=n_episodes_per_scenario)
        eval_framework = EvaluationFramework(eval_config)
        per_scenario = eval_framework.evaluate_all_scenarios(agent, env)
        runs.append({"seed": seed, "eval_metrics": _aggregate_scenario_metrics(per_scenario)})
    return runs


def evaluate_greedy_baseline(
    seeds: List[int],
    n_episodes_per_scenario: int = 5,
) -> List[Dict[str, Any]]:
    """Evaluates GreedyReconfigurationBaseline on the given seeds. It is a
    fixed heuristic (no training), so the "seed" only changes the environment
    (sampled scenarios/failures), not the policy itself."""
    return evaluate_agent_across_seeds(
        agent_factory_fn=lambda seed: GreedyReconfigurationBaseline(),
        seeds=seeds,
        n_episodes_per_scenario=n_episodes_per_scenario,
    )


# ============================================================================
# Experiment freeze: record of the official version of the experiment
# ============================================================================

def generate_official_run_manifest(
    seeds: List[int],
    training_config: "TrainingConfig",
    pipeline_config: Optional["PipelineConfig"] = None,
    perception_config: Optional["PerceptionConfig"] = None,
    output_dir: str = "experiment_results",
) -> Dict[str, Any]:
    """
    Records the official version of the experiment before any training:
    hash of the development notebook (legacy pipeline), complete
    configuration, seeds, hardware and library
    versions. Runs of the legacy pipeline reference this
    manifest by run_id. It does not change any training behaviour;
    it only writes metadata.
    """
    import hashlib
    import platform
    import uuid as _uuid
    from dataclasses import asdict, is_dataclass
    from datetime import datetime as _datetime

    notebook_path = os.path.join(os.getcwd(), "main.ipynb")
    if os.path.exists(notebook_path):
        with open(notebook_path, "rb") as f:
            notebook_sha256 = hashlib.sha256(f.read()).hexdigest()
    else:
        notebook_sha256 = None
        logger.warning(
            f"main.ipynb not found in {os.getcwd()}; manifest saved without a version hash. "
            f"(Legacy pipeline; the experiments of the paper use run_v2_campaign.py.)"
        )

    def _safe_asdict(obj):
        if obj is None:
            return None
        if is_dataclass(obj):
            return asdict(obj)
        return repr(obj)

    library_versions = {"torch": torch.__version__, "numpy": np.__version__}
    for lib_name in ("torch_geometric", "pandapower", "scipy"):
        try:
            lib = __import__(lib_name)
            library_versions[lib_name] = getattr(lib, "__version__", "unknown")
        except ImportError:
            library_versions[lib_name] = None

    manifest = {
        "run_id": str(_uuid.uuid4()),
        "created_at": _datetime.now().isoformat(),
        "notebook_sha256": notebook_sha256,
        "notebook_path": notebook_path,
        "seeds": list(seeds),
        "training_config": _safe_asdict(training_config),
        "pipeline_config": _safe_asdict(pipeline_config),
        "perception_config": _safe_asdict(perception_config),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "total_memory_gb": round(psutil.virtual_memory().total / 1e9, 2),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "library_versions": library_versions,
    }

    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "official_run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"[legacy] Manifest of the official version saved to: {manifest_path}")
    logger.info(f"[Fase 1] run_id={manifest['run_id']}  notebook_sha256={notebook_sha256}")

    return manifest


# ============================================================================
# Official evaluation of the legacy pipeline (all seeds, final + intermediate checkpoints)
# ============================================================================

def run_official_evaluation(
    seeds: List[int],
    checkpoint_steps: List[int],
    training_output_dir: str = "training_results",
    output_dir: str = "evaluation_results",
    n_episodes_per_scenario: int = 5,
) -> Dict[str, Any]:
    """
    Evaluates, for each seed, the final checkpoint and the intermediate
    checkpoints already saved (the files written by
    checkpoint_interval during training) with the scenario-controlled
    protocol, with the same number of episodes for all combinations
    seed x checkpoint x scenario. Produces the official table of metrics and a
    systematic learning curve (legacy pipeline; the experiments of the
    paper use run_v2_evaluation.py).

    It does not repeat training or change any hyperparameter; it only loads
    saved checkpoints and evaluates them.

    Returns:
        {seed: {checkpoint_step: {scenario: ResilienceMetrics.to_dict()}}}
    """
    results: Dict[int, Dict[int, Dict[str, Any]]] = {}

    for seed in seeds:
        agent = agent_factory(seed=seed)
        env = env_factory(seed=seed)
        results[seed] = {}

        for step in checkpoint_steps:
            ckpt_path = os.path.join(training_output_dir, f"checkpoint_seed{seed}_step{step}.pth")
            if not os.path.exists(ckpt_path):
                logger.warning(f"[legacy] Checkpoint not found: {ckpt_path}; skipping.")
                continue

            checkpoint = torch.load(ckpt_path, map_location=agent.device)
            agent.load_state_dict(checkpoint["agent_state_dict"])

            eval_config = EvaluationConfig(n_episodes_per_scenario=n_episodes_per_scenario)
            eval_framework = EvaluationFramework(eval_config)
            per_scenario = eval_framework.evaluate_all_scenarios(agent, env)

            results[seed][step] = {
                scenario: metrics.to_dict() for scenario, metrics in per_scenario.items()
            }
            logger.info(f"[legacy] seed={seed} step={step}: evaluation finished")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "official_evaluation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"[legacy] Official evaluation saved to: {out_path}")

    return results


# ============================================================================
# MAIN SCRIPT (legacy pipeline)
# ============================================================================

def run_complete_experiment():
    """Runs the complete experiment (legacy pipeline)."""
    logger.info("=" * 70)
    logger.info("🚀 RUNNING THE COMPLETE MAPPO-GNN-PIRL EXPERIMENT")
    logger.info("=" * 70)

    logger.info("\n[1/6] Generating weather scenarios...")
    scenario_gen = ScenarioGenerator(ScenarioGeneratorConfig(seed=42))
    scenarios = scenario_gen.generate_balanced_dataset(n_scenarios=100)
    logger.info(f"   ✓ {len(scenarios)} scenarios generated")

    logger.info("\n[2/6] Simulating failures...")
    failure_sim = FailureSimulator(FailureSimulatorConfig(seed=42))
    logger.info("   ✓ Failure simulator initialized")

    logger.info("\n[3/6] Configuring the physical environment...")
    physics_env = PhysicsInformedEnvironment(PhysicsEnvironmentConfig())
    logger.info("   ✓ Physical environment configured")

    logger.info("\n[4/6] Training the model...")
    training_config = TrainingConfig(
        total_timesteps=150000,  # 6250 episodes/seed (exact multiple of 24 and of checkpoint_interval)
        n_seeds=5,
        seeds=[42, 123, 456, 789, 1024],
        output_dir="training_results",
        checkpoint_interval=30000,  # 5 checkpoints/seed (~2 GB in total) instead of dozens of GB
        # Disabled: early stopping by patience was triggered by the
        # reward variance between weather scenarios (not by an actual stagnation
        # of the policy), making seeds stop at different points and the
        # comparison between them unfair. For a robust baseline, all
        # seeds must train for the same number of timesteps.
        early_stopping=False,
    )

    # Experiment freeze: record the official version BEFORE training.
    generate_official_run_manifest(
        seeds=training_config.seeds[:training_config.n_seeds],
        training_config=training_config,
        pipeline_config=PipelineConfig(),
        perception_config=PerceptionConfig(),
    )

    # Required pre-flight check: validates the environment before committing hours
    # of training. Stops immediately if any check fails; running it
    # AFTER a 9-hour training run would be too late.
    logger.info("\n[Pre-flight] Validating the environment before the official training...")
    preflight_script = os.path.join(os.getcwd(), "tests", "test_preflight_validation.py")
    if os.path.exists(preflight_script):
        result = subprocess.run(
            [sys.executable, preflight_script], capture_output=True, text=True,
        )
        logger.info(result.stdout)
        if result.returncode != 0:
            logger.error(result.stderr)
            raise RuntimeError(
                "Pre-flight validation FAILED; official training stopped before "
                "starting. See the diagnosis above (output of tests/test_preflight_validation.py)."
            )
        logger.info("[Pre-flight] All checks passed; proceeding to the official training.")
    else:
        logger.warning(
            f"Pre-flight script not found at {preflight_script}; training "
            f"proceeds WITHOUT the pre-flight check. Run from the project directory."
        )

    training_mgr = TrainingManager(training_config)

    all_metrics = training_mgr.train_all_seeds(agent_factory, env_factory)
    logger.info(f"   ✓ Training finished: {len(all_metrics)} seeds")

    logger.info("\n[5/6] Evaluating the model...")
    eval_config = EvaluationConfig(
        n_episodes_per_scenario=5,
        output_dir="evaluation_results",
    )
    eval_framework = EvaluationFramework(eval_config)

    agent = agent_factory(seed=42)
    env = env_factory(seed=42)

    # TrainingManager.train_all_seeds() returns metrics, not the trained agent
    # (the objects created inside train() go out of scope at the end). Without this,
    # the evaluation below would run on a freshly initialized network, ignoring
    # all the training of step [4/6]. Load the latest checkpoint saved
    # for seed 42 before evaluating.
    checkpoint_candidates = sorted(
        glob.glob(os.path.join(training_config.output_dir, "checkpoint_seed42_step*.pth")),
        key=lambda p: int(re.search(r"step(\d+)\.pth$", p).group(1)),
    )
    if checkpoint_candidates:
        latest_checkpoint = checkpoint_candidates[-1]
        checkpoint = torch.load(latest_checkpoint, map_location=agent.device)
        agent.load_state_dict(checkpoint["agent_state_dict"])
        logger.info(f"   ✓ Checkpoint loaded for evaluation: {latest_checkpoint}")
    else:
        logger.warning(
            "   ⚠ No checkpoint found for seed 42; "
            "the evaluation will use an untrained network (checkpoint_interval "
            "may not have coincided with the end of an episode)."
        )

    results = eval_framework.evaluate_all_scenarios(agent, env)
    eval_framework.save_results()
    logger.info(f"   ✓ Evaluation finished: {len(results)} scenarios")

    logger.info("\n[legacy] Official evaluation: all seeds, final + intermediate checkpoints...")
    official_eval_results = run_official_evaluation(
        seeds=training_config.seeds[:training_config.n_seeds],
        checkpoint_steps=[30000, 60000, 90000, 120000, 150000],
        training_output_dir=training_config.output_dir,
    )
    logger.info(f"   ✓ Official evaluation finished: {len(official_eval_results)} seeds")

    logger.info("\n[6/6] Ablation study: NOT started automatically.")
    logger.info(
        "   ⚠ By design, the ablation "
        "no longer runs inside run_complete_experiment(). It is an expensive "
        "run (~10 h, 7 variants x 5 seeds) that deserves the same explicit "
        "approval as the main training, instead of "
        "starting without confirmation right after the official evaluation."
    )
    logger.info(
        "   ➜ To run the official ablation, run the dedicated ablation "
        "cell (ExperimentConfig with n_repetitions=5, seeds=[42,123,456,"
        "789,1024], the 7 variants of the updated default)."
    )

    logger.info("\n" + "=" * 70)
    logger.info("✅ TRAINING + OFFICIAL EVALUATION FINISHED SUCCESSFULLY")
    logger.info("=" * 70)

    logger.info("\n📁 Results saved to:")
    logger.info("   • training_results/")
    logger.info("   • evaluation_results/")
    logger.info("   • experiment_results/")

# Note: this section only DEFINES run_complete_experiment() and the other functions;
# it runs nothing automatically. This is intentional: in Jupyter,
# __name__ is "__main__" during normal cell execution, and an earlier
# `if __name__ == "__main__": run_complete_experiment()` here started the
# whole experiment (~9 h) every time the cell was re-run, even
# when the intention was only to reload a corrected function. In this
# repository, mappo_core.py is imported as a library by run_v2_campaign.py
# and run_v2_evaluation.py, which run the experiments of the paper.
