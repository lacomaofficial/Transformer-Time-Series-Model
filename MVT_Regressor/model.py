# MVT/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple
from einops import rearrange

# Relative import to find the sub-package
from . import dd_unit_scaling as uu
from .dd_unit_scaling import functional as U


# ======================
# ROTARY EMBEDDINGS (MuP Compatible)
# ======================

class ExtrapolatableRotaryProjection(nn.Module):
    """RoPE with xPos scaling for length extrapolation."""
    def __init__(self, dim: int, base: float = 10000.0, xpos_scale_base: int = 256, xpos_scale_exponent: float = 1.0):
        super().__init__()
        self.dim = dim
        self.xpos_scale_base = xpos_scale_base
        self.xpos_scale_exponent = xpos_scale_exponent
        
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        
        xpos_base_scale = (torch.arange(0, dim, 2).float() + 0.4 * dim) / (1.4 * dim)
        self.register_buffer("xpos_base_scale", xpos_base_scale, persistent=False)

    def forward(self, x: torch.Tensor, seq_ids: Optional[torch.Tensor] = None):
        B, H, L, D = x.shape
        if seq_ids is None:
            t = torch.arange(L, device=x.device, dtype=torch.float32)
        else:
            t = seq_ids.float()
        
        freqs = torch.einsum("i,j->ij", t, self.inv_freq.float())
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos(), emb.sin()
        
        def rotate_half(x):
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat((-x2, x1), dim=-1)
            
        x_rope = (x * cos.unsqueeze(0).unsqueeze(0)) + (rotate_half(x) * sin.unsqueeze(0).unsqueeze(0))
        
        if seq_ids is None:
            seq_ids = torch.arange(L, device=x.device, dtype=torch.float32)
        
        max_pos = seq_ids.max()
        center = torch.div(max_pos + 1, 2, rounding_mode="floor")
        power = (seq_ids.float() - center) / self.xpos_scale_base
        
        scale_half = self.xpos_base_scale.unsqueeze(0) ** power.unsqueeze(-1)
        scale_full = scale_half.repeat(1, 2)
        scale_full = scale_full ** self.xpos_scale_exponent
        scale_full = scale_full.unsqueeze(0).unsqueeze(0)
        
        return x_rope * scale_full.to(x.dtype)


# ======================
# ATTENTION MECHANISMS (MuP Compatible)
# ======================

class GQAWithRoPE(nn.Module):
    """Grouped Query Attention with RoPE, using MuP-scaled Linear layers."""
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: Optional[int] = None, is_causal: bool = True, dropout_attn: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or max(1, n_heads // 4)
        assert n_heads % self.n_kv_heads == 0
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads
        self.is_causal = is_causal
        self.dropout_attn = dropout_attn

        # Using uu.Linear for MuP scaling
        self.q_proj = uu.Linear(d_model, d_model, bias=False)
        self.k_proj = uu.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = uu.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = uu.Linear(d_model, d_model, bias=False)
        
        self.rope = ExtrapolatableRotaryProjection(self.head_dim)
        self.attn_dropout = nn.Dropout(dropout_attn) if dropout_attn > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope(q), self.rope(k)
        
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn = F.scaled_dot_product_attention(
            q, k, v, 
            dropout_p=self.dropout_attn if self.training else 0.0, 
            is_causal=self.is_causal
        )
        
        attn = self.attn_dropout(attn)
        return self.out_proj(attn.transpose(1, 2).contiguous().view(B, L, D))


class StableCrossAttention(nn.Module):
    """Cross-Attention for fusing multi-scale streams, using MuP-scaled Linear layers."""
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Using uu.Linear for MuP scaling
        self.q_proj = uu.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = uu.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = uu.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = uu.Linear(embed_dim, embed_dim, bias=False)
        self.dropout_p = dropout
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        B, L_q, D = query.shape
        L_kv = key.size(1)
        
        q = self.q_proj(query).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, L_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, L_kv, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False
        )
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L_q, D)
        return self.out_proj(attn_output)


# ======================
# FEED FORWARD NETWORKS (MuP Compatible)
# ======================

class InputResidualMLP(nn.Module):
    """Residual MLP with MuP scaling using τ-rule residual connections."""
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout_p: float = 0.0, bias: bool = True):
        super().__init__()
        self.tau = 1.0
        self.linear1 = uu.Linear(in_dim, hidden_dim, bias=bias, constraint=None)
        self.linear2 = uu.Linear(hidden_dim, out_dim, bias=bias)
        self.skip_proj = uu.Linear(in_dim, out_dim, bias=bias, constraint=None)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_main, x_skip = U.residual_split(x, self.tau)
        h = F.silu(self.linear1(x_main))
        h = self.dropout(self.linear2(h))
        skip = self.skip_proj(x_skip)
        return U.residual_add(h, skip, self.tau)


class SwiGLU(nn.Module):
    """SwiGLU Feed Forward Network with MuP scaling."""
    def __init__(self, d_model: int, d_ff: int, dropout_ffn: float = 0.0):
        super().__init__()
        self.w1 = uu.Linear(d_model, d_ff, bias=False)
        self.w2 = uu.Linear(d_ff, d_model, bias=False)
        self.w3 = uu.Linear(d_model, d_ff, bias=False)
        self.dropout = nn.Dropout(dropout_ffn) if dropout_ffn > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w2(F.silu(self.w1(x)) * self.w3(x))
        return self.dropout(x)


# ======================
# PATCH EMBEDDING (Multi-Scale)
# ======================

class PatchTSTEmbedding(nn.Module):
    """Single-scale patch embedding using MuP-scaled Linear."""
    def __init__(self, patch_size: int, embed_dim: int):
        super().__init__()
        self.patch_size = patch_size
        # Using uu.Linear for MuP scaling
        self.patch_proj = uu.Linear(patch_size * embed_dim, embed_dim, bias=False)
        self.norm = uu.RMSNorm(embed_dim, eps=1e-6, include_weight=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        assert T % self.patch_size == 0, f"Sequence length {T} not divisible by patch_size {self.patch_size}"
        num_patches = T // self.patch_size
        x = x.reshape(B, num_patches, self.patch_size * D)
        x = self.patch_proj(x)
        x = self.norm(x)
        return x


class MultiScalePatchEmbedding(nn.Module):
    """
    Multi-scale patch embedding that concatenates patches of different sizes.
    Uses learned positional embeddings.
    """
    def __init__(
        self,
        patch_configs: List[Dict[str, int]],
        embed_dim: int,
        max_total_patches: int = 128
    ):
        super().__init__()
        self.patch_configs = patch_configs
        self.scales = nn.ModuleList([
            PatchTSTEmbedding(
                patch_size=config["patch_size"],
                embed_dim=embed_dim
            )
            for config in patch_configs
        ])
        # Positional embedding parameter
        self.patch_pos_embed = nn.Parameter(torch.zeros(1, max_total_patches, embed_dim))
        self.max_total_patches = max_total_patches
        nn.init.normal_(self.patch_pos_embed, mean=0.0, std=0.01)

    def forward(self, x_proj: torch.Tensor) -> torch.Tensor:
        patch_sequences = []
        for i, config in enumerate(self.patch_configs):
            lookback = config['lookback']
            # Take the last 'lookback' time steps for this scale
            x_scale = x_proj[:, -lookback:, :]
            patches = self.scales[i](x_scale)
            patch_sequences.append(patches)
        
        all_patches = torch.cat(patch_sequences, dim=1)
        N = all_patches.size(1)
        
        # Add positional embeddings
        if N <= self.max_total_patches:
            all_patches = all_patches + self.patch_pos_embed[:, :N, :]
        else:
            # Interpolate positional embeddings if sequence is longer than max
            pos = F.interpolate(
                self.patch_pos_embed.permute(0, 2, 1),
                size=N,
                mode='linear',
                align_corners=False
            ).permute(0, 2, 1)
            all_patches = all_patches + pos
            
        return all_patches


# ======================
# MVT MODEL: Multivariate Time Series Transformer  Regressor Model 
# ======================


class MVT_Regressor(nn.Module):
    """
    MV-TST Regressor Model.
    Integrates Multi-Scale Patching, Stochastic Depth, Cross-Attention, 
    and Adaptive Pooling while maintaining MuP scaling and Quantile Output.
    """
    def __init__(
        self, 
        feature_dim=11, 
        embed_dim=256, 
        num_heads=8, 
        num_layers=8,
        horizon=7,
        stochastic_depth_rate: float = 0.1,
        dropout_attn: float = 0.1,
        dropout_ffn: float = 0.1,
        enable_checkpointing: bool = False,
        patch_configs=[
            {"patch_size": 3, "lookback": 96},
            {"patch_size": 6, "lookback": 96},
            {"patch_size": 12, "lookback": 96},
        ],
        min_seq_len: int = 96
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.horizon = horizon
        self.enable_checkpointing = enable_checkpointing
        self.min_seq_len = min_seq_len
        self.num_layers = num_layers
        self.stochastic_depth_rate = stochastic_depth_rate
        self.patch_configs = patch_configs

        # Calculate dynamic patch counts for splitting streams later
        self.patch_counts = [
            min_seq_len // cfg["patch_size"]
            for cfg in patch_configs
        ]
        # First scale is "fine", rest are "context"
        self.n_fine = self.patch_counts[0]
        self.n_context = sum(self.patch_counts[1:])

        # 1. Input Normalization & Projection (MuP)
        self.input_norm = uu.RMSNorm(feature_dim, eps=1e-6, include_weight=True)
        self.input_proj = InputResidualMLP(
            in_dim=feature_dim, 
            hidden_dim=4 * embed_dim, 
            out_dim=embed_dim, 
            dropout_p=0.0, 
            bias=True
        )

        # 2. Multi-Scale Patching
        self.patch_embed = MultiScalePatchEmbedding(
            patch_configs=patch_configs,
            embed_dim=embed_dim
        )

        # 3. Transformer Layers with Stochastic Depth
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'norm1': uu.RMSNorm(embed_dim, eps=1e-6, include_weight=True),
                'attn': GQAWithRoPE(
                    d_model=embed_dim,
                    n_heads=num_heads,
                    dropout_attn=dropout_attn,
                    is_causal=False # Non-causal for global context understanding in patches
                ),
                'norm2': uu.RMSNorm(embed_dim, eps=1e-6, include_weight=True),
                'ffn': SwiGLU(embed_dim, embed_dim * 4, dropout_ffn=dropout_ffn),
            })
            for _ in range(num_layers)
        ])

        # 4. Cross-Attention Fusion (Fine <-> Context)
        self.cross_attn = StableCrossAttention(
            embed_dim, num_heads, dropout=dropout_attn
        )
        self.cross_norm = uu.RMSNorm(embed_dim, eps=1e-6, include_weight=True)

        # 5. Adaptive Temporal Pooling
        self.temporal_attn = nn.Sequential(
            uu.Linear(embed_dim, 64, bias=True),
            nn.Tanh(),
            nn.Dropout(0.1),
            uu.Linear(64, 1, bias=True)
        )

        # 6. Quantile Regression Head (MuP Readout)
        # Output: 9 quantiles * horizon days
        self.head = nn.Sequential(
            uu.Linear(embed_dim * 2, embed_dim, bias=False), # Combined fine + context
            uu.RMSNorm(embed_dim, eps=1e-6, include_weight=True),
            nn.SiLU(),
            uu.LinearReadout(embed_dim, 9 * horizon, bias=True)
        )
        
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with MuP-compatible scaling."""
        for name, m in self.named_modules():
            if isinstance(m, (uu.Linear, uu.LinearReadout)):
                # MuP handles most scaling, but we ensure stable init
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None: 
                    nn.init.zeros_(m.bias)
        
        # Explicitly initialize positional embeddings
        if hasattr(self.patch_embed, 'patch_pos_embed'):
            nn.init.normal_(self.patch_embed.patch_pos_embed, mean=0.0, std=0.01)

    def _layer_block(self, layer, x, layer_idx):
        """Transformer block with Stochastic Depth."""
        survival_prob = 1.0 - self.stochastic_depth_rate * (layer_idx / max(1, self.num_layers - 1))
        
        # Attention block
        residual = x
        x = layer['norm1'](x)
        x = layer['attn'](x)
        
        # Stochastic Depth: Drop the entire residual branch with probability (1 - survival_prob)
        if self.training and torch.rand(1, device=x.device).item() >= survival_prob:
            x = residual
        else:
            x = residual + x

        # FFN block
        residual = x
        x = layer['norm2'](x)
        x = layer['ffn'](x)
        
        if self.training and torch.rand(1, device=x.device).item() >= survival_prob:
            x = residual
        else:
            x = residual + x

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        assert D == self.feature_dim, f"Expected feature_dim={self.feature_dim}, got {D}"
        assert T == self.min_seq_len, f"Expected seq_len={self.min_seq_len}, got {T}"

        # 1. Normalize and Project Input
        x = self.input_norm(x)
        x_proj = self.input_proj(x)

        # 2. Multi-Scale Patching
        all_patches = self.patch_embed(x_proj)

        # 3. Transformer Encoder with Stochastic Depth
        x = all_patches
        for i, layer in enumerate(self.layers):
            if self.training and x.size(1) > 128 and self.enable_checkpointing:
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(self._layer_block, layer, x, i, use_reentrant=False)
            else:
                x = self._layer_block(layer, x, i)

        # 4. Split Streams: Fine (short-term) vs Context (long-term/multi-scale)
        fine = x[:, :self.n_fine, :]      # Patches from scale 0 (e.g., ps=3)
        context = x[:, self.n_fine:, :]   # Patches from scales 1+ (e.g., ps=6, 12)

        # 5. Cross-Attention Fusion
        # Fine queries Context to enhance short-term features with long-term regime info
        fused = self.cross_attn(fine, context, context)
        fine_enhanced = self.cross_norm(fine + fused)

        # 6. Adaptive Temporal Pooling
        # Learn which time steps in the 'fine' stream are most important
        attn_weights = F.softmax(self.temporal_attn(fine_enhanced), dim=1)
        global_fine = (fine_enhanced * attn_weights).sum(dim=1)
        
        # Simple mean pooling for context stream
        global_context = context.mean(dim=1)

        # 7. Combine and Predict
        combined = torch.cat([global_fine, global_context], dim=1)
        
        # Output shape: (B, 9 * horizon) -> Reshape to (B, 9, horizon)
        logits = self.head(combined)
        return logits.reshape(B, 9, self.horizon)


