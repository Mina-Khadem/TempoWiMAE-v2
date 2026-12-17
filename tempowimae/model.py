"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

The TempoWiMAE-v2 foundation model: tokenization, positional encoding, attention and the masked
autoencoder. The encoder processes the visible tokens only; a light decoder reconstructs the masked
tokens and is discarded after pretraining.
"""

from dataclasses import asdict, dataclass, fields
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import read_checkpoint


# =============================================================================
# 1. Geometry-aware tubelet tokenization
# A CSI tensor has the shape [B, 2, T, S, A]: real and imaginary part, snapshots, subcarriers and
# antennas. One token covers p_t snapshots, p_s subcarriers and p_a antennas. Tokens are ordered with
# time as the outer and antennas as the inner index.
# =============================================================================

# ---------------------------------------------------------------------------
# Antenna array geometry
# ---------------------------------------------------------------------------


def subarray_permutation(rows, columns):
    """Antenna order that places every physical 2 x 2 sub-array in four consecutive positions.

    The array elements are stored column by column, ``a = rows * column + row``. Returns
    ``(permutation, inverse)`` as int64 arrays; position ``p`` of the new order holds the
    stored antenna ``permutation[p]``. Sub-arrays are ordered by column pair, then row pair.
    """
    if rows % 2 or columns % 2:
        raise ValueError(f"2 x 2 sub-arrays need an even number of rows and columns, got {rows} x {columns}.")
    permutation = np.asarray(
        [rows * (2 * column_pair + dc) + (2 * row_pair + dr)
         for column_pair in range(columns // 2) for row_pair in range(rows // 2)
         for dc in (0, 1) for dr in (0, 1)], dtype=np.int64)
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(len(permutation))
    return permutation, inverse


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


class TubeletTokenizer(nn.Module):
    """Linear embedding of non-overlapping tubelets.

    Args:
        input_size: ``(T, S, A)`` of one CSI sample.
        tubelet_size: snapshots per token ``p_t``.
        patch_size: ``(p_s, p_a)`` subcarriers and antennas per token.
        in_channels: 2 (real and imaginary part).
        embed_dim: token dimension.
        tokenization: ``"geometry_aware"`` (each token covers a 2 x 2 sub-array) or
            ``"sequential"`` (each token covers ``p_a`` consecutive antenna indices).
        array_shape: ``(rows, columns)`` of a planar array, or ``None`` for a linear array.
            A linear array has no 2 x 2 sub-arrays: consecutive elements are fed to the
            sub-array positions of the pretrained tokenizer without any new parameter.
    """

    def __init__(self, input_size, tubelet_size, patch_size, in_channels, embed_dim,
                 tokenization="geometry_aware", array_shape=(4, 8)):
        super().__init__()
        self.input_size = tuple(input_size)
        self.patch_shape = (tubelet_size, *patch_size)
        self.grid = tuple(n // p for n, p in zip(self.input_size, self.patch_shape))
        self.num_tokens = int(np.prod(self.grid))
        self.in_channels = in_channels
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=self.patch_shape, stride=self.patch_shape)

        self.has_antenna_order = tokenization == "geometry_aware" and array_shape is not None
        if self.has_antenna_order:
            permutation, inverse = subarray_permutation(*array_shape)
            self.register_buffer("antenna_order", torch.from_numpy(permutation), persistent=False)
            self.register_buffer("antenna_inverse", torch.from_numpy(inverse), persistent=False)

    def arrange(self, csi):
        """Reorder the antenna axis (last axis) from storage order to token order."""
        return csi.index_select(-1, self.antenna_order) if self.has_antenna_order else csi

    def restore(self, csi):
        """Inverse of :meth:`arrange`."""
        return csi.index_select(-1, self.antenna_inverse) if self.has_antenna_order else csi

    def forward(self, csi):
        """``[B, 2, T, S, A]`` -> tokens ``[B, N, D]``."""
        if tuple(csi.shape[1:]) != (self.in_channels, *self.input_size):
            raise ValueError(f"Expected a CSI tensor [B, {self.in_channels}, T, S, A] with "
                             f"(T, S, A) = {self.input_size}, got {tuple(csi.shape)}.")
        return self.proj(self.arrange(csi)).flatten(2).transpose(1, 2)

    def split(self, csi):
        """CSI values of every token, ``[B, N, p_t * p_s * p_a, C]``."""
        b, c = csi.shape[:2]
        (gt, gs, ga), (pt, ps, pa) = self.grid, self.patch_shape
        x = self.arrange(csi).reshape(b, c, gt, pt, gs, ps, ga, pa)
        return x.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(b, self.num_tokens, pt * ps * pa, c)

    def merge(self, values):
        """Inverse of :meth:`split` for flattened tokens ``[B, N, p_t * p_s * p_a * C]``."""
        (gt, gs, ga), (pt, ps, pa) = self.grid, self.patch_shape
        c = values.shape[-1] // (pt * ps * pa)
        x = values.reshape(values.shape[0], gt, gs, ga, pt, ps, pa, c)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(values.shape[0], c, *self.input_size)
        return self.restore(x)


# =============================================================================
# 2. Positional encoding
# Fixed functions of the token position without trainable parameters.
# =============================================================================

# ---------------------------------------------------------------------------
# Additive sinusoidal encodings
# ---------------------------------------------------------------------------


def sinusoidal_1d(dim, positions):
    """Encode ``positions`` ``[M]`` with sines and cosines into ``[M, dim]``."""
    if dim % 2:
        raise ValueError(f"The encoding dimension must be even, got {dim}.")
    omega = np.arange(dim // 2, dtype=np.float32)
    omega = 1.0 / (10000 ** (omega / (dim / 2.0)))
    angles = np.outer(positions, omega)
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)


def factored_encoding(dim, num_t, num_s, num_a, subarray_rows=None):
    """Factored encoding ``p(t, s, a) = p_time(t) + [p_subcarrier(s) | p_antenna(a)]``.

    Args:
        dim: token dimension.
        num_t, num_s, num_a: token grid (time, subcarrier, antenna).
        subarray_rows: number of 2 x 2 sub-arrays per array column pair. When given, the
            antenna half is split between the sub-array column and the sub-array row
            (geometry-aware tokens). ``None`` encodes the 1-D antenna-group index.

    Returns:
        Tensor ``[1, num_t * num_s * num_a, dim]`` in token order (time outer, antenna inner).
    """
    time_code = sinusoidal_1d(dim, np.arange(num_t, dtype=np.float32))
    dim_s = dim // 2
    dim_a = dim - dim_s
    subcarrier_code = sinusoidal_1d(dim_s, np.arange(num_s, dtype=np.float32))
    group = np.arange(num_a)
    if subarray_rows is None:
        antenna_code = sinusoidal_1d(dim_a, group.astype(np.float32))
    else:
        dim_col = (dim_a // 4) * 2
        columns = (group // subarray_rows).astype(np.float32)
        rows = (group % subarray_rows).astype(np.float32)
        antenna_code = np.concatenate(
            [sinusoidal_1d(dim_col, columns), sinusoidal_1d(dim_a - dim_col, rows)], axis=1)

    spatial = np.concatenate(
        [np.tile(subcarrier_code[:, None, :], (1, num_a, 1)),
         np.tile(antenna_code[None, :, :], (num_s, 1, 1))], axis=-1).reshape(num_s * num_a, dim)
    encoding = np.tile(spatial[None], (num_t, 1, 1)) + np.tile(time_code[:, None, :], (1, num_s * num_a, 1))
    return torch.tensor(encoding.reshape(1, num_t * num_s * num_a, dim), dtype=torch.float)


def build_positional_encoding(mode, dim, grid, subarray_rows=None):
    """Additive encoding for ``mode``: ``"factored"``, ``"flat"`` (token index) or ``"none"``."""
    num_tokens = grid[0] * grid[1] * grid[2]
    if mode == "factored":
        return factored_encoding(dim, *grid, subarray_rows=subarray_rows)
    if mode == "flat":
        code = sinusoidal_1d(dim, np.arange(num_tokens, dtype=np.float32))
        return torch.tensor(code, dtype=torch.float).unsqueeze(0)
    if mode == "none":
        return torch.zeros(1, num_tokens, dim)
    raise ValueError(f"Unknown positional encoding '{mode}'.")


def grid_indices(num_t, num_s, num_a):
    """``[N, 3]`` grid index ``(time, subcarrier, antenna)`` of every token, in token order."""
    t, s, a = torch.meshgrid(torch.arange(num_t), torch.arange(num_s), torch.arange(num_a), indexing="ij")
    return torch.stack([t, s, a], dim=-1).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Rotary encoding (optional, not used by the released checkpoints)
# ---------------------------------------------------------------------------


def _rotate(x, positions, base):
    """Rotate ``x`` ``[B, heads, N, d]`` by the grid index ``positions`` ``[B, N]``."""
    half = x.shape[-1] // 2
    frequencies = 1.0 / (base ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    angles = positions.float()[..., None] * frequencies
    angles = torch.cat([angles, angles], dim=-1)[:, None]
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * angles.cos().to(x.dtype) + rotated * angles.sin().to(x.dtype)


def _split_head_dimension(head_dim):
    """Split ``head_dim`` into three even parts for (time, subcarrier, antenna)."""
    part = max(2, head_dim // 3 - (head_dim // 3) % 2)
    if head_dim - 2 * part < 2 or (head_dim - 2 * part) % 2:
        part = 2
    return head_dim - 2 * part, part, part


def apply_rotary_encoding(q, k, positions, mode, base):
    """Rotary encoding of queries and keys.

    ``mode="temporal"`` rotates by the time index only; ``mode="factored"`` rotates separate
    parts of each head by the time, subcarrier and antenna index. ``positions`` is ``[B, N, 3]``.
    """
    if mode == "temporal":
        return _rotate(q, positions[..., 0], base), _rotate(k, positions[..., 0], base)
    q_parts, k_parts, start = [], [], 0
    for axis, size in enumerate(_split_head_dimension(q.shape[-1])):
        q_parts.append(_rotate(q[..., start:start + size], positions[..., axis], base))
        k_parts.append(_rotate(k[..., start:start + size], positions[..., axis], base))
        start += size
    return torch.cat(q_parts, dim=-1), torch.cat(k_parts, dim=-1)


# =============================================================================
# 3. Bias-factored space-time attention
# The pre-norm block with layer scale follows BEiT and VideoMAE, see NOTICE.md.
# =============================================================================

# ---------------------------------------------------------------------------
# Factored attention biases
# ---------------------------------------------------------------------------

ATTENTION_CYCLES = {
    "temporal_spatial": ("temporal", "spatial"),
    "temporal_frequency_antenna": ("temporal", "frequency", "antenna"),
}


def factored_attention_biases(positions, cycle, temporal_window=0):
    """Fixed additive biases (0 allowed, -inf forbidden) for the successive blocks.

    Args:
        positions: ``[B, N, 3]`` grid index (time, subcarrier, antenna) of the given tokens.
        cycle: key of :data:`ATTENTION_CYCLES`. ``temporal`` connects tokens at the same
            subcarrier-antenna position, ``spatial`` tokens of the same time index,
            ``frequency`` / ``antenna`` tokens that differ only along that axis.
        temporal_window: largest time distance in temporal attention (0 = unlimited).

    Returns:
        List of ``[B, 1, N, N]`` tensors, one per element of the cycle. Block ``i`` uses
        element ``i % len(cycle)``.
    """
    t, s, a = positions.unbind(dim=-1)
    same_t = t[:, :, None] == t[:, None, :]
    same_s = s[:, :, None] == s[:, None, :]
    same_a = a[:, :, None] == a[:, None, :]
    biases = []
    for scope in ATTENTION_CYCLES[cycle]:
        if scope == "temporal":
            allowed = same_s & same_a
            if temporal_window > 0:
                allowed = allowed & ((t[:, :, None] - t[:, None, :]).abs() <= temporal_window)
        else:
            allowed = {"spatial": same_t, "frequency": same_t & same_a, "antenna": same_t & same_s}[scope]
        bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill(~allowed, float("-inf"))
        biases.append(bias[:, None])
    return biases


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------


class Attention(nn.Module):
    """Multi-head self-attention with an optional additive bias and rotary encoding."""

    def __init__(self, dim, num_heads, rotary="none", rotary_base=10000.0):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.rotary = rotary
        self.rotary_base = rotary_base
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, bias=None, positions=None):
        b, n, _ = x.shape
        qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        qkv = F.linear(x, self.qkv.weight, qkv_bias)
        q, k, v = qkv.reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        if self.rotary != "none":
            q, k = apply_rotary_encoding(q, k, positions, self.rotary, self.rotary_base)
        scores = (q * self.scale) @ k.transpose(-2, -1)
        if bias is not None:
            scores = scores + bias.to(scores.dtype)
        return self.proj((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, n, -1))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm attention and feed-forward layers with trainable layer scale."""

    def __init__(self, dim, num_heads, mlp_ratio, rotary="none", rotary_base=10000.0, layer_scale=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, rotary, rotary_base)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = FeedForward(dim, int(dim * mlp_ratio))
        self.gamma_1 = nn.Parameter(layer_scale * torch.ones(dim))
        self.gamma_2 = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x, bias=None, positions=None):
        x = x + self.gamma_1 * self.attn(self.norm1(x), bias, positions)
        return x + self.gamma_2 * self.mlp(self.norm2(x))


# =============================================================================
# 4. Masked autoencoder
# =============================================================================

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# All sizes use 6 encoder blocks and 4 decoder blocks with 4 decoder heads.
MODEL_SIZES = {
    "nano": dict(embed_dim=64, num_heads=4, decoder_dim=64, mlp_ratio=2),
    "tiny": dict(embed_dim=96, num_heads=4, decoder_dim=32, mlp_ratio=4),
    "little": dict(embed_dim=128, num_heads=4, decoder_dim=64, mlp_ratio=4),
    "small": dict(embed_dim=256, num_heads=4, decoder_dim=128, mlp_ratio=4),
    "base": dict(embed_dim=512, num_heads=8, decoder_dim=256, mlp_ratio=4),
}
ENCODER_DEPTH = 6
DECODER_DEPTH = 4
DECODER_HEADS = 4


@dataclass
class TempoWiMAEConfig:
    """Architecture and input geometry. The defaults are the released TempoWiMAE-v2 model."""

    size: str = "nano"                              # Options: nano, tiny, little, small, base
    num_snapshots: int = 16                         # T; a multiple of tubelet_size
    num_subcarriers: int = 32                       # S; a multiple of patch_size[0]
    num_antennas: int = 32                          # A; a multiple of patch_size[1]
    tubelet_size: int = 4                           # Snapshots per token
    patch_size: Tuple[int, int] = (4, 4)            # (subcarriers, antennas) per token
    in_channels: int = 2                            # Real and imaginary part
    tokenization: str = "geometry_aware"            # Options: geometry_aware, sequential
    array_shape: Optional[Tuple[int, int]] = (4, 8)  # (rows, columns) of a planar array; None for a linear array
    attention: str = "factored"                     # Options: factored, joint
    attention_scope: str = "both"                   # Factored stages. Options: both, encoder, decoder
    attention_cycle: str = "temporal_spatial"       # Options: temporal_spatial, temporal_frequency_antenna
    temporal_window: int = 0                        # Largest token-time distance in temporal attention; 0 = unlimited
    positional_encoding: str = "factored"           # Options: factored, flat, none (none requires rotary encoding)
    rotary_encoding: str = "none"                   # Options: none, temporal, factored
    rotary_base: float = 10000.0

    def __post_init__(self):
        self.patch_size = tuple(int(v) for v in self.patch_size)
        self.array_shape = None if self.array_shape is None else tuple(int(v) for v in self.array_shape)
        self._check("size", MODEL_SIZES)
        self._check("tokenization", ("geometry_aware", "sequential"))
        self._check("attention", ("factored", "joint"))
        self._check("attention_scope", ("both", "encoder", "decoder"))
        self._check("attention_cycle", ATTENTION_CYCLES)
        self._check("positional_encoding", ("factored", "flat", "none"))
        self._check("rotary_encoding", ("none", "temporal", "factored"))
        if self.positional_encoding == "none" and self.rotary_encoding == "none":
            raise ValueError("positional_encoding='none' requires rotary_encoding 'temporal' or 'factored'.")
        for name, total, part in (("num_snapshots", self.num_snapshots, self.tubelet_size),
                                  ("num_subcarriers", self.num_subcarriers, self.patch_size[0]),
                                  ("num_antennas", self.num_antennas, self.patch_size[1])):
            if total < part or total % part:
                raise ValueError(f"{name} = {total} must be a positive multiple of {part}.")
        if self.tokenization == "geometry_aware":
            if self.patch_size[1] != 4:
                raise ValueError("Geometry-aware tokens cover 2 x 2 antennas: patch_size[1] must be 4.")
            if self.array_shape is not None and self.array_shape[0] * self.array_shape[1] != self.num_antennas:
                raise ValueError(f"array_shape {self.array_shape} does not match num_antennas = {self.num_antennas}.")

    def _check(self, name, options):
        if getattr(self, name) not in options:
            raise ValueError(f"{name} must be one of {', '.join(options)}; got '{getattr(self, name)}'.")

    @property
    def input_size(self):
        return self.num_snapshots, self.num_subcarriers, self.num_antennas

    @property
    def token_grid(self):
        """Tokens along (time, subcarrier, antenna)."""
        return (self.num_snapshots // self.tubelet_size, self.num_subcarriers // self.patch_size[0],
                self.num_antennas // self.patch_size[1])

    @property
    def token_values(self):
        """Number of real CSI values covered by one token."""
        return self.in_channels * self.tubelet_size * self.patch_size[0] * self.patch_size[1]

    @property
    def subarray_rows(self):
        """Rows of the 2 x 2 sub-array grid used by the positional encoding (``None``: 1-D index)."""
        if self.tokenization != "geometry_aware":
            return None
        return 2 if self.array_shape is None else self.array_shape[0] // 2

    def factored_in(self, stage):
        return self.attention == "factored" and self.attention_scope in ("both", stage)

    def to_dict(self):
        values = asdict(self)
        values["patch_size"] = list(self.patch_size)
        values["array_shape"] = None if self.array_shape is None else list(self.array_shape)
        return values

    @classmethod
    def from_dict(cls, values, **overrides):
        """Build a configuration from a mapping; unknown keys raise an error."""
        values = {**values, **overrides}
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown model options: {', '.join(sorted(unknown))}.")
        return cls(**values)


# ---------------------------------------------------------------------------
# Encoder and decoder
# ---------------------------------------------------------------------------


def _initialize(module):
    """Xavier-uniform linear layers with zero bias."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class TransformerStage(nn.Module):
    """Transformer blocks that share the attention configuration of one stage."""

    def __init__(self, config, stage):
        super().__init__()
        self.config = config
        self.factored = config.factored_in(stage)

    def build_blocks(self, dim, depth, num_heads, mlp_ratio):
        config = self.config
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio, config.rotary_encoding, config.rotary_base)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def run_blocks(self, x, positions):
        """Apply the blocks and the final norm. ``positions`` is ``[B, N, 3]`` in the order of ``x``."""
        biases = [None]
        if self.factored:
            biases = factored_attention_biases(positions, self.config.attention_cycle, self.config.temporal_window)
        for i, block in enumerate(self.blocks):
            x = block(x, biases[i % len(biases)], positions)
        return self.norm(x)


class TempoWiMAEEncoder(TransformerStage):
    """Encoder over the visible tokens. This is the pretrained foundation model."""

    def __init__(self, config):
        size = MODEL_SIZES[config.size]
        super().__init__(config, "encoder")
        self.embed_dim = size["embed_dim"]
        self.patch_embed = TubeletTokenizer(config.input_size, config.tubelet_size, config.patch_size,
                                            config.in_channels, self.embed_dim, config.tokenization,
                                            config.array_shape)
        self.build_blocks(self.embed_dim, ENCODER_DEPTH, size["num_heads"], size["mlp_ratio"])
        self.register_buffer("grid_positions", grid_indices(*config.token_grid), persistent=False)
        self.register_buffer("pos_embed", build_positional_encoding(
            config.positional_encoding, self.embed_dim, config.token_grid, config.subarray_rows), persistent=False)

    @property
    def num_tokens(self):
        return self.patch_embed.num_tokens

    def forward(self, csi, mask=None):
        """Encode CSI.

        Args:
            csi: ``[B, 2, T, S, A]``.
            mask: boolean ``[B, N]``, ``True`` for tokens removed before the first block; the
                same number of tokens must remain in every sample. ``None`` keeps all tokens.

        Returns:
            Visible tokens ``[B, N_visible, D]`` in token order.
        """
        b = csi.shape[0]
        x = self.patch_embed(csi)
        x = x + self.pos_embed.to(x.dtype)
        positions = self.grid_positions.expand(b, -1, -1)
        if mask is not None:
            x = x[~mask].reshape(b, -1, self.embed_dim)
            positions = positions[~mask].reshape(b, -1, 3)
        return self.run_blocks(x, positions)


class TempoWiMAEDecoder(TransformerStage):
    """Decoder that predicts the CSI values of the masked tokens."""

    def __init__(self, config):
        size = MODEL_SIZES[config.size]
        super().__init__(config, "decoder")
        self.build_blocks(size["decoder_dim"], DECODER_DEPTH, DECODER_HEADS, size["mlp_ratio"])
        self.head = nn.Linear(size["decoder_dim"], config.token_values)

    def forward(self, x, positions, num_masked):
        """``x``: ``[B, N, D_dec]`` ordered as [visible tokens | masked tokens]."""
        return self.head(self.run_blocks(x, positions)[:, -num_masked:])


# ---------------------------------------------------------------------------
# Complete model
# ---------------------------------------------------------------------------


class TempoWiMAE(nn.Module):
    """TempoWiMAE-v2 masked autoencoder.

    Args:
        config: :class:`TempoWiMAEConfig` or ``None`` for the released nano architecture.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TempoWiMAEConfig()
        size = MODEL_SIZES[self.config.size]
        self.encoder = TempoWiMAEEncoder(self.config)
        self.encoder.apply(_initialize)
        self.decoder = TempoWiMAEDecoder(self.config)
        self.decoder.apply(_initialize)
        self.encoder_to_decoder = nn.Linear(size["embed_dim"], size["decoder_dim"], bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, size["decoder_dim"]))
        self.register_buffer("pos_embed", build_positional_encoding(
            self.config.positional_encoding, size["decoder_dim"], self.config.token_grid,
            self.config.subarray_rows), persistent=False)
        nn.init.trunc_normal_(self.mask_token, std=0.02, a=-0.02, b=0.02)
        self.apply(_initialize)

    def forward(self, csi, mask, return_features=False):
        """Predict the masked tokens.

        Args:
            csi: ``[B, 2, T, S, A]``.
            mask: boolean ``[B, N]``, ``True`` = masked, with equal counts per sample.
            return_features: also return the encoder output of the visible tokens.

        Returns:
            ``[B, N_masked, token_values]`` (standardised values when the model was pretrained
            with standardised targets), and the visible tokens if requested.
        """
        b = csi.shape[0]
        features = self.encoder(csi, mask)
        visible = self.encoder_to_decoder(features)
        dim = visible.shape[-1]
        encoding = self.pos_embed.to(csi.dtype).expand(b, -1, -1)
        masked = self.mask_token + encoding[mask].reshape(b, -1, dim)
        x = torch.cat([visible + encoding[~mask].reshape(b, -1, dim), masked], dim=1)
        grid = self.encoder.grid_positions.expand(b, -1, -1)
        positions = torch.cat([grid[~mask].reshape(b, -1, 3), grid[mask].reshape(b, -1, 3)], dim=1)
        prediction = self.decoder(x, positions, masked.shape[1])
        return (prediction, features) if return_features else prediction

    @torch.no_grad()
    def embed(self, csi, mask=None, pooling="mean"):
        """Encoder representation of ``csi``.

        ``pooling="mean"`` returns ``[B, D]``; ``pooling="none"`` returns the tokens
        ``[B, N_visible, D]``.
        """
        if pooling not in ("mean", "none"):
            raise ValueError(f"pooling must be 'mean' or 'none'; got '{pooling}'.")
        tokens = self.encoder(csi, mask)
        return tokens.mean(dim=1) if pooling == "mean" else tokens

    @torch.no_grad()
    def reconstruct(self, csi, mask):
        """Fill the masked tokens of ``csi`` and return ``[B, 2, T, S, A]``.

        The decoder predicts standardised tokens. Their scale is restored with the mean and
        standard deviation of the original tokens, so this is a visualisation and diagnostic
        of the pretraining task, not an estimator of unseen CSI.
        """
        tokenizer = self.encoder.patch_embed
        values = tokenizer.split(csi)
        mean = values.mean(dim=-2, keepdim=True)
        std = values.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6
        prediction = self(csi, mask).float()
        count = prediction.shape[1]
        restored = prediction.reshape(len(csi), count, *values.shape[2:])
        shape = (len(csi), count, 1, values.shape[-1])
        restored = restored * std[mask].reshape(shape) + mean[mask].reshape(shape)
        values = values.clone()
        values[mask] = restored.reshape(-1, *values.shape[2:])
        return tokenizer.merge(values.flatten(2))


def count_parameters(module, trainable_only=False):
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


# =============================================================================
# 5. Loading of pretrained weights
# =============================================================================


def load_pretrained(path, **geometry):
    """Load a pretrained TempoWiMAE-v2 model in evaluation mode.

    Args:
        path: pretrained checkpoint.
        geometry: options of :class:`TempoWiMAEConfig` that differ from pretraining, for example
            ``num_snapshots=4`` or ``num_antennas=64, array_shape=(8, 8)``.
    """
    checkpoint = read_checkpoint(path)
    if "model" not in checkpoint or "model_config" not in checkpoint:
        raise ValueError(f"{path} is not a pretrained TempoWiMAE-v2 checkpoint (missing 'model' or 'model_config').")
    model = TempoWiMAE(TempoWiMAEConfig.from_dict(checkpoint["model_config"], **geometry))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()
