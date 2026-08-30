import torch
import torch.nn as nn
from einops import einsum, rearrange

class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
      # call superclass constructor
      super().__init__()
      self.in_features = in_features
      self.out_features = out_features
      self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))

      std = (2.0 / (in_features + out_features)) ** 0.5
      nn.init.trunc_normal_(self.weight, mean =0.0, std=std, a = -3*std, b = 3*std)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
      return einsum(input, self.weight, "... d_in, d_out d_in -> ... d_out")

class Embedding(nn.Module):
  def __init__(
      self,
      num_embeddings: int,
      embedding_dim: int,
      device: torch.device | None = None,
      dtype: torch.dtype | None = None,
  ):
    super().__init__()
    self.num_embeddings = num_embeddings
    self.embedding_dim = embedding_dim
    self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
    nn.init.trunc_normal_(self.weight, mean =0.0, std=1.0, a = -3, b = 3)

  def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
    return self.weight[token_ids]

class RMSNorm(nn.Module):
  def __init__(
      self,
      d_model: int,
      eps: float = 1e-5,
      device: torch.device | None = None,
      dtype: torch.dtype | None = None,
  ):
    super().__init__()
    self.d_model = d_model
    self.eps = eps
    self.weight = nn.Parameter(torch.empty((d_model,), device=device, dtype=dtype))
    nn.init.ones_(self.weight)

  def forward(self, input: torch.Tensor) -> torch.Tensor:
    norm_factor = (input.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
    return input / norm_factor * self.weight

def silu(x: torch.Tensor) -> torch.Tensor:
    """Computes SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))"""
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
  def __init__(
      self,
      d_model: int,
      d_ff: int,
      device: torch.device | None = None,
      dtype: torch.dtype | None = None,
  ):
    super().__init__()
    self.d_model = d_model
    self.d_ff = d_ff
    self.w1 = Linear(d_model, self.d_ff, device=device, dtype=dtype)
    self.w2 = Linear(self.d_ff, d_model, device=device, dtype=dtype)
    self.w3 = Linear(d_model, self.d_ff, device=device, dtype=dtype)

  def forward(self, input: torch.Tensor) -> torch.Tensor:
    x1 = self.w1(input)
    return self.w2(silu(x1) * self.w3(input))

class RotaryPositionalEmbedding(nn.Module):
  def __init__(
      self,
      theta: float,
      d_k: int,
      max_seq_len: int,
      device: torch.device | None = None,
      dtype: torch.dtype | None = None,
  ):
    super().__init__()
    self.d_k = d_k
    self.theta = theta
    self.max_seq_len = max_seq_len
    # 1. Compute theta frequencies: theta_i = theta ^ (-2(i-1)/d_k) for i in [1, d_k // 2]
    # Exponents: [0, 2, 4, ..., d_k - 2]
    freq_indices = torch.arange(0, d_k, 2, dtype=torch.float32, device=device)
    freqs = 1.0 / (theta ** (freq_indices / d_k))  # Shape: (d_k // 2,)

    # 2. Precompute angles for positions [0, ..., max_seq_len - 1]
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    # Outer product: angles[pos, i] = pos * freqs[i] -> Shape: (max_seq_len, d_k // 2)
    angles = torch.outer(positions, freqs)

    # 3. Compute and duplicate cos/sin values across pairs to match d_k
    # Shape: (max_seq_len, d_k // 2) -> (max_seq_len, d_k)
    # [cos_0, cos_1, ...] -> [cos_0, cos_0, cos_1, cos_1, ...]
    cos_table = torch.repeat_interleave(torch.cos(angles), repeats=2, dim=-1)
    sin_table = torch.repeat_interleave(torch.sin(angles), repeats=2, dim=-1)

    # Register tables as non-learnable persistent buffers
    self.register_buffer("cos_table", cos_table, persistent=False)
    self.register_buffer("sin_table", sin_table, persistent=False)

  def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
    """
    Args:
        x: Input tensor of shape (..., seq_len, d_k)
        token_positions: Position indices tensor of shape (..., seq_len)
    Returns:
        Rotated tensor of same shape (..., seq_len, d_k)
    """
    # 1. Look up cos and sin tables according to token_positions
    # Shape: (..., seq_len, d_k)
    cos = self.cos_table[token_positions]
    sin = self.sin_table[token_positions]

    # 2. Form rotated vector [-x_1, x_0, -x_3, x_2, ...] for 2D pairwise rotations
    # Rearrange x to separate adjacent pairs: (..., seq_len, d_k // 2, 2)
    x_paired = rearrange(x, "... (d pairs) -> ... d pairs", pairs=2)
    x0 = x_paired[..., 0]
    x1 = x_paired[..., 1]

    # Stack into [-x1, x0] and flatten back: (..., seq_len, d_k)
    x_rot = rearrange(
        torch.stack([-x1, x0], dim=-1),
        "... d pairs -> ... (d pairs)",
    )

    # 3. Apply rotation formula: R(x) = x * cos + x_rot * sin
    return (x * cos) + (x_rot * sin)

def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Applies the softmax operation along the specified dimension of a tensor,
    using the max-subtraction trick for numerical stability.

    Args:
        x: Input tensor of arbitrary shape.
        dim: The dimension along which softmax will be computed.

    Returns:
        Tensor of the same shape as `x` with normalized probabilities along `dim`.
    """
    # 1. Compute maximum along the target dimension (keepdim=True preserves broadcasting shape)
    # torch.max returns a namedtuple (values, indices)
    max_val = torch.max(x, dim=dim, keepdim=True).values

    # 2. Subtract max for numerical stability (prevents exp from overflowing to inf)
    # The largest entry becomes 0, so exp(0) = 1 (bounded in (0, 1])
    exp_shifted = torch.exp(x - max_val)

    # 3. Sum exponentiated values along the target dimension
    sum_exp = torch.sum(exp_shifted, dim=dim, keepdim=True)

    # 4. Normalize to obtain probabilities that sum to 1.0
    return exp_shifted / sum_exp

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """
    Computes the scaled dot-product attention.

    Args:
        Q: Query tensor of shape (..., seq_len, d_k)
        K: Key tensor of shape (..., seq_len, d_k)
        V: Value tensor of shape (..., seq_len, d_v)
        mask: Optional boolean mask tensor of shape (..., seq_len, seq_len)

    Returns:
        Tensor of shape (..., seq_len, d_v) representing the attention output.
    """
    # 1. Compute raw attention scores by dot product of Q and K^T
    # Shape: (..., seq_len, seq_len)
    scores = einsum(Q, K, "... seq_len_q d_k, ... seq_len_k d_k -> ... seq_len_q seq_len_k")

    # 2. Scale scores by sqrt(d_k) for stability
    d_k = Q.size(-1)
    scaled_scores = scores / (d_k ** 0.5)

    # 3. Apply mask if provided (mask should be broadcastable to scaled_scores)
    if mask is not None:
        scaled_scores = scaled_scores.masked_fill(mask == 0, float('-inf'))

    # 4. Apply softmax to obtain attention weights
    attn_weights = softmax(scaled_scores, dim=-1)

    # 5. Compute the final output as weighted sum of values V
    output = einsum(attn_weights, V, "... seq_len_q seq_len_k, ... seq_len_k d_v -> ... seq_len_q d_v")
    
    return output

class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        assert (d_model % num_heads == 0), "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        # Define linear projections for Q, K, V, and output
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.out_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        
    def forward(self, x: torch.Tensor, rope: nn.Module | None = None) -> torch.Tensor:
        seq_len = x.size(-2)
        # 1. Project input to Q, K, V
        Q = self.q_proj(x)  # Shape: (..., seq_len, d_model)
        K = self.k_proj(x)  # Shape: (..., seq_len, d_model)
        V = self.v_proj(x)  # Shape: (..., seq_len, d_model)
        
        # 2. Split into multiple heads and reshape to (..., num_heads, seq_len, d_k)
        Q = rearrange(Q, "... seq_len (head d_k) -> ... head seq_len d_k", head=self.num_heads)
        K = rearrange(K, "... seq_len (head d_k) -> ... head seq_len d_k", head=self.num_heads)
        V = rearrange(V, "... seq_len (head d_v) -> ... head seq_len d_v", head=self.num_heads)
        
        # 3. Apply rotary positional embeddings if provided
        if rope is not None:
            Q = rope(Q, torch.arange(seq_len, device=x.device))
            K = rope(K, torch.arange(seq_len, device=x.device))
            
        # 4. Create causal mask to prevent attending to future tokens
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device)).bool()
        
        # 5. Scaled Dot-Product Attention: shape (..., h, seq_len, d_v)
        attn_out = scaled_dot_product_attention(Q, K, V, mask=causal_mask)

        # 6. Merge heads back into model dimension: shape (..., seq_len, d_model)
        attn_out = rearrange(attn_out, "... h s d -> ... s (h d)")
        
        #7. Output projection
        output = self.out_proj(attn_out)
        return output