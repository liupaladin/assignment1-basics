import torch
import torch.nn as nn
from einops import einsum, rearrange
import numpy as np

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
    
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None):
        """Args:

            d_model: Dimensionality of the input and output token embeddings.
            num_heads: Number of attention heads in multi-head self-attention.
            d_ff: Hidden dimension size of the SwiGLU feed-forward network.
            theta: Base frequency for Rotary Position Embeddings.
            max_seq_len: Maximum sequence length supported by RoPE cache.
            eps: Epsilon parameter for RMSNorm numerical stability.
            device: Target device for parameters.
            dtype: Target data type for parameters.
        """
        super().__init__()
        self.ln1 = RMSNorm(d_model, eps=eps, device=device, dtype=dtype)
        self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, device=device, dtype=dtype)
        self.rope = RotaryPositionalEmbedding(theta=theta, d_k=d_model // num_heads, max_seq_len=max_seq_len, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, eps=eps, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ln1 = self.ln1(x)
        x_ln1_output = x + self.attn(x_ln1, self.rope)
        x_ln2 = self.ln2(x_ln1_output)
        x_ln2 = x_ln1_output + self.ffn(x_ln2)
        return  x_ln2  # Implementation for the transformer block
    
class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, theta: float, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, theta, context_length, eps=eps, device=device, dtype=dtype)
            for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model, eps=eps, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_embedded = self.embedding(x)
        for layer in self.layers:
            x_embedded = layer(x_embedded)
        x_ln_final = self.ln_final(x_embedded)
        logits = self.output_proj(x_ln_final)
        return logits
    
def transformer_accounting(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
) -> tuple[int, int]:
    """
    Computes the total number of parameters and FLOPs for a TransformerLM model.

    Args:
        vocab_size: Size of the vocabulary.
        context_length: Maximum sequence length.
        d_model: Dimensionality of the model.
        num_layers: Number of Transformer blocks.
        num_heads: Number of attention heads.
        d_ff: Hidden dimension size of the feed-forward network.
    """
    # 1. Embedding layer parameters: vocab_size * d_model
    embedding_params = vocab_size * d_model

    # 2. Transformer block parameters
    # Each block has:
    # - Attention: 4 linear layers (Q, K, V, output) each with d_model * d_model weights
    # - Feed-forward: SwiGLU has 3 linear layers: d_model * d_ff + d_ff * d_model + d_ff * d_model
    # - RMSNorm layers: 2 layers each with d_model parameters
    attention_params = 4 * (d_model * d_model)
    feedforward_params = (d_model * d_ff) + (d_ff * d_model) + (d_ff * d_model)
    rmsnorm_params = 2 * d_model
    transformer_block_params = attention_params + feedforward_params + rmsnorm_params

    total_transformer_params = num_layers * transformer_block_params

    # 3. Final layer normalization and output projection
    final_ln_params = d_model
    output_proj_params = d_model * vocab_size

    total_params = embedding_params + total_transformer_params + final_ln_params + output_proj_params

    # FLOPs calculation (approximate):
    # For each token in the sequence:
    # - Embedding lookup: negligible FLOPs
    # - Each Transformer block:
    #   - Attention: Q*K^T (seq_len^2*d_k), softmax (seq_len^2), V*attn_weights (seq_len^2*d_v)
    #   - Feed-forward: 2 matrix multiplications (seq_len*d_model*d_ff + seq_len*d_ff*d_model)
    # Total FLOPs per block per token: O(seq_len^2*d_k + seq_len*d_model*d_ff)
    
    flops_per_block_per_sequence = (
        3 * context_length * 2 * d_model ** 2 +  # QKV projections
        2 * context_length ** 2 * (d_model) +  # Q*K^T
        2 * context_length ** 2 * (d_model) +  # V*attn_weights
        3 * 2 * context_length * d_model * d_ff +       # SwiGLU matmul
        2 * context_length * d_model ** 2 # Output projection
    )
    lm_head_flops = 2 * context_length * d_model * vocab_size
    print(f"Transformer FLOPs per sequence: {flops_per_block_per_sequence}")
    total_flops_per_token = num_layers * flops_per_block_per_sequence + lm_head_flops
    return total_params, total_flops_per_token

def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Computes the cross-entropy loss between logits and target indices.

    Args:
        logits: Tensor of shape (..., vocab_size) containing unnormalized log probabilities.
        targets: Tensor of shape (...) containing target class indices.
    """
    # 1. 
    # Normalize logits to prevent numerical overflow using the max-subtraction trick
    max_logits = torch.max(logits, dim=-1, keepdim=True).values
    shifted_logits = logits - max_logits
    
    # 2. Cancel out log and exp:
    # -log(softmax(inputs)[y])
    # = -log( exp(o_y - max) / sum_a exp(o_a - max) )
    # = -(o_y - max) + log( sum_a exp(o_a - max) )
    # = -shifted_inputs[y] + log(sum_exp)
    
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=-1))
    
    # 3. Extract the logits corresponding to the target indices
    target_shifted_logit = torch.gather(
        shifted_logits, dim=-1, index=targets.unsqueeze(-1)
    )
    
    # $ Compute per-element loss and return mean loss
    loss = - target_shifted_logit.squeeze(-1) + log_sum_exp
    loss = loss.mean()
    
    return loss      

from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math
class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
            state = self.state[p] # Get state associated with p.
            t = state.get("t", 0) # Get iteration number from the state, or 0.
            grad = p.grad.data # Get the gradient of loss with respect to p.
            p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
            state["t"] = t + 1 # Increment iteration number.
        return loss
    
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)
                if p.grad is None:
                    continue
                t = state.get("t", 0)
                grad = p.grad.data
                m, v = state["m"], state["v"]
                m = betas[0] * m + (1 - betas[0]) * grad
                v = betas[1] * v + (1 - betas[1]) * grad * grad
                lr_t = lr * math.sqrt(1 - betas[1] ** (t + 1)) / (1 - betas[0] ** (t + 1))
                p.data = p.data - lr_t * (m / (torch.sqrt(v) + eps)) - lr * weight_decay * p.data
                state["m"], state["v"] = m, v
                state["t"] = t + 1
            return loss

def learning_rate_schedule(
    t: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """
    Returns the learning rate at a given iteration
    based on a cosine schedule with linear warmup.

    Args:
        t: The current iteration.
        max_learning_rate: The maximum learning rate after warmup.
        min_learning_rate: The minimum learning rate at the end of the cosine cycle.
        warmup_iters: Number of iterations to linearly increase the learning rate.
        cosine_cycle_iters: Total number of iterations for one cosine cycle.
    """
    if t < warmup_iters:
        # Linear warmup
        return max_learning_rate * (t / warmup_iters)
    elif t <= cosine_cycle_iters:
        # Cosine decay
        progress = (t - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return min_learning_rate + (max_learning_rate - min_learning_rate) * cosine_decay
    else:
        # Post annealing phase: return the minimum learning rate
        # t > cosine_cycle_iters
        return min_learning_rate
    
def gradient_clipping(parameters: Iterable[torch.nn.Parameter], M: float) -> None:
    """
    Clips the gradients of the given parameters to have a maximum L2 norm of `M`.
    This is done in-place, modifying the gradients of the parameters directly.

    Args:
        parameters: An iterable of torch.nn.Parameter objects whose gradients will be clipped.
        M: The maximum allowed L2 norm for the gradients.
    """
    # Compute the total norm of all gradients
    total_norm = 0.0
    for p in parameters:
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5

    # If the total norm exceeds M, scale down all gradients
    eps = 1e-6  # Small epsilon to avoid division by zero
    if total_norm >= M:
        clip_coef = M / (total_norm + eps)  # Add epsilon to avoid division by zero
        for p in parameters:
            if p.grad is not None:
                p.grad.data.mul_(clip_coef)

def data_loading(x: np.ndarray, batch_size: int, context_length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generates random input and target tensors for testing.

    Args:
        x: The input data as a numpy array.
        batch_size: Number of sequences in a batch.
        context_length: Length of each sequence.
        device: The device on which to create the tensors.
    Returns:
        A tuple containing:
        - inputs: A tensor of shape (batch_size, context_length, vocab_size) representing random logits.
        - targets: A tensor of shape (batch_size, context_length) representing random target indices.
    """
    max_start_index = len(x) - context_length
    start_index = np.random.randint(0, max_start_index, size=batch_size)
    inputs = np.stack([x[i:i + context_length] for i in start_index])
    targets = np.stack([x[i + 1 :i + context_length + 1] for i in start_index])
    # Convert to PyTorch tensors (int64 / long for token IDs) and move to device
    inputs_tensor = torch.tensor(inputs, dtype=torch.long, device=device)
    targets_tensor = torch.tensor(targets, dtype=torch.long, device=device)
    return inputs_tensor, targets_tensor

def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out: str) -> None:
    """
    Saves the model and optimizer state dictionaries along with the current epoch to a checkpoint file.

    Args:
        model: The PyTorch model to save.
        optimizer: The optimizer whose state will be saved.
        iteration: The current iteration number.
        out: The file path where the checkpoint will be saved.
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(checkpoint, out)
    return out


def load_checkpoint(src: str, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:
    checkpoint = torch.load(src, map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["iteration"]