import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # Linear layers for Query, Key, and Value
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        
        self.out_linear = nn.Linear(d_model, d_model)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.size()
        
        # 1. Linear projection & split into heads
        q = self.q_linear(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_linear(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_linear(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        
        # 2. Scaled Dot-Product Attention
        # Scores: [batch, n_heads, seq_len, seq_len]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # 3. Apply Mask (fill future tokens with -inf so softmax makes them 0)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        weights = F.softmax(scores, dim=-1)
        attention = torch.matmul(weights, v)
        
        # 4. Re-combine heads
        attention = attention.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.out_linear(attention)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        # GPT-2 style: expand 4x then contract
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.gelu = nn.GELU() # Standard activation for modern Transformers

    def forward(self, x):
        return self.linear2(self.dropout(self.gelu(self.linear1(x))))

class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 1. Sublayer 1: Masked Attention + Residual + Norm
        # We use "Pre-Norm" (LayerNorm before attention), which is more stable
        norm_x = self.ln1(x)
        attn_out = self.attention(norm_x, mask)
        x = x + self.dropout(attn_out)
        
        # 2. Sublayer 2: Feed Forward + Residual + Norm
        norm_x = self.ln2(x)
        ff_out = self.feed_forward(norm_x)
        x = x + self.dropout(ff_out)
        
        return x

if __name__ == "__main__":
    # Parameters
    seq_len = 5 # "unstopable" tokens
    d_model = 16
    
    # Create a dummy embedding (from your previous step)
    x = torch.randn(1, seq_len, d_model)
    
    # Create Causal Mask (Lower Triangular Matrix)
    mask = torch.tril(torch.ones((seq_len, seq_len))).expand(1, 1, seq_len, seq_len)
    
    # Initialize the block
    block = DecoderBlock(d_model=d_model, n_heads=2, d_ff=64)
    
    output = block(x, mask)
    print(f"Input Shape: {x.shape}")
    print(f"Output Shape: {output.shape}")
    print("\nCausal Mask (Ensures model doesn't look ahead):")
    print(mask[0][0])