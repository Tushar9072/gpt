import torch
import torch.nn as nn
import math


def build_vocab(merges):
    # 1. Start with the base byte-level characters
    # This matches your BYTE_ENCODER logic
    bs = list(range(33, 127)) + list(range(161, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    
    # Initial vocab from bytes
    vocab = {chr(c): i for i, c in enumerate(cs)}
    
    # 2. Add the merged tokens
    for pair in merges:
        new_token = "".join(pair)
        if new_token not in vocab:
            vocab[new_token] = len(vocab)
            
    # 3. Add Special Tokens
    if "<PAD>" not in vocab:
        vocab["<PAD>"] = len(vocab)
        
    return vocab

class PositionalEncoding(nn.Module):
    def __init__(self,vocab_size,d_model,max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size,d_model)
        
        pe = torch.zeros(max_len,d_model)
        position = torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))


    def forward(self, input_ids):
        # input_ids: [batch_size, seq_len]
        
        # Get embeddings: [batch_size, seq_len, d_model]
        x = self.token_embedding(input_ids) 
        
        # Scale embeddings by sqrt(d_model) as per the original Paper
        x = x * math.sqrt(self.d_model)
        
        # Add Positional Encoding
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        
        return x


vocab_size = 50000 
d_model = 512 


embedding_layer = PositionalEncoding(vocab_size, d_model)

from Tokenizer import load_merges, tokenize 

if __name__ == "__main__":
    try:
        merges = load_merges()
    except FileNotFoundError:
        print("No merges found! Run training first.")
        merges = [('u', 'n'), ('s', 't'), ('o', 'p')] 

    print(merges[:10])

    vocab = build_vocab(merges)
    print(f"Vocab Size: {len(vocab)}")

    sample_text = "unstopable"
    tokens = tokenize(sample_text, merges)
    print(f"Tokens: {tokens}")
    token_ids = [vocab.get(t, vocab["<PAD>"]) for t in tokens]
    
    input_tensor = torch.tensor([token_ids])
    print(f"Token IDs: {token_ids}")

    d_model = 16  
    model = PositionalEncoding(vocab_size=len(vocab), d_model=d_model)

    # 5. Run the Forward Pass
    with torch.no_grad():
        output_vectors = model(input_tensor)

    print("\nOutput Vector Shape (Batch, Seq_Len, D_Model):")
    print(output_vectors.shape)
    
    print("\nFirst Token's Combined Embedding Vector:")
    print(output_vectors[0][0])

