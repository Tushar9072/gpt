import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import trange, tqdm

from Embadding import PositionalEncoding, build_vocab
from MHA import DecoderBlock
from Tokenizer import load_merges, tokenize, detokenize


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.embedding = PositionalEncoding(vocab_size, d_model, max_len)

        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, targets=None):
        B, T = input_ids.shape
        mask = torch.tril(torch.ones((T, T), device=input_ids.device)).view(1, 1, T, T)

        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)
    return x, y


# ---------------- Hyperparameters ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 32
block_size = 64
max_iters = 5000
learning_rate = 3e-4
n_layers = 4
n_heads = 4
d_model = 128
d_ff = 512


if __name__ == "__main__":
    print("🔹 Loading tokenizer merges...")
    merges = load_merges()
    vocab = build_vocab(merges)

    print("🔹 Loading text...")
    with open("wiki_clean.txt", "r", encoding="utf-8") as f:
        text = f.read(50_000_000)  # Load first 50M chars for faster training

    print("🔹 Tokenizing corpus...")
    all_tokens = []
    for i in tqdm(range(0, len(text), 1_000_000), desc="Tokenizing"):
        chunk = text[i:i + 1_000_000]
        all_tokens.extend(tokenize(chunk, merges))

    data = torch.tensor([vocab.get(t, vocab["<PAD>"]) for t in all_tokens], dtype=torch.long)

    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    print("🔹 Initializing model...")
    model = GPT(len(vocab), d_model, n_heads, n_layers, d_ff, block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"🚀 Starting training on {device}...")
    pbar = trange(max_iters, desc="Training GPT")
    for it in pbar:
        xb, yb = get_batch(train_data, block_size, batch_size, device)
        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if it % 50 == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    print("💾 Saving checkpoint...")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "vocab": vocab,
        "merges": merges,
        "config": {
            "vocab_size": len(vocab),
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "block_size": block_size,
        }
    }
    torch.save(checkpoint, "gpt_checkpoint.pt")
    print("✅ Model saved to gpt_checkpoint.pt")

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)

    print("\n🧠 Generating text...")
    out_ids = model.generate(context, max_new_tokens=100, temperature=0.9, top_k=40)

    inverse_vocab = {v: k for k, v in vocab.items()}
    tokens = [inverse_vocab.get(i, "") for i in out_ids[0].tolist()]
    print("\n--- Generated Result ---")
    print(detokenize(tokens))
    print("------------------------")
