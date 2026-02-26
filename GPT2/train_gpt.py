import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from pathlib import Path
from gpt_model import GPT, GPTConfig,DataLoader
from gpt_dataloader import DATASET_ROOT, read_wiki_file,get_all_files,folders
from tqdm import tqdm


num_return_sequences = 1
max_length = 50
# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"
print(f"Using device: {device}")


# files = get_all_files()

# print(folders[0])

# import tiktoken
# enc = tiktoken.get_encoding("gpt2")
# with open("wiki_clean.txt", "r", encoding="utf-8", errors="ignore") as f:
#     text = f.read()
    
# # text = text[:1000]
# tokens = enc.encode(text)
# print(f"Encoded {len(tokens)} tokens from the input text.")
# tokens = torch.tensor(tokens, dtype=torch.long, device=device)
# B,T = 4,32
# buf = torch.tensor(tokens[:B*T+1], dtype=torch.long, device=device)
# x = buf[:-1].view(B,T)
# y = buf[1:].view(B,T)

# train_data = DataLoader(B=64, T=1024)
# x,y = train_data()

# x = x.to(device)
# y = y.to(device)
# print(f"Sample batch shapes - x: {x.shape}, y: {y.shape}")

    
# config = GPTConfig(n_layer=48, n_head=12, n_embd=768, vocab_size=50257, block_size=1024)
# model = GPT(config=config)
# print("Model loaded successfully!")

# model.eval()

# model.to(device)

# try:
    
#     if os.path.exists("gpt2_48.pth"):
#         print("Loading model from gpt2_48.pth...")
#         model.load_state_dict(torch.load("gpt2_48.pth", map_location=device))
#         print("Model loaded successfully!")
#     else:
#         print("No pretrained model found. Starting training from scratch.")
# except Exception as e:
#     print(f"Error loading model weights: {e}")
# logit ,loss = model(x, targets=y)
# print(f"logit.shape: {logit.shape} , loss: {loss.item()}")


epochs = 50
# optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# for i in range(epochs):
#     model.train()
#     logit ,loss = model(x, targets=y)
#     print(f"Epoch {i+1}/{epochs} - Loss: {loss.item():.4f}")
#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()
    
#     print(f"Epoch {i+1}/{epochs} - Loss: {loss.item():.4f}")

# torch.save(model.state_dict(), "gpt2_48.pth")






# print(model.state_dict().keys())


def eval_pretrained_model(model, enc, prompt="What is the capital of France?", max_length=50):
    model.eval()
    tokens = enc.encode(prompt)
    tokens = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        for _ in range(max_length):
            logits, _ = model(tokens)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            topk_probs, topk_indices = torch.topk(probs, k=50, dim=-1)
            ix = torch.multinomial(topk_probs, num_samples=1)
            next_token = topk_indices.gather(-1, ix)
            tokens = torch.cat((tokens, next_token), dim=1)

    generated_text = enc.decode(tokens[0].tolist())
    print(f"Generated text: {generated_text}")

def model_test():
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode("what is the capital of france?")
    tokens = torch.tensor(tokens, dtype=torch.long, device=device)
    tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
    x = tokens.to(device)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    while x.size(1) < max_length:
        with torch.no_grad():
            logits , loss = model(x)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            
            topk_probs, topk_indices = torch.topk(probs, k=50, dim=-1)
            ix = torch.multinomial(topk_probs, num_samples=1)
            xcol = topk_indices.gather(-1, ix)
            x = torch.cat((x, xcol), dim=1)
            
            
    for i in range(num_return_sequences):
        print(enc.decode(x[i].tolist()))

def safe_save(model, path="gpt2_48.pth"):
    tmp_path = path + ".tmp"
    torch.save(model.state_dict(), tmp_path)
    os.replace(tmp_path, path)  # atomic on Windows/Linux


TOTAL_EPOCHS = 10    # full passes over entire wiki_data
STEPS_PER_FILE = 1  # how many optimizer steps per file per epoch

def train_one_step(x, y, optimizer, model):
    model.train()
    logits, loss = model(x, targets=y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    return loss.item()



def model_train():
    for epoch in range(1, TOTAL_EPOCHS + 1):
        running_loss = 0.0
        step_count = 0
        folder_bar = tqdm(folders, desc=f"📁 Epoch {epoch} - Folders", dynamic_ncols=True)

        for folder in folder_bar:
            files = sorted([p for p in Path(DATASET_ROOT, folder).iterdir() if p.is_file()])

            for file_path in files:
                data = read_wiki_file(file_path)

                text = " ".join(
                    article["text"] for article in data
                    if isinstance(article, dict) and article.get("text")
                )
                if len(text) < 500:
                    continue

                train_data = DataLoader(B=4, T=1024, text=text)
                x, y = train_data()
                x, y = x.to(device), y.to(device)

                loss_val = train_one_step(x, y, optimizer, model)
                running_loss += loss_val
                step_count += 1
                avg_loss = running_loss / step_count

                folder_bar.set_postfix_str(f"loss={loss_val:.4f} avg={avg_loss:.4f}")
                
    safe_save(model)  # Save after each epoch
    print("Training complete and model saved!")


if __name__ == "__main__":
    # model_train()
    # model_test()
    model = GPT.from_pretrained('gpt2-xl')
    model.to(device)
    eval_pretrained_model(model, enc=tiktoken.get_encoding("gpt2"), prompt="What is the capital of France?", max_length=50)

    