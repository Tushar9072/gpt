from datasets import load_dataset

ds = load_dataset("wikimedia/wikipedia", "20231101.en", streaming=True)

out_path = "wiki_clean.txt"
count = 0

with open(out_path, "w", encoding="utf-8") as f:
    for item in ds["train"]:
        text = item["text"].replace("\n", " ").strip()
        if len(text) > 200:
            f.write(text + "\n")
            count += 1
        if count >= 100000:   # ~100k articles is plenty to start
            break

print(f"✅ Saved {count} articles to {out_path}")
