from collections import defaultdict , Counter
import re
from tqdm import trange



def bytes_to_unicode():
    """
    Maps bytes (0–255) to unicode characters.
    Ensures all bytes are printable and reversible.
    """
    bs = list(range(33, 127)) + list(range(161, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))

BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}



def prepare_corpus(text):
    """
    GPT does BPE on the FULL byte stream (not per word).
    Corpus = list containing ONE token sequence.
    """
    byte_sequence = text.encode("utf-8")
    symbols = [BYTE_ENCODER[b] for b in byte_sequence]
    return [symbols]


def get_pair_freq(corpus):
    pairs = defaultdict(int)
    for seq in corpus:
        for i in range(len(seq) - 1):
            pairs[(seq[i], seq[i + 1])] += 1
    return pairs



def merge_pair(pair, corpus):
    merged = []
    a, b = pair
    ab = a + b

    for seq in corpus:
        new_seq = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                new_seq.append(ab)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        merged.append(new_seq)

    return merged

def train_bpe(text, num_merges=1000, min_freq=2):
    corpus = prepare_corpus(text)[0]  # single sequence
    merges = []

    # Build initial pair frequencies
    pair_freq = Counter()
    pair_positions = defaultdict(set)

    for i in range(len(corpus) - 1):
        pair = (corpus[i], corpus[i+1])
        pair_freq[pair] += 1
        pair_positions[pair].add(i)

    for step in trange(num_merges, desc="Training BPE (fast)"):
        if not pair_freq:
            print("⚠️ No more pairs.")
            break

        (a, b), freq = pair_freq.most_common(1)[0]

        if freq < min_freq:
            print(f"⚠️ Early stop at step {step+1}, freq={freq}")
            break

        merges.append((a, b))
        ab = a + b

        positions = sorted(pair_positions[(a, b)])
        new_positions = set()

        for pos in positions:
            if pos >= len(corpus) - 1:
                continue
            if corpus[pos] == a and corpus[pos+1] == b:
                # Remove old pairs around
                if pos - 1 >= 0:
                    prev = (corpus[pos-1], corpus[pos])
                    pair_freq[prev] -= 1
                    pair_positions[prev].discard(pos-1)

                if pos + 2 < len(corpus):
                    nxt = (corpus[pos+1], corpus[pos+2])
                    pair_freq[nxt] -= 1
                    pair_positions[nxt].discard(pos+1)

                # Merge
                corpus[pos:pos+2] = [ab]

                # Add new neighboring pairs
                if pos - 1 >= 0:
                    prev_new = (corpus[pos-1], ab)
                    pair_freq[prev_new] += 1
                    pair_positions[prev_new].add(pos-1)

                if pos + 1 < len(corpus):
                    next_new = (ab, corpus[pos+1])
                    pair_freq[next_new] += 1
                    pair_positions[next_new].add(pos)

                new_positions.add(pos)

        # Clean up old pair
        del pair_freq[(a, b)]
        del pair_positions[(a, b)]

        pair_positions[ab] = new_positions

    return merges


def tokenize(text, merges):
    tokens = [BYTE_ENCODER[b] for b in text.encode("utf-8")]

    for pair in merges:
        i = 0
        a, b = pair
        ab = a + b

        while i < len(tokens) - 1:
            if tokens[i] == a and tokens[i + 1] == b:
                tokens[i:i + 2] = [ab]
            else:
                i += 1

    return tokens


def detokenize(tokens):
    byte_values = []
    for token in tokens:
        for ch in token:
            byte_values.append(BYTE_DECODER[ch])
    return bytes(byte_values).decode("utf-8", errors="replace")

import json

def save_merges(merges, path="GPT_token.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(merges, f, ensure_ascii=False)


def load_merges(path="GPT_token.json"):
    with open(path, "r", encoding="utf-8") as f:
        return [tuple(pair) for pair in json.load(f)]




# if __name__ == "__main__":
#     with open("bpe_corpus_basic.txt", "r", encoding="utf-8") as f:
#         text = f.read()

#     print("Training BPE...")
#     merges = train_bpe(text, num_merges=10000, min_freq=5)

#     tokens = tokenize("unstopable", merges)
#     recovered = detokenize(tokens)

#     print("\nOriginal:", "unstopable")
#     print("Tokens:", tokens)
#     print("Recovered:", recovered)


# if __name__ == "__main__":
#     with open("wiki_clean.txt", "r", encoding="utf-8") as f:
#         text = f.read(50_000_000)

#     print("Training BPE...")
#     merges = train_bpe(text, num_merges=100000, min_freq=5)

#     save_merges(merges)


if __name__ == "__main__":
    merges = load_merges()

    tokens = tokenize("missunderstanding", merges)
    recovered = detokenize(tokens)

    print("Tokens:", tokens)
    print("Recovered:", recovered)

