import re
import time
import hashlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset


TOKEN_RE = re.compile(r"[a-z0-9']+")


def stable_hash(feature: str, num_buckets: int) -> int:
    h = int(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).hexdigest(), 16)
    return h % num_buckets


def text_to_ids(text: str, ngram: int, num_buckets: int) -> list[int]:
    words = TOKEN_RE.findall(text.lower())
    if not words:
        return [0]
    ids = [stable_hash(w, num_buckets) for w in words]
    for n in range(2, ngram + 1):
        for i in range(len(words) - n + 1):
            ids.append(stable_hash(" ".join(words[i : i + n]), num_buckets))
    return ids


def precompute(split, ngram: int, num_buckets: int):
    return [(text_to_ids(x["text"], ngram, num_buckets), x["label"]) for x in split]


class FastText(nn.Module):
    def __init__(self, num_buckets: int, embed_dim: int, num_classes: int):
        super().__init__()
        self.embedding = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean")
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, flat_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.fc(self.embedding(flat_ids, offsets))


def collate_precomputed(batch):
    labels, all_ids, offsets = [], [], []
    offset = 0
    for ids, label in batch:
        labels.append(label)
        all_ids.extend(ids)
        offsets.append(offset)
        offset += len(ids)
    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


@torch.no_grad()
def evaluate(model, loader) -> float:
    model.eval()
    correct, total = 0, 0
    for flat_ids, offsets, labels in loader:
        preds = model(flat_ids, offsets).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def run_experiment(train_data, test_data, embed_dim: int, ngram: int, num_buckets: int,
                   num_classes: int = 4, epochs: int = 5, batch_size: int = 64, lr: float = 5.0):
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_precomputed)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, collate_fn=collate_precomputed)

    model = FastText(num_buckets=num_buckets, embed_dim=embed_dim, num_classes=num_classes)
    nn.init.uniform_(model.embedding.weight, -0.1, 0.1)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.0, total_iters=epochs * len(train_loader)
    )

    print(f"\n--- Running: h={embed_dim}, ngram={ngram}, buckets={num_buckets:,}, lr={lr} ---")
    t_start = time.time()
    acc = 0.0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for flat_ids, offsets, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(flat_ids, offsets), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        acc = evaluate(model, test_loader)
        print(f"Epoch {epoch}/{epochs} | loss={total_loss/len(train_loader):.4f} | test_acc={acc:.2f}% | time={time.time()-t0:.1f}s")

    total_time = time.time() - t_start
    return {"embed_dim": embed_dim, "ngram": ngram, "test_acc": acc, "total_time": total_time}


def main():
    NUM_BUCKETS = 2_000_000
    EPOCHS = 5
    BATCH_SIZE = 64
    LR = 5.0

    print("Loading AG News...")
    ds = load_dataset("fancyzhx/ag_news")

    print("Hashing dataset for ngram=1 (one-time)...")
    train_ng1 = precompute(ds["train"], 1, NUM_BUCKETS)
    test_ng1 = precompute(ds["test"], 1, NUM_BUCKETS)

    print("Hashing dataset for ngram=2 (one-time)...")
    train_ng2 = precompute(ds["train"], 2, NUM_BUCKETS)
    test_ng2 = precompute(ds["test"], 2, NUM_BUCKETS)

    # Run all 4 unique configurations
    r_ng1_h10 = run_experiment(train_ng1, test_ng1, embed_dim=10, ngram=1, num_buckets=NUM_BUCKETS, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)
    r_ng2_h10 = run_experiment(train_ng2, test_ng2, embed_dim=10, ngram=2, num_buckets=NUM_BUCKETS, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)
    r_ng2_h2  = run_experiment(train_ng2, test_ng2, embed_dim=2,  ngram=2, num_buckets=NUM_BUCKETS, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)
    r_ng2_h50 = run_experiment(train_ng2, test_ng2, embed_dim=50, ngram=2, num_buckets=NUM_BUCKETS, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)

    
    print("\n" + "=" * 76)
    print("TABLE 1: N-gram Ablation on AG News (h=10, buckets=2M)")
    print("=" * 76)
    print(f"{'Model':<32} | {'Test Acc':>10} | {'Paper (Table 1)':>15} | {'Total Time':>10}")
    print("-" * 76)
    print(f"{'fastText (unigram, ngram=1)':<32} | {r_ng1_h10['test_acc']:>9.2f}% | {'91.50%':>15} | {r_ng1_h10['total_time']:>9.1f}s")
    print(f"{'fastText (bigram,  ngram=2)':<32} | {r_ng2_h10['test_acc']:>9.2f}% | {'92.50%':>15} | {r_ng2_h10['total_time']:>9.1f}s")


    print("\n" + "=" * 64)
    print("TABLE 2: Hidden Dimension (h) Ablation on AG News (ngram=2, buckets=2M)")
    print("=" * 64)
    print(f"{'Hidden Dim (h)':<18} | {'Test Acc':>10} | {'Total Time':>12} | {'Avg Time/Epoch':>15}")
    print("-" * 64)
    for r in [r_ng2_h2, r_ng2_h10, r_ng2_h50]:
        label = f"h = {r['embed_dim']}"
        print(f"{label:<18} | {r['test_acc']:>9.2f}% | {r['total_time']:>11.1f}s | {r['total_time']/EPOCHS:>14.1f}s")


if __name__ == "__main__":
    main()
