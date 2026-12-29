\
import re
import time
import hashlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset


TOKEN_RE = re.compile(r"[a-z0-9']+")


def stable_hash(feature, num_buckets):
    h = int(hashlib.blake2b(feature.encode("utf-8"), digest_size=8).hexdigest(), 16)
    return h % num_buckets


def text_to_ids(text, ngram, num_buckets):
    words = TOKEN_RE.findall(text.lower())

    if not words:
        return [0]

    ids = [stable_hash(w, num_buckets) for w in words]

    for n in range(2, ngram + 1):
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i+n])
            ids.append(stable_hash(phrase, num_buckets))

    return ids


def precompute(split, ngram, num_buckets):
    data = []
    for x in split:
        ids = text_to_ids(x["text"], ngram, num_buckets)
        data.append((ids, x["label"]))
    return data


class FastText(nn.Module):
    def __init__(self, num_buckets, embed_dim, num_classes):
        super().__init__()
        self.embedding = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean")
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, flat_ids, offsets):
        x = self.embedding(flat_ids, offsets)
        return self.fc(x)


def collate_precomputed(batch):
    all_ids = []
    offsets = []
    labels = []
    offset = 0

    for ids, label in batch:
        all_ids.extend(ids)
        offsets.append(offset)
        labels.append(label)
        offset += len(ids)

    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long)
    )


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0

    for flat_ids, offsets, labels in loader:
        output = model(flat_ids, offsets)
        preds = output.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return 100.0 * correct / total


def run_experiment(train_data, test_data, embed_dim, ngram, num_buckets,
                   num_classes=4, epochs=5, batch_size=64, lr=5.0):

    train_loader = DataLoader(
        train_data, batch_size=batch_size,
        shuffle=True, collate_fn=collate_precomputed
    )

    test_loader = DataLoader(
        test_data, batch_size=batch_size,
        shuffle=False, collate_fn=collate_precomputed
    )

    model = FastText(num_buckets, embed_dim, num_classes)
    nn.init.uniform_(model.embedding.weight, -0.1, 0.1)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.0,
        total_iters=epochs * len(train_loader)
    )

    print(f"\nRunning h={embed_dim}, ngram={ngram}, buckets={num_buckets:,}")

    start = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        total_loss = 0

        for flat_ids, offsets, labels in train_loader:
            optimizer.zero_grad()

            output = model(flat_ids, offsets)
            loss = criterion(output, labels)

            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        test_acc = evaluate(model, test_loader)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"Test accuracy: {test_acc:.2f}% | "
            f"Time: {time.time() - epoch_start:.1f}s"
        )

    total_time = time.time() - start

    return {
        "embed_dim": embed_dim,
        "ngram": ngram,
        "test_acc": test_acc,
        "total_time": total_time
    }


def main():
    NUM_BUCKETS = 2_000_000
    EPOCHS = 5
    BATCH_SIZE = 64
    LR = 5.0

    print("Loading AG News dataset...")
    ds = load_dataset("fancyzhx/ag_news")

    print("Precomputing unigram features...")
    train_ng1 = precompute(ds["train"], 1, NUM_BUCKETS)
    test_ng1 = precompute(ds["test"], 1, NUM_BUCKETS)

    print("Precomputing unigram + bigram features...")
    train_ng2 = precompute(ds["train"], 2, NUM_BUCKETS)
    test_ng2 = precompute(ds["test"], 2, NUM_BUCKETS)

    # N-gram comparison
    r_ng1_h10 = run_experiment(
        train_ng1, test_ng1, 10, 1, NUM_BUCKETS,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR
    )

    r_ng2_h10 = run_experiment(
        train_ng2, test_ng2, 10, 2, NUM_BUCKETS,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR
    )

    # Embedding dimension comparison
    r_ng2_h2 = run_experiment(
        train_ng2, test_ng2, 2, 2, NUM_BUCKETS,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR
    )

    r_ng2_h50 = run_experiment(
        train_ng2, test_ng2, 50, 2, NUM_BUCKETS,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR
    )

    
    print("N-GRAM COMPARISON (h=10)")
    print(f"{'Model':<30} | {'Test accuracy':>14} | {'Paper result':>12} | {'Time':>8}")
    print("-" * 65)

    print(
        f"{'Unigram':<30} | {r_ng1_h10['test_acc']:>13.2f}% | "
        f"{'91.50%':>12} | {r_ng1_h10['total_time']:>7.1f}s"
    )

    print(
        f"{'Unigram + bigram':<30} | {r_ng2_h10['test_acc']:>13.2f}% | "
        f"{'92.50%':>12} | {r_ng2_h10['total_time']:>7.1f}s"
    )

    print("\n" + "=" * 65)
    print("EMBEDDING DIMENSION COMPARISON (ngram=2)")
    print("=" * 65)
    print(f"{'Dimension':<18} | {'Test accuracy':>14} | {'Total time':>12} | {'Per epoch':>10}")
    print("-" * 65)

    for r in [r_ng2_h2, r_ng2_h10, r_ng2_h50]:
        print(
            f"{'h = ' + str(r['embed_dim']):<18} | "
            f"{r['test_acc']:>13.2f}% | "
            f"{r['total_time']:>11.1f}s | "
            f"{r['total_time'] / EPOCHS:>9.1f}s"
        )


if __name__ == "__main__":
    main()
