"""Train SmallFileNet, LargeFileNet, Char N-Gram Logistic Regression, and an Ensemble.

Reads:
    data/train.csv  (synthetic training set)
    data/val.csv    (synthetic validation set, group-disjoint from train)
    data/real.csv   (real Downloads filenames, used ONLY for final evaluation)

Saves:
    data/checkpoints/small_filenet.pt
    data/checkpoints/large_filenet.pt
    data/checkpoints/ngram_logreg.pt
    data/checkpoints/ensemble.pt
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import zlib
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from slm.nn import LargeFileNet, SmallFileNet

# Exact 14-class order matching slm/nn.py (classes=14) with Acads/ replacing Papers/.
LABELS = [
    "Acads/",
    "Books/",
    "Notes/",
    "Reports/",
    "Invoices/",
    "Resumes/",
    "Certificates/",
    "Datasets/",
    "Code/",
    "Installers/",
    "Movies/",
    "Songs/",
    "Screenshots/",
    "Misc/",
]
LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(LABELS)}
MISC_IDX = LABEL_TO_IDX["Misc/"]

# slm/nn.py fixes vocab=50 and sequence length=64.
# Index 0 MUST be <PAD> because nn.Embedding(..., padding_idx=0) keeps row 0 at zero,
# and LargeFileNet builds its mean-pooling mask with `mask = (ids != 0)`.
# Index 1 is <UNK> for any unseen symbol/non-ASCII character.
# Indices 2..49 give us 48 character slots: 26 letters + 10 digits + 12 common filename symbols.
PAD_ID = 0
UNK_ID = 1
ALLOWED_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789._- ()#+&,/@"
assert len(ALLOWED_CHARS) == 48, f"Expected 48 chars to fit vocab=50, got {len(ALLOWED_CHARS)}"
CHAR_TO_ID = {ch: i + 2 for i, ch in enumerate(ALLOWED_CHARS)}

MAX_LEN = 64
NGRAM_DIM = 8192  # Hashed char n-gram feature space (no external sklearn/numpy needed).


def encode_filename(name: str, max_len: int = MAX_LEN) -> list[int]:
    """Convert a filename string into a fixed-length list of 64 character IDs.

    Why head+tail truncation instead of simple [:64]?
    File extensions (e.g. '.pdf', '.exe', '.mp4') and trailing tags ('1080p', 'v2')
    carry strong signal. Keeping the first 48 chars + last 16 chars preserves both
    the title and the extension whenever len(name) > 64.
    """
    s = name.strip().lower()
    if len(s) > max_len:
        s = s[:48] + s[-16:]
    ids = [CHAR_TO_ID.get(ch, UNK_ID) for ch in s]
    if len(ids) < max_len:
        ids.extend([PAD_ID] * (max_len - len(ids)))
    return ids


def augment_filename(name: str, rng: random.Random) -> str:
    """Apply light character-level noise to the stem while keeping the extension intact.

    Randomly dropping 1 stem character or swapping separators forces the CNN
    to rely on robust subwords and extensions instead of memorizing template strings.
    """
    if "." in name and not name.startswith("."):
        stem, ext = name.rsplit(".", 1)
        ext_part = "." + ext
    else:
        stem, ext_part = name, ""

    if len(stem) > 6 and rng.random() < 0.35:
        old_sep = rng.choice(["_", "-", " "])
        new_sep = rng.choice(["_", "-", " ", ""])
        stem = stem.replace(old_sep, new_sep)

    if len(stem) > 8 and rng.random() < 0.25:
        idx = rng.randrange(len(stem))
        stem = stem[:idx] + stem[idx + 1 :]

    return stem + ext_part


class AugmentedFilenameDataset(Dataset):
    """On-the-fly augmented dataset for training so each epoch sees slight stem variations."""

    def __init__(self, filenames: list[str], targets: torch.Tensor, seed: int = 42):
        self.filenames = filenames
        self.targets = targets
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.filenames[idx]
        if self.rng.random() < 0.40:
            name = augment_filename(name, self.rng)
        ids = torch.tensor(encode_filename(name), dtype=torch.long)
        return ids, self.targets[idx]


def extract_char_ngrams(name: str) -> Counter[int]:
    """Hash character 3-, 4-, and 5-grams into NGRAM_DIM buckets.

    Why add '^' and '$' boundary markers?
    Markers let the linear model distinguish start-of-name prefixes ('img_', 'scan')
    and end-of-name extensions ('.pdf$', '.exe$', '.csv$') from middle substrings.
    """
    s = "^" + name.strip().lower() + "$"
    counts: Counter[int] = Counter()
    for n in (3, 4, 5):
        if len(s) < n:
            continue
        for i in range(len(s) - n + 1):
            gram = s[i : i + n].encode("utf-8")
            bucket = zlib.crc32(gram) % NGRAM_DIM
            counts[bucket] += 1
    return counts


def fit_idf(filenames: list[str]) -> torch.Tensor:
    """Compute smoothed IDF weights over hashed char n-grams on the training split."""
    df = torch.zeros(NGRAM_DIM, dtype=torch.float32)
    for name in filenames:
        for bucket in extract_char_ngrams(name).keys():
            df[bucket] += 1.0
    n_docs = float(len(filenames))
    return torch.log((1.0 + n_docs) / (1.0 + df)) + 1.0


def vectorize_tfidf(filenames: list[str], idf: torch.Tensor) -> torch.Tensor:
    """Convert filenames into L2-normalized sublinear TF-IDF tensors of shape (N, NGRAM_DIM)."""
    mat = torch.zeros((len(filenames), NGRAM_DIM), dtype=torch.float32)
    for row_idx, name in enumerate(filenames):
        counts = extract_char_ngrams(name)
        for bucket, cnt in counts.items():
            mat[row_idx, bucket] = 1.0 + math.log(cnt)
    mat *= idf.unsqueeze(0)
    norms = mat.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return mat / norms


def load_csv_dataset(path: Path, filter_needs_review: bool = False) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Load a dataset CSV into (ids_tensor, labels_tensor, raw_filenames)."""
    encoded: list[list[int]] = []
    targets: list[int] = []
    filenames: list[str] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if filter_needs_review and row.get("needs_review", "").lower() == "true":
                continue
            lbl = row["label"]
            if lbl not in LABEL_TO_IDX:
                continue
            encoded.append(encode_filename(row["filename"]))
            targets.append(LABEL_TO_IDX[lbl])
            filenames.append(row["filename"])

    x = torch.tensor(encoded, dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.long)
    return x, y, filenames


def set_seed(seed: int) -> None:
    """Fix RNG seeds so runs are reproducible across CPU and CUDA."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (softmax_probs [N, 14], targets [N]) for a model and DataLoader."""
    model.eval()
    probs_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        probs = torch.softmax(model(x), dim=1).cpu()
        probs_list.append(probs)
        targets_list.append(y)
    return torch.cat(probs_list, dim=0), torch.cat(targets_list, dim=0)


def score_probs(probs: torch.Tensor, targets: torch.Tensor, threshold: float = 0.0) -> tuple[float, list[int], list[int]]:
    """Compute accuracy from class probabilities, routing low-confidence rows to Misc/."""
    max_probs, preds = probs.max(dim=1)
    if threshold > 0.0:
        preds = torch.where(max_probs >= threshold, preds, torch.full_like(preds, MISC_IDX))
    p_list = preds.tolist()
    t_list = targets.tolist()
    acc = sum(p == t for p, t in zip(p_list, t_list)) / max(len(t_list), 1)
    return acc, p_list, t_list


def tune_misc_threshold(probs: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """Sweep confidence thresholds on val.csv to find the best Misc/ fallback cutoff."""
    best_thresh = 0.0
    best_acc = -1.0
    for step in range(0, 86, 5):
        thresh = step / 100.0
        acc, _, _ = score_probs(probs, targets, threshold=thresh)
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh
    return best_thresh, best_acc


def print_per_class_report(preds: list[int], targets: list[int], title: str) -> None:
    """Print per-class accuracy and top confusions for labels present in `targets`."""
    total_per_cls = Counter(targets)
    correct_per_cls = Counter(t for p, t in zip(preds, targets) if p == t)
    print(f"\n  Per-class accuracy ({title}):")
    for idx, lbl in enumerate(LABELS):
        n = total_per_cls[idx]
        if n == 0:
            continue
        c = correct_per_cls[idx]
        print(f"    {lbl:14s} {c:3d}/{n:<3d} ({100.0 * c / n:5.1f}%)")

    confusions = Counter((LABELS[t], LABELS[p]) for p, t in zip(preds, targets) if p != t)
    if confusions:
        print("  Top confusions (true -> pred):")
        for (t_lbl, p_lbl), cnt in confusions.most_common(6):
            print(f"    {t_lbl:14s} -> {p_lbl:14s} ({cnt})")


def compute_class_weights(targets: torch.Tensor) -> torch.Tensor:
    """Inverse-sqrt class weights so smaller classes (Code/, Installers/) aren't drowned out."""
    counts = Counter(targets.tolist())
    weights = [1.0 / math.sqrt(max(counts[i], 1)) for i in range(len(LABELS))]
    mean_w = sum(weights) / len(weights)
    return torch.tensor([w / mean_w for w in weights], dtype=torch.float32)


def train_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float = 1e-4,
) -> tuple[nn.Module, dict[str, torch.Tensor], torch.Tensor]:
    """Generic training loop for both CNNs and the Char N-Gram Logistic Regression model."""
    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training {name} ({param_count:,} params) on {device} ===")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_seen = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            total_seen += x.size(0)

        scheduler.step()
        val_probs, val_targets = predict_probs(model, val_loader, device)
        val_acc, _, _ = score_probs(val_probs, val_targets, threshold=0.0)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            avg_loss = running_loss / max(total_seen, 1)
            print(f"  Epoch {epoch:2d}/{epochs} | train_loss={avg_loss:.4f} | val_acc={val_acc*100:5.2f}%")

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_probs, _ = predict_probs(model, val_loader, device)
    print(f"  Best val_acc (raw argmax)={best_val_acc*100:.2f}%")
    return model, best_state, val_probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNNs + Char N-Gram LogReg + Ensemble on CUDA.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/checkpoints"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, train_names = load_csv_dataset(args.data_dir / "train.csv")
    x_val, y_val, val_names = load_csv_dataset(args.data_dir / "val.csv")
    x_real_all, y_real_all, real_all_names = load_csv_dataset(args.data_dir / "real.csv", filter_needs_review=False)
    x_real_clean, y_real_clean, real_clean_names = load_csv_dataset(args.data_dir / "real.csv", filter_needs_review=True)

    print(f"Loaded train={len(x_train)}, val={len(x_val)}, real_all={len(x_real_all)}, real_clean={len(x_real_clean)}")

    class_weights = compute_class_weights(y_train)
    pin = device.type == "cuda"

    # DataLoaders for character-ID CNNs
    train_ds = AugmentedFilenameDataset(train_names, y_train, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    real_all_loader = DataLoader(TensorDataset(x_real_all, y_real_all), batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    real_clean_loader = DataLoader(TensorDataset(x_real_clean, y_real_clean), batch_size=args.batch_size, shuffle=False, pin_memory=pin)

    # 1. SmallFileNet
    small_model, small_state, small_val_probs = train_model(
        name="SmallFileNet",
        model=SmallFileNet(vocab=50, classes=len(LABELS)),
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        device=device,
        epochs=args.epochs,
        lr=2e-3,
    )
    small_rc_probs, _ = predict_probs(small_model, real_clean_loader, device)
    small_ra_probs, _ = predict_probs(small_model, real_all_loader, device)
    torch.save({"model_name": "SmallFileNet", "state_dict": small_state, "labels": LABELS, "char_to_id": CHAR_TO_ID, "max_len": MAX_LEN}, args.out_dir / "small_filenet.pt")

    # 2. LargeFileNet
    large_model, large_state, large_val_probs = train_model(
        name="LargeFileNet",
        model=LargeFileNet(vocab=50, classes=len(LABELS)),
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        device=device,
        epochs=args.epochs,
        lr=1.5e-3,
    )
    large_rc_probs, _ = predict_probs(large_model, real_clean_loader, device)
    large_ra_probs, _ = predict_probs(large_model, real_all_loader, device)
    torch.save({"model_name": "LargeFileNet", "state_dict": large_state, "labels": LABELS, "char_to_id": CHAR_TO_ID, "max_len": MAX_LEN}, args.out_dir / "large_filenet.pt")

    # 3. Char N-Gram TF-IDF + Logistic Regression (pure PyTorch nn.Linear)
    idf = fit_idf(train_names)
    tfidf_train = vectorize_tfidf(train_names, idf)
    tfidf_val = vectorize_tfidf(val_names, idf)
    tfidf_real_all = vectorize_tfidf(real_all_names, idf)
    tfidf_real_clean = vectorize_tfidf(real_clean_names, idf)

    lr_train_loader = DataLoader(TensorDataset(tfidf_train, y_train), batch_size=args.batch_size, shuffle=True, pin_memory=pin)
    lr_val_loader = DataLoader(TensorDataset(tfidf_val, y_val), batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    lr_ra_loader = DataLoader(TensorDataset(tfidf_real_all, y_real_all), batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    lr_rc_loader = DataLoader(TensorDataset(tfidf_real_clean, y_real_clean), batch_size=args.batch_size, shuffle=False, pin_memory=pin)

    logreg_model, logreg_state, logreg_val_probs = train_model(
        name="CharNGramLogReg",
        model=nn.Linear(NGRAM_DIM, len(LABELS)),
        train_loader=lr_train_loader,
        val_loader=lr_val_loader,
        class_weights=class_weights,
        device=device,
        epochs=25,
        lr=1e-2,
        weight_decay=5e-5,
    )
    logreg_rc_probs, _ = predict_probs(logreg_model, lr_rc_loader, device)
    logreg_ra_probs, _ = predict_probs(logreg_model, lr_ra_loader, device)
    torch.save({"model_name": "CharNGramLogReg", "state_dict": logreg_state, "idf": idf, "ngram_dim": NGRAM_DIM, "labels": LABELS}, args.out_dir / "ngram_logreg.pt")

    # 4. Tune Ensemble blend weight w_cnn on val.csv (keep w_cnn >= 0.5 so LargeFileNet leads)
    best_w = 0.5
    best_ens_val = -1.0
    for step in range(5, 8):  # 0.5, 0.6, 0.7
        w = step / 10.0
        blend = w * large_val_probs + (1.0 - w) * logreg_val_probs
        acc, _, _ = score_probs(blend, y_val, threshold=0.0)
        if acc > best_ens_val:
            best_ens_val = acc
            best_w = w

    ens_val_probs = best_w * large_val_probs + (1.0 - best_w) * logreg_val_probs
    ens_rc_probs = best_w * large_rc_probs + (1.0 - best_w) * logreg_rc_probs
    ens_ra_probs = best_w * large_ra_probs + (1.0 - best_w) * logreg_ra_probs

    torch.save(
        {
            "large_state": large_state,
            "logreg_state": logreg_state,
            "idf": idf,
            "w_cnn": best_w,
            "ngram_dim": NGRAM_DIM,
            "labels": LABELS,
            "char_to_id": CHAR_TO_ID,
            "max_len": MAX_LEN,
        },
        args.out_dir / "ensemble.pt",
    )

    # Summary comparison across all models
    print(f"\n=== Model Comparison (Ensemble w_cnn={best_w:.1f}) ===")
    models_eval = [
        ("SmallFileNet", small_val_probs, small_rc_probs, small_ra_probs),
        ("LargeFileNet", large_val_probs, large_rc_probs, large_ra_probs),
        ("CharNGramLogReg", logreg_val_probs, logreg_rc_probs, logreg_ra_probs),
        ("Ensemble", ens_val_probs, ens_rc_probs, ens_ra_probs),
    ]
    for m_name, vp, rcp, rap in models_eval:
        v_acc, _, _ = score_probs(vp, y_val, threshold=0.0)
        rc0, _, _ = score_probs(rcp, y_real_clean, threshold=0.0)
        ra0, _, _ = score_probs(rap, y_real_all, threshold=0.0)
        rc35, _, _ = score_probs(rcp, y_real_clean, threshold=0.35)
        ra35, _, _ = score_probs(rap, y_real_all, threshold=0.35)
        print(
            f"  {m_name:16s} | val={v_acc*100:5.2f}% | "
            f"real_clean@0.00={rc0*100:5.2f}% real_all@0.00={ra0*100:5.2f}% | "
            f"real_clean@0.35={rc35*100:5.2f}% real_all@0.35={ra35*100:5.2f}%"
        )

    _, ens_preds, ens_targets = score_probs(ens_rc_probs, y_real_clean, threshold=0.0)
    print_per_class_report(ens_preds, ens_targets, "Ensemble@0.00 on confident real.csv")
    print(f"\nSaved ensemble checkpoint -> {args.out_dir / 'ensemble.pt'}")


if __name__ == "__main__":
    main()
