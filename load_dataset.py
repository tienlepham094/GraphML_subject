import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch


# split balance label in train/val/test
def build_stratified_split(labels, train_ratio=0.6, valid_ratio=0.2, seed=42, split_dir=None):
    rng = np.random.default_rng(seed)
    labels_np = labels.cpu().numpy()
    split_parts = {"train": [], "valid": [], "test": []}

    for cls in np.unique(labels_np):
        cls_idx = np.where(labels_np == cls)[0]
        rng.shuffle(cls_idx)
        n_total = len(cls_idx)
        n_train = int(n_total * train_ratio)
        n_valid = int(n_total * valid_ratio)
        if n_train + n_valid >= n_total and n_total >= 3:
            n_train = max(1, n_total - 2)
            n_valid = 1
        elif n_train + n_valid >= n_total and n_total == 2:
            n_train = 1
            n_valid = 1
        elif n_total == 1:
            n_train = 1
            n_valid = 0
        split_parts["train"].append(cls_idx[:n_train])
        split_parts["valid"].append(cls_idx[n_train:n_train + n_valid])
        split_parts["test"].append(cls_idx[n_train + n_valid:])

    split_idx = {}
    for name, parts in split_parts.items():
        if any(len(part) > 0 for part in parts):
            idx = np.concatenate([part for part in parts if len(part) > 0])
        else:
            idx = np.array([], dtype=np.int64)
        rng.shuffle(idx)
        split_idx[name] = torch.from_numpy(idx).long()
    if split_dir is not None:
        split_dir = Path(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
        split_path = split_dir / "split_idx.csv"
        with split_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "idx"])
            for name, idx in split_idx.items():
                for value in idx.cpu().tolist():
                    writer.writerow([name, int(value)])
    return split_idx


def find_amazon_computer_npz(root):
    root = Path(root)
    candidates = sorted(root.glob("amazon_co_buy_computer*/amazon_co_buy_computer.npz"))
    candidates += sorted(root.glob("**/amazon_co_buy_computer.npz"))
    if not candidates:
        raise FileNotFoundError(f"amazon_co_buy_computer.npz not found under {root}")
    return candidates[0]


def load_split_indices(split_dir, logger=None, split_seed=42):
    split_dir = Path(split_dir)
    split_csv = split_dir / "split_idx.csv"
    if split_csv.exists():
        split_parts = {"train": [], "valid": [], "test": []}
        with split_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                split_name = row["split"]
                if split_name not in split_parts:
                    raise ValueError(f"Unknown split name '{split_name}' in {split_csv}")
                split_parts[split_name].append(int(row["idx"]))
        split_idx = {name: torch.as_tensor(values, dtype=torch.long) for name, values in split_parts.items()}
        if logger is not None:
            logger.info(
                "Loaded split indices from %s | train=%d valid=%d test=%d",
                split_csv,
                split_idx["train"].numel(),
                split_idx["valid"].numel(),
                split_idx["test"].numel(),
            )
        return split_idx

    split_paths = {name: split_dir / f"{name}.pt" for name in ("train", "valid", "test")}
    if all(path.exists() for path in split_paths.values()):
        split_idx = {name: torch.load(path, map_location="cpu") for name, path in split_paths.items()}
        if logger is not None:
            logger.info(
                "Loaded split indices from %s | train=%d valid=%d test=%d",
                split_dir,
                split_idx["train"].numel(),
                split_idx["valid"].numel(),
                split_idx["test"].numel(),
        )
        return split_idx
    raise FileNotFoundError(f"Split files not found under {split_dir}")


def load_products(root, logger, split_seed=42, split_dir=None):
    npz_path = find_amazon_computer_npz(root)
    with np.load(npz_path, allow_pickle=True) as loader:
        loader = dict(loader)

    adj = sp.csr_matrix(
        (loader["adj_data"], loader["adj_indices"], loader["adj_indptr"]),
        shape=tuple(loader["adj_shape"]),
    )
    adj = adj.maximum(adj.T).tocoo()
    edge_index = torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64, copy=False))

    if "attr_data" in loader:
        x = sp.csr_matrix(
            (loader["attr_data"], loader["attr_indices"], loader["attr_indptr"]),
            shape=tuple(loader["attr_shape"]),
        ).toarray()
    else:
        x = loader["attr_matrix"]

    labels = torch.as_tensor(loader["labels"], dtype=torch.long).view(-1)
    num_classes = int(len(np.unique(loader["labels"])))
    split_dir = Path(split_dir) if split_dir is not None else Path(root) / "splits"
    try:
        split_idx = load_split_indices(split_dir, logger=logger, split_seed=split_seed)
    except FileNotFoundError:
        split_idx = build_stratified_split(labels, seed=split_seed, split_dir=split_dir)
        if logger is not None:
            logger.info("Saved split indices to %s", split_dir)
    data = SimpleNamespace(
        x=torch.as_tensor(x, dtype=torch.float32),
        edge_index=edge_index.long(),
        num_nodes=int(labels.numel()),
        cache_name="amazon_computer",
    )
    logger.info(
        "Loaded Amazon Computers from %s | nodes=%d edges=%d train=%d valid=%d test=%d classes=%d",
        npz_path,
        data.num_nodes,
        data.edge_index.size(1),
        split_idx["train"].numel(),
        split_idx["valid"].numel(),
        split_idx["test"].numel(),
        num_classes,
    )
    return data, labels, split_idx, num_classes


class AccuracyEvaluator:
    def eval(self, input_dict):
        y_true = input_dict["y_true"].view(-1)
        y_pred = input_dict["y_pred"].view(-1)
        return {"acc": float((y_true == y_pred).float().mean().item())}
