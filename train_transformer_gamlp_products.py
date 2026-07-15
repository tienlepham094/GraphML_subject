"""Train a multi-operator Transformer GAMLP model on Amazon Computers.

This is an enhanced alternative to ``GAMLP_original/train_gamlp_products.py``.
It preserves GAMLP's scalable, offline graph propagation, but replaces its
MLP-only hop encoder with a Transformer over mean- and symmetric-normalized
hop tokens.  A gated residual classifier consumes the attention-pooled token
representation.  The runner intentionally reuses the original plain/RLU
training protocol and output format, so results are directly comparable.
"""

import argparse
import gc
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from GAMLP_original.train_gamlp_products import (
    AccuracyEvaluator,
    build_mean_adj,
    evaluate,
    make_output_dir,
    predict_logits,
    prepare_label_emb,
    set_seed,
    train_stage,
    write_json,
)
from load_dataset import load_products


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-operator Transformer GAMLP for Amazon Computers"
    )
    parser.add_argument("--dataset-root", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs/transformer_gamlp")
    parser.add_argument("--cache-dir", type=str, default="outputs/cache")
    parser.add_argument("--cache-features", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-runs", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument("--mode", choices=["plain", "rlu"], default="plain")
    parser.add_argument("--num-hops", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--token-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-multiplier", type=int, default=2)
    parser.add_argument("--classifier-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--input-drop", type=float, default=0.15)
    parser.add_argument("--attention-dropout", type=float, default=0.1)
    parser.add_argument("--hop-dropout", type=float, default=0.1)
    parser.add_argument("--label-drop", type=float, default=0.1)
    parser.add_argument("--label-num-hops", type=int, default=9)
    parser.add_argument("--label-hidden", type=int, default=256)
    parser.add_argument("--n-layers-3", type=int, default=3)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--stages", nargs="+", type=int, default=[400, 300, 300, 300])
    parser.add_argument("--train-num-epochs", nargs="+", type=int, default=[0, 0, 0, 0])
    parser.add_argument("--batch-size", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--gama", type=float, default=0.1)

    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="")
    return parser.parse_args()


def setup_logger(out_dir):
    logger = logging.getLogger("transformer_gamlp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(out_dir / "train.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


@torch.no_grad()
def precompute_multi_operator_features(data, num_hops, cache_dir, cache_features, logger):
    """Build cached mean and symmetric-normalized feature-hop tokens.

    The raw feature is included once, followed by mean-hop tokens and then
    symmetric-normalized-hop tokens.  This gives the model a choice between
    degree-preserving mean aggregation and degree-aware symmetric smoothing.
    """
    cache_name = getattr(data, "cache_name", "graph")
    cache_path = Path(cache_dir) / f"{cache_name}_multi_operator_hops_{num_hops}.pt"
    if cache_features and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        if isinstance(cached, dict) and "features" in cached:
            logger.info("Loading cached multi-operator features from %s", cache_path)
            return cached["features"], cached["token_names"]
        logger.warning("Ignoring incompatible feature cache at %s", cache_path)

    adj_t, degree = build_mean_adj(data.edge_index, data.num_nodes)
    mean_features = [data.x.float().cpu()]
    symmetric_features = []
    symmetric_current = mean_features[0]
    inverse_sqrt_degree = degree.rsqrt()
    for hop in range(1, num_hops + 1):
        start = time.time()
        mean_features.append(adj_t.matmul(mean_features[-1]) / degree)
        symmetric_current = inverse_sqrt_degree * adj_t.matmul(
            inverse_sqrt_degree * symmetric_current
        )
        symmetric_features.append(symmetric_current)
        logger.info("Computed multi-operator hop %d in %.2fs", hop, time.time() - start)

    features = mean_features + symmetric_features
    token_names = (
        [f"mean_hop_{hop}" for hop in range(num_hops + 1)]
        + [f"sym_hop_{hop}" for hop in range(1, num_hops + 1)]
    )
    if cache_features:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"features": features, "token_names": token_names}, cache_path)
        logger.info("Saved multi-operator feature cache to %s", cache_path)
    return features, token_names


class GatedResidualBlock(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.expand = nn.Linear(hidden, 2 * hidden)
        self.project = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate, value = self.expand(self.norm(x)).chunk(2, dim=-1)
        update = self.project(F.gelu(gate) * value)
        return x + self.dropout(update)


class TransformerGAMLP(nn.Module):
    """GAMLP with multi-operator hop tokens and contextual hop attention."""

    def __init__(self, in_feats, hidden, nclass, num_tokens, args, use_label=False):
        super().__init__()
        if hidden % args.num_heads:
            raise ValueError("--hidden must be divisible by --num-heads")
        if args.token_layers < 0:
            raise ValueError("--token-layers must be non-negative")
        self.num_tokens = num_tokens
        self.use_label = use_label
        self.input_drop = nn.Dropout(args.input_drop)
        self.hop_drop_prob = args.hop_dropout
        self.token_projection = nn.Sequential(
            nn.Linear(in_feats, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )
        self.token_position = nn.Parameter(torch.empty(1, num_tokens, hidden))
        if args.token_layers == 0:
            self.token_encoder = nn.Identity()
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=args.num_heads,
                dim_feedforward=hidden * args.ffn_multiplier,
                dropout=args.attention_dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.token_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=args.token_layers, norm=nn.LayerNorm(hidden)
            )
        self.pool_score = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.classifier_input = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
        self.classifier = nn.ModuleList(
            [GatedResidualBlock(hidden, args.dropout) for _ in range(args.classifier_layers)]
        )
        self.output_norm = nn.LayerNorm(hidden)
        self.output = nn.Linear(hidden, nclass)
        self.label_drop = nn.Dropout(args.label_drop)
        self.label_fc = (
            nn.Sequential(
                nn.Linear(nclass, args.label_hidden),
                nn.GELU(),
                nn.Dropout(args.label_drop),
                nn.Linear(args.label_hidden, nclass),
            )
            if use_label
            else None
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.token_position, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, feature_list, label_emb=None):
        if len(feature_list) != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} feature tokens, received {len(feature_list)}")
        tokens = torch.stack([self.input_drop(feature) for feature in feature_list], dim=1)
        tokens = self.token_projection(tokens) + self.token_position
        if self.training and self.hop_drop_prob > 0:
            keep = torch.rand(tokens.shape[:2], device=tokens.device) >= self.hop_drop_prob
            keep[:, 0] = True  # Always retain the raw feature token.
            tokens = tokens * keep.unsqueeze(-1)
        tokens = self.token_encoder(tokens)
        weights = F.softmax(self.pool_score(tokens).squeeze(-1), dim=1)
        fused = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        hidden = self.classifier_input(fused + tokens[:, 0])
        for block in self.classifier:
            hidden = block(hidden)
        logits = self.output(self.output_norm(hidden))
        if self.label_fc is not None and label_emb is not None:
            logits = logits + self.label_fc(self.label_drop(label_emb))
        return logits


def build_model(args, in_feats, num_classes, num_tokens, use_label):
    return TransformerGAMLP(in_feats, args.hidden, num_classes, num_tokens, args, use_label)


def run_once(args, run_id, device):
    run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_run{run_id}_{args.mode}_transformer"
    out_dir = make_output_dir(args.output_dir, run_name)
    logger = setup_logger(out_dir)
    logger.info("Args: %s", json.dumps(vars(args), sort_keys=True))
    set_seed(args.seed + run_id)

    data, labels, split_idx, num_classes = load_products(
        args.dataset_root, logger, split_seed=args.seed + run_id
    )
    features, token_names = precompute_multi_operator_features(
        data, args.num_hops, args.cache_dir, args.cache_features, logger
    )
    logger.info("Using %d feature tokens: %s", len(token_names), token_names)
    in_feats = features[0].size(1)
    evaluator = AccuracyEvaluator()
    adj_t, degree = build_mean_adj(data.edge_index, data.num_nodes)
    labels = labels.cpu()
    split_idx = {name: index.cpu() for name, index in split_idx.items()}

    if args.eval_only:
        if not args.checkpoint:
            raise ValueError("--eval-only requires --checkpoint")
        use_label = args.mode == "rlu"
        label_emb = prepare_label_emb(
            adj_t, degree,
            labels, split_idx, num_classes, args.label_num_hops,
        ) if use_label else None
        model = build_model(args, in_feats, num_classes, len(features), use_label).to(device)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        result = {
            "train_acc": evaluate(model, features, labels, label_emb, split_idx["train"], evaluator, args.batch_size, device),
            "valid_acc": evaluate(model, features, labels, label_emb, split_idx["valid"], evaluator, args.batch_size, device),
            "test_acc": evaluate(model, features, labels, label_emb, split_idx["test"], evaluator, args.batch_size, device),
        }
        write_json(out_dir / "eval_results.json", result)
        logger.info("Eval-only results: %s", result)
        return result

    teacher_probs = None
    stage_results = []
    stages = args.stages if args.mode == "rlu" else [args.epochs]
    for stage, epochs in enumerate(stages):
        use_label = args.mode == "rlu"
        label_emb = None
        if use_label:
            label_emb = prepare_label_emb(
                adj_t, degree,
                labels, split_idx, num_classes, args.label_num_hops, teacher_probs,
            )
        model = build_model(args, in_feats, num_classes, len(features), use_label).to(device)
        logger.info("Stage %d model parameters: %d", stage, sum(p.numel() for p in model.parameters()))
        best_val, best_test, best_epoch, checkpoint_path = train_stage(
            args, stage, epochs, model, features, labels, label_emb, split_idx,
            evaluator, out_dir, logger, device, teacher_probs,
        )
        logits = predict_logits(model, features, label_emb, args.batch_size, device)
        torch.save(logits, out_dir / f"logits_stage_{stage}.pt")
        np.save(out_dir / f"logits_stage_{stage}.npy", logits.numpy())
        teacher_probs = (logits / args.temp).softmax(dim=1)
        stage_results.append({
            "stage": stage,
            "best_val": best_val,
            "best_test": best_test,
            "best_epoch": best_epoch,
            "checkpoint": str(checkpoint_path),
        })
        gc.collect()

    result = {
        "run": run_id,
        "mode": args.mode,
        "method": "multi_operator_transformer_gamlp",
        "feature_tokens": token_names,
        "model_config": {
            "token_layers": args.token_layers,
            "classifier_layers": args.classifier_layers,
            "num_heads": args.num_heads,
            "hop_dropout": args.hop_dropout,
        },
        "best_val": stage_results[-1]["best_val"],
        "best_test": stage_results[-1]["best_test"],
        "stages": stage_results,
        "output_dir": str(out_dir),
    }
    write_json(out_dir / "results.json", result)
    logger.info("Final result: %s", result)
    return result


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")
    results = [run_once(args, run_id, device) for run_id in range(args.num_runs)]
    if len(results) > 1:
        values = np.array([[r["best_val"], r["best_test"]] for r in results], dtype=np.float64)
        print(json.dumps({
            "valid_mean": float(values[:, 0].mean()), "valid_std": float(values[:, 0].std()),
            "test_mean": float(values[:, 1].mean()), "test_std": float(values[:, 1].std()),
        }, indent=2))


if __name__ == "__main__":
    main()
