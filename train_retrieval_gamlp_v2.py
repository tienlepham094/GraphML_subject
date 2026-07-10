import argparse
import gc
import json
import logging
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor

from load_dataset import AccuracyEvaluator, load_products


def parse_args():
    parser = argparse.ArgumentParser(
        description="Retrieval-Guided Adaptive Multi-Hop GAMLP for Amazon Computers"
    )
    parser.add_argument("--dataset-root", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs/retrieval_gamlp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-runs", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument("--num-hops", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--n-layers-1", type=int, default=4)
    parser.add_argument("--n-layers-2", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--input-drop", type=float, default=0.2)
    parser.add_argument("--att-drop", type=float, default=0.5)
    parser.add_argument("--retrieval-drop", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--act", choices=["relu", "leaky_relu", "sigmoid"], default="leaky_relu")
    parser.add_argument("--pre-process", action="store_true", default=True)
    parser.add_argument("--no-pre-process", dest="pre_process", action="store_false")
    parser.add_argument("--residual", action="store_true", default=True)
    parser.add_argument("--no-residual", dest="residual", action="store_false")
    parser.add_argument("--bns", action="store_true", default=True)
    parser.add_argument("--no-bns", dest="bns", action="store_false")

    parser.add_argument("--retrieval-topk", type=int, default=16)
    parser.add_argument("--retrieval-backend", choices=["auto", "faiss", "torch"], default="auto")
    parser.add_argument("--retrieval-embedding", choices=["hop0", "mean_hops"], default="mean_hops")
    parser.add_argument("--retrieval-temp", type=float, default=0.07)
    parser.add_argument("--retrieval-chunk-size", type=int, default=256)
    parser.add_argument("--trainable-retrieval", action="store_true")
    parser.add_argument("--retrieval-embed-dim", type=int, default=128)
    parser.add_argument("--retrieval-encoder-hidden", type=int, default=256)
    parser.add_argument("--retrieval-encoder-layers", type=int, default=2)
    parser.add_argument("--retrieval-update-every", type=int, default=10)
    parser.add_argument("--retrieval-warmup-epochs", type=int, default=0)
    parser.add_argument("--freeze-retrieval-encoder-after", type=int, default=-1)
    parser.add_argument("--faiss-index", choices=["hnsw", "flat"], default="hnsw")
    parser.add_argument("--faiss-hnsw-m", type=int, default=32)
    parser.add_argument("--faiss-ef-search", type=int, default=128)
    parser.add_argument("--aggregation-chunk-size", type=int, default=200000)
    parser.add_argument("--cache-dir", type=str, default="outputs/cache")
    parser.add_argument("--cache-features", action="store_true")
    parser.add_argument("--cache-retrieval", action="store_true")
    parser.add_argument("--cache-dtype", choices=["float32", "float16"], default="float16")

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--patience", type=int, default=100)

    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_output_dir(base_dir, run_name):
    out_dir = Path(base_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def setup_logger(out_dir):
    logger = logging.getLogger("retrieval_gamlp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    file_handler = logging.FileHandler(out_dir / "train.log")
    file_handler.setFormatter(fmt)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def append_jsonl(path, payload):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


class Dense(nn.Module):
    def __init__(self, in_features, out_features, use_bn=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.BatchNorm1d(out_features) if use_bn else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.out_features)
        self.weight.data.uniform_(-stdv, stdv)
        if isinstance(self.bias, nn.BatchNorm1d):
            self.bias.reset_parameters()

    def forward(self, x):
        out = torch.mm(x, self.weight)
        out = self.bias(out)
        if self.in_features == self.out_features:
            out = out + x
        return out


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, alpha, use_bn=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.BatchNorm1d(out_features) if use_bn else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.out_features)
        self.weight.data.uniform_(-stdv, stdv)
        if isinstance(self.bias, nn.BatchNorm1d):
            self.bias.reset_parameters()

    def forward(self, x, h0):
        support = (1.0 - self.alpha) * x + self.alpha * h0
        out = torch.mm(support, self.weight)
        out = self.bias(out)
        if self.in_features == self.out_features:
            out = out + x
        return out


class FeedForwardNet(nn.Module):
    def __init__(self, in_feats, hidden, out_feats, n_layers, dropout, use_bn=True):
        super().__init__()
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.n_layers = n_layers
        self.use_bn = use_bn
        if n_layers == 1:
            self.layers.append(nn.Linear(in_feats, out_feats))
        else:
            self.layers.append(nn.Linear(in_feats, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
            for _ in range(n_layers - 2):
                self.layers.append(nn.Linear(hidden, hidden))
                self.bns.append(nn.BatchNorm1d(hidden))
            self.layers.append(nn.Linear(hidden, out_feats))
            self.prelu = nn.PReLU()
            self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x):
        for layer_id, layer in enumerate(self.layers):
            x = layer(x)
            if layer_id < self.n_layers - 1:
                if self.use_bn:
                    x = self.bns[layer_id](x)
                x = self.dropout(self.prelu(x))
        return x


class FeedForwardNetII(nn.Module):
    def __init__(self, in_feats, hidden, out_feats, n_layers, dropout, alpha, use_bn=True):
        super().__init__()
        self.layers = nn.ModuleList()
        self.n_layers = n_layers
        if n_layers == 1:
            self.layers.append(Dense(in_feats, out_feats, use_bn=False))
        else:
            self.layers.append(Dense(in_feats, hidden, use_bn=use_bn))
            for _ in range(n_layers - 2):
                self.layers.append(GraphConvolution(hidden, hidden, alpha, use_bn=use_bn))
            self.layers.append(Dense(hidden, out_feats, use_bn=False))
        self.prelu = nn.PReLU()
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def forward(self, x):
        x = self.layers[0](x)
        h0 = x
        for layer_id, layer in enumerate(self.layers[1:], start=1):
            if layer_id == self.n_layers - 1:
                x = self.dropout(self.prelu(x))
                x = layer(x)
            else:
                x = self.dropout(self.prelu(x))
                x = layer(x, h0)
        return x


def activation(name):
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.2)
    return nn.ReLU()


class RetrievalEmbeddingNet(nn.Module):
    def __init__(self, in_feats, hidden, out_feats, n_layers, dropout):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        layers = []
        if n_layers == 1:
            layers.append(nn.Linear(in_feats, out_feats))
        else:
            layers.append(nn.Linear(in_feats, hidden))
            layers.append(nn.PReLU())
            layers.append(nn.Dropout(dropout))
            for _ in range(n_layers - 2):
                layers.append(nn.Linear(hidden, hidden))
                layers.append(nn.PReLU())
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden, out_feats))
        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=gain)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return F.normalize(self.net(x.float()), p=2, dim=1)


def should_refresh_retrieval(epoch, update_every, warmup_epochs):
    if epoch == 0:
        return True
    if update_every <= 0 or epoch < warmup_epochs:
        return False
    return (epoch - warmup_epochs) % update_every == 0


class RetrievalGAMLP(nn.Module):
    def __init__(self, nfeat, hidden, nclass, num_hops, args):
        super().__init__()
        self.num_hops = num_hops
        self.pre_process = args.pre_process
        self.residual = args.residual
        self.input_drop = nn.Dropout(args.input_drop)
        self.att_drop = nn.Dropout(args.att_drop)
        self.retrieval_drop = nn.Dropout(args.retrieval_drop)
        self.dropout = nn.Dropout(args.dropout)
        self.prelu = nn.PReLU()
        self.act = activation(args.act)

        dim = hidden if self.pre_process else nfeat
        if self.pre_process:
            self.graph_process = nn.ModuleList(
                [FeedForwardNet(nfeat, hidden, hidden, 2, args.dropout, args.bns) for _ in range(num_hops)]
            )
            self.ret_process = nn.ModuleList(
                [FeedForwardNet(nfeat, hidden, hidden, 2, args.dropout, args.bns) for _ in range(num_hops)]
            )
        else:
            self.graph_process = None
            self.ret_process = None

        self.gates = nn.ModuleList([nn.Linear(dim * 2, dim) for _ in range(num_hops)])
        self.lr_jk_ref = FeedForwardNetII(num_hops * dim, hidden, hidden, args.n_layers_1, args.dropout, args.alpha, args.bns)
        self.lr_att = nn.Linear(dim + hidden, 1)
        self.lr_output = FeedForwardNetII(dim, hidden, nclass, args.n_layers_2, args.dropout, args.alpha, args.bns)
        self.res_fc = nn.Linear(nfeat, dim)
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        for gate in self.gates:
            nn.init.xavier_uniform_(gate.weight, gain=gain)
            nn.init.zeros_(gate.bias)
        nn.init.xavier_uniform_(self.lr_att.weight, gain=gain)
        nn.init.zeros_(self.lr_att.bias)
        nn.init.xavier_uniform_(self.res_fc.weight, gain=gain)
        nn.init.zeros_(self.res_fc.bias)
        self.lr_jk_ref.reset_parameters()
        self.lr_output.reset_parameters()
        if self.graph_process is not None:
            for layer in self.graph_process:
                layer.reset_parameters()
            for layer in self.ret_process:
                layer.reset_parameters()

    def forward(self, graph_features, retrieved_features, return_attention=False):
        graph_features = [self.input_drop(x) for x in graph_features]
        retrieved_features = [self.retrieval_drop(x) for x in retrieved_features]
        if self.pre_process:
            graph_inputs = [self.graph_process[i](graph_features[i]) for i in range(self.num_hops)]
            ret_inputs = [self.ret_process[i](retrieved_features[i]) for i in range(self.num_hops)]
        else:
            graph_inputs = graph_features
            ret_inputs = retrieved_features

        fused = []
        retrieval_gates = []
        for i in range(self.num_hops):
            gate = torch.sigmoid(self.gates[i](torch.cat([graph_inputs[i], ret_inputs[i]], dim=1)))
            fused_i = graph_inputs[i] + gate * ret_inputs[i]
            fused.append(fused_i)
            retrieval_gates.append(gate.mean(dim=1, keepdim=True))

        jk_ref = self.dropout(self.prelu(self.lr_jk_ref(torch.cat(fused, dim=1))))
        scores = [self.act(self.lr_att(torch.cat([jk_ref, x], dim=1))) for x in fused]
        hop_weights = F.softmax(torch.cat(scores, dim=1), dim=1)
        hidden = fused[0] * self.att_drop(hop_weights[:, 0:1])
        for i in range(1, self.num_hops):
            hidden = hidden + fused[i] * self.att_drop(hop_weights[:, i:i + 1])
        if self.residual:
            hidden = self.dropout(self.prelu(hidden + self.res_fc(graph_features[0])))
        out = self.lr_output(hidden)
        if return_attention:
            return out, hop_weights, torch.cat(retrieval_gates, dim=1)
        return out


def build_mean_adj(edge_index, num_nodes):
    adj_t = SparseTensor(
        row=edge_index[1],
        col=edge_index[0],
        sparse_sizes=(num_nodes, num_nodes),
    ).coalesce()
    deg = adj_t.sum(dim=1).to(torch.float32).clamp(min=1).view(-1, 1)
    return adj_t, deg


@torch.no_grad()
def precompute_features(data, num_hops, cache_dir, cache_features, logger):
    cache_name = getattr(data, "cache_name", "graph")
    cache_path = Path(cache_dir) / f"{cache_name}_hops_{num_hops}.pt"
    if cache_features and cache_path.exists():
        logger.info("Loading cached hop features from %s", cache_path)
        return torch.load(cache_path, map_location="cpu")
    logger.info("Precomputing %d-hop mean features", num_hops)
    adj_t, deg = build_mean_adj(data.edge_index, data.num_nodes)
    feats = [data.x.float().cpu()]
    for hop in range(1, num_hops + 1):
        start = time.time()
        feats.append(adj_t.matmul(feats[-1]) / deg)
        logger.info("Computed hop %d feature in %.2fs", hop, time.time() - start)
        gc.collect()
    if cache_features:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(feats, cache_path)
        logger.info("Saved hop feature cache to %s", cache_path)
    return feats


@torch.no_grad()
def build_retrieval_embedding(feats, mode):
    if mode == "hop0":
        emb = feats[0].float()
    else:
        emb = torch.stack([x.float() for x in feats], dim=0).mean(dim=0)
    return F.normalize(emb, p=2, dim=1)


def concat_hop_features(feats, idx):
    return torch.cat([feat[idx].float() for feat in feats], dim=1)


@torch.no_grad()
def encode_retrieval_embeddings(encoder, feats, batch_size, device):
    encoder.eval()
    embeddings = []
    all_idx = torch.arange(feats[0].size(0))
    for batch in run_batches(all_idx, batch_size, shuffle=False):
        x = concat_hop_features(feats, batch).to(device)
        embeddings.append(encoder(x).cpu())
    return torch.cat(embeddings, dim=0)


@torch.no_grad()
def retrieve_with_faiss(emb, topk, args, logger):
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("FAISS is not installed") from exc
    logger.info("Building FAISS retrieval index: %s", args.faiss_index)
    emb_np = emb.cpu().numpy().astype("float32", copy=False)
    if args.faiss_index == "hnsw":
        index = faiss.IndexHNSWFlat(emb_np.shape[1], args.faiss_hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = args.faiss_ef_search
    else:
        index = faiss.IndexFlatIP(emb_np.shape[1])
    index.add(emb_np)
    sims, neigh = index.search(emb_np, topk + 1)
    neigh = torch.from_numpy(neigh).long()
    sims = torch.from_numpy(sims).float()
    return remove_self_neighbors(neigh, sims, topk)


@torch.no_grad()
def retrieve_with_torch(emb, topk, chunk_size, logger):
    logger.info("Running exact torch cosine retrieval in chunks")
    emb = emb.cpu().float()
    all_idx = []
    all_scores = []
    for start in range(0, emb.size(0), chunk_size):
        end = min(start + chunk_size, emb.size(0))
        sim = emb[start:end].matmul(emb.t())
        row = torch.arange(start, end)
        sim[torch.arange(end - start), row] = -float("inf")
        scores, idx = torch.topk(sim, k=topk, dim=1)
        all_idx.append(idx.cpu())
        all_scores.append(scores.cpu())
        logger.info("Retrieved rows %d:%d", start, end)
        del sim
        gc.collect()
    return torch.cat(all_idx, dim=0), torch.cat(all_scores, dim=0)


@torch.no_grad()
def remove_self_neighbors(neigh, sims, topk):
    rows = torch.arange(neigh.size(0)).view(-1, 1)
    sims = sims.masked_fill(neigh == rows, -float("inf"))
    clean_sims, pos = torch.topk(sims, k=topk, dim=1)
    clean_idx = torch.gather(neigh, 1, pos)
    return clean_idx, clean_sims


@torch.no_grad()
def aggregate_retrieved_features(feats, neighbors, scores, args, logger=None):
    weights = F.softmax(scores / args.retrieval_temp, dim=1).float()
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    retrieved_features = []
    out_dtype = torch.float16 if args.cache_dtype == "float16" else torch.float32
    for hop, feat in enumerate(feats):
        start = time.time()
        chunks = []
        for chunk_start in range(0, feat.size(0), args.aggregation_chunk_size):
            chunk_end = min(chunk_start + args.aggregation_chunk_size, feat.size(0))
            neigh_chunk = neighbors[chunk_start:chunk_end]
            weight_chunk = weights[chunk_start:chunk_end]
            agg = (feat[neigh_chunk].float() * weight_chunk.unsqueeze(-1)).sum(dim=1)
            chunks.append(agg.to(out_dtype).cpu())
        retrieved_features.append(torch.cat(chunks, dim=0))
        if logger is not None:
            logger.info("Aggregated retrieved hop %d in %.2fs", hop, time.time() - start)
        gc.collect()
    return retrieved_features


@torch.no_grad()
def compute_retrieval_from_embeddings(emb, feats, args, logger):
    backend = args.retrieval_backend
    if backend in ("auto", "faiss"):
        try:
            neighbors, scores = retrieve_with_faiss(emb, args.retrieval_topk, args, logger)
            backend = "faiss"
        except RuntimeError:
            if args.retrieval_backend == "faiss":
                raise
            logger.info("FAISS unavailable; falling back to torch retrieval")
            neighbors, scores = retrieve_with_torch(emb, args.retrieval_topk, args.retrieval_chunk_size, logger)
            backend = "torch"
    else:
        neighbors, scores = retrieve_with_torch(emb, args.retrieval_topk, args.retrieval_chunk_size, logger)

    logger.info("Aggregating retrieved hop features with backend=%s", backend)
    retrieved_features = aggregate_retrieved_features(feats, neighbors, scores, args, logger)
    return retrieved_features, neighbors, scores, backend


@torch.no_grad()
def compute_retrieval(feats, args, logger):
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_name = "amazon_computer"
    cache_key = (
        f"{cache_name}_retrieval_h{args.num_hops}_k{args.retrieval_topk}_"
        f"{args.retrieval_embedding}_{args.cache_dtype}.pt"
    )
    cache_path = cache_dir / cache_key
    if args.cache_retrieval and cache_path.exists():
        logger.info("Loading cached retrieval tensors from %s", cache_path)
        payload = torch.load(cache_path, map_location="cpu")
        return payload["retrieved_features"], payload["neighbors"], payload["scores"]

    emb = build_retrieval_embedding(feats, args.retrieval_embedding)
    retrieved_features, neighbors, scores, backend = compute_retrieval_from_embeddings(emb, feats, args, logger)

    if args.cache_retrieval:
        torch.save(
            {"retrieved_features": retrieved_features, "neighbors": neighbors, "scores": scores, "backend": backend},
            cache_path,
        )
        logger.info("Saved retrieval cache to %s", cache_path)
    return retrieved_features, neighbors, scores


def ogb_acc(evaluator, y_true, y_pred):
    return evaluator.eval({"y_true": y_true.view(-1, 1), "y_pred": y_pred.view(-1, 1)})["acc"]


def run_batches(indices, batch_size, shuffle):
    return torch.utils.data.DataLoader(indices.cpu(), batch_size=batch_size, shuffle=shuffle, drop_last=False)


def trainable_retrieved_batch(retrieval_encoder, feats, batch, neighbors, args, device):
    batch_neighbors = neighbors[batch].long()
    flat_neighbors = batch_neighbors.reshape(-1)
    all_ids = torch.cat([batch.long(), flat_neighbors], dim=0)
    unique_ids, inverse = torch.unique(all_ids, sorted=False, return_inverse=True)
    emb = retrieval_encoder(concat_hop_features(feats, unique_ids.cpu()).to(device))
    batch_size = batch.numel()
    topk = batch_neighbors.size(1)
    query_emb = emb[inverse[:batch_size]]
    neigh_emb = emb[inverse[batch_size:]].view(batch_size, topk, -1)
    scores = (query_emb.unsqueeze(1) * neigh_emb).sum(dim=-1)
    weights = F.softmax(scores / args.retrieval_temp, dim=1)
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    retrieved = []
    for feat in feats:
        neigh_feat = feat[flat_neighbors].float().to(device).view(batch_size, topk, -1)
        retrieved.append((neigh_feat * weights.unsqueeze(-1)).sum(dim=1))
    return retrieved


@torch.no_grad()
def rebuild_trainable_retrieval(retrieval_encoder, feats, args, logger, device):
    logger.info("Rebuilding retrieval from trainable embeddings")
    emb = encode_retrieval_embeddings(retrieval_encoder, feats, args.batch_size, device)
    ret_feats, neighbors, scores, backend = compute_retrieval_from_embeddings(emb, feats, args, logger)
    logger.info("Finished trainable retrieval rebuild with backend=%s", backend)
    return ret_feats, neighbors, scores


def train_epoch(
    model,
    feats,
    ret_feats,
    labels,
    train_idx,
    optimizer,
    evaluator,
    batch_size,
    device,
    retrieval_encoder=None,
    neighbors=None,
    args=None,
):
    model.train()
    if retrieval_encoder is not None:
        retrieval_encoder.train()
    total_loss = 0.0
    total_examples = 0
    y_true, y_pred = [], []
    for batch in run_batches(train_idx, batch_size, shuffle=True):
        graph_batch = [feat[batch].to(device) for feat in feats]
        if retrieval_encoder is None:
            ret_batch = [feat[batch].float().to(device) for feat in ret_feats]
        else:
            ret_batch = trainable_retrieved_batch(retrieval_encoder, feats, batch, neighbors, args, device)
        y = labels[batch].to(device)
        out = model(graph_batch, ret_batch)
        loss = F.cross_entropy(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * batch.numel()
        total_examples += batch.numel()
        y_true.append(y.detach().cpu())
        y_pred.append(out.argmax(dim=-1).detach().cpu())
    train_acc = ogb_acc(evaluator, torch.cat(y_true), torch.cat(y_pred))
    return total_loss / max(total_examples, 1), train_acc


@torch.no_grad()
def evaluate(model, feats, ret_feats, labels, idx, evaluator, batch_size, device):
    model.eval()
    preds = []
    for batch in run_batches(idx, batch_size, shuffle=False):
        graph_batch = [feat[batch].to(device) for feat in feats]
        ret_batch = [feat[batch].float().to(device) for feat in ret_feats]
        preds.append(model(graph_batch, ret_batch).argmax(dim=-1).cpu())
    pred = torch.cat(preds)
    return ogb_acc(evaluator, labels[idx.cpu()], pred)


@torch.no_grad()
def predict_logits(model, feats, ret_feats, batch_size, device):
    model.eval()
    logits = []
    hop_weights = []
    ret_gates = []
    all_idx = torch.arange(feats[0].size(0))
    for batch in run_batches(all_idx, batch_size, shuffle=False):
        graph_batch = [feat[batch].to(device) for feat in feats]
        ret_batch = [feat[batch].float().to(device) for feat in ret_feats]
        out, hop_w, gate = model(graph_batch, ret_batch, return_attention=True)
        logits.append(out.cpu())
        hop_weights.append(hop_w.cpu())
        ret_gates.append(gate.cpu())
    return torch.cat(logits, dim=0), torch.cat(hop_weights, dim=0), torch.cat(ret_gates, dim=0)


def train_model(args, run_id, device):
    run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_run{run_id}_retrieval"
    out_dir = make_output_dir(args.output_dir, run_name)
    logger = setup_logger(out_dir)
    logger.info("Args: %s", json.dumps(vars(args), sort_keys=True))
    set_seed(args.seed + run_id)

    data, labels, split_idx, num_classes = load_products(args.dataset_root, logger, split_seed=args.seed + run_id)
    feats = precompute_features(data, args.num_hops, args.cache_dir, args.cache_features, logger)
    labels = labels.cpu()
    split_idx = {k: v.cpu() for k, v in split_idx.items()}
    evaluator = AccuracyEvaluator()

    model = RetrievalGAMLP(feats[0].size(1), args.hidden, num_classes, args.num_hops + 1, args).to(device)
    retrieval_encoder = None
    if args.trainable_retrieval:
        if args.cache_retrieval:
            logger.info("Ignoring --cache-retrieval during trainable retrieval because embeddings change during training")
        retrieval_encoder = RetrievalEmbeddingNet(
            in_feats=sum(feat.size(1) for feat in feats),
            hidden=args.retrieval_encoder_hidden,
            out_feats=args.retrieval_embed_dim,
            n_layers=args.retrieval_encoder_layers,
            dropout=args.dropout,
        ).to(device)
        if args.eval_only:
            ret_feats, neighbors, scores = None, None, None
        else:
            ret_feats, neighbors, scores = rebuild_trainable_retrieval(retrieval_encoder, feats, args, logger, device)
    else:
        ret_feats, neighbors, scores = compute_retrieval(feats, args, logger)
    logger.info("Model params: %d", sum(p.numel() for p in model.parameters()))
    if retrieval_encoder is not None:
        logger.info("Retrieval encoder params: %d", sum(p.numel() for p in retrieval_encoder.parameters()))

    if args.eval_only:
        if not args.checkpoint:
            raise ValueError("--eval-only requires --checkpoint")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        if retrieval_encoder is not None:
            if "retrieval_encoder_state" not in checkpoint:
                raise ValueError("--eval-only with --trainable-retrieval requires checkpoint retrieval_encoder_state")
            retrieval_encoder.load_state_dict(checkpoint["retrieval_encoder_state"])
            ret_feats, neighbors, scores = rebuild_trainable_retrieval(retrieval_encoder, feats, args, logger, device)
        result = {
            "train_acc": evaluate(model, feats, ret_feats, labels, split_idx["train"], evaluator, args.batch_size, device),
            "valid_acc": evaluate(model, feats, ret_feats, labels, split_idx["valid"], evaluator, args.batch_size, device),
            "test_acc": evaluate(model, feats, ret_feats, labels, split_idx["test"], evaluator, args.batch_size, device),
        }
        write_json(out_dir / "eval_results.json", result)
        logger.info("Eval-only results: %s", result)
        return result

    params = list(model.parameters())
    if retrieval_encoder is not None:
        params += list(retrieval_encoder.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    best_val = -1.0
    best_test = -1.0
    best_epoch = -1
    stale = 0
    metrics_path = out_dir / "metrics.jsonl"
    ckpt_path = out_dir / "best_model.pt"
    for epoch in range(args.epochs):
        start = time.time()
        if retrieval_encoder is not None and should_refresh_retrieval(
            epoch, args.retrieval_update_every, args.retrieval_warmup_epochs
        ):
            ret_feats, neighbors, scores = rebuild_trainable_retrieval(retrieval_encoder, feats, args, logger, device)
        if (
            retrieval_encoder is not None
            and args.freeze_retrieval_encoder_after >= 0
            and epoch == args.freeze_retrieval_encoder_after
        ):
            for param in retrieval_encoder.parameters():
                param.requires_grad_(False)
            logger.info("Froze retrieval encoder at epoch=%d", epoch)
        loss, train_acc = train_epoch(
            model,
            feats,
            ret_feats,
            labels,
            split_idx["train"],
            optimizer,
            evaluator,
            args.batch_size,
            device,
            retrieval_encoder=retrieval_encoder,
            neighbors=neighbors,
            args=args,
        )
        val_acc = None
        if epoch % args.eval_every == 0:
            val_acc = evaluate(model, feats, ret_feats, labels, split_idx["valid"], evaluator, args.batch_size, device)
            if val_acc > best_val:
                best_val = val_acc
                best_epoch = epoch
                best_test = evaluate(model, feats, ret_feats, labels, split_idx["test"], evaluator, args.batch_size, device)
                checkpoint_payload = {"model_state": model.state_dict(), "args": vars(args)}
                if retrieval_encoder is not None:
                    checkpoint_payload["retrieval_encoder_state"] = retrieval_encoder.state_dict()
                torch.save(checkpoint_payload, ckpt_path)
                stale = 0
            else:
                stale += args.eval_every
        elapsed = time.time() - start
        payload = {
            "epoch": epoch,
            "loss": loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "best_val": best_val,
            "best_test": best_test,
            "best_epoch": best_epoch,
            "time_sec": elapsed,
        }
        append_jsonl(metrics_path, payload)
        logger.info(
            "epoch=%d loss=%.4f train=%.4f val=%s best_val=%.4f best_test=%.4f time=%.2fs",
            epoch,
            loss,
            train_acc,
            "None" if val_acc is None else f"{val_acc:.4f}",
            best_val,
            best_test,
            elapsed,
        )
        if stale >= args.patience:
            logger.info("Early stopping at epoch=%d", epoch)
            break

    if ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        if retrieval_encoder is not None:
            retrieval_encoder.load_state_dict(checkpoint["retrieval_encoder_state"])
            ret_feats, neighbors, scores = rebuild_trainable_retrieval(retrieval_encoder, feats, args, logger, device)
    logits, hop_weights, ret_gates = predict_logits(model, feats, ret_feats, args.batch_size, device)
    torch.save(logits, out_dir / "logits.pt")
    np.save(out_dir / "logits.npy", logits.numpy())
    torch.save(hop_weights, out_dir / "hop_attention.pt")
    torch.save(ret_gates, out_dir / "retrieval_gates.pt")
    torch.save(neighbors, out_dir / "retrieval_neighbors.pt")
    torch.save(scores, out_dir / "retrieval_scores.pt")
    result = {
        "run": run_id,
        "best_val": best_val,
        "best_test": best_test,
        "best_epoch": best_epoch,
        "checkpoint": str(ckpt_path),
        "output_dir": str(out_dir),
        "mean_hop_attention": hop_weights.mean(dim=0).tolist(),
        "mean_retrieval_gate": ret_gates.mean(dim=0).tolist(),
    }
    write_json(out_dir / "results.json", result)
    logger.info("Final result: %s", result)
    return result


def main():
    args = parse_args()
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")
    results = [train_model(args, run_id, device) for run_id in range(args.num_runs)]
    if len(results) > 1 and "best_test" in results[0]:
        vals = np.array([r["best_val"] for r in results], dtype=np.float64)
        tests = np.array([r["best_test"] for r in results], dtype=np.float64)
        print(
            json.dumps(
                {
                    "valid_mean": float(vals.mean()),
                    "valid_std": float(vals.std()),
                    "test_mean": float(tests.mean()),
                    "test_std": float(tests.std()),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
