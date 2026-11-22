"""Student pipeline: OpenABC-D historical normalized-score prediction.

Implement models.py, train_epoch() and evaluate(); their TODOs are intentional.
Official train/test CSVs and all-1500-outcome target normalization are retained.
The latter uses held-out answer statistics: this is a historical benchmark score,
not deployable raw node-count prediction on a new circuit.

Course protocol v1.1: validation groups are fixed independently of run seeds:
set1 holds out 10% of training recipe IDs, set2 holds out 20% of training designs
(rounded up). Training graph stores exclude validation-only and test designs.
All four baseline models take ONE Adam step per epoch using sample-weighted MSE.
Graph embeddings are computed once per active training design with gradients.
Chunking limits individual forward sizes, but retained autograd graphs still
consume memory until backward; it does not guarantee a lower peak memory bound.

OPENABC_SMOKE_LIMIT subsamples train/validation for debugging, never test.
Smoke results carry an explicit flag and are rejected by formal summarization.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import math
import platform
import json
import os
import pickle
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch import Tensor

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:  # allow `python3 path/to/train.py`
    sys.path.insert(0, str(PACKAGE_DIR))

from prepare_data import OPENABC_DIR, load_design_graphs  # noqa: E402
from models import build_model  # noqa: E402
from protocol import PROTOCOL_VERSION, VALIDATION_SEED, NORMALIZATION, OPTIMIZATION  # noqa: E402

DATASET_DIR = OPENABC_DIR / "root" / "OPENABC2_DATASET"
STATS_FILE = DATASET_DIR / "synthesisStatistics.pickle"
SYNTH_ID2VEC_FILE = OPENABC_DIR / "synthID2Vec.pickle"

RECIPE_LEN = 20
NUM_RECIPES = 1500
TARGET_INDEX = 0  # synthesisStatistics layout: [numNodes, depth, misc, area, delay]
BATCH_SIZE = 2048
EVAL_BATCH_SIZE = 8192

FILE_PATTERN = re.compile(r"^(?P<design>.+)_syn(?P<syn_id>\d+)_step0")


@dataclass
class SplitTensors:
    """Tensors describing one benchmark split (indices, not graphs)."""

    designs: List[str]
    train_design: Tensor
    train_syn: Tensor
    train_y: Tensor
    val_design: Tensor
    val_syn: Tensor
    val_y: Tensor
    test_design: Tensor
    test_syn: Tensor
    test_y: Tensor
    manifest: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
def parse_file_name(name: str) -> Tuple[str, int]:
    """``ac97_ctrl_syn621_step0.pt.zip`` -> ``("ac97_ctrl", 621)``."""
    match = FILE_PATTERN.match(name)
    if match is None:
        raise ValueError(f"unparsable dataset file name: {name!r}")
    return match.group("design"), int(match.group("syn_id"))


def read_dataset_csv(path: Path) -> Tuple[List[str], np.ndarray]:
    """Read a split CSV (single ``fileName`` column) into (designs, synIDs)."""
    import pandas as pd

    frame = pd.read_csv(path)
    designs: List[str] = []
    syn_ids = np.empty(len(frame), dtype=np.int64)
    for i, name in enumerate(frame["fileName"].astype(str)):
        design, syn_id = parse_file_name(name)
        designs.append(design)
        syn_ids[i] = syn_id
    return designs, syn_ids


def load_synthesis_statistics() -> Dict[str, List[List[float]]]:
    """``design -> [numNodes, depth, misc, area, delay]``, each 1500 long."""
    with open(STATS_FILE, "rb") as handle:
        return pickle.load(handle)


def load_recipe_table() -> Tensor:
    """``[1500, 20]`` int64 table of recipe op codes indexed by ``synID``."""
    with open(SYNTH_ID2VEC_FILE, "rb") as handle:
        raw = pickle.load(handle)
    if set(raw) != set(range(NUM_RECIPES)):
        raise ValueError("recipe table must contain every synID 0..1499 exactly once")
    table = torch.tensor([raw[i] for i in range(NUM_RECIPES)], dtype=torch.long)
    if table.shape != (NUM_RECIPES, RECIPE_LEN) or not bool(((table >= 0) & (table < 7)).all()):
        raise ValueError("expected 1500 recipes of 20 op codes in 0..6")
    return table


def build_split(split: str, stats: Dict[str, List[List[float]]]) -> SplitTensors:
    """Build train/val/test index tensors with per-design normalized targets.

    Normalization uses the mean/std over ALL 1500 recipes of a design (not just
    the recipes that happen to be in the training split), matching the official
    ``computeMeanAndVarianceOfTargets`` / ``addNormalizedTargets`` helpers.
    """
    if split not in ("set1", "set2"):
        raise ValueError("only set1 and set2 are implemented; V3 is an optional extension")
    train_designs, train_syn = read_dataset_csv(DATASET_DIR / f"train_data_{split}.csv")
    test_designs, test_syn = read_dataset_csv(DATASET_DIR / f"test_data_{split}.csv")

    train_pairs, test_pairs = set(zip(train_designs, train_syn)), set(zip(test_designs, test_syn))
    if len(train_pairs) != len(train_syn) or len(test_pairs) != len(test_syn) or train_pairs & test_pairs:
        raise ValueError("duplicate samples or overlapping official train/test pairs")
    if split == "set1" and set(train_syn) & set(test_syn):
        raise ValueError("set1 must hold out recipe IDs")
    if split == "set2" and set(train_designs) & set(test_designs):
        raise ValueError("set2 must hold out designs")
    if any(syn < 0 or syn >= NUM_RECIPES for _, syn in train_pairs | test_pairs):
        raise ValueError("synID outside 0..1499")
    designs = sorted(set(train_designs) | set(test_designs))
    for design in designs:
        if design not in stats:
            raise KeyError(f"design {design!r} missing from {STATS_FILE.name}")

    design_to_idx = {design: i for i, design in enumerate(designs)}
    normalizers: Dict[str, Tuple[float, float]] = {}
    for design in designs:
        counts = np.asarray(stats[design][TARGET_INDEX], dtype=np.float64)
        if counts.shape != (NUM_RECIPES,) or not np.isfinite(counts).all():
            raise ValueError(f"{design}: expected {NUM_RECIPES} finite target values, got shape {counts.shape}")
        normalizers[design] = (float(counts.mean()), float(counts.std()))

    def to_tensors(names: Sequence[str], syn_ids: np.ndarray) -> Tuple[Tensor, Tensor, Tensor]:
        design_idx = np.array([design_to_idx[d] for d in names], dtype=np.int64)
        targets = np.empty(len(names), dtype=np.float32)
        for i, (design, syn_id) in enumerate(zip(names, syn_ids)):
            mean, std = normalizers[design]
            value = float(stats[design][TARGET_INDEX][int(syn_id)])
            targets[i] = (value - mean) / (std if std > 0 else 1.0)
        return (
            torch.from_numpy(design_idx),
            torch.from_numpy(syn_ids.astype(np.int64)),
            torch.from_numpy(targets),
        )

    train_design, train_syn_t, train_y = to_tensors(train_designs, train_syn)
    test_design, test_syn_t, test_y = to_tensors(test_designs, test_syn)

    # Use a private generator: changing the model seed never changes validation.
    rng = np.random.RandomState(VALIDATION_SEED)
    groups = sorted(set(train_syn.tolist())) if split == "set1" else sorted(set(train_designs))
    count = math.ceil(len(groups) * (0.1 if split == "set1" else 0.2))
    if count >= len(groups):
        raise ValueError("not enough groups for disjoint train/validation")
    held_out = sorted(groups[int(i)] for i in rng.permutation(len(groups))[:count])
    values = train_syn.tolist() if split == "set1" else train_designs
    held_set = set(held_out)
    val_mask = torch.tensor([v in held_set for v in values], dtype=torch.bool)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "split": split,
        "validation_seed": VALIDATION_SEED,
        "validation_group": "recipe_id" if split == "set1" else "design",
        "validation_groups": held_out,
        "normalization": NORMALIZATION,
        "train_designs": sorted(set(np.array(train_designs)[~val_mask.numpy()].tolist())),
        "val_designs": sorted(set(np.array(train_designs)[val_mask.numpy()].tolist())),
        "test_designs": sorted(set(test_designs)),
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in {
                "train_csv": DATASET_DIR / f"train_data_{split}.csv",
                "test_csv": DATASET_DIR / f"test_data_{split}.csv",
                "statistics": STATS_FILE,
                "recipe_table": SYNTH_ID2VEC_FILE,
            }.items()
        },
        "sizes": {"train": int((~val_mask).sum()), "val": int(val_mask.sum()), "test": len(test_syn)},
    }
    return SplitTensors(
        designs=designs,
        train_design=train_design[~val_mask],
        train_syn=train_syn_t[~val_mask],
        train_y=train_y[~val_mask],
        val_design=train_design[val_mask],
        val_syn=train_syn_t[val_mask],
        val_y=train_y[val_mask],
        test_design=test_design,
        test_syn=test_syn_t,
        test_y=test_y,
        manifest=manifest,
    )


def apply_smoke_limit(data: SplitTensors) -> SplitTensors:
    """Subsample train/val when ``OPENABC_SMOKE_LIMIT`` is set (debug only)."""
    raw = os.environ.get("OPENABC_SMOKE_LIMIT", "").strip()
    if not raw:
        return data
    limit = int(raw)
    if limit <= 0:
        raise ValueError("OPENABC_SMOKE_LIMIT must be a positive integer when set")

    def subsample(x: Tensor, n: int) -> Tensor:
        if x.numel() <= n:
            return x
        step = max(1, x.numel() // n)
        return x[::step][:n]

    val_limit = max(500, limit // 4)
    print(
        f"[train] OPENABC_SMOKE_LIMIT={limit}: train {data.train_y.numel()} -> "
        f"{min(limit, data.train_y.numel())}, val {data.val_y.numel()} -> "
        f"{min(val_limit, data.val_y.numel())}",
        flush=True,
    )
    return SplitTensors(
        designs=data.designs,
        train_design=subsample(data.train_design, limit),
        train_syn=subsample(data.train_syn, limit),
        train_y=subsample(data.train_y, limit),
        val_design=subsample(data.val_design, val_limit),
        val_syn=subsample(data.val_syn, val_limit),
        val_y=subsample(data.val_y, val_limit),
        test_design=data.test_design,
        test_syn=data.test_syn,
        test_y=data.test_y,
        manifest={**data.manifest, "smoke_limit": limit},
    )


# --------------------------------------------------------------------------- #
# graph batching
# --------------------------------------------------------------------------- #
GraphStore = Dict[str, Dict[str, Tensor]]


def move_graphs_to_device(graphs: Dict[str, Dict[str, Tensor]], device: torch.device) -> GraphStore:
    """Pin every design graph on the target device once (they are reused 80x)."""
    store: GraphStore = {}
    for design, graph in graphs.items():
        store[design] = {key: value.to(device) for key, value in graph.items()}
    return store


def make_chunks(designs: Sequence[str], n_chunks: int) -> List[List[str]]:
    """Split the design list into ``n_chunks`` contiguous chunks."""
    if not designs or n_chunks < 1:
        raise ValueError("need at least one design and a positive chunk count")
    n_chunks = min(n_chunks, len(designs))
    size = (len(designs) + n_chunks - 1) // n_chunks
    return [list(designs[i : i + size]) for i in range(0, len(designs), size)]


def collate_chunk(store: GraphStore, design_ids: Sequence[str], device: torch.device):
    """Manual PyG batch: concatenated node features, offset edges, node->graph map."""
    node_types, ninvs, edges, batches = [], [], [], []
    offset = 0
    for graph_id, design in enumerate(design_ids):
        graph = store[design]
        node_type = graph["node_type"]
        n = int(node_type.numel())
        node_types.append(node_type)
        ninvs.append(graph["ninv"])
        edges.append(graph["edge_index"] + offset)
        batches.append(torch.full((n,), graph_id, dtype=torch.long, device=device))
        offset += n
    return (
        torch.cat(node_types),
        torch.cat(ninvs),
        torch.cat(edges, dim=1),
        torch.cat(batches),
    )


def encode_designs(
    model,
    store: GraphStore,
    designs: Sequence[str],
    device: torch.device,
    n_chunks: int,
    with_grad: bool,
) -> Tensor:
    """Run the GNN over every design once and return ``[num_designs, 2*emb]``.

    ``with_grad=False`` is used for validation/test, where the embeddings are
    final features and must not keep the (large) graph alive.
    """
    if with_grad != model.training:
        raise ValueError("training encoding requires train()/grad; evaluation requires eval()/no_grad")
    if any(name not in store for name in designs):
        raise ValueError("requested a design outside the provided graph store")
    embeddings: List[Tensor] = []
    context = torch.enable_grad() if with_grad else torch.no_grad()
    with context:
        for chunk in make_chunks(designs, n_chunks):
            node_type, ninv, edge_index, batch = collate_chunk(store, chunk, device)
            embeddings.append(model.encode_graph(node_type, ninv, edge_index, batch))
    return embeddings[0] if len(embeddings) == 1 else torch.cat(embeddings, dim=0)


def graph_store_for(store: GraphStore, data: SplitTensors, design_idx: Tensor) -> GraphStore:
    """Restrict physical graph access to the designs belonging to one split."""
    ids = sorted(set(design_idx.tolist()))
    if not ids or ids[0] < 0 or ids[-1] >= len(data.designs):
        raise ValueError("empty or out-of-range design indices")
    return {data.designs[i]: store[data.designs[i]] for i in ids}


def encode_split_designs(model, store: GraphStore, data: SplitTensors,
                         design_idx: Tensor, device: torch.device,
                         n_chunks: int, with_grad: bool) -> Tensor:
    """Encode only active designs and return rows indexed by GLOBAL design ID.

    Inactive rows are zero placeholders, never encoded. index_copy preserves
    gradients into active embeddings. A training request may only use actual
    training designs, even if the caller accidentally supplies a larger store.
    Use data.train_design for training and the supplied design_idx for evaluation.
    """
    ids = sorted(set(design_idx.tolist()))
    if with_grad and not set(ids) <= set(data.train_design.tolist()):
        raise ValueError("held-out design requested during training")
    selected = graph_store_for(store, data, design_idx)
    active = encode_designs(model, selected, [data.designs[i] for i in ids],
                            device, n_chunks, with_grad)
    context = torch.enable_grad() if with_grad else torch.no_grad()
    with context:
        return active.new_zeros((len(data.designs), active.size(1))).index_copy(
            0, torch.tensor(ids, device=device), active)


# --------------------------------------------------------------------------- #
# train / evaluate -- TODO(學生): 這兩個函式是本作業的實作標的
# --------------------------------------------------------------------------- #
# TODO(學生): 實作 train_epoch()：一個 epoch 的訓練迴圈，回傳該 epoch 的平均訓練 MSE。
def train_epoch(
    model,
    optimizer,
    store: GraphStore,
    data: SplitTensors,
    recipe_table: Tensor,
    device: torch.device,
    n_chunks: int,
    is_graph_model: bool,
) -> float:
    """Implement the COMMON BASELINE protocol, returning mean training MSE.

    * model.train(); optimizer.zero_grad(set_to_none=True) ONCE per epoch.
    * n = data.train_y.numel(); order = torch.randperm(n); use BATCH_SIZE.
    * For graph models call encode_split_designs(model, store, data,
      data.train_design, device, n_chunks, with_grad=True) ONCE. It returns
      [len(data.designs), 2*emb_dim] with global indexing, but only training
      designs are encoded. store also physically excludes held-out designs.
    * For each minibatch idx, gather graph_emb rows with data.train_design[idx]
      on device (MLP uses None), recipe_table[data.train_syn[idx]].to(device),
      and data.train_y[idx].to(device). Compute F.mse_loss of predictions/targets.
    * For BOTH GNN and recipe-only MLP accumulate batch_loss * idx.numel() / n.
      Backpropagate the sum ONCE, then optimizer.step() ONCE for the whole epoch.
      Do not detach the graph embeddings or update parameters between batches.
    * Return the detached sample-weighted loss as a Python float.

    More minibatch optimizer steps are an extension experiment, not this baseline.
    Holding autograd graphs until backward needs memory; n_chunks alone does not
    release them. Shared graph encoding avoids repeating identical graph work.
    """
    raise NotImplementedError("TODO(學生): 實作 train_epoch()")


# TODO(學生): 實作 evaluate()：對整個 split 做推論，回傳 (predictions, targets)。
@torch.no_grad()
def evaluate(
    model,
    store: GraphStore,
    data: SplitTensors,
    design_idx: Tensor,
    syn_idx: Tensor,
    target: Tensor,
    recipe_table: Tensor,
    device: torch.device,
    n_chunks: int,
    is_graph_model: bool,
) -> Tuple[Tensor, Tensor]:
    """Return ``(predictions, targets)`` for one split, in normalized space.

    Contract
    --------
    * ``model.eval()``; the decorator already disables gradients.
    * For graph models call encode_split_designs(model, store, data,
      design_idx, device, n_chunks, with_grad=False). Only this split's active
      designs are encoded; output rows retain global design indexing.
      For the recipe-only baseline pass None as the graph embedding.
    * Walk the split in chunks of ``EVAL_BATCH_SIZE``: take
      ``recipe_table[syn_idx[sl]]``, gather the graph rows with
      ``graph_emb.index_select(0, design_idx[sl].to(device))`` (graph models
      only) and call ``model.predict``.
    * Both returned tensors live in normalized-target space; predictions are
      moved to CPU and ``target`` is returned unchanged, so ``main`` can feed
      them straight into :func:`metrics`.
    """
    raise NotImplementedError("TODO(學生): 實作 evaluate()")


def metrics(pred: Tensor, target: Tensor) -> Tuple[float, float, float]:
    """MSE, MAE and R^2 in normalized-target space."""
    if pred.shape != target.shape or pred.ndim != 1 or not pred.numel():
        raise ValueError("predictions and targets must be nonempty matching 1-D tensors")
    if not bool(torch.isfinite(pred).all() and torch.isfinite(target).all()):
        raise ValueError("non-finite predictions or targets")
    mse = float(F.mse_loss(pred, target))
    mae = float((pred - target).abs().mean())
    r2 = float(r2_score(target.numpy(), pred.numpy())) if target.numel() > 1 else float("nan")
    return mse, mae, r2


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["set1", "set2"], required=True)
    parser.add_argument("--model", choices=["gcn", "sage", "gat", "mlp"], required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="cpu")
    parser.add_argument("--graph-chunks", type=int, default=2)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=2,
        help="run validation every N epochs (the final epoch is always validated)",
    )
    parser.add_argument("--outdir", type=str, default="results")
    args = parser.parse_args(argv)
    for key in ("epochs", "patience", "graph_chunks", "eval_every"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    return args


def resolve_device(name: str) -> torch.device:
    """``auto`` -> MPS when available, else CPU."""
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps requested but MPS is not available")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    return torch.device(name)


def set_seeds(seed: int) -> None:
    """Seed every RNG used by the pipeline."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    set_seeds(args.seed)
    device = resolve_device(args.device)
    is_graph_model = args.model != "mlp"

    graphs = load_design_graphs()
    store = move_graphs_to_device(graphs, device)
    stats = load_synthesis_statistics()
    recipe_table = load_recipe_table()
    data = apply_smoke_limit(build_split(args.split, stats))

    train_store = graph_store_for(store, data, data.train_design) if is_graph_model else {}
    val_store = graph_store_for(store, data, data.val_design) if is_graph_model else {}
    test_store = graph_store_for(store, data, data.test_design) if is_graph_model else {}
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.split}_{args.model}_seed{args.seed}"
    if any((outdir / (stem + ext)).exists() for ext in (".json", ".best.pt", ".predictions.csv")):
        raise FileExistsError(f"run already exists: {stem}; choose a new --outdir")
    model = build_model(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    optimizer_steps = [0]
    def record_step(*_):
        optimizer_steps[0] += 1
    optimizer.register_step_post_hook(record_step)

    # Historical reference only: zero assumes the all-outcome design normalizer.
    null_baseline = float((data.test_y.double() ** 2).mean())

    print(
        f"[train] split={args.split} model={args.model} seed={args.seed} device={device.type} "
        f"designs={len(data.designs)} train={data.train_y.numel()} val={data.val_y.numel()} "
        f"test={data.test_y.numel()}",
        flush=True,
    )

    started = time.perf_counter()
    best_val = float("inf")
    best_epoch = 0
    best_state: Optional[dict] = None
    epochs_run = 0

    try:
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            steps_before = optimizer_steps[0]
            train_mse = train_epoch(
                model,
                optimizer,
                train_store,
                data,
                recipe_table,
                device,
                args.graph_chunks,
                is_graph_model,
            )
            if optimizer_steps[0] - steps_before != 1:
                raise ValueError("common baseline requires exactly one optimizer.step() per epoch for every model")
            if not math.isfinite(train_mse):
                raise ValueError("non-finite training MSE")
            epochs_run = epoch

            # Validation is the expensive part (full design forward + head), so
            # it only runs every --eval-every epochs, and on the final epoch.
            should_eval = (epoch % max(1, args.eval_every) == 0) or (epoch == args.epochs)
            if should_eval:
                model.eval()
                val_pred, val_target = evaluate(
                    model,
                    val_store,
                    data,
                    data.val_design,
                    data.val_syn,
                    data.val_y,
                    recipe_table,
                    device,
                    args.graph_chunks,
                    is_graph_model,
                )
                if not torch.equal(val_target, data.val_y):
                    raise ValueError("evaluate must return the supplied validation targets unchanged")
                val_mse, _, _ = metrics(val_pred, val_target)
                if val_mse < best_val - 1e-6:
                    best_val = val_mse
                    best_epoch = epoch
                    best_state = copy.deepcopy(
                        {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
                    )
                print(
                    f"[train] epoch {epoch:3d}/{args.epochs} train_mse={train_mse:.4f} "
                    f"val_mse={val_mse:.4f} best={best_val:.4f}@{best_epoch} "
                    f"({time.perf_counter() - epoch_start:.1f}s)",
                    flush=True,
                )
                if epoch - best_epoch >= args.patience:
                    print(f"[train] early stopping after {epoch} epochs", flush=True)
                    break
            else:
                print(
                    f"[train] epoch {epoch:3d}/{args.epochs} train_mse={train_mse:.4f} "
                    f"val_mse=-- ({time.perf_counter() - epoch_start:.1f}s)",
                    flush=True,
                )
    except (RuntimeError, NotImplementedError) as exc:
        if device.type == "mps":
            print(
                "[train] MPS runtime error:\n"
                f"  {type(exc).__name__}: {exc}\n"
                "Rerun the same command with --device cpu.",
                file=sys.stderr,
                flush=True,
            )
            return 3
        raise

    if best_state is None:
        raise RuntimeError("no finite validation checkpoint was selected")
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    test_pred, test_target = evaluate(
        model,
        test_store,
        data,
        data.test_design,
        data.test_syn,
        data.test_y,
        recipe_table,
        device,
        args.graph_chunks,
        is_graph_model,
    )
    if not torch.equal(test_target, data.test_y):
        raise ValueError("evaluate must return the supplied test targets unchanged")
    test_mse, test_mae, test_r2 = metrics(test_pred, test_target)
    elapsed = time.perf_counter() - started

    manifest_hash = hashlib.sha256(json.dumps(data.manifest, sort_keys=True).encode()).hexdigest()
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PACKAGE_DIR, text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PACKAGE_DIR, text=True))
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_sha, git_dirty = None, None
    versions = {name: importlib.metadata.version(name)
                for name in ("torch", "torch-geometric", "numpy", "pandas", "scikit-learn")}
    source_hash = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (PACKAGE_DIR / "train.py", PACKAGE_DIR / "models.py", PACKAGE_DIR / "prepare_data.py", PACKAGE_DIR / "protocol.py")}
    per_design = {}
    for idx in sorted(set(data.test_design.tolist())):
        mask = data.test_design == idx
        mse, mae, r2 = metrics(test_pred[mask], test_target[mask])
        per_design[data.designs[idx]] = {"n": int(mask.sum()), "mse": mse, "mae": mae, "r2": r2}
    result = {
        "protocol_version": PROTOCOL_VERSION,
        "normalization": NORMALIZATION,
        "optimization": OPTIMIZATION,
        "smoke": "smoke_limit" in data.manifest,
        "manifest_sha256": manifest_hash,
        "manifest": data.manifest,
        "config": vars(args),
        "versions": {"python": platform.python_version(), **versions},
        "runtime": {"platform": platform.platform(), "machine": platform.machine(),
                    "torch_num_threads": torch.get_num_threads(),
                    "torch_num_interop_threads": torch.get_num_interop_threads()},
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "source_sha256": source_hash,
        "graph_cache_sha256": hashlib.sha256((OPENABC_DIR / "design_graphs.pt").read_bytes()).hexdigest(),
        "per_design": per_design,
        "checkpoint": stem + ".best.pt",
        "predictions": stem + ".predictions.csv",
        "split": args.split,
        "model": args.model,
        "seed": args.seed,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "val_mse": best_val,
        "test_mse": test_mse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "null_baseline_mse": null_baseline,
        "elapsed_sec": round(elapsed, 2),
        "device": device.type,
    }
    torch.save({"model_state_dict": best_state, "best_epoch": best_epoch,
                "metadata": {k: v for k, v in result.items() if k != "per_design"}}, outdir / result["checkpoint"])
    with (outdir / result["predictions"]).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["design", "syn_id", "target_normalized", "prediction_normalized"])
        writer.writerows((data.designs[d], syn, y, pred) for d, syn, y, pred in zip(
            data.test_design.tolist(), data.test_syn.tolist(), test_target.tolist(), test_pred.tolist()))
    out_path = outdir / (stem + ".json")
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    print(
        f"[result] {args.split}/{args.model}/seed{args.seed} device={device.type} "
        f"epochs={epochs_run} best_epoch={best_epoch} val_mse={best_val:.4f} "
        f"test_mse={test_mse:.4f} test_mae={test_mae:.4f} test_r2={test_r2:.4f} "
        f"null={null_baseline:.4f} elapsed={elapsed:.1f}s -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
