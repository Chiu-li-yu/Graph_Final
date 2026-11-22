"""Training pipeline for the OpenABC-D graph-level QoR regression benchmark.

**Student skeleton** -- this file is handed out as part of the final project.
Most of the pipeline is provided and must not be rewritten:

Provided (already implemented)
------------------------------
* data loading / official splits / per-design target normalization
  (:func:`build_split` and friends);
* graph caching helpers (:func:`collate_chunk`, :func:`encode_designs`);
* metrics, seeding, device selection, CLI parsing;
* :func:`main`: training loop, validation/early stopping, null baseline,
  best-checkpoint restore, result JSON writing and the MPS error fallback.

To implement (TODO)
-------------------
* :func:`train_epoch` -- one training epoch;
* :func:`evaluate` -- full-split inference;
* the model classes in :mod:`models`.

The shared evaluation protocol is fixed -- do not change the official CSVs,
the per-design normalization (mean/std over all 1500 recipes), the target
variable (``numNodes``), the validation carve-out, the metric definitions or
the seeds.  Model architecture, features, hyper-parameters and the training
schedule are where you are expected to experiment.

Task
----
Given (a) the *initial* AIG of a hardware design and (b) a 20-step
logic-synthesis recipe (op codes 0..6), predict the final AIG node count after
the recipe is applied.  Targets are normalized per design with the mean/std of
that design's 1500 recipe outcomes (the official OpenABC-D protocol).

Benchmark splits (official CSVs)
--------------------------------
set1  "new recipes on seen designs": train synIDs 0-999, test 1000-1499, 27 designs.
set2  "unseen designs": train 18 designs, test 9 held-out designs, all recipes.

Efficiency hint
---------------
A design graph can have up to ~140k nodes and every recipe for that design
shares the same graph.  Re-running the GNN for every one of the ~24k training
samples per epoch would repeat the same expensive forward pass (up to 1000
times per design).  The intended structure is therefore:

1. encode every design graph **once per epoch** with
   :func:`encode_designs` (and ``model.encode_graph``);
2. slice the resulting ``[num_designs, 2*emb_dim]`` tensor per minibatch and
   call ``model.predict``, which only runs the cheap recipe encoder + head.

With this split a full epoch backpropagates through the graph once, so the
epoch's weighted minibatch losses are accumulated into a single scalar and
``backward`` runs once (one Adam step per epoch).  The naive alternative --
re-running the graph forward inside every minibatch -- is still correct and
passes the tests, but is roughly an order of magnitude slower.

Determinism
-----------
All RNGs are seeded (``--seed``) and the data order is fully determined by the
seed, so repeated runs on CPU are reproducible.  MPS uses nondeterministic
fused kernels, so small run-to-run differences on Apple GPUs are expected.

Environment variables
---------------------
OPENABC_SMOKE_LIMIT
    Debug-only escape hatch: when set to an integer ``n``, the training split
    (and proportionally the validation split) is subsampled to ~``n`` samples
    and the test set is left untouched.  Unused (and unset) for real runs, so
    full runs are never limited.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import random
import re
import sys
import time
from dataclasses import dataclass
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

DATASET_DIR = OPENABC_DIR / "root" / "OPENABC2_DATASET"
STATS_FILE = DATASET_DIR / "synthesisStatistics.pickle"
SYNTH_ID2VEC_FILE = OPENABC_DIR / "synthID2Vec.pickle"

RECIPE_LEN = 20
NUM_RECIPES = 1500
TARGET_INDEX = 0  # synthesisStatistics layout: [numNodes, depth, misc, area, delay]
BATCH_SIZE = 2048
VAL_EVERY = 10  # every 10th training sample becomes validation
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
    table = torch.zeros(NUM_RECIPES, RECIPE_LEN, dtype=torch.long)
    for syn_id, ops in raw.items():
        if 0 <= int(syn_id) < NUM_RECIPES and len(ops) == RECIPE_LEN:
            table[int(syn_id)] = torch.tensor(ops, dtype=torch.long)
    return table


def build_split(split: str, stats: Dict[str, List[List[float]]]) -> SplitTensors:
    """Build train/val/test index tensors with per-design normalized targets.

    Normalization uses the mean/std over ALL 1500 recipes of a design (not just
    the recipes that happen to be in the training split), matching the official
    ``computeMeanAndVarianceOfTargets`` / ``addNormalizedTargets`` helpers.
    """
    train_designs, train_syn = read_dataset_csv(DATASET_DIR / f"train_data_{split}.csv")
    test_designs, test_syn = read_dataset_csv(DATASET_DIR / f"test_data_{split}.csv")

    designs = sorted(set(train_designs) | set(test_designs))
    for design in designs:
        if design not in stats:
            raise KeyError(f"design {design!r} missing from {STATS_FILE.name}")

    design_to_idx = {design: i for i, design in enumerate(designs)}
    normalizers: Dict[str, Tuple[float, float]] = {}
    for design in designs:
        counts = np.asarray(stats[design][TARGET_INDEX], dtype=np.float64)
        if counts.shape[0] != NUM_RECIPES:
            raise ValueError(f"{design}: expected {NUM_RECIPES} target values, got {counts.shape[0]}")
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

    # Validation carve-out: every 10th sample of the official training list.
    val_mask = torch.arange(train_y.numel()) % VAL_EVERY == 0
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
    )


def apply_smoke_limit(data: SplitTensors) -> SplitTensors:
    """Subsample train/val when ``OPENABC_SMOKE_LIMIT`` is set (debug only)."""
    raw = os.environ.get("OPENABC_SMOKE_LIMIT", "").strip()
    if not raw:
        return data
    limit = int(raw)
    if limit <= 0:
        return data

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
    n_chunks = max(1, min(n_chunks, len(designs)))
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
    embeddings: List[Tensor] = []
    context = torch.enable_grad() if with_grad else torch.no_grad()
    with context:
        for chunk in make_chunks(designs, n_chunks):
            node_type, ninv, edge_index, batch = collate_chunk(store, chunk, device)
            embeddings.append(model.encode_graph(node_type, ninv, edge_index, batch))
    return embeddings[0] if len(embeddings) == 1 else torch.cat(embeddings, dim=0)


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
    """Run one training epoch and return its mean training MSE (``float``).

    Contract
    --------
    * ``model.train()`` first.
    * Iterate over ``data.train_y`` (``n = data.train_y.numel()``) in batches of
      ``BATCH_SIZE``; use ``torch.randperm(n)`` for the epoch order.
    * Graph models (``is_graph_model=True``): encode **all** design graphs once
      per epoch via
      ``encode_designs(model, store, data.designs, device, n_chunks, with_grad=True)``,
      giving ``[num_designs, 2*emb_dim]``; for each batch slice the rows with
      ``graph_emb.index_select(0, data.train_design[idx].to(device))``, take
      ``recipe_table[data.train_syn[idx]].to(device)`` and compute
      ``F.mse_loss(model.predict(emb, recipe), data.train_y[idx].to(device))``.
      Do **not** re-run the GNN per minibatch: that is ~10x slower but still
      correct, so a naive version also passes.
    * Recipe-only baseline (``is_graph_model=False``): call
      ``model.predict(None, recipe)`` and take one ordinary optimizer step per
      minibatch.
    * Return the sample-weighted mean MSE over the epoch (normalized space) as
      a Python ``float`` so that ``main`` can log it.

    Hints
    -----
    With the shared graph forward, accumulate the weighted minibatch losses
    (``batch_loss * idx.numel() / n``) and backpropagate their sum once at the
    end of the epoch, then ``optimizer.step()``.  Remember
    ``optimizer.zero_grad(set_to_none=True)``.  Keep the model in training mode
    for the whole epoch.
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
    * For graph models encode **all** graphs in ``data.designs`` once with
      ``encode_designs(..., with_grad=False)``; for the recipe-only baseline
      pass ``None`` as the graph embedding.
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
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--graph-chunks", type=int, default=2)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=2,
        help="run validation every N epochs (the final epoch is always validated)",
    )
    parser.add_argument("--outdir", type=str, default="results")
    return parser.parse_args(argv)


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

    model = build_model(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    # Trivial baseline in normalized space: always predict 0.0 (= the design mean).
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
            train_mse = train_epoch(
                model,
                optimizer,
                store,
                data,
                recipe_table,
                device,
                args.graph_chunks,
                is_graph_model,
            )
            epochs_run = epoch

            # Validation is the expensive part (full design forward + head), so
            # it only runs every --eval-every epochs, and on the final epoch.
            should_eval = (epoch % max(1, args.eval_every) == 0) or (epoch == args.epochs)
            if should_eval:
                val_pred, val_target = evaluate(
                    model,
                    store,
                    data,
                    data.val_design,
                    data.val_syn,
                    data.val_y,
                    recipe_table,
                    device,
                    args.graph_chunks,
                    is_graph_model,
                )
                val_mse = float(F.mse_loss(val_pred, val_target))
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

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    test_pred, test_target = evaluate(
        model,
        store,
        data,
        data.test_design,
        data.test_syn,
        data.test_y,
        recipe_table,
        device,
        args.graph_chunks,
        is_graph_model,
    )
    test_mse, test_mae, test_r2 = metrics(test_pred, test_target)
    elapsed = time.perf_counter() - started

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    result = {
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
    out_path = outdir / f"{args.split}_{args.model}_seed{args.seed}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")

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
