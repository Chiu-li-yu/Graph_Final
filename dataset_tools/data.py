"""Dataset readers and fixed splits; no model or training implementation."""
from __future__ import annotations
import hashlib
import math
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch
from torch import Tensor
if __package__:
    from .prepare_data import OPENABC_DIR, load_design_graphs
    from .protocol import PROTOCOL_VERSION, VALIDATION_SEED, NORMALIZATION
else:
    from prepare_data import OPENABC_DIR, load_design_graphs
    from protocol import PROTOCOL_VERSION, VALIDATION_SEED, NORMALIZATION


DATASET_DIR = OPENABC_DIR / "root" / "OPENABC2_DATASET"
STATS_FILE = DATASET_DIR / "synthesisStatistics.pickle"
SYNTH_ID2VEC_FILE = OPENABC_DIR / "synthID2Vec.pickle"

RECIPE_LEN = 20
NUM_RECIPES = 1500
TARGET_INDEX = 0  # Official layout: [AND gates, NOT edges, longest path, area, delay]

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
    """``design -> [AND gates, NOT edges, longest path, area, delay]``, each 1500 long."""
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



def validate_split_tables(data, stats, root=None):
    """Check provided CSV rows against official sources and fixed validation groups."""
    import pandas as pd
    root = Path(root) if root is not None else OPENABC_DIR / 'splits'
    for role in ('train','val','test'):
        frame = pd.read_csv(root/data.manifest['split']/(role+'.csv'))
        if list(frame.columns) != ['design','syn_id','and_count','label']:
            raise ValueError(f'{role}: invalid split table columns')
        ids=getattr(data,role+'_design').tolist()
        syns=getattr(data,role+'_syn').tolist()
        names=[data.designs[i] for i in ids]
        if frame['design'].tolist()!=names or frame['syn_id'].tolist()!=syns:
            raise ValueError(f'{role}: sample rows differ from fixed split')
        counts=[stats[name][0][syn] for name,syn in zip(names,syns)]
        if not np.array_equal(frame['and_count'].to_numpy(),np.asarray(counts)):
            raise ValueError(f'{role}: actual AND counts differ from source')
        if not np.allclose(frame['label'].to_numpy(),getattr(data,role+'_y').numpy(),rtol=0,atol=1e-7):
            raise ValueError(f'{role}: normalized labels differ from source')
