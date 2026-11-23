"""Consolidate the OpenABC-D initial AIG graphs into a single cache file.

OpenABC-D ships one zipped PyTorch Geometric ``Data`` object per design
(``<design>_syn0_step0.pt.zip``) describing the *initial* AIG.  Every one of the
1500 synthesis recipes for that design is applied to this same graph, so the
graphs can be extracted once and reused for all 1500 x 27 samples.

Running this script:

1. unzips every ``*_syn0_step0.pt.zip`` in memory,
2. extracts ``node_type``, ``num_inverted_predecessors``, ``edge_index``, ``edge_type`` and
   ``desName`` while checking dataset integrity (node counts, edge indices,
   recipe vectors),
3. writes ``openabc_data/design_graphs.pt``.

``load_design_graphs`` is the shared loader used by student research code so the
extraction logic exists in exactly one place.
"""

from __future__ import annotations

import pickle
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, Iterable

import torch

# --- paths (all relative to the repository root, i.e. the parent of this dir) ---
PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parent
OPENABC_DIR = PROJECT_ROOT / "openabc_data"

# Official download puts the graphs both directly under ``openabc_data/processed``
# and, in this checkout, under ``openabc_data/OPENABC2_DATASET/processed``.
PROCESSED_DIRS = (
    OPENABC_DIR / "processed",
    OPENABC_DIR / "OPENABC2_DATASET" / "processed",
)
CACHE_FILE = OPENABC_DIR / "design_graphs.pt"
SYNTH_ID2VEC_FILE = OPENABC_DIR / "synthID2Vec.pickle"

GRAPH_PATTERN = re.compile(r"^(?P<design>.+)_syn(?P<syn_id>\d+)_step0\.pt\.zip$")

GraphDict = Dict[str, Dict[str, torch.Tensor]]


def validate_edge_types(graph: Dict[str, torch.Tensor]) -> None:
    """Official edges point from receiving gate to its signal source.

    edge_type[i] describes edge_index[:, i]: 0=original, 1=inverted.
    Summing flags at receiving gates must reproduce ninv exactly.
    """
    edges, flags, ninv = (graph[k] for k in ("edge_index", "edge_type", "ninv"))
    if flags.dtype != torch.long or flags.shape != (edges.size(1),):
        raise ValueError("edge_type must be int64 with one value per edge")
    if not bool(((flags == 0) | (flags == 1)).all()):
        raise ValueError("edge_type must contain only 0 or 1")
    counts = torch.zeros_like(ninv)
    counts.index_add_(0, edges[0], flags)
    if not torch.equal(counts, ninv):
        raise ValueError("edge_type does not reproduce inverted predecessor counts")


def find_graph_zips() -> Dict[str, Path]:
    """Return ``{design: zip_path}`` for every packaged step-0 AIG."""
    zips: Dict[str, Path] = {}
    for directory in PROCESSED_DIRS:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*_syn0_step0.pt.zip")):
            match = GRAPH_PATTERN.match(path.name)
            if match is None:
                continue
            # The first configured directory wins if a design appears twice.
            zips.setdefault(match.group("design"), path)
    return zips


def load_synth_id2vec() -> Dict[int, list]:
    """Recipe lookup table: ``synID -> [20 op codes]``."""
    # Plain Python pickle (not a torch archive), so use the pickle module.
    with open(SYNTH_ID2VEC_FILE, "rb") as handle:
        return pickle.load(handle)


def _load_data_object(zip_path: Path):
    """Load the single ``Data`` object stored inside ``zip_path``.

    ``weights_only=False`` is required because these files are PyG 1.x-era
    pickles; the resulting object keeps its attributes in ``__dict__`` (PyG 2.7
    would only look at a newer ``_store``), hence all access below goes through
    ``vars(data)``.
    """
    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".pt")]
        if len(names) != 1:
            raise RuntimeError(f"{zip_path.name}: expected 1 .pt member, found {names}")
        with archive.open(names[0]) as handle:
            return torch.load(handle, weights_only=False)


def extract_design_graphs(verify: bool = True) -> GraphDict:
    """Read every design's initial AIG and optionally run integrity checks.

    Integrity checks (all must pass):
      * ``desName`` inside the pickle equals the design encoded in the filename;
      * the stored graph is recipe 0 / step 0;
      * ``len(node_type) == data['__num_nodes__'] == len(num_inverted_predecessors)``;
      * every ``edge_index`` endpoint is a valid node id;
      * the ``synVec`` stored in the graph matches ``synthID2Vec.pickle``.
    """
    zips = find_graph_zips()
    if not zips:
        raise FileNotFoundError(
            "no *_syn0_step0.pt.zip found in " + ", ".join(str(d) for d in PROCESSED_DIRS)
        )
    synth_id2vec = load_synth_id2vec() if verify else {}

    graphs: GraphDict = {}
    failures: list[str] = []
    for design, zip_path in zips.items():
        data = _load_data_object(zip_path)
        # PyG 2.7 exposes some attributes (e.g. edge_index) as properties that
        # expect a new-style store, so read the raw 1.x-era dict instead.
        attrs = vars(data)

        node_type = attrs["node_type"].to(torch.long).contiguous()
        ninv = attrs["num_inverted_predecessors"].to(torch.long).contiguous()
        edge_index = attrs["edge_index"].to(torch.long).contiguous()
        edge_type = attrs["edge_type"].to(torch.long).contiguous()

        problems: list[str] = []
        if verify:
            num_nodes = attrs.get("__num_nodes__", node_type.numel())
            des_name = list(attrs.get("desName", []))
            syn_id = int(list(attrs.get("synID", [-1]))[0])
            step_id = int(list(attrs.get("stepID", [-1]))[0])
            syn_vec = [int(v) for v in attrs.get("synVec", torch.empty(0)).tolist()]

            if des_name and des_name[0] != design:
                problems.append(f"desName {des_name[0]!r} != filename design {design!r}")
            if syn_id != 0:
                problems.append(f"synID {syn_id} != 0")
            if step_id != 0:
                problems.append(f"stepID {step_id} != 0")
            if node_type.numel() != num_nodes or ninv.numel() != num_nodes:
                problems.append(
                    f"node count mismatch: node_type={node_type.numel()} "
                    f"ninv={ninv.numel()} __num_nodes__={num_nodes}"
                )
            if edge_index.numel() and int(edge_index.max()) >= node_type.numel():
                problems.append(
                    f"edge_index max {int(edge_index.max())} out of range for {node_type.numel()} nodes"
                )
            expected = list(synth_id2vec.get(syn_id, []))
            if expected and syn_vec != expected:
                problems.append("stored synVec does not match synthID2Vec.pickle")

        status = "PASS" if not problems else "FAIL"
        print(
            f"[prepare_data] {design:<14s} {status}  nodes={node_type.numel():>7d} "
            f"edges={edge_index.size(1):>8d}",
            flush=True,
        )
        if problems:
            failures.append(f"{design}: " + "; ".join(problems))
            continue

        graphs[design] = {
            "node_type": node_type,
            "ninv": ninv,
            "edge_index": edge_index,
            "edge_type": edge_type,
        }

        validate_edge_types(graphs[design])

    if failures:
        raise RuntimeError("integrity check failed:\n  " + "\n  ".join(failures))
    return graphs


def load_design_graphs(force: bool = False) -> GraphDict:
    """Return ``{design: {'node_type', 'ninv', 'edge_index', 'edge_type'}}``.

    Regenerates ``openabc_data/design_graphs.pt`` when it is missing, lacks edge_type (or when
    ``force`` is set), so student research code needs no separate preparation step.
    """
    if CACHE_FILE.exists() and not force:
        cached = torch.load(CACHE_FILE, weights_only=False)
        if isinstance(cached, dict) and cached and all("edge_type" in g for g in cached.values()):
            return cached
    graphs = extract_design_graphs(verify=True)
    torch.save(graphs, CACHE_FILE)
    print(f"[prepare_data] wrote {CACHE_FILE} ({len(graphs)} designs)", flush=True)
    return graphs


def main(argv: Iterable[str] | None = None) -> int:
    """CLI entry point: extract, verify, and cache the 27 design graphs."""
    del argv  # no options yet
    try:
        graphs = load_design_graphs(force=True)
    except RuntimeError as exc:
        print(f"[prepare_data] FAILED: {exc}", file=sys.stderr)
        return 1
    total_nodes = sum(int(g["node_type"].numel()) for g in graphs.values())
    print(f"[prepare_data] OK: {len(graphs)} designs, {total_nodes} AIG nodes cached")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
