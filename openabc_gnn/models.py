"""Models for the OpenABC-D graph-level QoR prediction benchmark.

Domain terms
------------
AIG
    And-Inverter Graph: the technology-independent netlist representation of a
    hardware design.  Every graph in this benchmark is the *initial* AIG of one
    design (``<design>_syn0_step0.pt``), so all recipes for a design share the
    same input graph.
recipe
    A 20-step logic-synthesis script.  Each step is one of 7 transformation op
    codes (0..6), e.g. balance / rewrite / refactor / resub / dc2 / ... The
    benchmark predicts the outcome of a recipe without running synthesis.
QoR
    Quality of Results.  Here the single regression target is the *final* AIG
    node count obtained after applying the recipe, normalized per design.

The models are deliberately small: the benchmark is about the graph/recipe
conditioning, not about model capacity.

Student version
---------------
Everything except :class:`NodeEncoder` is a TODO stub: read each docstring,
which states the required inputs, outputs and layer stack, then replace the
``raise NotImplementedError`` bodies.  Do **not** change the public signatures
or :func:`build_model` -- the training pipeline (:mod:`train`) and the shared
evaluation protocol rely on them.  :class:`NodeEncoder` is a complete worked
example of the expected style.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, global_max_pool, global_mean_pool

# --- required course baseline architecture; extension experiments may change it ---
EMB_DIM: int = 64
RECIPE_EMB_DIM: int = 32
RECIPE_HIDDEN: int = 128
RECIPE_LEN: int = 20
NUM_OPS: int = 7  # recipe op codes 0..6
NUM_NODE_TYPES: int = 3  # AIG node kinds: PI / internal AND / PO
NUM_INV_BUCKETS: int = 3  # num_inverted_predecessors in {0, 1, 2}
DROPOUT: float = 0.1


class NodeEncoder(nn.Module):
    """Embed the two discrete node attributes and fuse them into ``emb_dim``.

    ``node_type`` is a categorical AIG node kind, ``num_inverted_predecessors``
    is the count of inverted fan-ins and is also treated as a small
    categorical attribute, matching the original OpenABC-D data encoding.

    This class is a complete worked example: implement the remaining classes in
    the same style (constructor builds the layers, ``forward`` documents shapes).
    """

    def __init__(self, emb_dim: int = EMB_DIM) -> None:
        super().__init__()
        self.emb_type = nn.Embedding(NUM_NODE_TYPES, emb_dim)
        self.emb_ninv = nn.Embedding(NUM_INV_BUCKETS, emb_dim)
        self.proj = nn.Linear(2 * emb_dim, emb_dim)

    def forward(self, node_type: Tensor, ninv: Tensor) -> Tensor:
        """Return ``[N, emb_dim]`` node features."""
        return self.proj(torch.cat([self.emb_type(node_type), self.emb_ninv(ninv)], dim=-1))


# TODO(學生): 實作 _make_conv：依 kind 回傳 GCNConv / SAGEConv / GATConv。
def _make_conv(kind: str, emb_dim: int) -> nn.Module:
    """Build one message-passing layer of the requested family.

    Parameters
    ----------
    kind:
        ``"gcn"``, ``"sage"`` or ``"gat"``.
    emb_dim:
        Input *and* output feature width of the layer.

    Returns
    -------
    nn.Module
        ``GCNConv(emb_dim, emb_dim)`` for ``"gcn"``,
        ``SAGEConv(emb_dim, emb_dim)`` for ``"sage"``,
        ``GATConv(emb_dim, emb_dim, heads=4, concat=False)`` for ``"gat"``.
        ``heads=4, concat=False`` averages the four attention heads so the
        output width stays ``emb_dim``.

    Raise ``ValueError`` for any other ``kind`` (as the reference version does).
    """
    raise NotImplementedError("TODO(學生): 實作 _make_conv（GCNConv / SAGEConv / GATConv）")


# TODO(學生): 實作 GraphEncoder 的 __init__ 與 forward（3 層 conv + BatchNorm1d + mean/max pooling）。
class GraphEncoder(nn.Module):
    """3-layer message-passing encoder producing one vector per AIG.

    Layer stack for the required course baseline (extensions must be reported separately):

    * ``conv -> BatchNorm1d`` for every one of the ``num_layers`` layers;
    * ``ReLU`` **between** layers, and **no** activation after the last layer;
    * global pooling = ``cat([global_mean_pool(h, batch),
      global_max_pool(h, batch)], dim=-1)``.

    Constructor requirements
    ------------------------
    ``__init__`` should create (attribute names are free, the shapes are not):

    * ``NodeEncoder(emb_dim)`` to turn the discrete node attributes into
      ``[N, emb_dim]`` features;
    * ``nn.ModuleList`` of ``num_layers`` convolutions built with
      :func:`_make_conv`;
    * ``nn.ModuleList`` of ``num_layers`` ``nn.BatchNorm1d(emb_dim)`` layers.

    ``forward``
    -----------
    Input ``node_type`` / ``ninv`` are ``[N]`` integer tensors, ``edge_index``
    is ``[2, E]`` (nodes offset per graph by :func:`train.collate_chunk`) and
    ``batch`` is ``[N]`` mapping every node to its graph id.  Return
    ``[num_graphs, 2 * emb_dim]``.
    """

    def __init__(self, kind: str = "gcn", emb_dim: int = EMB_DIM, num_layers: int = 3) -> None:
        super().__init__()
        raise NotImplementedError("TODO(學生): 建立 NodeEncoder、convs 與 norms")

    def forward(
        self,
        node_type: Tensor,
        ninv: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> Tensor:
        """Encode a (possibly batched) AIG into ``[num_graphs, 2 * emb_dim]``.

        ``batch`` maps every node to its graph id inside the batch.
        """
        raise NotImplementedError("TODO(學生): 實作 GraphEncoder.forward")


# TODO(學生): 實作 RecipeEncoder 的 __init__ 與 forward（Embedding → flatten → Linear → ReLU）。
class RecipeEncoder(nn.Module):
    """Embed the 20-op synthesis recipe into a dense vector.

    Architecture
    ------------
    * ``nn.Embedding(NUM_OPS, RECIPE_EMB_DIM)``;
    * flatten the ``[B, RECIPE_LEN, RECIPE_EMB_DIM]`` embedding to
      ``[B, RECIPE_LEN * RECIPE_EMB_DIM]``;
    * ``nn.Linear(RECIPE_LEN * RECIPE_EMB_DIM, out_dim)`` followed by ``ReLU``.

    ``forward`` maps ``[B, 20]`` int64 op codes to ``[B, out_dim]``.
    """

    def __init__(self, out_dim: int = RECIPE_HIDDEN) -> None:
        super().__init__()
        raise NotImplementedError("TODO(學生): 建立 embedding 與 proj")

    def forward(self, recipe: Tensor) -> Tensor:
        """``[B, 20]`` op codes -> ``[B, out_dim]``."""
        raise NotImplementedError("TODO(學生): 實作 RecipeEncoder.forward")


# TODO(學生): 實作 HeadMLP（Linear → ReLU → Dropout(DROPOUT) → Linear(1)）。
class HeadMLP(nn.Module):
    """Regression head: Linear -> ReLU -> Dropout -> Linear(1).

    ``__init__`` builds
    ``nn.Sequential(Linear(in_dim, hidden), ReLU(), Dropout(DROPOUT),
    Linear(hidden, 1))``; ``forward`` returns the squeezed ``[B]`` prediction.
    """

    def __init__(self, in_dim: int, hidden: int = RECIPE_HIDDEN) -> None:
        super().__init__()
        raise NotImplementedError("TODO(學生): 建立回歸 head")

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError("TODO(學生): 實作 HeadMLP.forward")


# TODO(學生): 實作 GraphQoRModel（組合 GraphEncoder + RecipeEncoder + HeadMLP，維持兩段式 API）。
class GraphQoRModel(nn.Module):
    """AIG graph + recipe -> normalized final node count.

    The forward pass is split in two so that training can encode every active training design
    graph once per epoch and then reuse those embeddings across many cheap
    recipe batches:

    * :meth:`encode_graph` -- expensive, graph-side only;
    * :meth:`predict` -- cheap, head-side only.

    Constructor
    -----------
    * ``graph_encoder = GraphEncoder(kind, emb_dim)``;
    * ``recipe_encoder = RecipeEncoder(RECIPE_HIDDEN)``;
    * ``head = HeadMLP(2 * emb_dim + RECIPE_HIDDEN)``.

    Preserve this API in both baseline and extension experiments.
    The two-stage API is mandatory: the training loop calls ``encode_graph``
    once per active training design per epoch (with gradients retained) and then calls
    ``predict`` for every recipe minibatch, so ``predict`` must not re-run the
    GNN.
    """

    def __init__(self, kind: str = "gcn", emb_dim: int = EMB_DIM) -> None:
        super().__init__()
        raise NotImplementedError("TODO(學生): 建立 graph_encoder、recipe_encoder、head")

    def encode_graph(
        self,
        node_type: Tensor,
        ninv: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> Tensor:
        """Graph side: delegate to ``self.graph_encoder``; ``[num_graphs, 2*emb_dim]``."""
        raise NotImplementedError("TODO(學生): 實作 encode_graph")

    def predict(self, graph_emb: Tensor, recipe: Tensor) -> Tensor:
        """Combine precomputed graph embeddings with recipe embeddings.

        ``graph_emb`` is ``[B, 2 * emb_dim]``, ``recipe`` is ``[B, 20]``;
        concatenate the recipe encoding and pass the result through the head.
        Returns ``[B]`` in normalized-target space.
        """
        raise NotImplementedError("TODO(學生): 實作 predict")


# TODO(學生): 實作 RecipeOnlyMLP（無圖對照組：只把 recipe 餵進 RecipeEncoder + HeadMLP）。
class RecipeOnlyMLP(nn.Module):
    """No-graph baseline: predicts from the recipe alone.

    This is the control model of the benchmark -- it measures how much of the
    target is explained by the synthesis recipe without looking at the design.

    Constructor: ``recipe_encoder = RecipeEncoder(RECIPE_HIDDEN)`` and
    ``head = HeadMLP(RECIPE_HIDDEN)``.  ``predict`` ignores ``graph_emb``
    (``train.py`` passes ``None``) and maps ``[B, 20]`` recipes to ``[B]``.
    """

    def __init__(self) -> None:
        super().__init__()
        raise NotImplementedError("TODO(學生): 建立 recipe_encoder 與 head")

    def predict(self, graph_emb: Optional[Tensor], recipe: Tensor) -> Tensor:
        """Recipe-only prediction; ``graph_emb`` is ignored."""
        raise NotImplementedError("TODO(學生): 實作 RecipeOnlyMLP.predict")


def build_model(kind: str) -> nn.Module:
    """Instantiate one of {gcn, sage, gat, mlp}."""
    if kind == "mlp":
        return RecipeOnlyMLP()
    return GraphQoRModel(kind)
