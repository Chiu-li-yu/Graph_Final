"""Shared recipe-encoder swap for plans A and B.

make_net(name) returns a subclass of experiment 3's QoRNet (gcn_ablation.QoRNet) whose recipe branch
is replaced by one of the encoders in encoders.py. The circuit side is unchanged, whichever of
QoRNet's three circuit encoders is used ("gcn": relational GCN, "hand": handcrafted graph features,
"none": recipe only); only the head's input width follows the recipe encoder's output size.
'mlp' is not handled here: callers use Orig, jimmy's original QoRNet, for it.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]   # this folder + repo root (gcn_ablation, openabc_experiments)
import torch
import torch.nn as nn
import gcn_ablation as G
from encoders import TFEnc, CNNEnc, BagEnc

ENC: dict[str, type[nn.Module]] = {"tf": TFEnc, "cnn": CNNEnc, "bag": BagEnc}
Orig = G.QoRNet   # kept before any caller monkeypatches G.QoRNet
ORIG_REC_DIM = 64  # output width of QoRNet's own recipe MLP (self.rec)
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # same fallback as gcn_ablation --device


def make_net(enc_name: str) -> type[nn.Module]:
    """QoRNet with its recipe branch replaced by ENC[enc_name].

    QoRNet stores the circuit-encoder kind in self.enc, so the recipe encoder lives in self.renc.
    """
    class QoRNetEnc(Orig):
        def __init__(self, n_rel: int, pool: str, enc: str = "gcn", n_feat: int = 0,
                     hid: int = 64, op_emb: int = 8, drop: float = 0.1) -> None:
            super().__init__(n_rel, pool, enc=enc, n_feat=n_feat, hid=hid, op_emb=op_emb, drop=drop)
            gdim = self.head[0].in_features - ORIG_REC_DIM   # circuit-embedding width: gcn/hand/none
            del self.op, self.rec
            self.renc = ENC[enc_name]()
            self.head = nn.Sequential(nn.Linear(gdim + self.renc.out_dim, 128), nn.ReLU(), nn.Dropout(drop),
                                      nn.Linear(128, 1))

        def embed(self, *args: torch.Tensor) -> torch.Tensor:
            if self.enc == "none":   # QoRNet reads the device from self.op, which was removed
                return torch.zeros(0, device=self.head[0].weight.device)
            return super().embed(*args)

        def predict(self, g_emb: torch.Tensor, recipes: torch.Tensor) -> torch.Tensor:
            return self.head(torch.cat([g_emb, self.renc(recipes)], 1)).squeeze(1)
    return QoRNetEnc
