"""Model registry for learn/run.py: name -> class(cardinalities, n_dense, n_tasks, **kw)."""
from learn.models.dcn import DCN
from learn.models.fibinet import FiBiNet
from learn.models.fm import DeepFM
from learn.models.lhuc import LHUC
from learn.models.mmoe import MMoE
from learn.models.shared_bottom import SharedBottom

MODELS = {
    "shared_bottom": SharedBottom,  # E1.1
    "mmoe": MMoE,  # E1.3
    "deepfm": DeepFM,  # E2.1
    "dcn": DCN,  # E2.2
    "lhuc": LHUC,  # E2.3
    "fibinet": FiBiNet,  # E2.4
}
