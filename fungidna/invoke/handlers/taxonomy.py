import json
from pathlib import Path

import torch
import torch.nn as nn

from ..inputs import taxonomy_windows
from ..report import Report
from ..request import Task
from ..sequence import read_sequences
from ..validation import check_task_variant
from .base import TaskHandler, WeightLoader, load_checkpoint, normalize_variant

_DEFAULT_RANK = "phylum"

_RANK_NUM_CLASSES = {"phylum": 6}

_LABEL_MAP_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "taxonomy"


def load_label_map(rank):
    path = _LABEL_MAP_DIR / f"{rank}_label_map.json"
    with open(path) as fh:
        name_to_id = json.load(fh)
    id_to_name = {int(v): k for k, v in name_to_id.items()}
    return name_to_id, id_to_name


class _TaxonomyHead(nn.Module):

    def __init__(self, num_classes, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class TaxonomyHandler(TaskHandler):
    task = Task.TAXONOMY

    def __init__(self, loader=None):
        self.loader = loader or WeightLoader()

    def run(self, request):
        variant = normalize_variant(getattr(request, "variant", "unigram"))
        check_task_variant(self.task.value, variant)
        rank = str(getattr(request, "rank", None) or _DEFAULT_RANK).strip().lower()
        backbone_ckpt = self.loader.resolve_backbone(variant=variant)
        head_ckpt = self.loader.resolve(self.task.value, rank=rank, variant=variant)
        tokenizer_path = self.loader.resolve_tokenizer()

        from fungidna.model.config import FungiDNAConfig
        from fungidna.model.striped_mamba import StripedMambaBackbone
        from fungidna.data.tokenizer import DualTokenizer

        tok = DualTokenizer(str(tokenizer_path))
        config = FungiDNAConfig()
        backbone = StripedMambaBackbone(config)
        load_checkpoint(backbone, backbone_ckpt, unwrap=None, skip_size_mismatch=("nt_embed",))
        backbone.eval()
        device = next(backbone.parameters()).device

        num_classes = _RANK_NUM_CLASSES.get(rank)
        if num_classes is None:
            state = torch.load(head_ckpt, map_location="cpu", weights_only=True)
            num_classes = state["net.4.weight"].shape[0]
        head = _TaxonomyHead(num_classes=num_classes)
        load_checkpoint(head, head_ckpt, unwrap=None)
        head.eval()

        _, id_to_name = load_label_map(rank)
        windows = {}
        skipped = {}
        with torch.no_grad():
            for header, seq in read_sequences(request.file_path):
                kept, dropped = taxonomy_windows(seq)
                if dropped:
                    skipped[header] = dropped
                predictions = []
                for start, end in kept:
                    window = seq[start:end]
                    ids = tok.encode_bpe(window, add_cls=True)
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                        hidden = backbone(x, token_type=0)
                        pooled = hidden.mean(dim=1)
                    logits = head(pooled.float())
                    label = int(logits.argmax(dim=1).item())
                    predictions.append({"start": start, "end": end, "label": label,
                                        "label_named": id_to_name.get(label)})
                if predictions:
                    windows[header] = predictions
        return Report(task=request.task, file_path=request.file_path, status="ok",
                      results={"rank": rank, "windows": windows, "skipped": skipped})
