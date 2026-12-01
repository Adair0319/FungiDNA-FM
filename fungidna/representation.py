from __future__ import annotations

from pathlib import Path

import numpy as np

from fungidna.data.tokenizer import PAD_ID, VARIANT_TOKEN_TYPE, DualTokenizer
from fungidna.invoke.handlers.base import (
    VARIANTS,
    WeightLoader,
    default_device,
    load_checkpoint,
)

_VARIANT_TOKEN_TYPE = VARIANT_TOKEN_TYPE

REPRESENTATION_LAYER_INDEX = 7


class RepresentationModel:

    def __init__(
        self,
        variant: str = "unigram",
        tokenizer_path=None,
        backbone_path=None,
        device=None,
        batch_size: int = 8,
    ):
        name = str(variant).strip().lower()
        if name not in _VARIANT_TOKEN_TYPE:
            raise ValueError(
                f"unknown variant {variant!r}; supported: {', '.join(VARIANTS)}"
            )
        self.variant = name
        self.token_type = _VARIANT_TOKEN_TYPE[name]
        self.batch_size = max(1, int(batch_size))

        import torch

        from fungidna.model.config import FungiDNAConfig
        from fungidna.model.striped_mamba import StripedMambaBackbone

        loader = WeightLoader()
        self.tokenizer_path = Path(
            tokenizer_path if tokenizer_path is not None else loader.resolve_tokenizer()
        )
        self.backbone_path = Path(
            backbone_path
            if backbone_path is not None
            else loader.resolve_backbone(variant=self.variant)
        )
        self.device = torch.device(device) if device is not None else default_device()

        self.tokenizer = DualTokenizer(str(self.tokenizer_path))
        self.backbone = StripedMambaBackbone(FungiDNAConfig())
        skip = () if self.variant == "snt" else ("nt_embed",)
        load_checkpoint(
            self.backbone,
            self.backbone_path,
            unwrap=None,
            skip_size_mismatch=skip,
            device=self.device,
        )
        self.backbone.eval()

        self._layer_output = None
        self.backbone.layers[REPRESENTATION_LAYER_INDEX].register_forward_hook(
            self._capture_layer_output
        )

    def _capture_layer_output(self, module, inputs, output):
        self._layer_output = output

    @property
    def last_layer_output(self):
        if self._layer_output is None:
            raise RuntimeError("no forward pass has been run yet")
        return self._layer_output

    def embed(self, sequences):
        single = isinstance(sequences, str)
        seqs = [sequences] if single else list(sequences)
        if not seqs:
            raise ValueError("no sequences provided")
        cleaned = [self._clean(s) for s in seqs]
        vectors = [None] * len(cleaned)
        for indices in self._equal_length_groups(cleaned):
            for idx, vec in zip(indices, self._forward_group(
                [cleaned[i] for i in indices]
            )):
                vectors[idx] = vec
        out = np.asarray(vectors, dtype=np.float32)
        return out[0] if single else out

    def _clean(self, seq) -> str:
        if not isinstance(seq, str):
            raise ValueError(f"sequence must be a string, got {type(seq).__name__}")
        text = seq.strip().upper()
        if not text:
            raise ValueError("empty sequence")
        return text

    def _encode(self, seq: str):
        if self.variant == "snt":
            return self.tokenizer.encode_single_nt(seq, add_cls=False)
        return self.tokenizer.encode_bpe(seq, add_cls=False)

    def _equal_length_groups(self, seqs):
        by_length = {}
        for index, seq in enumerate(seqs):
            by_length.setdefault(len(self._encode(seq)), []).append(index)
        groups = []
        for length in sorted(by_length):
            indices = by_length[length]
            for start in range(0, len(indices), self.batch_size):
                groups.append(indices[start:start + self.batch_size])
        return groups

    def _forward_group(self, seqs):
        import torch

        ids = [self._encode(s) for s in seqs]
        max_len = max(len(x) for x in ids)
        padded = torch.full((len(ids), max_len), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(ids), max_len), dtype=torch.float32)
        for i, row in enumerate(ids):
            padded[i, : len(row)] = torch.tensor(row, dtype=torch.long)
            mask[i, : len(row)] = 1.0
        padded = padded.to(self.device)
        mask = mask.to(self.device)

        amp_device = self.device.type
        amp_dtype = torch.bfloat16 if amp_device == "cuda" else torch.float32
        self._layer_output = None
        with torch.no_grad(), torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
            self.backbone(padded, token_type=self.token_type, add_cls=False)
        hidden = self._layer_output
        if hidden is None:
            raise RuntimeError(
                f"layer {REPRESENTATION_LAYER_INDEX} output was not captured"
            )

        hidden = hidden.float()
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
            dim=1, keepdim=True
        ).clamp(min=1e-9)
        return pooled.cpu().numpy().astype(np.float32)
