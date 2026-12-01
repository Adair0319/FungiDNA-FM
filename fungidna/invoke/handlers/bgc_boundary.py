import torch

from ..inputs import check_bgc_window
from ..report import Report
from ..request import Task
from ..sequence import read_sequences
from ..validation import check_task_variant
from .base import TaskHandler, WeightLoader, load_checkpoint, normalize_variant


class BGCBoundaryHandler(TaskHandler):
    task = Task.BGC_BOUNDARY

    def __init__(self, loader=None):
        self.loader = loader or WeightLoader()

    def run(self, request):
        variant = normalize_variant(getattr(request, "variant", "unigram"))
        check_task_variant(self.task.value, variant)
        ckpt = self.loader.resolve(self.task.value, variant=variant)
        tokenizer_path = self.loader.resolve_tokenizer()

        from fungidna.model.config import FungiDNAConfig
        from fungidna.model.fungi_dna import FungiDNAForBGCBoundary
        from fungidna.data.tokenizer import DualTokenizer

        tok = DualTokenizer(str(tokenizer_path))
        model = FungiDNAForBGCBoundary(FungiDNAConfig(), num_outputs=2, token_type=0)
        load_checkpoint(model, ckpt, unwrap="model", skip_size_mismatch=("nt_embed",))
        model.eval()
        device = next(model.parameters()).device

        boundaries = {}
        skipped = {}
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            for header, seq in read_sequences(request.file_path):
                reason = check_bgc_window(seq)
                if reason is not None:
                    skipped[header] = reason
                    continue
                ids = tok.encode_bpe(seq, add_cls=True)
                x = torch.tensor([ids], dtype=torch.long, device=device)
                out = model(x).float()
                left_bp, right_bp = (float(v) for v in torch.expm1(out[0]))
                boundaries[header] = {"left_bp": left_bp, "right_bp": right_bp}
        return Report(task=request.task, file_path=request.file_path, status="ok",
                      results={"boundaries": boundaries, "skipped": skipped})
