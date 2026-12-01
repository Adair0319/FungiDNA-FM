import torch

from ..inputs import check_short_cds
from ..report import Report
from ..request import Task
from ..sequence import read_sequences
from ..validation import check_task_variant
from .base import TaskHandler, WeightLoader, load_checkpoint, normalize_variant

_NUM_CLASSES = 2


class ShortCdsHandler(TaskHandler):
    task = Task.SHORT_CDS

    def __init__(self, loader=None):
        self.loader = loader or WeightLoader()

    def run(self, request):
        variant = normalize_variant(getattr(request, "variant", "unigram"))
        check_task_variant(self.task.value, variant)
        ckpt = self.loader.resolve(self.task.value, variant=variant)
        tokenizer_path = self.loader.resolve_tokenizer()

        from fungidna.model.config import FungiDNAConfig
        from fungidna.model.fungi_dna import FungiDNAForSequenceClassification
        from fungidna.data.tokenizer import DualTokenizer

        tok = DualTokenizer(str(tokenizer_path))
        config = FungiDNAConfig()
        model = FungiDNAForSequenceClassification(config, num_classes=_NUM_CLASSES,
                                                  token_type=0)
        load_checkpoint(model, ckpt, unwrap="model", skip_size_mismatch=("nt_embed",))
        model.eval()
        device = next(model.parameters()).device

        predictions = {}
        skipped = {}
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            for header, seq in read_sequences(request.file_path):
                reason = check_short_cds(seq)
                if reason is not None:
                    skipped[header] = reason
                    continue
                ids = tok.encode_bpe(seq, add_cls=True)
                x = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(x)
                prob = torch.softmax(logits, dim=1)[0, 1].item()
                predictions[header] = {
                    "probability": prob,
                    "label": "short_cds" if prob >= 0.5 else "intergenic_orf",
                }
        return Report(task=request.task, file_path=request.file_path, status="ok",
                      results={"predictions": predictions, "skipped": skipped})
