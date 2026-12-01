from ..report import Report
from ..request import Task
from ..sequence import read_sequences
from .base import TaskHandler, WeightLoader, normalize_variant


class EmbeddingHandler(TaskHandler):
    task = Task.EMBEDDING

    def __init__(self, loader=None):
        self.loader = loader or WeightLoader()

    def run(self, request):
        variant = normalize_variant(getattr(request, "variant", "unigram"))

        from fungidna.representation import RepresentationModel

        model = RepresentationModel(
            variant=variant,
            tokenizer_path=self.loader.resolve_tokenizer(),
            backbone_path=self.loader.resolve_backbone(variant=variant),
        )
        records = list(read_sequences(request.file_path))
        matrix = model.embed([sequence for _, sequence in records])

        embeddings = {
            header: vector.tolist() for (header, _), vector in zip(records, matrix)
        }
        return Report(task=request.task, file_path=request.file_path, status="ok",
                      results={"embeddings": embeddings, "dim": int(matrix.shape[1]),
                               "variant": variant})
