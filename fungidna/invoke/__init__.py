import importlib

from .dispatcher import dispatch, register
from .parser import parse_prompt
from .report import Report
from .request import StructuredRequest, Task, task_from_string
from .validation import ValidationError, normalize_options, validate

_HANDLER_FACTORIES = {
    Task.EMBEDDING: ("fungidna.invoke.handlers.embedding", "EmbeddingHandler"),
    Task.TAXONOMY: ("fungidna.invoke.handlers.taxonomy", "TaxonomyHandler"),
    Task.CDS: ("fungidna.invoke.handlers.cds", "CdsHandler"),
    Task.SHORT_CDS: ("fungidna.invoke.handlers.short_cds", "ShortCdsHandler"),
    Task.SPLICE_SITE: ("fungidna.invoke.handlers.splice_site", "SpliceSiteHandler"),
    Task.BGC_BOUNDARY: ("fungidna.invoke.handlers.bgc_boundary", "BGCBoundaryHandler"),
}


class _LazyHandler:

    def __init__(self, module, attr):
        self._module = module
        self._attr = attr
        self._handler = None

    def run(self, request):
        if self._handler is None:
            handler_cls = getattr(importlib.import_module(self._module), self._attr)
            self._handler = handler_cls()
        return self._handler.run(request)


for _task, (_module, _attr) in _HANDLER_FACTORIES.items():
    register(_task, _LazyHandler(_module, _attr))


def run_task(file_path, task, variant="unigram", rank="phylum"):
    import dataclasses
    req = validate(task, file_path)
    variant, rank = normalize_options(variant, rank, task=req.task.value)
    req = dataclasses.replace(req, variant=variant, rank=rank)
    return dispatch(req)


__all__ = [
    "run_task", "parse_prompt", "dispatch", "register", "Report",
    "StructuredRequest", "Task", "task_from_string", "ValidationError", "validate",
]
