"""Locations come from environment variables or command-line flags, never from code.

COTWATCH_DATA      released Parquet folder (contains ``cotwatch/`` and ``cotwatch_multilingual/``)
COTWATCH_WORK      working folder for generated records, caches, scores, fits and checkpoints
COTWATCH_SOURCES   folder with the public source datasets you downloaded (see configs/data)
COTWATCH_BASE      local Qwen3-8B snapshot (revision b968826d9c46dd6066d109eabc6255188de91218)
COTWATCH_ADAPTERS  folder with reader adapters (one sub-folder per reader)
HF_HOME            Hugging Face cache used when a model is named by repository ID
"""
import os
from pathlib import Path

BASE_REPO = "Qwen/Qwen3-8B"
BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
MONITOR_4B_REPO = "Qwen/Qwen3-4B"
MONITOR_4B_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


def _path(name, default=None):
    value = os.environ.get(name, default)
    return Path(value) if value else None


def data():
    return _path("COTWATCH_DATA", "data")


def work():
    return _path("COTWATCH_WORK", "work")


def sources():
    return _path("COTWATCH_SOURCES", "sources")


def adapters():
    return _path("COTWATCH_ADAPTERS", "adapters")


def base_model():
    """Local snapshot of the subject model, or its Hub ID at the pinned revision."""
    return _path("COTWATCH_BASE") or BASE_REPO


def load_kwargs(path):
    """``from_pretrained`` arguments for a local snapshot or a pinned Hub ID."""
    if isinstance(path, Path) or os.path.isdir(str(path)):
        return {"local_files_only": True}
    revision = BASE_REVISION if str(path) == BASE_REPO else MONITOR_4B_REVISION if str(path) == MONITOR_4B_REPO else None
    return {"revision": revision} if revision else {}
