import os
from pathlib import Path

from src.security.integrity import ROOT

DEFAULT_MODEL_ROOT = ROOT / "models"
MODEL_ROOT = Path(os.getenv("GUARDCHAT_MODEL_ROOT", str(DEFAULT_MODEL_ROOT))).expanduser()
if not MODEL_ROOT.is_absolute():
    raise ValueError("GUARDCHAT_MODEL_ROOT must be an absolute path")
MODEL_ROOT = MODEL_ROOT.resolve()


def existing_model_directory(*parts):
    selected = MODEL_ROOT.joinpath(*parts)
    if selected.is_dir() or MODEL_ROOT == DEFAULT_MODEL_ROOT:
        return selected
    fallback = DEFAULT_MODEL_ROOT.joinpath(*parts)
    return fallback if fallback.is_dir() else selected
