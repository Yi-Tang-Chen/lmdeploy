# Copyright (c) OpenMMLab. All rights reserved.

from .messages import GenerationConfig, PytorchEngineConfig, TurbomindEngineConfig, VisionConfig
from .model import ChatTemplateConfig
from .tokenizer import Tokenizer
from .version import __version__, version_info

__all__ = [
    'pipeline', 'serve', 'client', 'Tokenizer', 'GenerationConfig', '__version__', 'version_info', 'ChatTemplateConfig',
    'PytorchEngineConfig', 'TurbomindEngineConfig', 'VisionConfig', 'Pipeline'
]


def __getattr__(name: str):
    """Lazy-load serving APIs so PyTorch-only imports avoid VL extras."""
    if name in {'client', 'pipeline', 'serve'}:
        from .api import client, pipeline, serve

        return {'client': client, 'pipeline': pipeline, 'serve': serve}[name]
    if name == 'Pipeline':
        from .pipeline import Pipeline

        return Pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
