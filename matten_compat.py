"""
matten_compat.py

Compatibility shim for running MatTen (github.com/wengroup/matten) on
Roihu with the CSC python-pytorch/2.10 module (torch 2.10.0+cu130).

Usage: import this module BEFORE importing anything from `matten` or
`pytorch_lightning` that loads a checkpoint.

    import matten_compat
    from matten.predict import predict
    ...

Fixes applied:

1. torch.load weights_only default
   -----------------------------------
   Since PyTorch 2.6, torch.load defaults to weights_only=True, which
   blocks unpickling custom classes stored in MatTen's checkpoints
   (e.g. matten.model_factory.task.TensorRegressionTask). This patches
   torch.load to default to weights_only=False.

   SECURITY NOTE: weights_only=False allows arbitrary code execution
   if the checkpoint file is untrusted. Only use this with checkpoints
   you trust the source of (e.g. official MatTen releases, or your own
   training runs). Do not use this to load checkpoints from unknown
   sources.

2. torchtyping / _TensorBase subclassing
   -----------------------------------------
   torchtyping is unmaintained and breaks on torch >= ~2.4 because
   PyTorch forbade subclassing its internal _TensorBase type. This is
   NOT patched here at import time, it must be patched once in the
   MatTen source tree itself (a source-level sed patch, not a runtime
   shim), since the failure happens at class-definition time inside
   torchtyping's own module, before any user code runs. See
   installation_instructions.txt, Step 5(a), for that patch.

   If you re-clone MatTen fresh, re-apply that sed command before
   these runtime patches will matter.
"""

import torch

_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

_msg = "[matten_compat] torch.load patched to default weights_only=False"
try:
    from loguru import logger as _loguru_logger

    _loguru_logger.info(_msg)
except ImportError:
    print(_msg)
