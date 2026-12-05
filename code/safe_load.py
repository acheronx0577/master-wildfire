"""Restricted unpickling for downloaded SIT-FUSE assets.

Only whitelisted torch/numpy/collections rebuild callables are resolved; every other
global (Lightning, sklearn, wandb classes) becomes an inert Stub that just stores state.
So no code from the downloaded pickle can run.
"""
import pickle, types, collections
import numpy as np
import torch

ALLOW = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch", "Size"), ("torch", "device"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "slice"), ("builtins", "complex"),
}
TORCH_STORAGE = {"FloatStorage", "DoubleStorage", "LongStorage", "IntStorage", "BoolStorage",
                 "HalfStorage", "ByteStorage", "BFloat16Storage", "UntypedStorage"}
TORCH_DTYPES = {"float32", "float64", "float16", "int64", "int32", "bool", "uint8", "bfloat16"}


class Stub:
    def __init__(self, *a, **k):
        self._args = a; self.__dict__.update(k)
    def __setstate__(self, st):
        if isinstance(st, dict): self.__dict__.update(st)
        else: self._state = st
    def __call__(self, *a, **k): return Stub(*a, **k)


def _stub_class(mod, name):
    return type(name, (Stub,), {"_origin": f"{mod}.{name}"})


def _resolve(mod, name):
    import importlib
    return getattr(importlib.import_module(mod), name)


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) in ALLOW:
            return _resolve(mod, name)
        if mod == "torch" and (name in TORCH_STORAGE or name in TORCH_DTYPES):
            return _resolve(mod, name)
        if mod.startswith("numpy") and name.startswith("dtype"):
            return _resolve(mod, name)
        return _stub_class(mod, name)


safe_pickle = types.ModuleType("safe_pickle")
safe_pickle.Unpickler = SafeUnpickler
safe_pickle.load = lambda f, **kw: SafeUnpickler(f, **kw).load()
safe_pickle.__name__ = "pickle"


def load_ckpt(path):
    # torch's zip reader + our restricted Unpickler (weights_only=False only so pickle_module is used)
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=safe_pickle)


class _JoblibSafe(pickle._Unpickler):
    """Pure-Python restricted unpickler that also reads joblib's inline NumpyArrayWrapper bytes."""
    find_class = SafeUnpickler.find_class
    dispatch = dict(pickle._Unpickler.dispatch)

    def _build(self):
        pickle._Unpickler.load_build(self)
        obj = self.stack[-1]
        if getattr(obj, "_origin", "") == "joblib.numpy_pickle.NumpyArrayWrapper":
            dt = np.dtype(obj.dtype); n = int(np.prod(obj.shape))
            pad = self._file_read(1)[0]          # joblib >=1.2 alignment padding length
            if pad: self._file_read(pad)
            arr = np.frombuffer(self._file_read(n * dt.itemsize), dtype=dt).reshape(obj.shape).copy()
            self.stack[-1] = arr
    dispatch[pickle.BUILD[0]] = _build


def load_pkl(path):
    import io, zlib
    raw = open(path, "rb").read()
    if raw[:1] == b"x":
        raw = zlib.decompress(raw)
    return _JoblibSafe(io.BytesIO(raw)).load()
