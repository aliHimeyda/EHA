"""FLAME pkl dosyalarini chumpy/scipy olmadan okur ve .npz'ye cevirir.

Kullanim:
    python flame_io.py <flame2023_Open.pkl> <FLAME_masks.pkl> <cikti.npz>

Python 3.13+ ile chumpy calismaz. Bu modul pickle icindeki chumpy ve
scipy.sparse siniflarini kucuk "stub" siniflarla yakalar, durumlarini
numpy dizilerine cevirir. Hicbir harici kod calistirilmaz: find_class
yalnizca numpy'nin dizi yeniden kurma fonksiyonlarina ve stub'lara izin verir.
"""
from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np


class _Stub:
    """Bilinmeyen bir sinifin durumunu saklar."""

    def __init__(self, *args, **kwargs):
        self._args = args
        self._state = None

    def __setstate__(self, state):
        self._state = state


def _make_stub(module: str, name: str):
    return type(name, (_Stub,), {"_origin": f"{module}.{name}"})


_ALLOWED_NUMPY = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


class SafeFlameUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED_NUMPY:
            mod = __import__(module, fromlist=[name])
            return getattr(mod, name)
        if module == "builtins" and name in {"object", "dict", "list", "tuple", "set", "frozenset"}:
            return getattr(__import__("builtins"), name)
        if module.startswith("chumpy") or module.startswith("scipy"):
            return _make_stub(module, name)
        raise pickle.UnpicklingError(f"Izin verilmeyen sinif: {module}.{name}")


def _to_numpy(obj):
    """Stub'lari numpy'ye cevirir (ozyinelemeli)."""
    if isinstance(obj, np.ndarray):
        return obj
    if isinstance(obj, _Stub):
        origin = getattr(obj, "_origin", "")
        st = obj._state
        if origin.startswith("chumpy"):
            # chumpy Ch nesnesi: degeri 'x' anahtarinda
            if isinstance(st, dict) and "x" in st:
                return np.asarray(_to_numpy(st["x"]))
            raise ValueError(f"chumpy durumu okunamadi: {origin}")
        if origin.startswith("scipy"):
            # csc/csr matris -> yogun dizi (J_regressor kucuk)
            if isinstance(st, dict) and {"data", "indices", "indptr"} <= set(st):
                shape = st.get("_shape") or st.get("shape")
                data, ind, ptr = (np.asarray(st[k]) for k in ("data", "indices", "indptr"))
                dense = np.zeros(shape, dtype=np.float64)
                csc = "csc" in origin
                for j in range(len(ptr) - 1):
                    for p in range(ptr[j], ptr[j + 1]):
                        if csc:
                            dense[ind[p], j] = data[p]
                        else:
                            dense[j, ind[p]] = data[p]
                return dense
            raise ValueError(f"scipy durumu okunamadi: {origin}")
    if isinstance(obj, dict):
        return {k: _to_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_numpy(v) for v in obj)
    return obj


def load_pkl(path: Path):
    with open(path, "rb") as f:
        return _to_numpy(SafeFlameUnpickler(f, encoding="latin1").load())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    flame_path, masks_path, out_path = map(Path, argv[1:])
    flame = load_pkl(flame_path)
    masks = load_pkl(masks_path)

    v = np.asarray(flame["v_template"], dtype=np.float64)
    f = np.asarray(flame["f"], dtype=np.int64)
    out = {
        "v_template": v,
        "faces": f,
        "shapedirs": np.asarray(flame["shapedirs"], dtype=np.float64),
        "flame_sha256": np.array(sha256(flame_path)),
    }
    for k, idx in masks.items():
        out[f"mask_{k}"] = np.asarray(idx, dtype=np.int64)
    np.savez_compressed(out_path, **out)

    print("FLAME anahtarlari:", sorted(flame.keys()))
    print("v_template:", v.shape, "faces:", f.shape, "shapedirs:", out["shapedirs"].shape)
    print("maskeler:", {k: len(v_) for k, v_ in masks.items()})
    print("SHA-256:", out["flame_sha256"])
    print("yazildi:", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
