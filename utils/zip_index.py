import hashlib
import json
import os
import warnings
import zipfile
import zlib

import numpy as np
import zarr

FORMAT_VERSION = 1
TAIL_BYTES = 1 << 16


def index_paths(zip_path):
    return zip_path + ".index.json", zip_path + ".index.npy"


def _tail_sha256(zip_path):
    size = os.path.getsize(zip_path)
    with open(zip_path, "rb") as f:
        f.seek(max(0, size - TAIL_BYTES))
        return hashlib.sha256(f.read()).hexdigest()


def _split_chunk_key(key):
    array, _, chunk = key.rpartition("/")
    return array, chunk


class ZipIndexStore(zarr.storage.BaseStore):
    _readable = True
    _writeable = False
    _erasable = False
    _listable = True

    def __init__(self, zip_path, index_json=None, index_npy=None):
        default_json, default_npy = index_paths(zip_path)
        with open(index_json or default_json) as f:
            header = json.load(f)
        if header.get("format") != FORMAT_VERSION:
            raise ValueError(f"{index_json or default_json}: unsupported index format {header.get('format')}")
        self.path = zip_path
        self._meta = {k: v.encode("utf-8") for k, v in header["meta"].items()}
        self._arrays = {name: (a["base"], tuple(a["grid"])) for name, a in header["arrays"].items()}
        self._num_chunks = header["num_chunks"]
        self._header = header
        self._index = np.load(index_npy or default_npy, mmap_mode="r")
        self._fd = os.open(zip_path, os.O_RDONLY)

    def is_stale(self):
        return (os.path.getsize(self.path) != self._header["zip_size"]
                or _tail_sha256(self.path) != self._header["zip_tail_sha256"])

    def _row(self, key):
        array, chunk = _split_chunk_key(key)
        entry = self._arrays.get(array)
        if entry is None:
            return None
        base, grid = entry
        try:
            coords = [int(c) for c in chunk.split(".")]
        except ValueError:
            return None
        if len(coords) != len(grid) or any(not 0 <= c < g for c, g in zip(coords, grid)):
            return None
        row = self._index[base + int(np.ravel_multi_index(coords, grid))]
        return row if row["size"] >= 0 else None

    def __getitem__(self, key):
        if key in self._meta:
            return self._meta[key]
        row = self._row(key)
        if row is None:
            raise KeyError(key)
        size = int(row["size"])
        data = os.pread(self._fd, size, int(row["offset"]))
        if len(data) != size or zlib.crc32(data) != int(row["crc"]):
            raise zipfile.BadZipFile(f"{self.path}: bad data for {key} (index out of date?)")
        return data

    def __contains__(self, key):
        return key in self._meta or self._row(key) is not None

    def getitems(self, keys, *, contexts=None):
        out = {}
        for key in keys:
            try:
                out[key] = self[key]
            except KeyError:
                pass
        return out

    def __iter__(self):
        yield from self._meta
        for name, (base, grid) in self._arrays.items():
            sizes = self._index["size"][base:base + int(np.prod(grid, dtype=np.int64))]
            prefix = f"{name}/" if name else ""
            for flat in np.flatnonzero(sizes >= 0):
                yield prefix + ".".join(map(str, np.unravel_index(int(flat), grid)))

    def __len__(self):
        return len(self._meta) + self._num_chunks

    def __setitem__(self, key, value):
        raise PermissionError("ZipIndexStore is read-only")

    def __delitem__(self, key):
        raise PermissionError("ZipIndexStore is read-only")

    def close(self):
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self):
        self.close()


def open_zarr_zip(zip_path):
    index_json, _ = index_paths(zip_path)
    if os.path.isfile(index_json):
        store = ZipIndexStore(zip_path)
        if not store.is_stale():
            return zarr.open_group(store, mode="r")
        store.close()
        warnings.warn(f"{index_json} does not match {zip_path} "
                      "falling back to zarr.ZipStore")
    return zarr.open_group(zarr.ZipStore(zip_path, mode="r"), mode="r")
