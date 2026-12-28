"""Local indexed MAGI-2 tensors, with dense mappings and bounded expert reads."""

import hashlib
import math
from pathlib import Path

import torch
from safetensors import safe_open

from dinkster_inference.magi2_packed import _header, _json, _path, _routed


class IndexedCheckpoint:
    """Validate all shard headers before mapping any checkpoint tensor.

    The logical manifest matches PackedCheckpoint's tensor descriptors. No
    tensor or open mapping is retained by the reader. File identities bind
    every read to the complete index/shard snapshot, including untouched banks.
    The release index supplies no payload hashes, so this checks local snapshot
    consistency, not authenticity of a claimed upstream revision.
    """

    def __init__(self, index_path):
        self.path = Path(index_path).resolve()
        self.root = self.path.parent
        self._files = {Path(index_path).absolute(): self.path.stat()}
        self._paths = {}
        data = self.path.read_bytes()
        index = _json(data)
        if not isinstance(index, dict):
            raise ValueError("MAGI-2 index must be an object")
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map or not all(
            isinstance(k, str) and k and isinstance(v, str) and v for k, v in weight_map.items()
        ):
            raise ValueError("MAGI-2 index requires a nonempty weight_map")
        tensors, files = {}, {}
        for name in sorted(set(weight_map.values())):
            path = _path(self.root, name)
            self._files[self.root / name] = path.stat()
            self._paths[name] = path
            header, _, digest = _header(path)
            if header.keys() != {key for key, shard in weight_map.items() if shard == name}:
                raise ValueError(f"MAGI-2 index/header tensor mismatch: {name}")
            files[name] = {"header_sha256": digest}
            for key, desc in header.items():
                shape, dtype = desc["shape"], desc["dtype"]
                if dtype not in ("F32", "BF16") or any(d <= 0 for d in shape):
                    raise ValueError(f"Invalid MAGI-2 source tensor: {key}")
                if _routed(key) and (len(shape) != 3 or dtype != "BF16"):
                    raise ValueError(f"Invalid MAGI-2 BF16 expert bank: {key}")
                tensors[key] = {"shape": shape, "dtype": dtype, "encoding": "raw", "file": name}
        total_size = sum(
            (4 if desc["dtype"] == "F32" else 2) * math.prod(desc["shape"])
            for desc in tensors.values()
        )
        metadata = index.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("MAGI-2 index metadata must be an object")
        if "total_size" in metadata and (type(metadata["total_size"]) is not int or metadata["total_size"] != total_size):
            raise ValueError("MAGI-2 index total_size differs from shard payloads")
        self.manifest = {
            "format": "magi2-indexed-bf16-v1", "tensors": tensors,
            "source": {"index_sha256": hashlib.sha256(data).hexdigest(), "files": files},
        }
        self.validate_unchanged()

    def validate_unchanged(self):
        """Invalidate the entire logical checkpoint when any indexed file changes."""
        for path, before in self._files.items():
            try:
                after = path.stat()
            except OSError as error:
                raise ValueError(f"MAGI-2 checkpoint file disappeared: {path.name}") from error
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
            ):
                raise ValueError(f"MAGI-2 checkpoint changed; reload the complete index: {path.name}")

    def iter_raw_parts(self, key):
        """Map one dense tensor lazily, preserving source precision and storage."""
        if _routed(key):
            raise ValueError("MAGI-2 expert banks require bounded expert reads")
        self.validate_unchanged()
        desc = self.manifest["tensors"][key]
        with safe_open(self._paths[desc["file"]], framework="pt", device="cpu") as stream:
            value = stream.get_tensor(key)
            self.validate_unchanged()
            yield 0, desc["shape"][0] if desc["shape"] else 1, value

    def read_expert(self, key, expert_id, *, dtype=torch.bfloat16):
        """Copy one head-major [output,input] expert; never materialize its bank."""
        desc = self.manifest["tensors"][key]
        if not _routed(key) or type(expert_id) is not int or not 0 <= expert_id < desc["shape"][0]:
            raise ValueError("Expected a routed bank and valid global expert ID")
        self.validate_unchanged()
        with safe_open(self._paths[desc["file"]], framework="pt", device="cpu") as stream:
            value = stream.get_slice(key)[expert_id:expert_id + 1].to(dtype=dtype, copy=True)[0]
            self.validate_unchanged()
            return value
