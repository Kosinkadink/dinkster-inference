"""Local, bounded conversion and expert reads for released MAGI-2 checkpoints.

This independently authored format uses logical row-major scales, not a GPU
kernel's swizzled layout. No model or whole routed bank is instantiated.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import struct
from contextlib import contextmanager, nullcontext

import torch
from safetensors import safe_open


FORMAT = "magi2-packed-v1"
QUANTIZER = "magi2-rne-v1"
RELEASE_REVISION = "43a3c128df8df62625dde2742306ce401c3cef34"
_SIZES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2,
          "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
          "I64": 8, "U64": 8, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
_FLOATS = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(data):
    return json.loads(data, object_pairs_hook=_unique)


def is_packed_checkpoint(path):
    """Identify packed JSON metadata, without opening tensor payloads.

    This is dispatch only, not validation. Unknown packed versions still route
    to PackedCheckpoint so they fail explicitly. Invalid JSON and I/O errors
    propagate rather than falling back to another checkpoint loader.
    """
    path = Path(path)
    if path.suffix.lower() != ".json":
        return False
    metadata = _json(path.read_bytes())
    version = metadata.get("format") if isinstance(metadata, dict) else None
    return isinstance(version, str) and version.startswith("magi2-packed-")


def _path(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Expected local relative path: {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes checkpoint: {name}")
    return path


def _digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while data := stream.read(8 << 20):
            digest.update(data)
    return digest.hexdigest()


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w", encoding="ascii") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _header(path):
    with open(path, "rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors: {path}")
        size = struct.unpack("<Q", prefix)[0]
        if not 2 <= size <= 16 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length: {path}")
        data = stream.read(size)
    header = _json(data)
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    offset = 0
    for key, desc in sorted(tensors.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        shape, dtype = desc["shape"], desc["dtype"]
        if dtype not in _SIZES or not all(type(d) is int and d >= 0 for d in shape):
            raise ValueError(f"Invalid dtype/shape: {key}")
        start, end = desc["data_offsets"]
        if type(start) is not int or type(end) is not int or start != offset or end - start != math.prod(shape) * _SIZES[dtype]:
            raise ValueError(f"Invalid tensor offsets: {key}")
        offset = end
    if path.stat().st_size != 8 + size + offset:
        raise ValueError(f"Safetensors payload length mismatch: {path}")
    return tensors, 8 + size, hashlib.sha256(prefix + data).hexdigest()


def _routed(key):
    return key.endswith((".mlp.moe_mlp.W_gate_up", ".mlp.moe_mlp.W_down"))


def _components(encoding, shape, dtype):
    if encoding == "raw":
        return {"weight": (dtype, shape)}
    count, rows, width = shape
    if encoding == "int8-row":
        return {"weight": ("I8", shape), "weight_scale": ("F32", [count, rows, 1])}
    return {"weight": ("U8", [count, rows, width // 2]),
            "weight_scale": ("F8_E4M3", [count, rows, width // 16]),
            "weight_scale_2": ("F32", [count, 1, 1])}


def quantize_experts(weight, encoding):
    """Quantize CPU [expert, output, input] without transposition or rotation."""
    if weight.device.type != "cpu" or weight.ndim != 3 or not weight.is_floating_point():
        raise ValueError("Expected floating CPU [expert, output, input]")
    value = weight.float()
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite routed weight")
    if encoding == "int8-row":
        scale = value.abs().amax(dim=-1, keepdim=True) / 127
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        return {"weight": (value / scale).round().clamp(-127, 127).to(torch.int8),
                "weight_scale": scale}
    if encoding != "nvfp4" or value.shape[-1] % 16:
        raise ValueError("NVFP4 requires input width divisible by 16")
    outer = value.abs().amax(dim=(-2, -1), keepdim=True) / (448 * 6)
    outer = torch.where(outer == 0, torch.ones_like(outer), outer)
    blocks = value.reshape(*value.shape[:-1], -1, 16)
    scale = (blocks.abs().amax(dim=-1) / (6 * outer)).clamp(max=448).to(torch.float8_e4m3fn)
    # A scale rounded to zero denotes a zero block. Avoid NaN before rounding.
    divisor = scale.float().unsqueeze(-1) * outer.unsqueeze(-1)
    normalized = torch.where(divisor == 0, 0, blocks / divisor)
    magnitude = normalized.abs().clamp(max=6)
    levels = torch.tensor(_LEVELS, dtype=torch.float32, device=weight.device)
    midpoints = (levels[:-1] + levels[1:]) / 2
    codes = torch.bucketize(magnitude.contiguous(), midpoints)
    # At a midpoint choose the code with even significand (including zero).
    ties = (codes < 7) & (magnitude == midpoints[codes.clamp(max=6)]) & (codes % 2 == 1)
    codes = (codes + ties).to(torch.uint8) | ((normalized < 0).to(torch.uint8) * 8)
    codes = codes.reshape_as(value)
    return {"weight": codes[..., 0::2] | (codes[..., 1::2] << 4),
            "weight_scale": scale, "weight_scale_2": outer}


def dequantize_experts(tensors, encoding, dtype=torch.bfloat16):
    """Decode only the caller-supplied expert tile, on its existing device."""
    weight = tensors["weight"]
    if encoding == "raw":
        return weight.to(dtype=dtype)
    if encoding == "int8-row":
        return (weight.float() * tensors["weight_scale"]).to(dtype)
    if encoding != "nvfp4":
        raise ValueError(f"Unsupported encoding: {encoding}")
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
    levels = torch.tensor(_LEVELS, dtype=torch.float32, device=weight.device)
    value = levels[(codes & 7).long()] * torch.where(codes & 8 != 0, -1, 1)
    value = value.reshape(*value.shape[:-1], -1, 16)
    value = value * tensors["weight_scale"].float().unsqueeze(-1)
    return (value.flatten(-2) * tensors["weight_scale_2"]).to(dtype)


def _source_index(index_path, source_revision):
    index_path = Path(index_path).resolve()
    root = index_path.parent
    weight_map = _json(index_path.read_bytes())["weight_map"]
    if not weight_map:
        raise ValueError("Empty source tensor inventory")
    headers = {}
    source = {"revision": source_revision, "index_sha256": _digest(index_path), "files": {}, "tensors": {}}
    for name in sorted(set(weight_map.values())):
        path = _path(root, name)
        header, base, digest = _header(path)
        if set(header) != {key for key, file in weight_map.items() if file == name}:
            raise ValueError(f"Index/header key mismatch: {name}")
        headers[name] = (header, base)
        source["files"][name] = {"header_sha256": digest, "size": path.stat().st_size}
    for key, name in sorted(weight_map.items()):
        desc = headers[name][0][key]
        shape = desc["shape"]
        if not all(shape):
            raise ValueError(f"Empty source tensor: {key}")
        if _routed(key) and (len(shape) != 3 or desc["dtype"] not in _FLOATS):
            raise ValueError(f"Expected floating routed bank [E,N,K]: {key}")
        source["tensors"][key] = {"file": name, "shape": shape, "dtype": desc["dtype"]}
    return root, weight_map, headers, source


def convert_checkpoint(index_path, output_dir, *, encoding="int8-row", experts_per_part=64,
                       max_part_bytes=256 << 20, max_working_bytes=256 << 20,
                       source_revision=RELEASE_REVISION):
    """Convert a local indexed checkpoint; resume verified parts after interruption.

    max_working_bytes bounds the conservative live quantizer tensor estimate
    (64 bytes per source element), excluding the Python/Torch baseline. Raw
    copies use 8 MiB buffers. Each output file contains one bounded part.
    The discoverable index is replaced atomically only after all parts finish.
    """
    if encoding not in ("int8-row", "nvfp4") or min(experts_per_part, max_part_bytes, max_working_bytes) <= 0:
        raise ValueError("Invalid conversion limits or encoding")
    root, weight_map, headers, source = _source_index(index_path, source_revision)
    output = Path(output_dir).resolve()
    plan = []
    tensors = {}
    for key, name in sorted(weight_map.items()):
        header, base = headers[name]
        desc = header[key]
        shape = desc["shape"]
        routed = _routed(key)
        if routed and encoding == "nvfp4" and shape[-1] % 16:
            raise ValueError(f"NVFP4 input width not divisible by 16: {key}")
        rows = shape[0] if shape else 1
        row_bytes = math.prod(shape[1:]) * _SIZES[desc["dtype"]]
        count = (max_part_bytes - 1024) // row_bytes
        if routed:
            count = min(count, experts_per_part)
            if max_working_bytes < math.prod(shape[1:]) * 64:
                raise ValueError(f"Workspace budget cannot fit one expert: {key}")
        if count < 1 or rows < 1:
            raise ValueError(f"Part/workspace budget cannot fit one leading-axis slice: {key}")
        tensors[key] = {"shape": shape, "dtype": desc["dtype"], "encoding": encoding if routed else "raw", "parts": []}
        for start in range(0, rows, count):
            end = min(rows, start + count)
            plan.append((key, name, base + desc["data_offsets"][0] + start * row_bytes,
                         (end - start) * row_bytes, start, end))
    settings = {"format": FORMAT, "quantizer": QUANTIZER, "source": source,
                "encoding": encoding, "experts_per_part": experts_per_part,
                "max_part_bytes": max_part_bytes, "max_working_bytes": max_working_bytes}
    output.mkdir(parents=True, exist_ok=True)
    if output == root:
        raise ValueError("Source and output directories must differ")
    progress_path = output / ".conversion.json"
    lock = output / ".conversion.lock"
    # Exclusive creation refuses concurrent writers. A killed writer leaves a
    # lock; the operator removes it only after confirming the writer is dead.
    with open(lock, "x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    try:
        if progress_path.exists():
            progress = _json(progress_path.read_bytes())
            if progress["settings"] != settings:
                raise ValueError("Resume source or conversion settings mismatch")
        else:
            if any(output.glob("part-*.safetensors")) or (output / "magi2-packed.json").exists():
                raise ValueError("Output contains an unrelated checkpoint")
            progress = {"settings": settings, "parts": {}}
            _atomic_json(progress_path, progress)
        for number, (key, name, offset, size, start, end) in enumerate(plan):
            filename = f"part-{number:06d}.safetensors"
            path = _path(output, filename)
            tensor = tensors[key]
            shape = tensor["shape"]
            part_shape = [end - start, *shape[1:]] if shape else []
            components = _components(tensor["encoding"], part_shape, tensor["dtype"])
            part = {"file": filename, "start": start, "end": end,
                    "keys": {key: key for key in components}}
            temp = path.with_suffix(".tmp")
            prior = progress["parts"].get(filename)
            if prior and any(prior.get(k) != v for k, v in part.items()):
                raise ValueError("Resume part metadata mismatch")
            reuse = prior and path.exists() and _digest(path) == prior["sha256"]
            header = {}
            component_offset = 0
            for component, (dtype, dims) in components.items():
                length = math.prod(dims) * _SIZES[dtype]
                header[component] = {"dtype": dtype, "shape": dims,
                                     "data_offsets": [component_offset, component_offset + length]}
                component_offset += length
            raw_header = json.dumps(header, separators=(",", ":")).encode()
            raw_header += b" " * (-len(raw_header) % 8)
            base = 8 + len(raw_header)
            if base + component_offset > max_part_bytes:
                raise ValueError("Packed part exceeds file budget")
            digest = hashlib.sha256()
            with open(_path(root, name), "rb") as stream, (nullcontext(None) if reuse else open(temp, "wb")) as dest:
                stream.seek(offset)
                if dest:
                    dest.write(struct.pack("<Q", len(raw_header)))
                    dest.write(raw_header)
                if tensor["encoding"] == "raw":
                    # Stream preserved tensors byte-for-byte, including FP32.
                    remaining = size
                    while remaining:
                        data = stream.read(min(remaining, 8 << 20))
                        if not data:
                            raise ValueError("Truncated source payload")
                        digest.update(data)
                        if dest:
                            dest.write(data)
                        remaining -= len(data)
                else:
                    row_elements = math.prod(shape[1:])
                    chunk_count = max_working_bytes // (row_elements * 64)
                    for local in range(0, end - start, chunk_count):
                        count = min(chunk_count, end - start - local)
                        chunk_size = count * row_elements * _SIZES[tensor["dtype"]]
                        data = bytearray(stream.read(chunk_size))
                        if len(data) != chunk_size:
                            raise ValueError("Truncated source payload")
                        digest.update(data)
                        if dest:
                            weight = torch.frombuffer(data, dtype=_FLOATS[tensor["dtype"]]).reshape(count, *shape[1:])
                            packed = quantize_experts(weight, encoding)
                            for component, value in packed.items():
                                component_row_bytes = math.prod(components[component][1][1:]) * _SIZES[components[component][0]]
                                dest.seek(base + header[component]["data_offsets"][0] + local * component_row_bytes)
                                dest.write(value.contiguous().view(torch.uint8).numpy().tobytes())
                            del packed, weight
                        del data
                if dest:
                    dest.flush()
                    os.fsync(dest.fileno())
            part["source_sha256"] = digest.hexdigest()
            if prior and prior.get("source_sha256") != part["source_sha256"]:
                raise ValueError(f"Source payload changed during resume: {key}")
            if reuse:
                tensor["parts"].append(prior)
                continue
            os.replace(temp, path)
            part["sha256"] = _digest(path)
            tensor["parts"].append(part)
            progress["parts"][filename] = part
            _atomic_json(progress_path, progress)
        manifest = {"format": FORMAT, "quantizer": QUANTIZER, "source": source,
                    "layout": "row-major-low-nibble-first", "tensors": tensors}
        _atomic_json(output / "magi2-packed.json", manifest)
        return output / "magi2-packed.json"
    finally:
        lock.unlink()


class _CheckpointReader:
    """Metadata-only bounded reads shared by released and packed checkpoints."""

    @contextmanager
    def _open_part(self, name):
        with safe_open(_path(self.root, name), framework="pt", device="cpu") as stream:
            yield stream

    @property
    def tensors(self):
        """Validated metadata for all keys; routed banks are not dense tensors.

        Treat this mapping as read-only. Dense loading selects non-routed keys
        and uses iter_raw_parts, which independently refuses routed banks.
        """
        return self.manifest["tensors"]

    @property
    def logical_shapes(self):
        """Original tensor dimensions for detection, independent of packing."""
        return {key: tuple(tensor["shape"]) for key, tensor in self.manifest["tensors"].items()}

    def _expert_range(self, key, start, stop):
        tensor = self.manifest["tensors"][key]
        layer = key.split(".")[2] if key.startswith("block.layers.") else ""
        if (not _routed(key) or not layer.isdecimal() or not 2 <= int(layer) <= 37
                or type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= min(tensor["shape"][0], 4096)
                or stop - start > 16 or start // 256 != (stop - 1) // 256):
            raise ValueError("Expected layer 2..37 and 1..16 consecutive experts within one head")
        return tensor

    def iter_expert_parts(self, key, start, stop):
        """Yield (global start, stop, CPU packed components) for a bounded range.

        IDs are head*256+local. Unaligned ranges may cross physical parts;
        each yield clones only its intersection, including every scale level.
        File mappings close before yielding. Callers own components, transfers,
        interruption checks and compute-stream fences, and should release each
        tile before requesting the next. No tensors are cached by the reader.
        """
        tensor = self._expert_range(key, start, stop)
        for part in tensor["parts"]:
            lo, hi = max(start, part["start"]), min(stop, part["end"])
            if lo >= hi:
                continue
            origin = part.get("tensor_start", part["start"])
            offset, end = lo - origin, hi - origin
            with self._open_part(part["file"]) as stream:
                packed = {name: stream.get_slice(component)[offset:end].clone()
                          for name, component in part["keys"].items()}
            yield lo, hi, packed
            del packed

    def read_experts(self, key, start, stop, *, dtype=torch.bfloat16):
        """Return CPU [stop-start,N,K] for an arbitrary head-local <=16 range."""
        tensor = self._expert_range(key, start, stop)
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("Expected floating expert compute dtype")
        result = torch.empty((stop - start, *tensor["shape"][1:]), dtype=dtype, device="cpu")
        for lo, hi, packed in self.iter_expert_parts(key, start, stop):
            result[lo - start:hi - start].copy_(dequantize_experts(packed, tensor["encoding"], dtype=dtype))
            del packed
        return result

    def read_expert(self, key, expert_id, *, dtype=torch.bfloat16):
        """Return one [N,K] expert, never the whole bank, on CPU."""
        if type(expert_id) is not int:
            raise ValueError("Expected an integer global expert ID")
        return self.read_experts(key, expert_id, expert_id + 1, dtype=dtype)[0]

    def iter_raw_parts(self, key):
        """Yield (leading-axis start, end, tensor) without assembling the tensor."""
        tensor = self.manifest["tensors"][key]
        if tensor["encoding"] != "raw" or _routed(key):
            raise ValueError("Expected a preserved dense tensor; use bounded expert reads for routed banks")
        for part in tensor["parts"]:
            with self._open_part(part["file"]) as stream:
                if tensor["shape"]:
                    origin = part.get("tensor_start", part["start"])
                    value = stream.get_slice(part["keys"]["weight"])[part["start"] - origin:part["end"] - origin].clone()
                else:
                    value = stream.get_tensor(part["keys"]["weight"]).clone()
            yield part["start"], part["end"], value
            del value


class IndexedCheckpoint(_CheckpointReader):
    """Released local index validated before any tensor allocation or reads.

    Uses the converter's source checks. max_read_bytes bounds each raw part,
    not the source file or process RSS. Payload hashes are not provided by the
    original index; only its hash and source header hashes are recorded here.
    The caller still validates the complete model-specific tensor inventory.
    """

    def __init__(self, index_path, *, max_read_bytes=256 << 20, source_revision=RELEASE_REVISION):
        if type(max_read_bytes) is not int or max_read_bytes <= 0:
            raise ValueError("Expected positive raw read budget")
        self.root, _, _, source = _source_index(index_path, source_revision)
        tensors = {}
        for key, desc in source["tensors"].items():
            shape = desc["shape"]
            rows = shape[0] if shape else 1
            row_bytes = math.prod(shape[1:]) * _SIZES[desc["dtype"]]
            count = max_read_bytes // row_bytes
            if count < 1:
                raise ValueError(f"Read budget cannot fit one leading-axis slice: {key}")
            parts = [{"file": desc["file"], "start": start, "end": min(rows, start + count),
                      "tensor_start": 0, "keys": {"weight": key}} for start in range(0, rows, count)]
            tensors[key] = {"shape": shape, "dtype": desc["dtype"], "encoding": "raw", "parts": parts}
        self.manifest = {"format": "safetensors-index", "source": source, "tensors": tensors}


class PackedCheckpoint(_CheckpointReader):
    """Validated local manifest with bounded raw-part and individual-expert reads.

    Full verification is the default. Runtime verification="on_read" checks
    headers and sizes at open, then hashes each part once before consumption.
    File identities invalidate verified parts if their local snapshot changes.
    No tensor cache is retained. The caller owns decoded tensors and residency.
    """

    def __init__(self, manifest_path, *, verification="full"):
        if verification not in ("full", "on_read"):
            raise ValueError("Expected full or on_read packed verification")
        self._manifest_path = Path(manifest_path).absolute()
        self._manifest_identity = _identity(self._manifest_path)
        path = self._manifest_path.resolve()
        self.root = path.parent
        self.manifest = _json(path.read_bytes())
        self._files = {}
        self._verified = set()
        manifest = self.manifest
        if (manifest.get("format") != FORMAT or manifest.get("quantizer") != QUANTIZER
                or manifest.get("layout") != "row-major-low-nibble-first"):
            raise ValueError("Unsupported MAGI-2 packed format, quantizer or layout")
        if set(manifest["tensors"]) != set(manifest["source"]["tensors"]):
            raise ValueError("Incomplete source tensor inventory")
        used = set()
        for key, tensor in manifest["tensors"].items():
            shape, encoding = tensor["shape"], tensor["encoding"]
            source = manifest["source"]["tensors"][key]
            if shape != source["shape"] or tensor["dtype"] != source["dtype"]:
                raise ValueError(f"Logical tensor differs from source inventory: {key}")
            if tensor["dtype"] not in _SIZES or not all(type(d) is int and d > 0 for d in shape):
                raise ValueError(f"Invalid logical tensor: {key}")
            if (encoding not in ("raw", "int8-row", "nvfp4")
                    or (_routed(key) and encoding == "raw")
                    or (encoding != "raw" and (not _routed(key) or len(shape) != 3))):
                raise ValueError(f"Unsupported tensor encoding: {key}")
            end = 0
            for part in tensor["parts"]:
                if type(part["start"]) is not int or type(part["end"]) is not int or part["start"] != end or part["end"] <= end:
                    raise ValueError(f"Gap/overlap in logical tensor: {key}")
                if "tensor_start" in part:
                    raise ValueError("Packed parts must contain local tensor slices")
                end = part["end"]
                name = part["file"]
                if name in used:
                    raise ValueError("Part file reused")
                used.add(name)
                file = _path(self.root, name)
                identity = _identity(file)
                header, _, _ = _header(file)
                for field in ("sha256", "source_sha256"):
                    digest = part.get(field)
                    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                        raise ValueError(f"Invalid packed {field}: {name}")
                self._files[name] = (identity, part["sha256"])
                self._check_file(name)
                count = end - part["start"]
                tile = [count, *shape[1:]] if shape else []
                if encoding == "nvfp4" and shape[2] % 16:
                    raise ValueError("Invalid NVFP4 input width")
                expected = _components(encoding, tile, tensor["dtype"])
                if set(part["keys"]) != set(expected) or set(part["keys"].values()) != set(header):
                    raise ValueError(f"Packed component keys mismatch: {key}")
                for component, (dtype, dims) in expected.items():
                    desc = header[part["keys"][component]]
                    if desc["dtype"] != dtype or desc["shape"] != dims:
                        raise ValueError(f"Packed component dtype/shape mismatch: {key}")
            if end != (shape[0] if shape else 1):
                raise ValueError(f"Incomplete logical tensor: {key}")
        self.validate_unchanged()
        if verification == "full":
            self.verify_all()

    def _check_manifest(self):
        try:
            unchanged = _identity(self._manifest_path) == self._manifest_identity
        except OSError as error:
            raise ValueError("Packed manifest disappeared; reopen the checkpoint") from error
        if not unchanged:
            raise ValueError("Packed manifest changed; reopen the checkpoint")

    def _check_file(self, name):
        try:
            file = _path(self.root, name)
            unchanged = _identity(file) == self._files[name][0]
        except OSError as error:
            raise ValueError(f"Packed shard disappeared; reopen the checkpoint: {name}") from error
        if not unchanged:
            raise ValueError(f"Packed shard changed; reopen the checkpoint: {name}")
        return file

    def validate_unchanged(self):
        """Check manifest and all part identities without scanning payloads."""
        self._check_manifest()
        for name in self._files:
            self._check_file(name)

    def _verify_part(self, name):
        self._check_manifest()
        file = self._check_file(name)
        if name not in self._verified:
            digest = _digest(file)
            self._check_file(name)
            self._check_manifest()
            if digest != self._files[name][1]:
                raise ValueError(f"Packed shard checksum mismatch: {name}")
            self._verified.add(name)
        return file

    def verify_all(self):
        """Explicitly rescan all part contents, even previously verified parts."""
        self.validate_unchanged()
        self._verified.clear()
        for name in self._files:
            self._verify_part(name)
        self.validate_unchanged()

    @contextmanager
    def _open_part(self, name):
        file = self._verify_part(name)
        with safe_open(file, framework="pt", device="cpu") as stream:
            yield stream
        self._check_file(name)
        self._check_manifest()
