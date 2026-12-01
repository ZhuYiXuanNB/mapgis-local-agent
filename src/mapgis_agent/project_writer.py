"""Pure-Python writer for MapGIS 6.7 project files (.MPJ).

A project is a fixed 1113-byte header, one 400-byte record per layer, and a
trailing page/view blob. A layer record stores ".<basename>" in a fixed
256-byte GBK buffer, the layer kind in byte 0, and a 4-double display box at
offset 258. Only those fields are interpreted; every other byte is copied
from a same-kind prototype so unknown state survives unchanged.

No sampled project ships with the repository: the default template is generated
from the documented layout, so a new project carries no third-party bytes.
Pass template=<saved MPJ>, or set MAPGIS_MPJ_TEMPLATE to one, to clone that
project's header, trailer and per-kind prototypes when unknown fields must be
preserved exactly (keep such samples in a private location, never in the source
package).

Evidence: two supplied projects (6 and 15 layers) round-trip byte-identically
through read/write; a synthetic-template project opens in the MDI editor with
the written layer order and display state. Semantic limits are stated in
docs/PROJECT.md.
"""
from __future__ import annotations

import math
import os
import struct
from functools import lru_cache
from pathlib import Path

HEADER_SIZE = 1113
RECORD_SIZE = 400
_NAME_OFFSET = 2
_NAME_LENGTH = 256
_BOX_OFFSET = 258
_MAGIC = b"WMAP" + bytes([0x60]) + b"D2:" + bytes([9, 0, 0, 0])
TYPES = {".WL": 0, ".WT": 1, ".WP": 2}
_DEFAULT_PAGE = (0.0, 0.0, 297.0, 210.0)   # A4 横向，mm；仅作新工程缺省


@lru_cache(maxsize=1)
def _synthetic_template() -> tuple[bytes, dict[int, bytes]]:
    """Header plus one blank prototype record per kind, built from the layout only."""
    header = bytearray(HEADER_SIZE)
    header[:12] = _MAGIC
    struct.pack_into("<H", header, 12, 0)
    struct.pack_into("<I", header, 750, HEADER_SIZE)
    struct.pack_into("<2d", header, 770, 1.0, 1.0)
    struct.pack_into("<4d", header, 778, *_DEFAULT_PAGE)
    prototypes = {}
    for kind in TYPES.values():
        raw = bytearray(RECORD_SIZE)
        raw[0] = kind
        raw[1] = 2                       # 可见；记录其余字段留给调用方或模板继承
        prototypes[kind] = bytes(raw)
    return bytes(header), prototypes


def layer_name(value: str) -> str:
    """Return a bare basename, accepting the ".\\name" form used inside an MPJ."""
    text = str(value).strip()
    if text.startswith(".\\"):
        text = text[2:]
    elif text.startswith("."):
        text = text[1:]
    if not text or any(char in text for char in "\\/:\0") or text in (".", ".."):
        raise ValueError("MPJ_LAYER_NAME: a layer must be a bare file name")
    if Path(text).suffix.upper() not in TYPES:
        raise ValueError("MPJ_LAYER_TYPE: only WP, WL and WT layers are supported")
    return text


def _extent(value) -> tuple[float, float, float, float]:
    box = tuple(float(item) for item in value)
    if len(box) != 4 or not all(math.isfinite(item) for item in box):
        raise ValueError("MPJ_EXTENT: four finite numbers required")
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("MPJ_EXTENT: requires xmin < xmax and ymin < ymax")
    return box


def read_project(path) -> dict:
    """Parse a saved MPJ into its header, ordered layers and trailer."""
    data = Path(path).read_bytes()
    if len(data) < HEADER_SIZE or data[:12] != _MAGIC:
        raise ValueError("MPJ_HEADER: unsupported project header")
    if struct.unpack_from("<I", data, 750)[0] != HEADER_SIZE:
        raise ValueError("MPJ_LAYOUT: unsupported record start")
    count = struct.unpack_from("<H", data, 12)[0]
    end = HEADER_SIZE + count * RECORD_SIZE
    if len(data) < end:
        raise ValueError("MPJ_TRUNCATED: layer records run past the file")
    layers = []
    for index in range(count):
        raw = data[HEADER_SIZE + index * RECORD_SIZE: HEADER_SIZE + (index + 1) * RECORD_SIZE]
        name = raw[_NAME_OFFSET:_NAME_OFFSET + _NAME_LENGTH].split(b"\0", 1)[0].decode("gbk", "replace")
        layers.append({"file": layer_name(name) if name else "", "kind": raw[0], "state": raw[1],
                       "extent": struct.unpack_from("<4d", raw, _BOX_OFFSET), "raw": raw})
    return {"header": data[:HEADER_SIZE], "layers": layers, "trailer": data[end:],
            "count": count, "extent": struct.unpack_from("<4d", data[:HEADER_SIZE], 14)}


def _resolve_template(template):
    """Return an explicit template, else MAPGIS_MPJ_TEMPLATE, else None."""
    if template:
        return template
    return os.environ.get("MAPGIS_MPJ_TEMPLATE") or None


def write_project(path, layers, *, extent=None, scale=None, template=None) -> dict:
    """Write an MPJ listing layers in draw order (bottom layer first).

    Each item is a file name or {"file": name, "visible": bool, "extent": box}.
    Layer files are not opened here: place them beside the project first,
    because a record stores a relative name only.

    template may also be supplied through MAPGIS_MPJ_TEMPLATE; an explicitly
    passed template always wins. Samples used this way stay outside the package.
    """
    template = _resolve_template(template)
    if template:
        source = read_project(template)
        header_bytes, trailer = source["header"], source["trailer"]
        prototypes = {}
        for layer in source["layers"]:
            prototypes.setdefault(layer["kind"], layer["raw"])
    else:
        header_bytes, prototypes = _synthetic_template()
        trailer = b""
    names = [item["file"] if isinstance(item, dict) else item for item in layers]
    if not names:
        raise ValueError("MPJ_LAYERS: at least one layer is required")
    if len(names) > 65535:
        raise ValueError("MPJ_LAYERS: too many layers")
    header = bytearray(header_bytes)
    struct.pack_into("<H", header, 12, len(names))
    box = _extent(extent) if extent is not None else None
    if box is not None:
        struct.pack_into("<4d", header, 14, *box)
    if scale is not None:
        value = float(scale)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("MPJ_SCALE: positive finite scale required")
        struct.pack_into("<2d", header, 770, value, value)
    records = bytearray()
    for item in layers:
        name = layer_name(item["file"] if isinstance(item, dict) else item)
        kind = TYPES[Path(name).suffix.upper()]
        prototype = prototypes.get(kind)
        if prototype is None:
            raise ValueError("MPJ_PROTOTYPE: no template record for " + name)
        # A record read from an existing project keeps every byte it had, which is
        # what makes read/write round-trips lossless; a new layer clones the prototype.
        raw = bytearray(item.get("raw", prototype) if isinstance(item, dict) else prototype)
        previous = raw[_NAME_OFFSET:_NAME_OFFSET + _NAME_LENGTH].split(b"\0", 1)[0].decode("gbk", "replace")
        if not previous or layer_name(previous) != name:
            encoded = (".\\" + name).encode("gbk")
            if len(encoded) > _NAME_LENGTH:
                raise ValueError("MPJ_LAYER_NAME: relative path exceeds the 255-byte buffer")
            # The whole fixed buffer is replaced: NUL-tail strings left from a
            # previous path are stale, never reused.
            raw[_NAME_OFFSET:_NAME_OFFSET + _NAME_LENGTH] = encoded + b"\0" * (_NAME_LENGTH - len(encoded))
        raw[0] = kind
        if isinstance(item, dict):
            if "state" in item:
                raw[1] = int(item["state"]) & 0xFF
            elif "visible" in item:
                raw[1] = 2 if item["visible"] else 0
            if item.get("extent") is not None:
                struct.pack_into("<4d", raw, _BOX_OFFSET, *_extent(item["extent"]))
        if box is not None:
            struct.pack_into("<4d", raw, _BOX_OFFSET, *box)
        records += bytes(raw)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(header) + bytes(records) + trailer)
    result = read_project(target)
    if [layer["file"] for layer in result["layers"]] != names:
        raise ValueError("MPJ_READBACK: layer order changed after writing")
    return result
