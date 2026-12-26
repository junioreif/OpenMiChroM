"""Lossless, non-executable CNDB 5 annotation pages (typed arrays and groups)."""
from base64 import b64decode, b64encode
from math import prod
import re

import numpy as np

from .archive import MAX_PAGE, pack, unpack
from .exceptions import CNDBFormatError

_TYPE = re.compile(r"[<>|](?:b1|[iu][1248]|f[248]|c(?:8|16)|S[1-9][0-9]{0,6})")


def _encode(value):
    data = np.asarray(value)
    if data.dtype.kind in "OU":
        text = data.dtype.kind == "U" or (data.dtype.metadata or {}).get("vlen") is str
        items = []
        for item in data.flat:
            if isinstance(item, str):
                items.append(item)
            elif isinstance(item, bytes):
                items.append([b64encode(item).decode("ascii")])
            else:
                raise CNDBFormatError("Only strings are supported as variable-length annotations.")
        return ["utf8" if text else "bytes", list(data.shape), items]
    if not _TYPE.fullmatch(data.dtype.str) or "enum" in (data.dtype.metadata or {}):
        raise CNDBFormatError(f"Unsupported annotation dtype {data.dtype}.")
    return [data.dtype.str, list(data.shape), b64encode(data.tobytes()).decode("ascii")]


def _decode(item):
    if not isinstance(item, list) or len(item) != 3:
        raise CNDBFormatError("Invalid annotation array.")
    kind, shape, content = item
    if (not isinstance(kind, str) or not isinstance(shape, list) or len(shape) > 32
            or any(type(n) is not int or not 0 <= n <= MAX_PAGE for n in shape)):
        raise CNDBFormatError("Invalid annotation dimensions.")
    elements = prod(shape)
    if kind in ("utf8", "bytes"):
        if not isinstance(content, list) or len(content) != elements or elements * 8 > MAX_PAGE:
            raise CNDBFormatError("Invalid string table length.")
        dtype = np.dtype("O", metadata={"vlen": str if kind == "utf8" else bytes})
        result = np.empty(elements, dtype=dtype)
        for i, part in enumerate(content):
            if isinstance(part, str):
                result[i] = part
            elif isinstance(part, list) and len(part) == 1 and isinstance(part[0], str):
                result[i] = b64decode(part[0], validate=True)
            else:
                raise CNDBFormatError("Invalid string annotation.")
    elif _TYPE.fullmatch(kind) and isinstance(content, str):
        dtype = np.dtype(kind)
        raw = b64decode(content, validate=True)
        if len(raw) != elements * dtype.itemsize:
            raise CNDBFormatError("Invalid annotation byte count.")
        result = np.frombuffer(raw, dtype=dtype)
    else:
        raise CNDBFormatError("Unsupported annotation type.")
    return result.reshape(shape)


def group():
    return {"attrs": {}, "children": {}}


def _transform(node, convert, depth=0):
    if (depth > 32 or not isinstance(node, dict) or not isinstance(node.get("attrs"), dict)
            or set(node) not in ({"attrs", "children"}, {"attrs", "data"})):
        raise CNDBFormatError("Invalid CNDB annotation tree.")
    if any(not key or "\0" in key for key in node["attrs"]):
        raise CNDBFormatError("Invalid CNDB attribute name.")
    output = {"attrs": {key: convert(v) for key, v in node["attrs"].items()}}
    if "data" in node:
        output["data"] = convert(node["data"])
    else:
        children = node["children"]
        if not isinstance(children, dict) or any(
                k in ("", ".", "..") or "/" in k or "\0" in k for k in children):
            raise CNDBFormatError("Invalid CNDB group.")
        output["children"] = {k: _transform(v, convert, depth + 1) for k, v in children.items()}
    return output


def write_tree(record, output, tree):
    payload = pack(_transform(tree, _encode))
    record["metadata"] = [output.tell(), len(payload)]
    output.write(payload)


def read_tree(record, read, limit=MAX_PAGE):
    span = record.get("metadata")
    if not isinstance(span, list) or len(span) != 2:
        raise CNDBFormatError("Missing CNDB annotation page.")
    try:
        tree = _transform(unpack(read(*span), min(MAX_PAGE, limit)), _decode)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CNDBFormatError("Invalid annotation encoding.") from exc
    if "children" not in tree:
        raise CNDBFormatError("Expected a CNDB annotation group.")
    return tree
