"""Internal structural file detection and routing helpers."""

from .formats import StructuralFileInfo
from .selections import coalesce_indices


def __getattr__(name):
    if name == "detect_structural_file":
        from .detect import detect_structural_file
        return detect_structural_file
    if name == "convert_structure_file":
        from .converters import convert_structure_file
        return convert_structure_file
    raise AttributeError(name)


__all__ = [
    "StructuralFileInfo",
    "coalesce_indices",
    "convert_structure_file",
    "detect_structural_file",
]
