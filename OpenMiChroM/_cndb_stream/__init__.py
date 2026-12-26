"""Internal CNDB streaming backend for OpenMiChroM CNDBTools."""

from .analysis import distance_matrix, radius_of_gyration
from .exceptions import (
    CNDBFormatError,
    CNDBIndexError,
    CNDBStreamError,
    FrameNotFoundError,
    LegacyCNDBVersionWarning,
    RangeRequestUnsupportedError,
    RemoteAccessError,
    UnsupportedCNDBVersionError,
    UnsupportedLayoutError,
)
from .version import CNDB_FORMAT_NAME, CNDB_FORMAT_VERSION


def __getattr__(name):
    # A native CNDB 5 archive can be read and written without loading HDF5.
    if name == "IndexedCNDB":
        from .reader import IndexedCNDB
        return IndexedCNDB
    if name == "write_embedded_index":
        from .embedded_writer import write_embedded_index
        return write_embedded_index
    raise AttributeError(name)


__all__ = [
    "CNDBFormatError",
    "CNDB_FORMAT_NAME",
    "CNDB_FORMAT_VERSION",
    "CNDBIndexError",
    "CNDBStreamError",
    "FrameNotFoundError",
    "IndexedCNDB",
    "LegacyCNDBVersionWarning",
    "RangeRequestUnsupportedError",
    "RemoteAccessError",
    "UnsupportedCNDBVersionError",
    "UnsupportedLayoutError",
    "distance_matrix",
    "radius_of_gyration",
    "write_embedded_index",
]
