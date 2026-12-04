Vendored Dependencies
=====================

`OpenMiChroM._cndb_stream._vendor.hdf5_indexed_reader.pyfive` contains an
adapted copy of **pyfive**, not the JavaScript `hdf5-indexed-reader` package.
The historical directory name is retained for import compatibility. This
backend inspects HDF5 object headers through HTTP Range reads when a CNDB file
contains an embedded object index.

pyfive source and license
------------------------

The upstream baseline is pyfive **v1.0.1**, commit
`628f2272906f1c6b2fe51706b80176d6fa7182ed`. The source is credited to Jonathan
J. Helmus and the Pyfive Development Team, including Valeriu Predoi, David
Hassell, Bryan Lawrence, and Kai Muehlbauer. The original BSD-3-Clause notice
is preserved in `hdf5_indexed_reader/pyfive/LICENSE.txt`.

- Source: https://github.com/NCAS-CMS/pyfive/tree/v1.0.1
- Authors: https://github.com/NCAS-CMS/pyfive/blob/v1.0.1/pyproject.toml
- License: https://github.com/NCAS-CMS/pyfive/blob/v1.0.1/LICENSE.txt

Local adaptations include package-relative imports, embedded-index lookup,
and HDF5 signature, heap-padding, attribute, and filter handling. These files
are not an unmodified upstream release.

Inherited Zarr code
-------------------

`pyfive/indexing.py` includes code adapted from Zarr, as documented in its
upstream header dated 23 February 2024. Credit belongs to the Zarr Developers.
The MIT notice is preserved in `hdf5_indexed_reader/pyfive/LICENSE-ZARR.txt`,
using the notice from Zarr v2.17.0; this identifies the license source, not an
assertion that every inherited line matches that release.

- Source: https://github.com/NCAS-CMS/pyfive/blob/v1.0.1/pyfive/indexing.py
- License: https://github.com/zarr-developers/zarr-python/blob/v2.17.0/LICENSE.txt

Indexed HDF5 conventions
------------------------

Jim Robinson's **hdf5-indexer** and **hdf5-indexed-reader** projects provide
the embedded object-index convention used for compatibility. The latter is a
JavaScript reader based on jsfive; it is not installed or imported by this
Python package. The existing Jim Robinson MIT notice is retained at
`hdf5_indexed_reader/LICENSE`; it does not replace the pyfive or Zarr notices.

- https://github.com/jrobinso/hdf5-indexer
- https://github.com/jrobinso/hdf5-indexed-reader

OpenMiChroM implements its index writer internally. Coordinate payload reads
are handled by its internal CNDB streaming backend with strict byte-range
requests. pyfive and Zarr are vendored code, not additional installation
dependencies. All three license notices must accompany source and wheel
distributions.
