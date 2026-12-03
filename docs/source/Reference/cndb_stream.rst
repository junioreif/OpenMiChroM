=====================
CNDB format and I/O
=====================

CNDB stores chromosome structures as a series of frames (saved configurations).
You can read a file on your computer or select frames and beads from a
supported online file without downloading the whole trajectory. A bead
represents a genomic region at the resolution used to build the model.
Streaming reads the file's index and metadata as well as the coordinates you
request, so a small selection does not mean the total download is equally small.

Start with :doc:`/Tutorials/stream_remote_cndb` for a runnable example or
:doc:`/Tutorials/stream_remote_cndb_explained` for a plain-language explanation.
The details below describe the file format and reader options.

``CndbTools.load`` accepts either a local path (including
``os.PathLike`` objects) or an HTTP(S) URL. Strings are classified as remote
only when they contain a URL delimiter and pass strict scheme/host validation;
unusual local names such as ``archive:trajectory.cndb`` remain local paths.
``CndbTools.from_remote`` remains available as the explicit remote constructor.
The historical ``cndbTools`` class name and the preferred ``CndbTools`` name are
aliases for the same class.

Remote reads require a server that honors byte-range requests with ``206
Partial Content`` and a matching ``Content-Range`` header. A server that returns
``200 OK`` is rejected to prevent an accidental full-file download. Redirects
are followed only to another valid HTTP(S) URL. Short responses, missing files,
bad indexes, corrupt layouts, invalid frames, and unsupported versions raise
specific exceptions from ``OpenMiChroM._cndb_stream``.

Format metadata
===============

Classic writers (including ``OpenMiChroM.Converters.ndb_to_cndb``) store
the following attributes on the HDF5 root:

.. code-block:: text

   format = "cndb"
   format_version = "1.0.0"

The reader checks the file-format version before loading coordinates:

* Missing metadata and explicit 0.x versions are read as legacy files with a
  ``LegacyCNDBVersionWarning``.
* Valid 1.x and 2.x versions are supported. The version 2 layout keeps numeric
  frame datasets and types, and adds a Header with
  ``format_name="OpenMiChroM-CNDB"`` and ``format_version="2.0"``.
  The reporter can embed an index for HTTP range reads; close it to finalize
  the index before sharing the file. See :doc:`/Tutorials/write_indexed_cndb`.
* Malformed versions, unknown format markers, and future major versions fail
  before coordinate data is returned.

The index is a lookup table that tells the reader where data is stored in the
file. It has its own format, layout, and version fields, which are also checked.
A separate index file, also called a sidecar, must describe the same trajectory
file you are opening. Rebuild the index if you change that file.

Radial analysis compatibility
=============================

``compute_RDP`` and ``compute_RadNumDens`` use exact spherical shell
volumes by default (``normalization="shell-volume"``). To reproduce older
profiles, pass ``normalization="legacy"`` explicitly. Report the convention
when comparing results across software versions.

Caching and cleanup
===================

Coordinate indexes preserve the HDF5 byte order, including big-endian float32
and float64 data. Older JSON indexes that stored only a type name recover the
byte order from the local file or bounded remote header reads. If that recovery
fails, reading raises an actionable error rather than guessing; rebuild the
sidecar with ``build_index()`` or use the embedded-index reader.

Metadata byte reads use a bounded memory buffer. The parsed index and cached
metadata can remain in memory while the reader object exists; ``close()``
stops further reads. If ``index_cache_path`` is supplied, the parsed object
index is also saved as a JSON.gz file. This saved cache belongs to you and is
not removed by ``close()``. Temporary ``.tmp`` cache files are removed on both
success and failure. ``index_path`` selects a separate index file on your
computer; ``index_url`` selects one available online.

Use a context manager whenever practical:

.. code-block:: python

   from OpenMiChroM.CndbTools import CndbTools

   with CndbTools().load(url, index_cache_path="trajectory.index.json.gz") as tools:
       coordinates = tools.xyz(frames=[1], beadSelection=range(100))
       print(tools.stream_stats())

Calling ``close()`` more than once is safe for local and remote readers.
Trying to read a closed file raises an error. ``stream_stats()`` reports index,
metadata, and coordinate bytes separately, so you can see how much data was read.

Default remote tests use a temporary local HTTP range server and require no
internet access. The optional live ENCODE check is enabled by
``OPENMICHROM_RUN_ENCODE_STREAM_TESTS=1`` or ``scripts/validate.py --network``.

Credits and related references
==============================

CNDB streaming builds on Jim Robinson's ``hdf5-indexer`` and
``hdf5-indexed-reader`` projects and an adapted ``pyfive`` reader by Jonathan
J. Helmus and the Pyfive Development Team and contributors. See
:doc:`software credits </Developer/structural_file_io_credits>` for their roles,
the Zarr-derived selection code, h5py/HDF5, and license notices. Use the
:doc:`citation guide <citing>` to credit the NDB/CNDB resource and the data
producers for your selected trajectory.
