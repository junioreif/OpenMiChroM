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

Opening large files
===================

Use ``CndbTools.open`` for automatic local or HTTP access. Pass a trajectory
name for a file with multiple chromosomes or replicas. Choose frames by their
stored IDs, not by their position in a list.

.. code-block:: python

   from OpenMiChroM import CndbTools

   url = ("https://encode-public.s3.amazonaws.com/2023/02/02/"
          "7f75d816-342a-4b49-adbd-aaa499dc5201/ENCFF161DID.cndb")
   # One frame, no type or genomic annotations. Only beads 0 to 99.
   positions, traffic = CndbTools.read_frame(
       url, 7312, trajectory="replica1_chr1", stop=100, return_stats=True
   )
   print(traffic["http_requests"], traffic["bytes_read"])

   # Keep the connection open for repeated reads and analysis.
   with CndbTools.open(url, trajectory="replica1_chr1") as reader:
       print(reader.format_version, reader.indexed, reader.Nframes)
       xyz = reader.xyz(frames=[7312, 1, 9999], beadSelection=range(100))

Without ``return_stats=True``, ``read_frame()`` returns just the coordinates.
The optional counters include remote metadata and exclude HTTP headers.
They are zero for local files.

If you already know the IDs, pass ``frames=[7312, 1, 9999]`` **when opening**
the URL. For numeric-frame archives this skips downloading the global index.
The returned view lists only those frames in numeric order; pass the IDs
again to ``xyz`` for a specific order. In paged mode, a named remote trajectory
is opened without enumerating unrelated groups. On old files with no index,
listing every frame may require many HTTP requests.

The paged reader uses a persistent HTTP connection and caches HDF5 pages in
memory. ``stream_stats()["bytes_read"]`` measures response payloads, including
pages fetched for metadata. Pages can contain parts of other datasets.
Index bytes include the frame directory lookup; chunked reads can fetch
whole blocks. By default, ``load``, ``open`` and ``from_remote`` use the same
paged reader. Pass ``strategy="embedded"`` or an explicit index cache to use
the original embedded-index reader.

For public Dropbox, Google Drive and OneDrive links, the client recognizes
common file-sharing URLs and requests the download endpoint. A provider may
instead return a login, quota or confirmation page. In that case supply a
direct, authorized download URL that returns HTTP 206 or download locally.
The reader does not log in, bypass access controls or refresh expired links.
Do not share signed URLs or cache files containing them.

Experimental CNDB layouts
==========================

Create a separate, verified copy. The simulation reporter defaults do not
change. Use new file names for the outputs:

.. code-block:: python

   CndbTools.repack("run.cndb", "run-2.1.cndb", version="2.1")
   CndbTools.repack("run.cndb", "run-3.cndb", version="3.0")
   CndbTools.repack("run.cndb", "run-4.cndb", version="4.0")
   CndbTools.repack("run.cndb", "run-41.cndb", version="4.1")
   CndbTools.repack("run.cndb", "run-5.cndb", version="5.0")

* **2.1** keeps the individual frame datasets and adds a compressed
  ``_cndb_offsets`` table per trajectory (or at the root). Its two uint64
  columns store the numeric frame ID and the HDF5 object header address,
  not a coordinate byte address. The reader uses IDs to open named datasets.
  Rebuild the table after any changes. This is not a Jim Robinson ``/_index``.
* **3.0** replaces those datasets with ``coordinates[frame, bead, xyz]``
  and an increasing int64 ``frame_ids`` vector. A chunk spans one frame and
  up to 8,192 beads. Gzip and shuffle are enabled unless ``compression=False``.
* **4.0** uses the same two arrays but stores both contiguously in an ordinary
  HDF5 file. The reader gets the coordinate offset from HDF5. A frame or
  contiguous bead range takes one HTTP request for the coordinates after
  opening (one request per 64 MiB for larger reads). Opening still requires
  metadata and the selected trajectory's ID table. This layout trades
  compression and resizing for direct byte access. It requires no separate
  index, storage provider SDK or Zarr installation.
* **4.1** combines a fast-start directory with the compressed arrays of
  3.0. Use it if other software needs to open the file with HDF5. Each
  trajectory has a small map of its compressed chunks. Streaming one frame
  reads the directory, that trajectory's map and one complete frame.
* **5.0** is a separate binary format, not HDF5. It stores independently
  compressed blocks of at most 1,600 beads. The directory gives the size
  of each block's slot, so the reader can jump directly to a frame. A
  contiguous selection only reads the slots it intersects.

All versions preserve numeric IDs and ``t_`` labels. Readers that expect
separate datasets for each frame need an update for 3.0 and later.
Opening 4.1 with an HDF5 library does not by itself give an older CNDB
application support for the new layout. To recover an ordinary packed
HDF5 file from a 5.0 archive, use:

.. code-block:: python

   CndbTools.repack("run-5.cndb", "restored.cndb", version="4.0")

To write a new trajectory one frame at a time, specify the final count.
The default is 4.0. Pass ``version="4.1"`` or ``version="5.0"`` to
``CndbTools.writer`` to use either experimental archive.
IDs must increase but need not be consecutive. Each frame must have the same
shape and float32 or float64 dtype. The file appears only on successful close:

.. code-block:: python

   import numpy as np
   from OpenMiChroM import CndbTools

   xyz = np.array([[0, 0, 0], [1, 0, 0]], dtype="float32")
   with CndbTools.writer("example.cndb", types=["A1", "B2"], n_frames=2) as out:
       out.write(10, xyz)
       out.write(20, xyz + 1)

   second = CndbTools.read_frame("example.cndb", 20)

Fast start for immutable archives
---------------------------------

For an archive with regularly spaced frame IDs, try
``CndbTools.repack("run.cndb", "fast.cndb", version="4.0", fast_start=True)``.
The same option is available in ``CndbTools.writer``. It reserves a 16 KiB
`HDF5 user block <https://docs.h5py.org/en/stable/high/file.html#user-block>`_
at the start of the file. It stores a compact binary directory, **not** a
second copy of the coordinates. A remote ``read_frame()`` reads the directory
in its first 32 KiB request and then fetches the requested coordinates.
These are two requests for a contiguous selection up to 64 MiB, excluding
redirects.

If you only want positions, keep the directory in memory while you
read more frames from the same URL:

.. code-block:: python

   with CndbTools.open(url, trajectory="replica1_chr1", annotations=False) as reader:
       first = reader.xyz(frames=[7312])
       region = reader.xyz(frames=[1, 9999], beadSelection=range(100))
       print(reader.stream_stats()["bytes_read"])

On a remote fast-start file the first request gets the directory; each
subsequent frame or contiguous region needs just its own coordinates.
In coordinates-only mode, ``types`` is empty and ``genomic_positions`` is
``None``. Leave out ``annotations=False`` for analyses that use them.

This option is experimental. The directory contains absolute offsets.
Treat the file as immutable: if another tool edits, resizes or repacks it,
regenerate the directory by repacking to a new file before sharing it.
The length and checksum checks cover the directory and the first part of
the HDF5 file, not all coordinates or annotations. Programs that expect an
HDF5 signature at byte zero may not recognize the prefix. For irregular IDs,
large directories, or older readers, omit ``fast_start``.

Reading and writing 4.1 and 5.0
--------------------------------

Keep the same ``open()``, ``load()``, ``xyz()`` and ``read_frame()`` calls.
The reader identifies the format from the file, not the URL or suffix.
For typical frames on a range-capable server without redirects:

.. list-table::
   :header-rows: 1

   * - Coordinates only
     - First frame from a URL
     - Further frame in the open trajectory
   * - 4.0 fast start
     - 2 requests
     - 1 request
   * - 4.1
     - 3 requests
     - 1 request
   * - 5.0
     - 2 requests with regular IDs, 3 with irregular IDs
     - 1 request

These counts assume a full frame or one contiguous bead range fitting a
64 MiB response. Opening with annotations, redirects, or requesting
multiple disjoint regions can require more requests. 4.0 fast start can
read exactly the selected coordinate bytes; 4.1 decompresses the entire
frame even for a small region. In 5.0, no previous frame is needed to
decode a block. Differences are computed on integer bit patterns, without
rounding the original floats. A block is stored raw if compression would
increase its size.

Both formats are for **immutable** files. Write a new copy after edits.
4.1 uses a 16 KiB HDF5 user block and 5.0 reserves 32 KiB at the front.
Oversized directories and frames larger than 64 MiB are rejected.
For 5.0, plan temporary storage for one compressed trajectory at a time:
after 64 MiB the writer uses a temporary file to determine slot sizes.
The native reader and writer do not import h5py. The OpenMiChroM package
still depends on h5py for HDF5 inputs, outputs and conversions.

To run a small round-trip and HTTP check without downloading example files:

.. code-block:: console

   $ python -m OpenMiChroM.test --only cndb --only stream

For developers implementing a reader, see :doc:`cndb_archive_layout`.

.. toctree::
   :hidden:

   cndb_archive_layout

Nested HDF5 copies can include a small JSON list of trajectory names in the root
attribute ``_cndb_trajectories``. It lets remote readers list chromosomes and
replicas without opening every group. Files without this hint remain readable.

Repacking verifies frame IDs, shape, dtype and every coordinate byte before
publishing a new local file. It requires consistently labeled float32 or
float64 frames, rejects unsupported per-frame attributes when packing and
does not interpolate missing coordinates. For a directory, run
``python scripts/stage_cndb.py INPUT NEW_OUTPUT --version 3.0`` from a
checkout. Inspect the inventory, then add ``--write`` to stage copies and a
manifest. Check failures before considering a migration.

For a remote legacy archive with an embedded index and a strong ETag,
``CndbTools.build_remote_index(url, "chr1.cndi", trajectory="replica1_chr1")``
extracts a compact per-trajectory directory once. Serve that file on a
range-capable server, then pass its URL as ``directory_url`` to
``CndbTools.open`` along with the original URL and trajectory. The client
checks file size, ETag and trajectory before using the directory. This
optional extension is specific to the Python reader.

Run ``PYTHONPATH=. python scripts/benchmark_cndb_next.py NEW_FOLDER --repeat 2``
from a checkout with the test dependencies. Repeat with the same folder and
``--directories`` to compare an HTTP directory served on loopback with live
coordinates. The test times opening through receipt of the first requested
frame without a persistent cache. Repacked eight-frame copies use loopback
only. Do not compare their latencies with public internet measurements.

Comparing full remote archives
------------------------------

Run the following from the checkout on a dedicated Unix scratch host, once
per accession (``ENCFF161DID`` or ``ENCFF837YND``). Allow space for the original
(about 139 GB) and two or three full copies per accession. Use a new, private directory
(mode 700). Replace the path and hostname with the actual values.

.. code-block:: console

   $ python -m scripts.stage_encode_remote ENCFF161DID --scratch /scratch/example --execute-on NODE
   $ cd /scratch/example
   $ python /path/to/checkout/scripts/serve_cndb_benchmark.py ENCFF161DID.cndb ENCFF161DID-2.1.cndb ENCFF161DID-3.0.cndb

The first command verifies the source checksum and checks all converted
coordinates before publishing each scratch file. The second serves only
the listed files on the host's loopback interface. Forward the printed
port over SSH, keeping the URL token private. On a **different machine**,
set ``CNDB_BENCHMARK_URL`` to the forwarded base URL including its token
and run from the checkout:

.. code-block:: console

   $ python -m scripts.benchmark_cndb_remote_versions ENCFF161DID --repeats 6

To include 4.0, add ``--include-v4`` to both the staging and benchmarking
commands, and append ``ENCFF161DID-4.0.cndb`` to the server's file list.
Use a multiple of four trials to balance the order for four files.
The default uses ``replica1_chr1``. Repeat with ``--random-trajectories``
to sample distinct chromosome/replica groups. Set ``--seed`` to reproduce
the selection. Each version is tested on the same trajectory and frame IDs.

If the files have independent download links, set ``CNDB_BENCHMARK_URLS``
instead of ``CNDB_BENCHMARK_URL``. Its value is a JSON object mapping
``"original"``, ``"2.1"``, ``"3.0"`` and optionally ``"4.0"`` to their HTTP(S)
URLs. Keep signed URLs private. For fair comparisons use the same host
and network route for all versions.

The client checks all trajectory directories before timing. Each trial
opens a fresh HTTP connection, reads the remote directory and requests the
same randomly selected full frames in each format. It rotates the order,
checks the returned data and reports individual times, medians and p95.
``cold_s`` includes opening, index lookup, metadata and the first frame.
``index_lookup_s`` includes discovery and decoding and can reuse pages fetched during
that open. ``index_transfer_s`` separately requests only the directory's
stored bytes, after locating it on a new connection. It includes HTTP latency
but excludes connection setup and decoding. It is not added to ``cold_s``.
``single_frame_s`` opens a fresh connection to read a separate, randomly
selected ID without annotations. ``single_frame_bytes`` includes the directory
and metadata needed for that request. ``warm_s`` measures different frames
on the same open connection.
``region_s`` measures up to 100 contiguous beads on another frame.
The client uses no local data or index files. Server caches are not flushed.
Stop the server after testing. To measure just the published original from
ENCODE, use ``--original-only``; this is a different network path.

Measuring fast-start and native archives
-----------------------------------------

The following is a separate test of **four complete files**. On the
storage host, prepare a 3.0 file and a 4.0 file with ``fast_start=True``,
and repack to 4.1 and 5.0 as above. Serve the four files under the names
``ENCFF161DID-3.0.cndb``, ``ENCFF161DID-4.0S.cndb``,
``ENCFF161DID-4.1.cndb`` and ``ENCFF161DID-5.0.cndb``.
Use the same private base URL variable as above, or supply a JSON mapping
with keys ``3.0``, ``4.0S``, ``4.1`` and ``5.0`` for independent links.
Run the client from a different machine:

.. code-block:: console

   $ python -m scripts.benchmark_cndb_archives ENCFF161DID --seed 451

Replace the accession everywhere to test ``ENCFF837YND``. The client
compares complete frames and a 100-bead region byte for byte across all
four versions. By default it reads coordinates only. Add ``--annotations``
to measure opening with types and genomic intervals. Each JSON line after
the run settings contains the same trial in all four formats. Times are
in seconds. ``open_s`` includes the actual network requests and decoding
needed to open the selected trajectory. ``single_s`` measures a separate
one-frame call without annotations. ``warm_s`` measures further random
frames in the open trajectory. The separate ``index_transfer_s`` measurement
refetches the stored ID table (3.0), compact directory (4.0S or 5.0), or
directory and chunk map (4.1) over a connected stream. It excludes
padding and other HDF5 metadata and is **not** added to ``open_s``.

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
* 3.x files require packed coordinates and explicit frame IDs.
* 4.0 requires contiguous uncompressed coordinates and signed int64 IDs.
* 4.1 stores shuffled gzip chunks and an embedded byte-range directory.
* 5.0 requires the native binary signature. Changing the version attribute
  of an HDF5 file does not convert it to 5.0.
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
