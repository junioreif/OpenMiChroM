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

Save a simulation as native CNDB 5
===================================

The usual ``trajFormat="cndb"`` writes
native CNDB 5.1. You can also omit the format. Use a new output name for
each simulation. Close the trajectory once, after the last call to ``run``:

.. code-block:: python

   sim.createReporters(traj=True, trajFormat="cndb", outputName="run", interval=1000)
   sim.run(nsteps=5000)
   sim.closeTrajectory()

The first chain is ``run_0.cndb`` in the simulation output folder. To save a
single snapshot instead, use ``sim.saveStructure("snapshot", mode="cndb")``.
Native files are available only after closing and never overwrite a previous
run. Save at least one frame: the run must reach a reporting step.

**Compatibility:** Use ``trajFormat="cndb-hdf5"`` for programs that open
files with h5py or earlier viewer releases. As before, ``trajIndexed=False``
selects unindexed HDF5. The filename extension is the same in every case.

.. code-block:: python

   from pathlib import Path
   from OpenMiChroM import CndbTools

   with CndbTools.open(Path(sim.folder) / "run_0.cndb") as run:
       print(run.format_version, run.frame_ids, run.types[:5])
       xyz = run.xyz(frames=[run.frame_ids[0]])
       print(xyz.shape)  # (1, beads in this chain, 3)

Both reporters count saved frames from zero. The native reporter also
records the OpenMM step and time (ps) separately from those IDs. For
native files, ``run.trajectory_annotations`` holds the selected trajectory's
typed ``attrs`` and ``children``, including ``children["time"]["data"]`` and
``children["simulation_step"]["data"]`` when available. It is ``None`` for
other layouts or if annotations were skipped. Use ``types`` and
``genomic_positions`` across formats. To save known genomic intervals,
pass ``trajGenomicPositions=intervals`` (one integer pair per simulation
bead) to the native reporter. No genomic resolution is inferred.

The reporter splits a 64 MiB coordinate buffer budget across all chains.
Allow temporary disk space in the output folder for the compressed data
and the finalized files. See :doc:`/Tutorials/write_indexed_cndb` for a
short, self-contained example that checks both versions over HTTP.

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
paged reader. If an old script passes ``index_cache_path``, automatic mode
uses the cache only for files with a legacy HDF5 object map. For newer
directories and explicit frame or annotation selections it reads the file
directly, leaving the cache untouched. Use ``strategy="embedded"`` only
to require the legacy object map.

For public Dropbox, Google Drive and OneDrive links, the client recognizes
common file-sharing URLs and requests the download endpoint. A provider may
instead return a login, quota or confirmation page. In that case supply a
direct, authorized download URL that returns HTTP 206 or download locally.
The reader does not log in, bypass access controls or refresh expired links.
Do not share signed URLs or cache files containing them.

Experimental CNDB layouts
==========================

Create a separate, verified copy. Use new file names for the outputs:

.. code-block:: python

   CndbTools.repack("run.cndb", "run-2.1.cndb", version="2.1")
   CndbTools.repack("run.cndb", "run-3.cndb", version="3.0")
   CndbTools.repack("run.cndb", "run-4.cndb", version="4.0")
   CndbTools.repack("run.cndb", "run-41.cndb", version="4.1")
   CndbTools.repack("run.cndb", "run-5.cndb", version="5.0")
   CndbTools.repack("run.cndb", "run-51.cndb", version="5.1")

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
* **5.1** chooses a lossless encoding separately for each block, including
  blocks with unobserved positions. It preserves coordinate precision and
  direct frame access. A 5.0-only reader needs a 5.0 copy.

All versions preserve numeric IDs and ``t_`` labels. Readers that expect
separate datasets for each frame need an update for 3.0 and later.
Opening 4.1 with an HDF5 library does not by itself give an older CNDB
application support for the new layout. To recover an ordinary packed
HDF5 file from a native archive, use:

.. code-block:: python

   CndbTools.repack("run-5.cndb", "restored.cndb", version="4.0")

``CndbTools.writer`` defaults to 5.1. Set ``version="4.0"`` for uncompressed
HDF5 or ``version="4.1"`` for the hybrid layout. Both require ``n_frames``.
``fast_start=True`` selects 4.0 when no version is given. Native 5.0 and 5.1 can omit
``n_frames`` if the simulation length is unknown.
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

One chromosome or a whole nucleus
----------------------------------

One chromosome can stay in a standalone file. No replica number, external
index or assembly step is required. Here the simulation stops after two
frames. The file is ready for streaming when the context manager closes.

.. code-block:: python

   import numpy as np
   from OpenMiChroM import CndbTools

   xyz = np.array([[0, 0, 0], [1, 0, 0]], dtype="float32")
   with CndbTools.writer("chr1.cndb", types=["A1", "B2"], version="5.1") as out:
       out.write(10, xyz)
       out.write(20, xyz + 1)
   frame = CndbTools.read_frame("chr1.cndb", 20)

If each chromosome has its own file, ``combine`` creates a single CNDB 5
archive. It keeps trajectories separate: it does **not** join their time
axes, renumber frames, concatenate beads or transform coordinates. Each
key identifies a replica, chromosome and optional copy. Use the same
replica number for chains from the same run.

.. code-block:: python

   sources = {
       (1, "chr1", "A"): "run1/maternal.cndb",
       (1, "chr1", "B"): "run1/paternal.cndb",
       (2, "chr1", "A"): "run2/maternal.cndb",
       (2, "chr1", "B"): "run2/paternal.cndb",
   }
   CndbTools.combine(sources, "ensemble.cndb")
   print(CndbTools.catalog("ensemble.cndb"))
   name = "replica1_chr1_copyB"
   frame = CndbTools.read_frame("ensemble.cndb", 0, trajectory=name)
   CndbTools.extract("ensemble.cndb", "copyB.cndb", trajectory=name)

For a single copy use a key like ``(1, "chr2")`` (name: ``replica1_chr2``).
To select from an existing multi-trajectory source, use a value such as
``("old.cndb", "replica1_chr2")`` instead of a path alone.
``combine`` and ``extract`` require closed local files. They can use supported
HDF5 trajectories or copy native coordinate blocks without recompression.
They never overwrite an existing file. ``catalog`` accepts a local CNDB 5
file or a range-capable URL and reads no coordinates or annotations.

For numbered files written by ``SaveStructure``, supply the chain order
once. The number in ``traj_0.cndb`` is a **zero-based chain index**, not
a chromosome identifier. This example assumes paired autosomes, followed
by X and Y. Change the list to match your actual simulation.

.. code-block:: python

   order = [(f"chr{i}", copy) for i in range(1, 23) for copy in ("A", "B")]
   order += ["chrX", "chrY"]
   runs = {1: "run1/traj_{index}.cndb", 2: "run2/traj_{index}.cndb"}
   CndbTools.combine(runs, "nuclei.cndb", chromosomes=order)

This creates 92 trajectories. Use exactly one ``{index}`` in the filename.
Missing or extra numbered files stop the assembly. To combine a subset,
map the files explicitly as in the first example.

The catalog sorts by replica, chromosome and copy. For numbered files
it also preserves the original chain index. To recover the order in run 1:

.. code-block:: python

   records = CndbTools.catalog("nuclei.cndb")
   run1 = sorted((r for r in records if r["replica"] == 1),
                 key=lambda r: r["chain_index"])

By default numeric frame IDs and any time arrays must agree **within each
replica**. Conflicting ``coordinate_units`` declarations are rejected; no
coordinates are rescaled. The two replicas may have different lengths.
Use ``synchronized=False`` only when grouping independent trajectories.
Matching IDs do not establish a common time origin or coordinate system.
If the files do not declare units, check them before combining.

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

Reading and writing 4.1 and 5.x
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
   * - 5.0 and 5.1
     - 2 requests with regular IDs, 3 with irregular IDs
     - 1 request

These counts assume a full frame or one contiguous bead range fitting a
64 MiB response and an inline directory. A large native directory adds one
request for the selected descriptor page. Opening with annotations, redirects, or requesting
multiple disjoint regions can require more requests. 4.0 fast start can
read exactly the selected coordinate bytes; 4.1 decompresses the entire
frame even for a small region. In 5.x, no previous frame is needed to
decode a block. Differences are computed on integer bit patterns, without
rounding the original floats. A block is stored raw if compression would
not reduce its size.

For local files and URLs in CNDB 4.1, 5.0 or 5.1, use stored labels in file order:

.. code-block:: python

   with CndbTools.open(url) as reader:
       xyz = reader.xyz(frames=reader.frame_ids[:500])
       print(reader.stream_stats()["coordinate_range_requests"])

Physically adjacent HDF5 chunks (4.1) or native slots (5.x) share a file
read or HTTP request up to 4 MiB. A single larger frame can still be read.
The reader does not bridge gaps between selected tiles or reorder frames.
Use ``batch_frames=16`` to limit each read to 16 frames,
or ``batch_frames=1`` to disable grouping. This limits transfer buffers, not
the size of the returned array.

Both formats are for **immutable** files. Write a new copy after edits.
4.1 uses a 16 KiB HDF5 user block and 5.0 reserves 32 KiB at the front.
In 5.0, descriptors that exceed the initial directory are paged. The
names and page references must still fit in 32 KiB. Frames larger than
64 MiB are rejected.
For 5.0, plan temporary storage for one compressed trajectory at a time:
after 64 MiB the writer uses a temporary file to determine slot sizes.
The native reader and writer do not import h5py. The OpenMiChroM package
still depends on h5py for HDF5 inputs, outputs and conversions.

To run a small round-trip and HTTP check without downloading example files:

.. code-block:: console

   $ python -m OpenMiChroM.test --only simulation --only cndb --only stream

For the binary layout, decoder steps and a worked HTTP byte-range example,
see :doc:`cndb_archive_layout`.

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

Streaming legacy indexed HDF5 files builds on Jim Robinson's ``hdf5-indexer`` and
``hdf5-indexed-reader`` projects and an adapted ``pyfive`` reader by Jonathan
J. Helmus and the Pyfive Development Team and contributors. See
:doc:`software credits </Developer/structural_file_io_credits>` for their roles,
the Zarr-derived selection code, h5py/HDF5, and license notices. Native
5.0 shares the idea of locating data before reading it, but calculates
coordinate addresses from its own directory without an HDF5 index. Use the
:doc:`citation guide <citing>` to credit the NDB/CNDB resource and the data
producers for your selected trajectory.
