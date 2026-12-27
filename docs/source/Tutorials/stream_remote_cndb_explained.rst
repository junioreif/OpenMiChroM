How Remote CNDB Streaming Works
===============================

Streaming means reading part of an online file without downloading it all.
Use ``CndbTools.open(source)`` for a path or a direct download URL. You do not
need to tell it which version a file uses. The older
``CndbTools.from_remote(...)`` call is also supported.
For a runnable notebook, start with :doc:`stream_remote_cndb`; its short mode
works offline. Implementation details are in
:doc:`/Developer/structural_file_io_explained`.

The core idea
-------------

You may only need a few saved structures (**frames**) or chromosome regions
(**beads**) from a large trajectory. An **index** is a lookup table that tells
the reader where those coordinates are stored in the file. CNDBTools uses it
to read your selection without downloading the whole trajectory.

Opening the file also reads the index and other information about its layout
(**metadata**). Compressed data may require reading a larger block than the
coordinates you requested. The statistics below show these costs separately.

The following example uses the public ENCODE file ``ENCFF161DID`` and needs
internet access. It selects frame 1 and the first ten beads. Bead positions
start at zero; ``range(0, 10)`` includes positions 0 through 9. Use the frame
identifiers stored in your file; they are not necessarily consecutive.

.. code-block:: python

   from OpenMiChroM.CndbTools import CndbTools

   ENCODE_URL = (
       "https://encode-public.s3.amazonaws.com/2023/02/02/"
       "7f75d816-342a-4b49-adbd-aaa499dc5201/ENCFF161DID.cndb"
   )

   with CndbTools.from_remote(
       h5_url=ENCODE_URL,
       trajectory="replica1_chr1",
       index_cache_path="ENCFF161DID.embedded-index.json.gz",
   ) as tools:
       xyz = tools.xyz(frames=[1], beadSelection=range(0, 10))
       print(xyz.shape)  # (1 frame, 10 beads, 3 coordinates)
       print(tools.stream_stats())

The ``with`` block closes the reader when you finish, including if an error
occurs. The cache is a small index file saved in your working folder; it does
not contain the trajectory coordinates.

For a ``float32`` coordinate dataset, 10 beads require:

.. code-block:: text

   10 beads * 3 coordinates * 4 bytes = 120 coordinate bytes

The full ENCODE file used in the tutorial is about 139 GB. The call above does
not download that whole file. However, **120 bytes is only the coordinate
payload**, not the total download: the first open also reads about 25.5 MB of
index data plus metadata for this particular file.

What is read from the remote file?
----------------------------------

There are three categories of bytes:

``index_bytes_read``
  The embedded HDF5 index payload. For the ENCODE example this is about
  25.5 MB on the first open without a cache. If ``index_cache_path`` is used, later opens can load
  this metadata from the local cache instead.

``metadata_bytes_read``
  HDF5 object headers and dataset metadata needed to find coordinate datasets.
  The reader may fetch nearby bytes together to reduce the number of requests.

``data_bytes_read``
  Coordinate or chunk payload bytes. For contiguous uncompressed datasets this
  is the exact coordinate byte count for the requested bead range.

``bytes_read``
  The total of those categories.

Why HTTP Range requests matter
------------------------------

The backend sends HTTP requests with headers such as:

.. code-block:: text

   Range: bytes=123456-123575

The server must return:

.. code-block:: text

   206 Partial Content

If the server returns ``200 OK`` to a Range request, CNDBTools rejects the
response. A ``200 OK`` response often means the server ignored the byte range
and may be sending the whole file. Rejecting that response prevents accidental
large downloads.

What changes in CNDB 5?
-----------------------

The ENCODE example above uses the original HDF5 file and an optional
local index cache. Native CNDB 5 does not use this HDF5 cache. It keeps
a small directory at the front of the file and reads independently
compressed coordinate blocks. A collection may need an extra directory
page. For just the XYZ array, use ``CndbTools.read_frame(source, frame_id)``.
For types, genomic intervals and several frames, open one reader and reuse it.
Both choices work with the original ENCODE layout and native archives.

Try :doc:`write_indexed_cndb` to create both formats. The first frame ID
in that example is 0, whereas the ENCODE example starts at 1.

What the embedded index does
----------------------------

Indexed CNDB/HDF5 files contain:

.. code-block:: text

   /_index
   root attribute: _index_offset

``/_index`` stores a gzip-compressed JSON map of HDF5 object offsets. The root
``_index_offset`` attribute tells the reader where the ``/_index`` object is in
the HDF5 file. This lets CNDBTools jump directly to the metadata for paths such
as:

.. code-block:: text

   /replica1_chr1/spatial_position/1

Without an embedded index or a compatible separate index, finding each dataset
can require many remote requests. The automatic reader can inspect
unindexed HDF5 over HTTP ranges. It does not silently download the entire
file as a fallback.

How coordinate bytes are computed
---------------------------------

For a contiguous uncompressed frame dataset:

.. code-block:: text

   shape = (n_beads, 3)
   dtype = float32
   itemsize = 4
   row_size = 3 * itemsize = 12 bytes

For beads ``start:stop``:

.. code-block:: text

   byte_start = data_offset + start * row_size
   byte_length = (stop - start) * row_size

So for beads ``0:10``:

.. code-block:: text

   byte_length = 10 * 3 * 4 = 120 bytes

For the ENCODE ``replica1_chr1`` frame with 4,980 beads:

.. code-block:: text

   full frame = 4980 * 3 * 4 = 59,760 coordinate bytes

This is why selected bead ranges can be much cheaper than reading full frames.

Why small reads may not always feel faster
------------------------------------------

Remote reads have HTTP latency. A 10-bead read and a 1,000-bead read may take
similar wall time if each requires one HTTP request. The benefit is that the
coordinate payload is much smaller, and the savings become larger when reading
many frames or repeatedly analyzing selected loci.

Keep the same ``index_cache_path`` in the example above when reopening the
same unchanged file. Later opens can reuse the saved index and skip that
remote index read. If you replace or modify the trajectory, rebuild the file's
index and use a new cache path; both the index and cache must match the file.

Contiguous and non-contiguous bead selections
---------------------------------------------

Adjacent beads are the most efficient selection. Inside the ``with`` block
above, replace the ``xyz`` line with:

.. code-block:: python

   xyz = tools.xyz(frames=[1], beadSelection=range(0, 100))

You can also select beads separated along the chromosome. Nearby beads are
grouped into a small number of reads:

.. code-block:: python

   xyz = tools.xyz(frames=[1], beadSelection=[0, 1, 2, 10, 11, 12])

The backend can read two ranges, ``0:3`` and ``10:13``, then reassemble the
requested order in memory. If a sparse selection would require too many tiny
HTTP requests, CNDBTools may read the smallest enclosing range and select the
requested beads in memory. ``stream_stats()`` reports the strategy and any
**overfetch**: extra bytes read beyond the requested coordinates.

Chunked and compressed datasets
-------------------------------

When a frame is stored in one continuous, uncompressed block, the reader can
fetch just the requested coordinate bytes. Other files divide data into
blocks called **chunks**, which may also be compressed. The reader may need
the entire chunk to recover your selected coordinates.

Supported chunk filters include:

- no filter
- gzip/deflate
- shuffle + gzip
- shuffle + gzip + Fletcher32

Unsupported custom filters are rejected rather than decoded incorrectly.

Quick checklist
---------------

For the embedded-index example above, the remote file must:

- be an HDF5-based file, such as CNDB or binary SpaceWalk (SWB), not plain-text NDB
- be hosted by an HTTP endpoint that returns ``206 Partial Content`` to Range
  requests
- contain ``/_index`` and ``_index_offset``
- contain compatible coordinate datasets shaped ``(n_beads, 3)``
- use contiguous uncompressed frames, or supported chunked/gzip filter
  pipelines

Other workflows can use a compatible separate index instead of an embedded
one; see :doc:`/Reference/cndb_stream`.

To inspect a URL before opening it, run these commands from the cloned
repository folder, replacing ``URL`` with your file's address:

.. code-block:: bash

   python scripts/inspect_structural_file.py --url URL
   python scripts/inspect_structural_file.py --url URL --json

Credits and related references
------------------------------

This workflow builds on Jim Robinson's ``hdf5-indexer`` and
``hdf5-indexed-reader`` projects and ``pyfive`` by Jonathan J. Helmus and the
Pyfive Development Team and contributors. We also acknowledge the Zarr,
h5py, HDF5, NumPy, and Python communities. The
:doc:`software credits </Developer/structural_file_io_credits>` explain what
each contributes. When reporting results, follow the
:doc:`citation guide </Reference/citing>` and credit the data producers listed
in the trajectory's accession record.
