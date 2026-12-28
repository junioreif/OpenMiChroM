=============================================
CNDB 5.0 binary specification and 4.1 hybrid
=============================================

**Experimental profile, revision 2026-12-27.** The binary layout follows
OpenMiChroM ``9adda69``; the simulation reporter was added in ``6ac2460``. The revision
identifies this document, not a new signature or a released file version.
For use from Python see :doc:`cndb_stream`. The reader must inspect the
bytes: both formats can have the same suffix. Only 4.1 embeds HDF5.

The file represents a completed trajectory or collection, not a stream of
writes to a growing file. Publish only after closing the writer. Never
combine ranges from different revisions of an object.

For runnable examples, see
`writing a trajectory <https://github.com/junioreif/OpenMiChroM/blob/cndb-next/Tutorials/write_indexed_cndb.ipynb>`_
and `reading frames over HTTP <https://github.com/junioreif/OpenMiChroM/blob/cndb-next/Tutorials/stream_remote_cndb.ipynb>`_.

**Implementation and credits.** The native layout uses NumPy, zlib and
HTTP byte ranges. It does not embed HDF5 or require a Zarr store. The HDF5
streaming path draws on Jim Robinson's index convention and the pyfive
project. See :doc:`/Developer/structural_file_io_credits` for the software,
developers, ENCODE accessions and ARIES benchmark environment.

Conventions
===========

Offsets are absolute byte positions. Intervals are half open unless they
are HTTP Range headers. Rows, beads, blocks and page numbers start at zero.
A frame ID is a public identifier, **not** a row number. Integers in binary
headers are unsigned little-endian unless noted. Arrays carry their own
byte order. A KiB is 1,024 bytes and a MiB is 1,048,576 bytes.

JSON pages use UTF-8, unique object keys, finite JSON numbers and exact
integers for byte counts, dimensions and IDs. Booleans are not integers.
Retain object member order when matching names to descriptor pages. Do
not round large integers through a binary64 JSON number: an ID such as
9007199254740993 is valid. Use an exact-integer parser or reject values
outside the implementation's safe range. Ignore unfamiliar descriptive
fields only if they cannot change decoding. Do not guess an unknown layout.

A compressed page is a single complete `zlib stream (RFC 1950)
<https://www.rfc-editor.org/rfc/rfc1950.html>`_ with DEFLATE data, not
a gzip file or a raw DEFLATE stream. Do not accept trailing or concatenated
streams. Enforce output bounds during inflation, not after allocating
an unbounded result. CRC32 below means the unsigned result of
``zlib.crc32(data)`` with its default initial value.

First request
=============

Request bytes [0, 32768). A shorter 4.1 object ends at its declared length.
For HTTP, require a matching 206 response, check the returned total file
size, and pin a strong ETag when available.
The first 24 bytes use the Python struct format ``<8sQII``:

* Bytes 0–7: signature, hex ``43 4e 44 42 34 31 0d 0a`` for hybrid 4.1 or
  ``43 4e 44 42 35 0d 0a 1a`` for native 5.0.
* Bytes 8–15: total file length, unsigned 64-bit.
* Bytes 16–19: compressed directory length, unsigned 32-bit.
* Bytes 20–23: CRC32, unsigned 32-bit.

The directory starts at byte 24. The header and zlib-compressed JSON
directory must fit within the first 16 KiB (4.1) or 32 KiB (5.0).
Remaining bytes of the reservation are zero. In 5.0 use the CRC32 of the
compressed directory. In 4.1 continue the same CRC calculation over the
bytes [16384, min(32768, file length)), which start with the HDF5 signature.
The decompressed directory is limited to 2 MiB. Checksums detect accidental
damage; they do not authenticate an archive.

The JSON object contains a ``trajectories`` mapping, keyed by single-component
trajectory names or by ``"/"`` alone for an unnamed trajectory. Each entry
includes ``first``, ``step``, ``count``, ``prefix`` (empty or ``"t_"``),
``beads`` and ``dtype`` (``<f4``, ``>f4``, ``<f8`` or ``>f8``).
A raw frame is C-order ``[beads, 3]`` in x, y, z order. Its size is at
most 64 MiB. The frame count is between 1 and 10,000,000.

For positive ``step``, frame ID at zero-based row *r* is
``first + r * step``, with the prefix applied to its decimal representation.
Zero step specifies explicit, strictly increasing nonnegative int64 IDs
whose first value is ``first``. Whenever a page is referenced by
``[offset, length]``, validate the range against file length before reading.
Reject integer overflow, duplicate names, invalid dimensions and unexpected
bytes after a compressed stream.

4.1: hybrid HDF5
================

The 16 KiB HDF5 user block is followed by an ordinary HDF5 file containing
``coordinates[count, beads, 3]``, ``frame_ids[count]``, annotations and
a contiguous uint8 dataset ``_cndb_chunks`` per trajectory. Coordinates
have exactly one shuffled, gzip-compressed HDF5 chunk per frame. No filter
can be skipped. The uncompressed array dtype determines the shuffle width.

The trajectory's ``index`` field locates the bytes of ``_cndb_chunks``.
Inflate the zlib stream and parse the following sections in order:

#. Only for irregular IDs: ``count`` signed int64 IDs.
#. Eight byte planes of ``count`` bytes each, low byte first. Transpose to
   reconstruct unsigned 64-bit gaps. The first gap is an absolute position.
#. Four byte planes in the same order for unsigned 32-bit compressed lengths.

For row *i* after the first, compute the offset as the previous offset
plus the previous length plus this gap modulo 2^64. This permits physical
chunks stored out of row order. Check each reconstructed span. Inflate
one addressed chunk to exactly the raw frame size. Reverse HDF5 shuffle
by transposing the byte array from ``[itemsize, beads * 3]`` to
``[beads * 3, itemsize]`` and interpreting words in the declared byte order.
The chunk map is a snapshot. A file edited through HDF5 must be repacked.

5.0: native binary
===================

Reading by HTTP
---------------

Use a direct URL for the immutable object. The first request is
``Range: bytes=0-32767`` with ``Accept-Encoding: identity``. A server
returning a preview, authentication page, encoded response, a mismatched
byte interval or HTTP 200 for a Range request cannot serve this profile.
Check the actual number of bytes, the inclusive bounds and the total in
``Content-Range`` on every response. Reuse a strong ETag with
``If-Match`` when present. Reject a changed validator or size; a stable
length alone cannot prove identity. Without a strong validator use an
immutable or versioned URL. See `RFC 9110, sections 13-15
<https://www.rfc-editor.org/rfc/rfc9110.html#section-14>`_.

For a single interval with no redirects or retries, the reference reader
uses these requests. Cache the selected descriptor and any ID table in an
open session. These are access costs, not additional file fields.

.. list-table::
   :header-rows: 1
   :widths: 32 40 28

   * - Object
     - When needed
     - Requests
   * - Initial 32 KiB
     - Every fresh open
     - 1
   * - Descriptor page
     - Only if the root has ``pages``
     - 1 for the chosen trajectory
   * - Explicit ID table
     - Only when ``step == 0``
     - 1
   * - Trajectory metadata
     - Opening with bead annotations
     - 1
   * - Coordinate slots
     - Each contiguous interval of stored length L
     - ceil(L / 64 MiB)

A coordinates-only read does not need global or trajectory annotations.
The global metadata tree is a separate read when needed. A catalog listing
all descriptors must visit all pages; listing names alone needs just the
root. A 64 MiB decoded frame can occupy slightly more bytes on disk because
slot headers also travel over HTTP.

Directory and descriptors
-------------------------

No HDF5 structures are present. A small directory stores descriptors directly
in ``trajectories``. When the directory includes a ``pages`` list, each
``trajectories`` value is instead a zero-based index into that list. A page
record is ``[absolute_offset, byte_length, crc32]``. Read only the selected
page, check its CRC32 over the stored bytes, then inflate its zlib-compressed
JSON mapping from trajectory names to descriptors. Each page contains
1 to 128 entries and at most 2 MiB uncompressed. Require exactly the names
assigned to that page, in directory order. Pages do not overlap.

The ``pages`` array must be nonempty if present. Each page is nonempty,
has a stored length of at most 2 MiB, starts at or after byte 32768 and
follows the previous page without overlap. The compressed root, including
all names and page references, must still fit in 32744 bytes. There is
no fixed guarantee for the number of trajectory names that will fit.

A native root has ``trajectories`` and ``metadata``, plus ``pages`` when
paged. Validate every accessed span before fetching it: start at or after
32768, require positive length, and require length <= file size minus
start. Use checked arithmetic for products and prefix sums. The logical
fields below are required unless marked conditional or optional.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Descriptor field
     - Meaning and validity
   * - ``count``, ``beads``
     - Positive integers; count <= 10,000,000 and
       ``beads * 3 * itemsize <= 64 MiB``.
   * - ``dtype``
     - IEEE 754 binary32 or binary64 with explicit endianness, as above.
   * - ``first``, ``step``, ``prefix``
     - Nonnegative signed 64-bit first ID and step. Last ID must also
       fit. Prefix affects labels, never row addressing.
   * - ``ids`` (conditional)
     - Required when step is zero. The stored span is at most 64 MiB;
       the decompressed length must be exactly 8 * count.
   * - ``offset``
     - First coordinate slot, not the first payload byte.
   * - ``slots`` or ``segments``
     - Exactly one layout. The coordinate volume must fit in the file.
   * - ``metadata``
     - Stored annotation span, including when the tree is empty.
   * - ``missing_coordinate_rows`` (optional)
     - Number of XYZ rows with three NaNs across this trajectory, an
       integer from 0 to ``count * beads``. Use this count in preference
       to file-wide annotations. If omitted (e.g. in older files), the
       count is unknown: a complete first frame does not rule out gaps.
   * - ``identity``, ``source_trajectory``, ``chain_index``
     - Optional provenance fields, specified below.

For regular IDs, divide ``id - first`` by ``step``. Require a zero
remainder and a row in ``[0, count)``. For irregular IDs search the sorted
ID vector and require an exact match. Never round or substitute a neighbor.
The reference implementation accepts the bare numeric ID or its
``t_``-prefixed representation when that prefix is declared.

Assembly identity
-----------------

Descriptors written by ``combine`` have an ``identity`` triple (integer replica,
chromosome label, copy label or null) and a ``source_trajectory`` name, not a
filesystem path. Numbered input files also carry the original zero-based
``chain_index`` within the replica, independent of catalog order.
A source's global annotation tree is kept in the trajectory's
reserved ``_cndb_source`` subgroup. Extraction restores it as the global tree.
An unlabelled single simulation needs neither an identity nor a group name.

The assembly writer uses ``replica{r}_chr{c}`` and, for a labelled
homolog, appends ``_copy{h}``. Here r is a nonnegative decimal integer,
c is the chromosome suffix and h is the copy label. Each label is 1 to
64 ASCII letters, digits, periods or hyphens and starts with a letter or
digit. Numeric labels lose leading zeros. The stored chromosome includes
the ``chr`` prefix. For example, ``[2, "chr1", "B"]`` must agree with
``replica2_chr1_copyB``. A trajectory name alone does not assert identity.
The reference writer rejects duplicate identities or a mixture of labelled
and unlabelled copies of the same chromosome in a replica.

The optional source name may be ``"/"``. A chain index is a nonnegative
integer, only meaningful with an identity. Sorting the catalog does not
change that index. No time axes are spliced and no coordinates are rescaled.
Matching IDs alone do not establish shared units or a common time origin.
Keep the native file when those provenance fields matter: restoring HDF5
does not guarantee preservation of native-only directory fields.

Locating coordinates
--------------------

If IDs are irregular, ``ids`` locates a
zlib-compressed vector of ``count`` signed int64 IDs. Otherwise no separate
ID page is required. Each trajectory includes ``offset``, the start of
its coordinate volume, and exactly one of these fields:

* ``slots``: a single vector of byte lengths for the whole trajectory.
* ``segments``: at most 64 consecutive ``[end_row, slots]`` pairs. Ends are
  exclusive, strictly increasing, and the last is ``count``. The first
  segment begins at row zero. No segment depends on a previous frame.

The writer chooses segments only when the padding saved justifies the
extra descriptors. This limits the effect of poorly compressible outliers.
Earlier experimental readers that only support inline descriptors and
one slot vector must be updated to read paged or segmented archives.

Split each frame into consecutive blocks. Set the block count to
``ceil(beads / 1600)`` and the width to ``ceil(beads / block_count)``.
Clamp the last block to the bead count. Within each segment, the size
of a slot is the maximum encoded length at that position including the
8-byte block header. The stride is the sum of the slot sizes. The first
segment starts at ``offset``; subsequent segments immediately follow the
previous segment's ``row_count * stride`` bytes. Slot *j* in row *r* starts at
``segment_offset + (r - start_row) * stride + sum(slots[:j])``. Use the
absolute, zero-based trajectory row for the CRC, not the segment-relative
row or the public frame ID. Read adjacent slots in one
request. Each starts with two unsigned 32-bit words: payload length and
CRC32. The checksum covers the concatenation of the row and block numbers
as two unsigned 32-bit words followed by the payload. Zero padding fills
any unused space at the end of the slot.

The covered blocks for a nonempty interval ``[a,b)`` run from
``a // width`` through ``(b-1) // width`` inclusive, for
``0 <= a < b <= beads``. Trim decoded coordinates at both ends.
A slot for n beads holds more than 8 and at most ``8 + 3*n*w`` bytes,
where w is the word size. Account for the last block's actual bead count.
Validate that the payload fits inside its slot before checking the CRC.

Reversible block codec
----------------------

The input is a sequence of floating-point **bit patterns**. Let
``b = 8*w``, ``mask = (1 << b) - 1``. For every block, initialize three
previous words to zero. In bead order and separately for each axis:

.. code-block:: text

   d = (current_word - previous_word) & mask
   u = ((d << 1) ^ -(d >> (b - 1))) & mask
   previous_word = current_word

Serialize u as an unsigned little-endian word. Collect all byte-zero
values in x, y, z, x, y, z order, then byte-one values, and so on. Store
the lowest w-2 planes verbatim and the final two together in **one** zlib
stream. Use this representation only when strictly smaller than the raw
block. Otherwise store the original bytes in their declared endianness.

If payload length equals the raw block size, the payload is unmodified
array bytes. Otherwise it must be shorter. Decode a compressed block of
*n* beads with *w* bytes per coordinate as follows:

#. Read ``(w - 2) * 3 * n`` bytes as the low byte planes. Inflate the
   remaining zlib stream into exactly ``2 * 3 * n`` bytes (two high planes).
#. Concatenate these planes and transpose from ``[w, 3 * n]`` to
   ``[3 * n, w]``. Interpret each word as an **unsigned little-endian**
   integer *u*. Undo zigzag with ``(u >> 1) XOR -(u & 1)`` modulo 2^(8w).
#. Sum differences cumulatively, modulo 2^(8w), separately for x, y and z.
   Reset each accumulator to zero at each block boundary. Reinterpret
   the reconstructed bit patterns as floats in the declared byte order.
   No numerical cast, reference frame or coordinate rounding is involved.

Reject a compressed payload unless its length L satisfies
``(w - 2)*3*n < L < w*3*n``. A valid encoder need not reproduce another
encoder's compressed bytes. Conformance is measured on IDs, shapes,
declared types and **decoded bytes**, including signed zeros and NaN
payloads. A CRC covers neither the trajectory name nor the padding.
Validate zero padding independently. For a whole-file comparison use
a separate trusted digest.

Typed annotations
-----------------

Both the catalog and each trajectory reference a separate ``metadata``
page of zlib-compressed JSON. Both the stored and inflated JSON are limited to 64 MiB.
Each group has ``attrs`` and ``children`` mappings. A dataset has ``attrs``
and ``data``. Attribute values and data are triples ``[dtype, shape, content]``.
A scalar has shape ``[]``. Numeric arrays and fixed-width byte strings use
a NumPy dtype string and base64-encoded C-order bytes. Variable-length
string arrays use the tag ``utf8`` or ``bytes`` and a flat row-major list.
Each list item is either a Unicode string or a one-element list containing
a base64-encoded byte string. No pickle or executable objects are stored.
Metadata is not needed for coordinates-only reads.

The root of each tree is a group. Only the two node shapes above are
valid. Limit nesting to depth 32 (root at depth zero). Attribute names
must be nonempty and cannot contain NUL. Child names follow the same rule
and may not contain a slash or equal ``.`` or ``..``. Shapes have at most
32 nonnegative dimensions, each at most 67,108,864. Compute their product
with checked arithmetic; an empty shape has one element.

* Fixed types have a byte-order marker (``<``, ``>`` or ``|`` for
  order-independent data) and a type code. Codes are ``b1`` (boolean),
  ``i`` or ``u`` with 1, 2, 4 or 8 bytes, ``f`` with 2, 4 or 8 bytes,
  ``c8``, ``c16``, or ``S`` followed by a positive decimal byte width of
  up to seven digits. Decoded byte length must equal ``elements * itemsize``.
* Variable strings use exactly one item per element and at most
  8,388,608 items. Preserve the distinction between text and bytes.
  Use standard padded base64 for all binary content.
* When present for bead access, ``types`` has shape ``[beads]`` and
  ``genomic_position`` or ``_ndb_genomic_intervals`` has shape
  ``[beads, 2]``. The latter takes precedence in the reference reader.
  ``time`` and ``loops`` are annotations, not the ID lookup table.
  Storage does not imply a unit, genome assembly or genomic coordinate
  convention. Keep those declarations with the source data.

OpenMiChroM simulation profile
------------------------------

On ``cndb-next``, ``trajFormat="cndb"`` writes one native file per chain.
The first saved frame
has ID 0; this is not the OpenMM integration step. Bead types and any
supplied genomic intervals follow the order of beads in the chain.
With reporter metadata enabled, trajectory attributes include
``chain_index``, ``chain_start`` and ``chain_end`` (zero-based, both endpoints
included in the original simulation), ``is_ring``, ``report_interval``,
``coordinate_units`` (nanometer), ``coordinate_dtype`` and ``creator``.
When available, the datasets ``simulation_step`` and ``time`` (picoseconds)
have one value per saved row. These fields describe this writer; a general
CNDB 5 reader must not require them or infer missing genomic intervals.

Examples and validation
-----------------------

This two-bead example makes the coordinates and HTTP ranges reproducible.
Write in a directory without an existing ``regular.cndb``:

.. code-block:: python

   import numpy as np
   from OpenMiChroM import CndbTools

   with CndbTools.writer("regular.cndb", version="5.0",
                         types=["A1", "B2"],
                         genomic_positions=[[0, 50000], [50000, 100000]]) as w:
       for i in (1, 2, 3):
           xyz = np.array([[i, -i, -0.0], [2*i, 0.5*i, 0.25]], dtype="<f4")
           w.write(10*i, xyz)

The reference file has this directory, shown after inflation. Compressed
metadata lengths can differ between zlib implementations, so always take
the spans from the file being read.

.. code-block:: json

   {
     "trajectories": {
       "/": {
         "first": 10, "step": 10, "count": 3, "prefix": "",
         "beads": 2, "dtype": "<f4", "missing_coordinate_rows": 0,
         "offset": 32768, "slots": [32],
         "metadata": [32864, 118]
       }
     },
     "metadata": [32982, 31]
   }

For this file the reference writer uses ``offset=32768``, ``slots=[32]``,
``first=10`` and ``step=10``. ID 20 is row 1. Fetch ``bytes=0-32767``,
then ``bytes=32800-32831``. The latter contains the following hexadecimal
bytes. Whitespace separates the two little-endian header words and the
six raw float32 words:

.. code-block:: text

   18000000 942225a4
   00000040 000000c0 00000080
   00008040 0000803f 0000803e

The checksum is ``0xa4252294``, with row 1 and tile 0. The coordinates
are ``[[2, -2, -0.0], [4, 1, 0.25]]``. Equality of floating-point values
alone would miss the sign of zero. An independent reader can compare
the six words above without using HDF5 or an OpenMiChroM installation.

For an example with two blocks, 1601 beads produce widths 801 and 800.
A slice ``[800, 803)`` crosses that boundary, so it fetches both slots,
then keeps just three beads. With explicit IDs and inline descriptors
this takes three requests, not two. The resulting overfetch can matter
for analyses of short genomic intervals.

Implementation choices and compatibility
-----------------------------------------

The current writer tracks at most 64 windows of slot maxima and merges
adjacent windows when it reaches that limit. It may coalesce equal slot
vectors. Its savings threshold and temporary storage strategy are encoder
choices, not additional decoder requirements. It may stage compressed
data on disk before publishing an immutable file.

Readers limited to the initial inline, single-stride 5.0 prototype cannot
decode paged or segmented files. There is no feature negotiation through a
separate version byte. Inspect both the signature and the layout fields,
and reject unsupported features explicitly. To exchange with HDF5 tools,
restore a supported 4.0 copy; preserve the original for native provenance.
Do not infer viewer compatibility from a file suffix or from support in
the OpenMiChroM Python reader.

CNDB 5.1: experimental adaptive tiles
-------------------------------------

This opt-in draft leaves the simulation default at 5.0. Use a separate
output file; readers that support only 5.0 cannot open 5.1. The Python
reader on this branch detects either version locally or over HTTP.

.. code-block:: python

   from OpenMiChroM import CndbTools

   CndbTools.repack("run.cndb", "trial.cndb", version="5.1")
   with CndbTools.open("trial.cndb") as traj:
       print(traj.format_version, traj.frame_ids[:3])
   CndbTools.repack("trial.cndb", "compatible.cndb", version="5.0")

For a new trajectory, pass ``version="5.1"`` to ``CndbTools.writer``.
Native-to-native conversion verifies each frame, its labels and trajectory
annotations before publishing the new file. Neither conversion nor reading
requires a previous frame to predict coordinates.

The eight-byte signature is ``43 4e 44 42 35 31 0d 0a``. The directory
contains ``"version": "5.1"``. Keep the 5.0 directory size, metadata pages,
frame addressing, slot padding and row/tile CRC rules. The CRC includes
the tag, if present. A trajectory copied into a mixed assembly without a
``codec`` field still uses 5.0. A 5.1 writer marks adaptive trajectories
with ``"codec": "adaptive"``. Reject unknown codecs.

For a tile of *n* rows and *w* bytes per float, a payload of exactly
``3*n*w`` bytes is raw XYZ in file byte order, without a tag. A shorter
payload starts with one byte:

* **1**: compressed 5.0 delta payload.
* **2**: zlib stream of the byte planes of the original words, in file
  order. Require exactly ``3*n*w`` inflated bytes.
* **3**: packed integer differences, as described below.
* **4**: the same packing, after a bitmap of ``ceil(n/8)`` bytes. A set bit
  denotes three identical quiet NaNs with word value ``0x7fc00000`` or
  ``0x7ff8000000000000``. Omit these rows during prediction and restore
  them at their original indices. All other bit patterns are literal data.

For tags 3 and 4, store the first remaining row as three little-endian
unsigned words. If no rows remain there is no origin. With at least two
remaining rows, append three one-byte shifts followed by three one-byte
field widths, each in XYZ order. Take modular differences of consecutive
remaining words on each axis, view as signed, remove common low zero
bits by arithmetic right shift, then ZigZag encode. Pack the low bits of
each field in XYZ order without alignment. Both the bitmap and packed
stream are least-significant bit first with zero final padding. Require
each shift below ``8*w`` and shift plus field width at most ``8*w``.
Decode by reversing ZigZag, shifting left and accumulating modulo
``2**(8*w)``. Do not perform arithmetic on floating-point coordinates.

To compare complete archives made from the same HDF5 input, run
``python -m scripts.benchmark_cndb51 input.cndb --samples 24 --batch 500``
from the repository root. The benchmark uses a local HTTP range server,
not internet latency. It reports opening, single-frame and sequential
reads separately and checks the returned coordinate bytes against the input.
