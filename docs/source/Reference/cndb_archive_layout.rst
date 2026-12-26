=======================================
CNDB 4.1 and 5.0: reader specification
=======================================

These experimental layouts store immutable trajectories. For Python usage,
see :doc:`cndb_stream`. A filename or suffix does not determine the format.
All offsets below are absolute byte offsets from the start of the file.
Intervals exclude the last byte. Integers in the container are little-endian;
coordinate and annotation arrays specify their own byte order.

First request
=============

Read bytes [0, 32768). For HTTP, require a matching 206 response, check
the returned total file size, and pin a strong ETag when available.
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

No HDF5 structures are present. A small directory stores descriptors directly
in ``trajectories``. When the directory includes a ``pages`` list, each
``trajectories`` value is instead a zero-based index into that list. A page
record is ``[absolute_offset, byte_length, crc32]``. Read only the selected
page, check its CRC32 over the stored bytes, then inflate its zlib-compressed
JSON mapping from trajectory names to descriptors. Each page contains
1 to 128 entries and at most 2 MiB uncompressed. Require exactly the names
assigned to that page, in directory order. Pages do not overlap.

Descriptors written by ``combine`` have an ``identity`` triple (integer replica,
chromosome label, copy label or null) and a ``source_trajectory`` name, not a
filesystem path. Numbered input files also carry the original zero-based
``chain_index`` within the replica, independent of catalog order.
A source's global annotation tree is kept in the trajectory's
reserved ``_cndb_source`` subgroup. Extraction restores it as the global tree.
An unlabelled single simulation needs neither an identity nor a group name.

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

Both the catalog and each trajectory reference a separate ``metadata``
page of zlib-compressed JSON. Limit each page to 64 MiB after decoding.
Each group has ``attrs`` and ``children`` mappings. A dataset has ``attrs``
and ``data``. Attribute values and data are triples ``[dtype, shape, content]``.
A scalar has shape ``[]``. Numeric arrays and fixed-width byte strings use
a NumPy dtype string and base64-encoded C-order bytes. Variable-length
string arrays use the tag ``utf8`` or ``bytes`` and a flat row-major list.
Each list item is either a Unicode string or a one-element list containing
a base64-encoded byte string. No pickle or executable objects are stored.
Metadata is not needed for coordinates-only reads.
