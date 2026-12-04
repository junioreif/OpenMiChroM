OpenMiChroM
===================

OpenMiChroM.ChromDynamics
-------------------------------

.. automodule:: OpenMiChroM.ChromDynamics
   :members:
   :undoc-members:
   :show-inheritance:

OpenMiChroM.Optimization
-------------------------------

.. automodule:: OpenMiChroM.Optimization
   :members:
   :undoc-members:
   :show-inheritance:

OpenMiChroM.StructuralVariants
-------------------------------

.. automodule:: OpenMiChroM.StructuralVariants

The public helpers apply deletions, inversions, and tandem duplications to
symmetric locus matrices and paired directional motif tracks. Coordinates are
zero-based and structural-variant intervals are half-open. See
:doc:`Reference/structural_variants` for the complete API, deterministic
examples, file-output helpers, provenance, and scientific limitations.

OpenMiChroM.Extrusion_Bonds
-------------------------------

.. automodule:: OpenMiChroM.Extrusion_Bonds

``LoopExtrusionManager`` produces seeded, zero-based loop trajectories, while
``LoopBondUpdater`` and ``MiChroM.addDynamicLoopPotential`` activate their union
of harmonic bonds in one existing OpenMM Context. See
:doc:`Reference/structural_variants` for the supported workflow and model
assumptions.
   
OpenMiChroM.CndbTools
-------------------------------

.. automodule:: OpenMiChroM.CndbTools
   :members: 
   :undoc-members: 
   :show-inheritance:

Orientation and spatial periodicity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For an individual frame, ``compute_Orientation_OP(xyz, normalization="pairs")``
averages the dot product of unit tangents over the available pairs at each
bead separation. It starts at lag zero, where the correlation is one.
The default ``"legacy"`` retains the original weighting and lag numbering.
Pass ``chrom_end=None`` to use an entire chromosome longer than 1,000 beads.
For a spectrum without a bandpass filter, use
``compute_FFT_from_Oij(signal, lowcut=None, highcut=None)``. Divide the
returned frequencies (cycles per bead) by the bead size in Mb to obtain
cycles per Mb. For short records, an upper cutoff above Nyquist is treated
as unrestricted.

Streaming remote CNDB files
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``CndbTools`` can stream remote indexed CNDB/HDF5 files with an internal indexed
HDF5 backend. Existing local CNDBTools behavior is unchanged; local
``cndbTools().load("trajectory.cndb")`` continues to use ``h5py``.

After following :doc:`GettingStarted/install`, open an indexed ENCODE trajectory:

.. code-block:: python

   from OpenMiChroM.CndbTools import CndbTools

   ENCODE_URL = "https://encode-public.s3.amazonaws.com/2023/02/02/7f75d816-342a-4b49-adbd-aaa499dc5201/ENCFF161DID.cndb"

   tools = CndbTools().load(
       ENCODE_URL,
       trajectory="replica1_chr1",
       index_cache_path="ENCFF161DID.embedded-index.json.gz",
   )

   coords = tools.xyz(
       frames=[1, 10, 100],
       beadSelection=range(0, 100),
   )

   print(coords.shape)
   print(tools.stream_stats())

The full 139 GB CNDB file is not downloaded. The embedded index is read once and
can be cached locally. Contiguous bead ranges are fetched with exact HTTP Range
requests. Sparse selections are grouped into ranges; the reader can fall back
to the enclosing range when there would be too many separate requests. Remote type dictionaries are populated when the
selected index contains type metadata. The embedded HDF5 metadata reader adapts
``pyfive`` (BSD-3-Clause), including Zarr-derived selection code (MIT). The
index follows Jim Robinson's ``hdf5-indexer`` convention, also used by
``hdf5-indexed-reader``. See
:doc:`software credits </Developer/structural_file_io_credits>` for the
developers, upstream projects, and bundled license notices.

See :doc:`Reference/cndb_stream` for format-version compatibility, caching,
resource cleanup, and deterministic testing details. See also the tutorials on
:doc:`writing indexed CNDB </Tutorials/write_indexed_cndb>`,
:doc:`format detection </Tutorials/structural_file_detection>` and
:doc:`local structural conversion </Tutorials/structural_file_conversion>`.


OpenMiChroM.Integrators
-------------------------------

.. automodule:: OpenMiChroM.Integrators
   :members: 
   :undoc-members: 
   :show-inheritance:
