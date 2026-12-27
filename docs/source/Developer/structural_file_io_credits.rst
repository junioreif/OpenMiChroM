Software credits and acknowledgements
======================================

OpenMiChroM builds on community software. We thank the developers and
contributors whose work makes chromosome simulation, analysis, and online
trajectory access possible. This page explains what each project contributes;
the :doc:`citation guide </Reference/citing>` explains which scientific papers
to cite for your work.

CNDB streaming: tools and developers
------------------------------------

* **Jim Robinson and contributors** developed
  `hdf5-indexer <https://github.com/jrobinso/hdf5-indexer>`_ and
  `hdf5-indexed-reader <https://github.com/jrobinso/hdf5-indexed-reader>`_.
  These projects provide an index convention and a way to access datasets in
  large HDF5 files over the web. OpenMiChroM's embedded index follows that
  convention. Its writer implements the compatible index internally; users
  do not need to install either project separately.
* **Jonathan J. Helmus and the Pyfive Development Team and contributors**
  developed `pyfive <https://github.com/NCAS-CMS/pyfive>`_, the Python HDF5
  reader adapted inside OpenMiChroM. It reads information about the file's
  layout so the streaming code can locate selected frames and beads.
  The bundled code is based on **pyfive 1.0.1**, not on the JavaScript
  ``hdf5-indexed-reader`` package. The upstream
  `author list <https://github.com/NCAS-CMS/pyfive/blob/v1.0.1/pyproject.toml>`_
  credits the team and individual contributors.
* **The Zarr developers and contributors** provided array-selection code
  reused within pyfive's ``indexing.py``. This contribution is credited
  separately from the HDF5 index convention; OpenMiChroM does not require
  installing `Zarr <https://github.com/zarr-developers/zarr-python>`_ for
  CNDB streaming.
* **The h5py contributors and The HDF Group** provide
  `h5py <https://docs.h5py.org/en/stable/>`_ and
  `HDF5 <https://www.hdfgroup.org/solutions/hdf5/>`_. OpenMiChroM uses them to
  read, inspect, and write HDF5-based CNDB files. The legacy indexed
  path uses pyfive for HDF5 metadata and Python's ``urllib`` for HTTP
  requests. These are distinct from the experimental binary path.
* **The NumPy and Python communities** provide coordinate arrays and the
  standard-library tools used to request, decode, and process file contents.
  See NumPy's `citation guidance <https://numpy.org/citing-numpy/>`_ when
  reporting work that relies on it.

The experimental :doc:`CNDB 5.0 binary format </Reference/cndb_archive_layout>`
uses its own directory, slot addressing and lossless coordinate transform.
It uses NumPy and Python's ``zlib`` and ``http.client``; it does not use an
HDF5 object index, Pyfive or a Zarr store to decode native blocks.

OpenMiChroM connects these components through ``CndbTools`` and adds CNDB
selection, analysis, caching, and transfer statistics. The integration grew
from the separate ``cndb-stream`` prototype; no separate prototype package is
needed. Crediting the integration does not replace credit to the tools above.

The native CNDB 5 prototype uses NumPy, Python's HTTP client, and
`zlib <https://zlib.net/>`_ (Jean-loup Gailly and Mark Adler). The
`VMD reader <https://github.com/contessoto/vmd-cndb-reader>`_ and the
`ChimeraX and PyMOL plugins <https://github.com/contessoto/cndb-viewers>`_
share a C reader using libcurl, zlib and Tcl, with HDF5 for older files.
The original VMD reader was developed by Diego Barreto Gomes, with
earlier work by Angel Mendieta and the vmd-michrom-cndb contributors.
For the full-file benchmarks, conversion and serving ran on ARIES and
the client ran on macOS. The originals were ENCODE
`ENCFF161DID <https://www.encodeproject.org/files/ENCFF161DID/>`_ and
`ENCFF837YND <https://www.encodeproject.org/files/ENCFF837YND/>`_.

Converters and the wider software ecosystem
--------------------------------------------

The `NDB-Converters project <https://github.com/mellofariam/NDB-Converters>`_
established the conversion workflows that informed this package.
OpenMiChroM provides a new library implementation
of those workflows; it does not copy the original unlicensed source files.
See :doc:`/Reference/converters` for supported formats and limitations.

We also thank the **OpenMM, SciPy, pandas, and scikit-learn** developers and
contributors for the simulation and analysis libraries used by OpenMiChroM,
and the `polychrom community <https://github.com/open2c/polychrom>`_ for earlier
inspiration. Its software record is available on
`Zenodo <https://zenodo.org/records/3579473>`_. Cite the software and methods
actually used in your analysis, following each project's guidance.

Data and scientific references
------------------------------

The **Nucleome Data Bank** introduced the NDB/CNDB resource and should be
credited when using it :cite:p:`contessoto_nucleome_2021`. The streaming
tutorial also uses data distributed through the **ENCODE Portal**. For a
downloaded or streamed trajectory, record its accession and credit its data
producers and associated study, not only the portal that hosts it. The
`ENCFF161DID record <https://www.encodeproject.org/files/ENCFF161DID/>`_
identifies the example used in the remote-streaming notebook.

Bundled source and license notices
----------------------------------

The adapted pyfive code remains in the historical directory:

.. code-block:: text

   OpenMiChroM/_cndb_stream/_vendor/hdf5_indexed_reader/pyfive/

The directory name does not identify its upstream source. The package includes
pyfive's **BSD-3-Clause** notice and the **MIT** notice for the Zarr-derived
selection code. The existing Jim Robinson MIT notice is also retained.
These notices accompany the source and wheel distributions; OpenMiChroM's
own license does not replace them. Upstream source links and version details
are recorded in ``OpenMiChroM/_cndb_stream/_vendor/README.md``.

The embedded writer stores an object-location map as gzip-compressed JSON in
``/_index`` and its location in ``_index_offset``, following ``hdf5-indexer``.
For implementation details, see :doc:`structural_file_io_explained`.
