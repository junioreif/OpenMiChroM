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
  read, inspect, and write local CNDB files. The remote path uses pyfive for
  metadata and Python's ``urllib`` for HTTP requests.
* **The NumPy and Python communities** provide coordinate arrays and the
  standard-library tools used to request, decode, and process file contents.
  See NumPy's `citation guidance <https://numpy.org/citing-numpy/>`_ when
  reporting work that relies on it.

OpenMiChroM connects these components through ``CndbTools`` and adds CNDB
selection, analysis, caching, and transfer statistics. The integration grew
from the separate ``cndb-stream`` prototype; no separate prototype package is
needed. Crediting the integration does not replace credit to the tools above.

Converters and the wider software ecosystem
--------------------------------------------

The `NDB-Converters project <https://github.com/mellofariam/NDB-Converters>`_
by **Matheus Mello, Vinícius Contessoto, and Antonio B. Oliveira Junior**
established the conversion workflows that informed this package. Its
`source headers <https://github.com/mellofariam/NDB-Converters/blob/master/cndb2ndb.py>`_
identify these developers. OpenMiChroM provides a new library implementation
of those workflows; it does not copy the original unlicensed source files.
See :doc:`/Reference/converters` for supported formats and limitations.

We also thank the **OpenMM, SciPy, pandas, and scikit-learn** developers and
contributors for the simulation and analysis libraries used by OpenMiChroM,
and the **polychrom** community for earlier inspiration acknowledged in the
:doc:`references </Reference/references>`. Cite the software and methods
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
