OpenMiChroM
===========

|Citing OpenMiChroM| |PyPI| |conda-forge| |ReadTheDocs| |NDB| |Update| |Downloads| |GitHub-Stars|

.. |Citing OpenMiChroM| image:: https://img.shields.io/badge/cite-OpenMiChroM-informational
   :target: https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/Reference/citing.rst
.. |PyPI| image:: https://img.shields.io/pypi/v/OpenMiChroM.svg
   :target: https://pypi.org/project/OpenMiChroM/
.. |conda-forge| image:: https://img.shields.io/conda/vn/conda-forge/OpenMiChroM.svg
   :target: https://anaconda.org/conda-forge/OpenMiChroM
.. |ReadTheDocs| image:: https://readthedocs.org/projects/open-michrom/badge/?version=latest
   :target: https://open-michrom.readthedocs.io/
.. |NDB| image:: https://img.shields.io/badge/NDB-Nucleome%20Data%20Bank-informational
   :target: https://ndb.rice.edu/
.. |Update| image:: https://anaconda.org/conda-forge/openmichrom/badges/latest_release_date.svg
   :target: https://anaconda.org/conda-forge/openmichrom
.. |Downloads| image:: https://anaconda.org/conda-forge/openmichrom/badges/downloads.svg
   :target: https://anaconda.org/conda-forge/OpenMiChroM
.. |GitHub-Stars| image:: https://img.shields.io/github/stars/junioreif/OpenMiChroM.svg?style=social
   :target: https://github.com/junioreif/OpenMiChroM

`Candidate documentation <https://github.com/junioreif/OpenMiChroM/tree/prep-2.0/docs/source>`__
| `Install <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/GettingStarted/install.rst>`__
| `Tutorial guide <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/Tutorials/index.rst>`__
| `Forum <https://groups.google.com/g/open-michrom>`__

O OpenMiChroM também é mantido por falantes de português.

This branch contains the **2.0 release candidate**. The public
`Read the Docs site <https://open-michrom.readthedocs.io/>`__ describes the
published version; use the candidate links above for this branch's features
and installation instructions.

Overview
========

`OpenMiChroM <https://www.sciencedirect.com/science/article/pii/S0022283620306185>`_ is a Python library for performing chromatin dynamics simulations and analyses. OpenMiChroM uses the `OpenMM <http://openmm.org/>`_ Python API employing the `MiChroM (Minimal Chromatin Model) <https://www.pnas.org/content/113/43/12168>`_ energy function. The chromatin dynamics simulations generate an ensemble of 3D chromosomal structures that are consistent with experimental Hi-C maps. OpenMiChroM also allows simulations of a single or multiple chromosome chains using high-performance computing on different platforms (GPUs and CPUs). It is a highly flexible framework that can be extended for chromatin modeling and simulations across different species and for general biomolecular simulations.

.. image:: https://raw.githubusercontent.com/junioreif/OpenMiChroM/main/docs/source/images/OpenMiChroM_intro_small.jpg
   :align: center
   :height: 300px

The chromatin dynamics simulations can be performed for different human cell lines, cell phases (interphase to metaphase), and various organisms from `DNAzoo <https://www.dnazoo.org/>`_. Chromatin subcompartment annotations are available at the `NDB (Nucleome Data Bank) <https://ndb.rice.edu/>`_. The OpenMiChroM package accepts the chromatin sequence of compartments and subcompartments as input to create and simulate a chromosome polymer model. Start with the `single-chromosome tutorial <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/Tutorials/Chromosome_simulations/Tutorial_Single_Chromosome.ipynb>`_ to simulate a chromosome and analyze its CNDB trajectory.

.. image:: https://raw.githubusercontent.com/junioreif/OpenMiChroM/main/docs/source/images/A549_NDB.jpg
   :align: center
   :height: 300px

Install and check the 2.0 candidate
====================================

In a Python 3.10+ environment, install the candidate directly and run its
built-in quick checks:

.. code-block:: bash

    python -m pip install --upgrade "https://github.com/junioreif/OpenMiChroM/archive/refs/heads/prep-2.0.zip"
    python -m OpenMiChroM.test

No manual ZIP extraction, Git clone, pytest, or Jupyter installation is needed
for these checks. Pip downloads the current branch archive, not the Git
history; the installed package does not include the tutorial datasets.
``openmichrom-test`` is an equivalent command.

The checks cover a tiny simulation, training, local CNDB files, converters,
HTTP streaming, structural variants, and loops. They use one CPU thread by
default, generate temporary fixtures, and serve the streaming fixture on
loopback; they do not download external data. Run ``python -m OpenMiChroM.test
--list`` to list the groups. These are installation smoke tests, not the full
regression suite or a test of scientific convergence.

This command is included in the ``prep-2.0`` candidate. Installing
``OpenMiChroM`` from PyPI selects the published release, which will not include
it until the new version is published. To run the notebooks in VS Code, use
the repository workflow under **Notebook installation and developer testing**
below.

Annealing a mitotic chicken chromosome
======================================

The `DT40 annealing tutorial <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/Tutorials/DT40_Annealing_50kb/Tutorial_DT40_Annealing_50kb.ipynb>`__
models chromosome 7 at 50 kb per bead. Run it offline with the bundled
structures and interaction tables to compare the orientation spectrum of a
new trajectory with an archived 15-minute conformation. The default uses
2,600 CPU steps; set ``RUN = "extended"`` for 130,000 steps per replica.

Structural variants and loop extrusion
======================================

OpenMiChroM can transform symmetric locus matrices and paired directional motif
tracks for deletions, inversions, and tandem duplications. Structural-variant
coordinates are zero-based half-open intervals: ``start`` is included and
``end`` is excluded.

::

      import numpy as np
      from OpenMiChroM import apply_structural_variant, LoopExtrusionManager

      bead = np.arange(8)
      contact_map = 1.0 / (1.0 + np.abs(bead[:, None] - bead[None, :]))
      forward = np.zeros(8)
      reverse = np.zeros(8)
      variant = apply_structural_variant(
          contact_map, "inversion", 2, 5,
          forward_motifs=forward, reverse_motifs=reverse,
      )

      manager = LoopExtrusionManager(
          variant.forward_motifs, variant.reverse_motifs,
          num_steps=4, extruder_count=2, seed=2026,
      )
      loop_trajectory = manager.simulate()

Loop anchor pairs are also zero-based. ``MiChroM.addDynamicLoopPotential``
creates the union of trajectory bonds once; ``updateDynamicLoopPotential`` then
changes which bonds are active in the existing OpenMM Context. The seeded
synthetic tutorials are offline workflow checks, not calibrated biological
predictions. See the
`structural-variants reference <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/Reference/structural_variants.rst>`__,
`matrix tutorial <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/Tutorials/Structural_Variations/Tutorial_Apply_Structural_Variants.ipynb>`__,
and `loop-formation tutorial <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/Tutorials/Structural_Variations/Tutorial_Loop_Formation.ipynb>`__.

NDB trajectory converters
=========================

OpenMiChroM includes tested library converters for ``NDB <-> CNDB``,
``NDB <-> PDB``, ``NDB <-> SpaceWalk (SPW)``, ``GRO -> NDB``, and the
Bintu et al. ``CSV -> NDB`` layout.  Use an explicit function or let
``convert`` infer the route from the suffixes:

::

      from OpenMiChroM.Converters import convert, ndb_to_cndb

      ndb_to_cndb("ensemble.ndb", "ensemble.cndb")
      convert("ensemble.ndb", "ensemble.pdb")

The converter tutorial runs all eight routes with temporary deterministic
fixtures and semantic checks.  ``.spw`` is the SpaceWalk text format; it is not
the HDF5 ``.swb`` trajectory format produced by the SWB reporter.  See the
`converter reference <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/Reference/converters.rst>`__
and `executable tutorial <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/Tutorials/Converters/Tutorial_NDB_Converters.ipynb>`__.

Streaming remote CNDB files
===========================

Remote CNDB streaming is included in CNDBTools. CNDBTools uses an internal
indexed HDF5 streaming backend to read embedded CNDB indexes and fetch
coordinate byte ranges over HTTP. This extends CNDBTools without changing
existing local ``h5py`` workflows.

After installing this checkout as described below, open an indexed ENCODE file:

::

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

The full 139 GB CNDB file is not downloaded. The embedded HDF5 index is read
once and can be cached locally. Coordinate reads use HTTP Range requests, and
contiguous bead ranges are read with exact byte ranges. Sparse selections are grouped into byte ranges and returned in the requested
order. If there are too many separate ranges, the reader fetches their
enclosing interval; inspect ``selection_strategy`` in ``stream_stats()``.
When type metadata is present in the index, remote and local workflows both
populate ``ChromSeq`` and ``dictChromSeq``.
The embedded HDF5 metadata reader adapts ``pyfive`` (BSD-3-Clause), including
Zarr-derived selection code (MIT). The index follows Jim Robinson's
``hdf5-indexer`` convention, also used by ``hdf5-indexed-reader``. We thank
these projects' developers and contributors; see the
`software credits <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/Developer/structural_file_io_credits.rst>`__
for attribution, upstream links, and bundled license notices.

Classic CNDB files use format version 1; the reporter's version 2 layout
adds a Header and can embed a byte-range index when the writer closes.
Readers also accept unversioned legacy files with a warning. To try the full
write → local read → HTTP read workflow, run the
`indexed CNDB tutorial <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/Tutorials/write_indexed_cndb.ipynb>`__.

An ``index_cache_path`` is optional. When supplied, the parsed embedded index is
written atomically as a persistent JSON.gz file and is owned by the caller; it is
not deleted automatically. Without that option, metadata caching is in memory
only. ``close()`` stops further reads, but cached metadata can remain in memory
while the reader object exists. Use ``with CndbTools().load(...) as tools``
or call ``tools.close()`` to close readers and release local file handles promptly.

Resources
=========

- `Candidate Documentation <https://github.com/junioreif/OpenMiChroM/tree/prep-2.0/docs/source>`__: Examples, tutorials, and class details for this branch.
- `Installation Guide <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/GettingStarted/install.rst>`__: Instructions for installing the candidate or a published release.
- `GitHub repository <https://github.com/junioreif/OpenMiChroM/>`__: Download the **OpenMiChroM** source code.
- `Issue tracker <https://github.com/junioreif/OpenMiChroM/issues>`__: Report issues/bugs or request features.

Tutorial notebook synchronization
=================================

Canonical user-facing tutorial notebooks live under the top-level
``Tutorials/`` folder. Sphinx uses flattened copies under
``docs/source/Tutorials/``. Keep them synchronized with:

::

      python scripts/sync_tutorials.py --clear-outputs

Before committing tutorial changes, check consistency with:

::

      python scripts/sync_tutorials.py --check --clear-outputs

The sync script copies mapped ``.ipynb`` files, skips checkpoint files, preserves
notebook metadata and cell IDs, clears execution output in the docs copies,
and refuses source notebooks with very large
embedded outputs.

Notebook installation and developer testing
===========================================

To run the tutorials in VS Code, `download the prep-2.0 ZIP
<https://github.com/junioreif/OpenMiChroM/archive/refs/heads/prep-2.0.zip>`__,
extract it, and open the folder containing ``environment.yml``.
The ZIP includes all notebooks and sample inputs; Git is not required.
From a terminal in that folder, run:

::

    conda env create --solver classic -f environment.yml
    conda activate openmichrom-tutorials

If you want to pull updates or contribute using Git, get the same files with
``git clone -b prep-2.0 --depth 1 https://github.com/junioreif/OpenMiChroM.git``.
The environment file installs Python, OpenMM, JupyterLab and the validation tools;
OpenMiChroM is installed in editable mode.
The tutorial/documentation environment uses Python 3.11 for patched dependencies;
package-only installation remains compatible with Python 3.10+.
In VS Code, open ``Tutorials/Chromosome_simulations/Tutorial_Single_Chromosome.ipynb``,
select the ``openmichrom-tutorials`` kernel, and restart it. For a first short run,
add this as the first cell before **Run All**:

.. code-block:: python

    import os
    os.environ["OPENMICHROM_TUTORIAL_MODE"] = "fast"
    os.environ["OPENMICHROM_TUTORIAL_PLATFORM"] = "CPU"
    os.environ["OPENMM_CPU_THREADS"] = "1"

Without fast mode, several notebooks use production simulation lengths.
Follow the `tutorial guide <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/Tutorials/index.rst>`__
for the learning order and input requirements. To run the
full offline regression suite and every notebook with reduced CPU step counts:

::

    python scripts/validate.py fast

Unlike the built-in package checks, this developer command needs the repository
and its testing dependencies. Use ``complete`` to also build the documentation
and test the installed wheel.
Add ``--network`` to test a live ENCODE trajectory. Production-length
simulations are not part of the default test. For details see the
`validation guide <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/GettingStarted/validation.rst>`__.
For the published package rather than this branch, use
``python -m pip install OpenMiChroM`` or
``conda install -c conda-forge openmichrom``.

Example with the notebook inputs
--------------------------------

After obtaining the checkout above, run this from its root. It uses the bundled
chromosome 10 BED annotation; a package-only pip install does not contain this file.
The twenty steps below demonstrate setup and output, not equilibration.

.. code-block:: python

    from OpenMiChroM.ChromDynamics import MiChroM

    sim = MiChroM(name="chr10", temperature=1.0, timeStep=0.01)
    sim.setup(platform="CPU")
    sim.saveFolder("chr10_simulation")
    sim.buildClassicMichrom(
        ChromSeq="Tutorials/Chromosome_simulations/inputs/ENCFF963ZUJ.bed",
        chromosome="chr10",
    )
    sim.createReporters(statistics=True, traj=True, trajFormat="cndb", interval=10)
    sim.run(nsteps=20, interval=10)

How to cite
===========

For the software, cite Oliveira Junior et al., *A scalable computational
approach for simulating complexes of multiple chromosomes*, Journal of Molecular
Biology **433**, 166700 (2021), `doi:10.1016/j.jmb.2020.10.034 <https://doi.org/10.1016/j.jmb.2020.10.034>`__.
See the `citation guide <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/Reference/citing.rst>`__ and
`BibTeX file <https://github.com/junioreif/OpenMiChroM/blob/prep-2.0/docs/source/Reference/OpenMiChroM.bib>`__ for optimization,
NDB/CNDB, and the chicken DT40 mitosis and pulling studies.
