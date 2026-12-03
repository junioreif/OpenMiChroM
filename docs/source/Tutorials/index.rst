Tutorial guide
==============

Use the notebooks in the repository's ``Tutorials/`` folder; the pages below
are reading copies. Follow :doc:`/GettingStarted/install` to install their
environment and select its kernel in VS Code or Jupyter.

For a first run, begin with **Single chromosome simulation**. It introduces
model setup, trajectory output, and local analysis with ``cndbTools``.
Then follow the sections below according to your task; you do not need to
complete the optimization or advanced-model notebooks to analyze a CNDB file.

Choose the run length first
---------------------------

For a short CPU check, restart the kernel and add this as the first cell
before choosing **Run All**:

.. code-block:: python

   import os
   os.environ["OPENMICHROM_TUTORIAL_MODE"] = "fast"
   os.environ["OPENMICHROM_TUTORIAL_PLATFORM"] = "CPU"
   os.environ["OPENMM_CPU_THREADS"] = "1"

All fifteen notebooks can be checked offline in this mode. File-conversion
examples create small temporary example files; simulation notebooks use
bundled inputs and short runs. Most short runs take seconds to a few minutes,
depending on the computer. These checks show that the steps execute, but not
that a simulation has equilibrated or that fitted parameters have converged.
The short MiChroM optimization example collects too few independent samples
to fit parameters reliably, so it skips parameter updates and curve fitting.

Without this setting, several simulation notebooks use production step counts
and the remote-streaming example accesses ENCODE. The DT40 notebook has its
own ``RUN`` choices: its default compact run is short, while ``slow`` uses
55,005,000 steps from a straight chain. Do not interpret longer execution as
proof of convergence; compare independent replicas and the relevant observables.
See :doc:`/GettingStarted/validation` for the exact reduced/full-run distinction.

1. Simulate and analyze a chromosome
------------------------------------

Start with the single-chromosome workflow and its CNDB analysis section.
The classic MiChroM example shows the convenience setup from a BED annotation;
multiple chromosomes builds on the same concepts. Inputs are bundled.

.. toctree::
   :maxdepth: 1

   Tutorial_Single_Chromosome
   Tutorial_MiChroM_Simulation
   Tutorial_Multiple_Chromosomes

2. Read, convert, and stream trajectories
-----------------------------------------

These workflows can be used without running a simulation. Begin with file
detection to identify your input format, then choose a conversion tutorial.
The NDB converters cover eight conversion types; structural conversion lets
you export selected frames or chromosome regions. To share a trajectory for
online access, write an indexed CNDB: its index tells the reader where to find
each frame. The writing tutorial tests reading the file both directly and
through a small web server on your computer. Only the remote tutorial's full
mode and optional tests against public servers need internet.

.. toctree::
   :maxdepth: 1

   structural_file_detection
   Tutorial_NDB_Converters
   structural_file_conversion
   write_indexed_cndb
   stream_remote_cndb
   stream_remote_cndb_explained

3. Fit interaction parameters
-----------------------------

Read the simulation tutorial first. Both notebooks use a bundled experimental
Hi-C sample. MiChroM optimization fits compartment and genomic-distance terms;
FI-Chrom fits locus-pair interactions with Adam. Training needs informative
sampling, a clearly defined target normalization, and independent convergence
checks; passing a short notebook run does not validate fitted parameters.

.. toctree::
   :maxdepth: 1

   Tutorial_MiChroM_Optimization
   Tutorial_Full_Inversion_Optimization

4. Explore specialized models
-----------------------------

Choose the model relevant to your question. DT40 compares a new annealing
trajectory with a separately archived conformation at **50 kb per bead**;
pulling studies axial response, and active dynamics introduces correlated
noise. Structural variants and loop formation use synthetic examples, not
calibrated biological predictions. No GPU is required for the short checks.

.. toctree::
   :maxdepth: 1

   Tutorial_DT40_Annealing_50kb
   Tutorial_Pulling
   Tutorial_Active_Polymer
   Tutorial_Apply_Structural_Variants
   Tutorial_Loop_Formation

Report and cite your work
-------------------------

Record the package version, model parameters, random seeds, input accessions,
and simulation/sampling lengths. For an unreleased checkout, include the Git
commit. The :doc:`citation guide </Reference/citing>` distinguishes the software,
model, optimization, file-format resource, and application papers so you can
cite the methods and data actually used.

Software and community credits
-------------------------------

These workflows build on tools developed by other research and open-source
communities. In particular, CNDB streaming benefits from Jim Robinson's HDF5
indexing projects and the pyfive reader by Jonathan J. Helmus and the Pyfive
Development Team and contributors. The
:doc:`credits page </Developer/structural_file_io_credits>` explains these
contributions and also acknowledges Zarr, h5py, HDF5, the NDB-Converters
developers, and the wider software ecosystem.
