========================
Testing an installation
========================

Quick checks included in the package
------------------------------------

After installing OpenMiChroM 2.0 as described in :doc:`install`, run from
any directory:

.. code-block:: bash

   python -m OpenMiChroM.test

The equivalent console command is ``openmichrom-test``. These checks ship in
the installed package and need only its runtime dependencies: no repository,
pytest, Jupyter, tutorial inputs, or external downloads. They generate tiny
temporary fixtures and use a loopback HTTP server for range-streaming checks.
The default runs all groups on the CPU with one thread and reports whether
each passed. A failed check makes the command exit with a nonzero status.

The groups are ``simulation``, ``training``, ``cndb``, ``converters``,
``stream``, ``variants``, and ``loops``. To inspect or select them:

.. code-block:: bash

   python -m OpenMiChroM.test --list
   python -m OpenMiChroM.test --only converters --only stream

Use ``--verbose`` for diagnostic output, ``--threads 2`` to change the CPU
thread count, or ``--platform`` to request ``CPU``, ``Reference``, ``CUDA``,
or ``OpenCL``. For example:

.. code-block:: bash

   python -m OpenMiChroM.test --only simulation --platform CUDA --verbose

GPU checks require the corresponding OpenMM backend and a compatible device.
They fail if the requested backend is unavailable rather than silently using
the CPU. These built-in checks are small installation smoke tests. They do
not execute the full regression suite or notebooks, and they do not establish
simulation convergence or production-quality fitted parameters. The command
is included in the 2.0 source version; older PyPI releases do not contain it.

Developer validation from the repository
----------------------------------------

Increment the candidate version when publishing an updated installable
candidate. Pip's ``--upgrade`` can retain an already installed package when
the branch archive reports the same version. Keep the package version,
Sphinx release and Conda recipe version synchronized.

The repository records the Python 3.11 tutorial/documentation environment in
``environment.yml``. This environment includes patched notebook dependencies;
the smaller runtime package continues to support Python 3.10 and newer.
From a fresh clone, create it and install OpenMiChroM in editable mode with:

.. code-block:: bash

   conda env create --solver classic -f environment.yml
   conda activate openmichrom-tutorials

The fast offline suite is intended for frequent use:

.. code-block:: bash

   python scripts/validate.py fast

It checks all public imports, API compatibility, local CNDB access, deterministic
HTTP range streaming, format versions, a small CPU simulation, tutorial syntax
and synchronization, the full offline pytest suite, and all fifteen canonical
notebooks in reduced CPU mode. The structural-
variant and loop-extrusion notebooks use small deterministic synthetic fixtures;
they do not download the biological datasets that motivated the workflows.
The MiChroM optimization notebook uses two frames in reduced mode, which
cannot identify its parameter covariance. It checks sampling and contact-map
analysis but explicitly skips parameter updates and the IC curve fit, writing
no new parameter files. Separate regression tests validate inversion against
controlled, well-conditioned examples. Reduced execution is not evidence of
fit convergence or production-quality parameters.

Keeping the clone small
-----------------------

Before committing new tutorial data, stage the intended files and run
``python scripts/check_repo_size.py --staged``. The limits are 5 MiB per file,
1 MiB of embedded outputs and attachments per notebook, and 24 MiB for all
checked-out files combined (before compression). Commit small representative
inputs; keep simulation output and optional downloads outside the index.

In a clone with the base commit available, use
``python scripts/check_repo_size.py --base <base-commit>`` to check the whole
change. CI checks intermediate file versions too, so adding a large trajectory
and deleting it in the next commit does not bypass the check. The cumulative
limit for newly introduced file contents is 32 MiB.

Numerical changes in OpenMiChroM 2.0
------------------------------------

* When loading a PDB or NDB structure, OpenMiChroM reads the first model
  and keeps its chains separate. Check any previous restart from a reporter
  snapshot: a chain identifier could shift the coordinate columns. New PDB
  and GRO snapshots use LEU for B4 and ARG for B3. For older files that
  used ARG for both, supply the original sequence with ``ChromSeq``.
* Local and streamed CNDB readers recognize both ``2`` and ``t_2`` frame
  names. Use integer indices or a boolean mask for bead and axis selections.
  Recalculate mean-squared displacement from saved coordinates if previous
  results used single precision: rounding could distort long time lags.
* Adam fixes both directions of a pair in ``fixedPoints``, including when
  starting from saved moments. Pass the list again after restarting or
  reloading the target. Use separate training objects for IC and type fits.
* Confinement forces remain finite on the center axis. Analytic IC requires
  ``dinit >= 2`` because the logarithm in its denominator vanishes at one.
  Adding a force after initialization now uses a free energy group when
  available. Use a new MiChroM object to set up a second simulation.
* Training now accumulates the contact map of the current frame, including the
  first one. Previously a one-frame IC training run could accumulate a zero
  map. Normalizing Hi-C contact probabilities no longer doubles symmetric
  off-diagonal entries. Recompute previously trained parameters before
  comparing fitted values across versions.
* A custom ideal-chromosome (IC) table starts at ``dinit``; the last requested
  separation ``dend`` is included when physically possible. Compact tables are
  no longer silently truncated. Coordinate trajectories can change if an
  earlier run used one of the affected coefficients.
* Radial density profiles now use exact shell volumes. For comparison with
  older profiles pass ``normalization="legacy"``: :doc:`/Reference/cndb_stream`.
* Type-to-type training excludes self contacts from both the experimental
  and simulated averages, including their normalization and covariance.
  Previously only the experimental diagonal was removed, creating a nonzero
  update even when the target matched the simulated contacts. Refit type
  coefficients produced by the earlier implementation.
* Active-polymer setup supports NumPy 2 and raises an error for invalid
  activity instead of continuing without the requested force. The tutorial
  verifies that the active force exists and has the intended particles.
  Activity keeps force group 0 regardless of insertion order; the integrator's
  auxiliary noise variable starts at zero rather than a thermal velocity.
  Runs affected by missing activity or incorrect group assignment must be repeated.
* ``FullTraining`` now loads its target map and initializes the frame
  accumulators. Its initial coefficient table is both returned and saved;
  updates and correlations require at least one sampled frame.
* Parameter updates and curve fitting reject non-finite values; they are
  never replaced with zeros. The reduced MiChroM optimization notebook now
  explicitly skips unidentifiable updates instead of saving finite but
  enormous coefficients from two-frame covariance estimates.
* Type, IC and full-training covariance use centered online accumulation for
  newly sampled frames. Imported raw first/second moments use a conservative
  tolerance that includes their sample-count-dependent accumulation error;
  precision already lost in archived raw sums cannot be recovered. The
  optional ``require_full_rank=True`` check rejects
  insufficient sampling or rank before updating parameters. The production
  tutorial enables it; informative covariance is necessary, not sufficient,
  for a converged fit. Refit coefficients affected by near-singular covariance.
  Centered accumulation retains an additional covariance-sized matrix in
  memory; allow for this when choosing the fitted parameter set.
* Adam rejects empty sampling and non-finite weights, gradients, or updates
  before advancing its iteration or storing optimizer moments.
  Checkpoint files are staged before publication. If an interrupted write
  leaves ``.checkpoint-in-progress``, loading or saving fails explicitly
  instead of mixing optimizer generations. Restore a complete checkpoint or
  start with a new storage directory; do not simply delete the marker and
  continue from potentially mismatched files. This is not a durable,
  multi-file filesystem transaction.
* Nonbonded forces added with ``addAdditionalForce`` now receive the same
  bonded exclusions and cutoff configuration as forces added before simulation
  creation. Rerun simulations that used the previous late-addition behavior;
  their forces and energies can differ.
* GRO conversion uses the same topology/type parser with and without frame
  selection. Text conversions protect existing destinations, including
  dangling symbolic links and concurrent creation, unless overwrite is explicit.
* The MiChroM optimization tutorial now fits the same normalized probability
  target it displays, rather than passing raw counts to the optimizer.
  Its missing-as-zero and upper-triangle row-maximum normalization convention
  is explicit. Refit coefficients from earlier versions of this tutorial;
  its raw contact-count input has not changed.
  The full-inversion tutorial also displays its actual Adam training target,
  using the existing first-neighbor normalization rather than a separate
  row-maximum normalization only for plotting.
* The companion MiChroM fitting scripts accept the notebook's saved
  probability target, validate its dimensions, and apply each update once.
  Their sequence/table, replica-file, and launcher arguments are covered by
  small local regression fixtures; these checks do not submit cluster jobs.
* Single-type parameter tables retain their column label. Force construction,
  custom training and Adam updates now share a reader that does not mistake
  characters in a label such as ``A1`` for a delimiter.

Complete validation
-------------------

Before review, run the complete offline suite:

.. code-block:: bash

   python scripts/validate.py complete

This adds a Sphinx build with warnings treated as errors, source/wheel builds, an isolated
wheel install, and installed-package import checks. Temporary notebook copies,
HTTP servers, documentation output, and wheel-install directories are cleaned
automatically.

For interactive checks, open the repository in VS Code with its Python and
Jupyter extensions, select the environment above as the notebook kernel, and
open notebooks under ``Tutorials/`` (not the documentation copies). Restart the
kernel before choosing **Run All**. The input-based notebooks resolve their
bundled data from either the repository root or their own tutorial directory.
To use the same short CPU checks interactively, add this first cell before
running a notebook:

.. code-block:: python

   import os
   os.environ["OPENMICHROM_TUTORIAL_MODE"] = "fast"
   os.environ["OPENMICHROM_TUTORIAL_PLATFORM"] = "CPU"
   os.environ["OPENMM_CPU_THREADS"] = "1"

The :doc:`DT40 annealing tutorial </Tutorials/Tutorial_DT40_Annealing_50kb>`
defaults to 2,600 steps on CPU. To compare longer trajectories from the same
archived 10-minute starting structure, set ``RUN = "extended"`` in the
notebook and repeat with different seeds (for example, 15050 and 15051).
Each replica runs 100,000 cooling steps and 30,000 cold steps; the notebook
reports peaks separately for the new trajectory and the archived 15-minute
structure. The archived coordinates yield periods of 0.32 and 3.67 Mb with
the notebook's Fourier analysis. These are a check on the bundled reference,
not expected values for an individual annealing trajectory. The `notebook and its five input files
<https://github.com/junioreif/OpenMiChroM/tree/main/Tutorials/DT40_Annealing_50kb>`_
are included in the clone; no additional download is needed.

To run the full DT40 schedule from a **straight chain** on an OpenCL GPU,
set ``RUN = "slow"`` and ``PLATFORM = "OpenCL"`` in the first code cell
of the notebook. This cools the chain over 50,000,000 steps and then holds
it at reduced temperature 0.2 for 5,005,000 steps. The archived 15-minute
structure is used only for comparison. Check that the simulation cell
reports ``OpenCL`` as the backend; the default notebook run is on CPU.

For planning, allow **about two hours** for the full schedule on an Apple
M3 Max GPU (OpenMM 8.5.2, OpenCL, single precision). This estimate uses
the GPU portion of a run that started on CPU: the first 1,000,000 steps
were on CPU and the remaining 54,005,000 took 2 hours 1 minute on GPU.
This is not an end-to-end CPU timing or a benchmark for other devices.
For a quick installation
check, the default ``compact`` notebook took about 13 seconds on this Mac,
including kernel startup and plotting.

In this single trajectory, averaging the orientation correlations over all
1,001 cold frames before the Fourier transform gave dominant periods of
0.765 and 1.529 Mb. The 20 frames sampled by the notebook gave the same
two peak bins. Neither dominant period matched the 0.322 and 3.670 Mb
peaks of the archived structure. The
:download:`example spectra (CSV) <../../../Tutorials/DT40_Annealing_50kb/example_results/slow_spectrum.csv>`
give spatial frequency in cycles per Mb and both Fourier amplitudes.
These values describe one historically measured trajectory, not a new
production run of OpenMiChroM 2.0 or a convergence test. Its 800-row IC
input gives exactly the same 733 active coefficients (separations 3 through
735) under both table implementations.

Without fast mode, other simulation notebooks use production step counts.
The remote CNDB example can require network access. Both optimization notebooks
run offline with the same experimental GM12878 chromosome 10 sample (512 bins
at 100 kb). To use the full 1,356-bin map, download the archived input once
and select it in the notebook. Neither option requires Java or Juicer.
Input-generation cells reset their files on each run rather than appending to
previous parameters.

Reduced mode executes every notebook cell while replacing production simulation
counts with small deterministic counts. It validates program flow and basic
shapes, not scientific convergence. The multi-chromosome smoke test expands its
spherical wall to contain the unequilibrated short-run structures; production
mode retains the density-derived radius and checks that collapse is sufficient
before enabling that wall. To request the original production counts
and external data, use ``python scripts/validate.py complete --full-science
--network``; this can require many hours. Add ``--network`` alone for the live
ENCODE smoke test. Use ``--public-sources`` to also check the current NDB and
NCBI endpoints with native TLS certificate verification. Availability, redirects,
and byte-range support depend on those servers. Default validation is offline and uses OpenMM's CPU
platform. For a separate ten-step GPU check, add ``--gpu-platform OpenCL``
on an OpenCL GPU, or ``--gpu-platform CUDA`` (also spelled ``--gpu``) on a
CUDA GPU. The check creates a context on the requested device, tests for
finite energies and forces, and verifies that the particles move. It fails
if the requested backend is unavailable; it does not switch the tutorial
suite from CPU to GPU.
