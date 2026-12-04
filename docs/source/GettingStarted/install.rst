.. _installation:

============
Installation
============

Install and test the current source version
-------------------------------------------

In a Python 3.10+ environment, run:

.. code-block:: bash

   python -m pip install --upgrade "https://github.com/junioreif/OpenMiChroM/archive/refs/heads/main.zip"
   python -m OpenMiChroM.test

Pip installs directly from the branch archive: there is no manual extraction,
repository folder to manage, or Git history to download. The installed package
contains the built-in checks but not the tutorial datasets. Its declared
runtime dependencies, including OpenMM, are installed by pip if needed.

The check command (also available as ``openmichrom-test``) uses one CPU thread
by default. It generates tiny temporary inputs and a loopback HTTP server to
check simulation, training, CNDB, converters, streaming, variants, and loops.
No external data download, pytest, or Jupyter is required. See
:doc:`validation` for selecting groups and testing a GPU backend. These quick
checks establish basic installation and workflow functionality, not scientific
convergence or full regression coverage.

The check command is included in OpenMiChroM 2.0, but not older PyPI releases.
The URL above installs the current ``main`` source, not the PyPI release.
Use a dedicated environment rather than installing into your system Python.

Run the notebooks from the repository
-------------------------------------

For the notebooks, `download the source ZIP
<https://github.com/junioreif/OpenMiChroM/archive/refs/heads/main.zip>`_
and extract it. A CPU is sufficient for the short tutorial runs.
Open a terminal in the extracted folder containing ``environment.yml`` and run:

.. code-block:: bash

   conda env create --solver classic -f environment.yml
   conda activate openmichrom-tutorials

This environment uses **Python 3.11** for supported, patched notebook and
documentation dependencies. Package-only installation still supports Python
3.10 or newer. If an older environment has the same name, create a new one with
``conda env create --solver classic -n openmichrom-tutorials-2 -f environment.yml``
and select that name when activating it and choosing the notebook kernel.

The ZIP includes all notebooks and their sample inputs. If you want to pull
updates or contribute using Git, clone the branch instead with
``git clone --depth 1 https://github.com/junioreif/OpenMiChroM.git``.
Omit ``--depth 1`` only if you need the commit history, which contains old
simulation files. Both methods install the local source in editable mode, with OpenMM,
Jupyter, and the tools for testing and building the documentation. No second
pip install is needed. To confirm which code is loaded:

.. code-block:: bash

   python -c "import OpenMiChroM; print(OpenMiChroM.__file__)"

The printed path should point into your OpenMiChroM folder. In VS Code, open that
folder, install the Python and Jupyter extensions if needed, open a notebook
under ``Tutorials/``, and select the Conda environment above as its kernel.
For your first run, open ``Tutorials/Chromosome_simulations/Tutorial_Single_Chromosome.ipynb``.
Restart the kernel and add this as the first cell before **Run All**:

.. code-block:: python

   import os
   os.environ["OPENMICHROM_TUTORIAL_MODE"] = "fast"
   os.environ["OPENMICHROM_TUTORIAL_PLATFORM"] = "CPU"
   os.environ["OPENMM_CPU_THREADS"] = "1"

Several notebooks otherwise use production step counts. Follow the
:doc:`tutorial guide </Tutorials/index>` for a suggested order and input
requirements, and :doc:`validation` for the complete test command. For the
papers to cite with your results, see :doc:`/Reference/citing`.

Install a published release
---------------------------

If you do not need the branch tutorials, install the latest published package
in a Python 3.10+ environment using **one** of these alternatives:

.. code-block:: bash

   python -m pip install OpenMiChroM

or:

.. code-block:: bash

   conda install -c conda-forge openmichrom

These commands install the packaged release, not a development branch.
OpenMM, NumPy, SciPy, h5py, pandas, and scikit-learn are declared runtime
dependencies. For GPU-specific OpenMM setup, see the
`OpenMM installation guide <https://docs.openmm.org/latest/userguide/application/01_getting_started.html>`_.
