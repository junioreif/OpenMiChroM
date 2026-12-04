OpenMiChroM
===========

|Citing OpenMiChroM| |PyPI| |ReadTheDocs| |NDB| |GitHub-Stars|

.. |Citing OpenMiChroM| image:: https://img.shields.io/badge/cite-OpenMiChroM-informational
   :target: https://doi.org/10.1016/j.jmb.2020.10.034
.. |PyPI| image:: https://img.shields.io/pypi/v/OpenMiChroM.svg
   :target: https://pypi.org/project/OpenMiChroM/
.. |ReadTheDocs| image:: https://readthedocs.org/projects/open-michrom/badge/?version=latest
   :target: https://open-michrom.readthedocs.io/
.. |NDB| image:: https://img.shields.io/badge/NDB-Nucleome%20Data%20Bank-informational
   :target: https://ndb.rice.edu/
.. |GitHub-Stars| image:: https://img.shields.io/github/stars/junioreif/OpenMiChroM.svg?style=social
   :target: https://github.com/junioreif/OpenMiChroM

OpenMiChroM is a Python library for simulating chromosome dynamics and
analyzing chromosome structures. It implements the MiChroM (Minimal Chromatin
Model) energy function using `OpenMM <https://openmm.org/>`_ and runs on CPUs
and GPUs.

<<<<<<< HEAD
Installation
============

.. code-block:: bash

    pip install OpenMiChroM

This installs the published version from PyPI. See the
`installation guide <https://open-michrom.readthedocs.io/en/latest/GettingStarted/install.html>`_
for requirements and platform-specific setup.
=======
O OpenMiChroM também é mantido por falantes de português (BR).
>>>>>>> f29bed9 (README correction)

Overview
========

OpenMiChroM uses chromatin compartment annotations to build models of one or
more chromosomes. Simulations produce ensembles of three-dimensional
structures that can be compared with experimental Hi-C maps. Input annotations
and structural data are available from the
`Nucleome Data Bank <https://ndb.rice.edu/>`_.

.. image:: https://raw.githubusercontent.com/junioreif/OpenMiChroM/main/docs/source/images/OpenMiChroM_intro_small.jpg
   :align: center
   :height: 300px

.. image:: https://raw.githubusercontent.com/junioreif/OpenMiChroM/main/docs/source/images/A549_NDB.jpg
   :align: center
   :height: 300px

Resources
=========

- `Documentation <https://open-michrom.readthedocs.io/>`_
- `Issue tracker <https://github.com/junioreif/OpenMiChroM/issues>`_
- `Discussion forum <https://groups.google.com/g/open-michrom>`_

Citation
========

If you use OpenMiChroM in your work, please cite:

Oliveira Junior et al., *A scalable computational approach for simulating
complexes of multiple chromosomes*, Journal of Molecular Biology **433**,
166700 (2021). `doi:10.1016/j.jmb.2020.10.034 <https://doi.org/10.1016/j.jmb.2020.10.034>`_.
