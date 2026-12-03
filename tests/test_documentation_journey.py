"""Keep candidate onboarding, references and dependency guidance coherent."""
from pathlib import Path
import re

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/source"


def test_tutorial_guide_links_every_documented_notebook():
    guide = (DOCS / "Tutorials/index.rst").read_text()
    for notebook in (DOCS / "Tutorials").glob("*.ipynb"):
        assert re.search(r"^   " + re.escape(notebook.stem) + r"$", guide, re.MULTILINE)


def test_first_run_instructions_choose_a_short_cpu_run():
    for filename in (ROOT / "README.rst", DOCS / "GettingStarted/install.rst", DOCS / "Tutorials/index.rst"):
        content = filename.read_text()
        assert 'os.environ["OPENMICHROM_TUTORIAL_MODE"] = "fast"' in content
        assert 'os.environ["OPENMM_CPU_THREADS"] = "1"' in content
        assert "Tutorial_Single_Chromosome" in content


def test_candidate_links_do_not_target_unpublished_latest_pages():
    readme = (ROOT / "README.rst").read_text()
    assert "open-michrom.readthedocs.io/en/latest/" not in readme
    assert "published version" in readme


def test_documentation_dependencies_exclude_known_affected_versions():
    requirements = {
        r.name.lower(): r.specifier
        for line in (ROOT / "docs/requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
        for r in [Requirement(line)]
    }
    for package, affected, patched in (
        ("nbconvert", "7.17.1", "7.17.2"),
        ("pillow", "12.3.0", "13.0.0"),
        ("soupsieve", "2.10", "4.0"),
        ("tornado", "6.5.10", "6.6.1"),
    ):
        assert not requirements[package].contains(affected)
        assert requirements[package].contains(patched)


def test_citation_guide_distinguishes_methods_and_data():
    content = (DOCS / "Reference/citing.rst").read_text()
    bibliography = (DOCS / "Reference/OpenMiChroM.bib").read_text()
    for key in ("eastman_openmm_2024", "di_pierro_transferable_2016", "oliveira_downsampled_2021",
                "oliveira_full_inversion_2026", "contessoto_nucleome_2021",
                "contessoto_cell_cycle_2025", "gibcus_mitotic_2018", "ruben_pulling_2023"):
        assert key in content and "{" + key + "," in bibliography
    assert "Oliveira, Jr., Antonio B." in bibliography
