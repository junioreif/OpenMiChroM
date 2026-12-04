"""Keep onboarding, references and dependency guidance coherent."""
import ast
from pathlib import Path
import re
from textwrap import dedent

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/source"


def test_tutorial_guide_links_every_documented_notebook():
    guide = (DOCS / "Tutorials/index.rst").read_text()
    for notebook in (DOCS / "Tutorials").glob("*.ipynb"):
        assert re.search(r"^   " + re.escape(notebook.stem) + r"$", guide, re.MULTILINE)


def test_first_run_instructions_choose_a_short_cpu_run():
    for filename in (DOCS / "GettingStarted/install.rst", DOCS / "Tutorials/index.rst"):
        content = filename.read_text()
        assert 'os.environ["OPENMICHROM_TUTORIAL_MODE"] = "fast"' in content
        assert 'os.environ["OPENMM_CPU_THREADS"] = "1"' in content
        assert "Tutorial_Single_Chromosome" in content


def test_readme_keeps_installation_simple_and_links_published_documentation():
    readme = (ROOT / "README.rst").read_text()
    assert readme.count("pip install OpenMiChroM") == 1
    assert "https://open-michrom.readthedocs.io/en/latest/GettingStarted/install.html" in readme
    assert "published version" in readme
    for removed_topic in ("tutorial", "notebook", "annealing", "streaming", "git clone", "portugu"):
        assert removed_topic not in readme.lower()


def test_documentation_targets_main_and_has_a_visible_repository_link():
    home = (DOCS / "index.rst").read_text()
    assert home.index("GitHub repository") < home.index("Simulate chromosome dynamics")
    assert "https://github.com/junioreif/OpenMiChroM" in home
    for path in (DOCS / "GettingStarted").glob("*.rst"):
        assert "prep-2.0" not in path.read_text()
    from OpenMiChroM import __version__
    assert __version__ == "2.0.0"
    assert "release = '2.0.0'" in (DOCS / "conf.py").read_text()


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
    for key in ("di_pierro_transferable_2016", "oliveira_downsampled_2021",
                "oliveira_full_inversion_2026", "contessoto_nucleome_2021",
                "contessoto_cell_cycle_2025", "cheng_exploring_2020", "ruben_pulling_2023"):
        assert key in content and "{" + key + "," in bibliography
    assert "Oliveira, Jr., Antonio B." in bibliography
    assert set(re.findall(r"@article\{([^,]+),", bibliography)) == {
        "oliveira_junior_scalable_2021", "contessoto_nucleome_2021",
        "cheng_exploring_2020", "di_pierro_transferable_2016",
        "oliveira_downsampled_2021", "oliveira_full_inversion_2026",
        "contessoto_cell_cycle_2025", "ruben_pulling_2023",
    }


def test_streaming_credits_are_visible_and_distinguish_upstream_components():
    content = (DOCS / "Developer/structural_file_io_credits.rst").read_text()
    for attribution in (
        "Jim Robinson", "Jonathan J. Helmus", "Pyfive Development Team",
        "Zarr developers", "NDB-Converters", "BSD-3-Clause",
        "https://github.com/jrobinso/hdf5-indexer",
        "https://github.com/jrobinso/hdf5-indexed-reader",
        "https://github.com/NCAS-CMS/pyfive",
    ):
        assert attribution in content
    converter_credit = content.split("Converters and the wider software ecosystem", 1)[1]
    converter_credit = converter_credit.split("We also thank", 1)[0]
    for personal_name in ("Matheus", "Vinícius", "Antonio"):
        assert personal_name not in converter_credit
    for page in (
        "index.rst", "Tutorials/index.rst", "Reference/citing.rst",
        "Reference/cndb_stream.rst", "Tutorials/stream_remote_cndb_explained.rst",
        "_templates/footer.html",
    ):
        assert "Developer/structural_file_io_credits" in (DOCS / page).read_text()


def test_streaming_first_example_defines_url_and_closes_reader():
    content = (DOCS / "Tutorials/stream_remote_cndb_explained.rst").read_text()
    first = content.split(".. code-block:: python\n\n", 1)[1]
    lines = []
    for line in first.splitlines():
        if line and not line.startswith("   "):
            break
        lines.append(line)
    example = dedent("\n".join(lines))
    tree = ast.parse(example)
    assert any(
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "ENCODE_URL" for target in node.targets)
        for node in tree.body
    )
    assert any(isinstance(node, ast.With) for node in tree.body)
    assert "/tmp/" not in example
    assert "120 bytes is only the coordinate" in content
