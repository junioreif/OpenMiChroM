"""Keep the inherited streaming notices in source and installed packages."""

import ast
import hashlib
from importlib.resources import files
from pathlib import Path

import pytest


VENDOR = "OpenMiChroM._cndb_stream._vendor.hdf5_indexed_reader"
NOTICES = (
    (VENDOR, "LICENSE", "Copyright (c) Jim Robinson 2023"),
    (VENDOR + ".pyfive", "LICENSE.txt", "Copyright (c) 2016 Jonathan J. Helmus"),
    (VENDOR + ".pyfive", "LICENSE-ZARR.txt", "Copyright (c) 2015-2023 Zarr Developers"),
)


@pytest.mark.parametrize("package,filename,copyright_notice", NOTICES)
def test_vendored_notices_are_package_resources(package, filename, copyright_notice):
    """Also works against an installed wheel, without building one per test."""
    notice = files(package).joinpath(filename).read_text(encoding="utf-8")
    assert copyright_notice in notice
    assert '"AS IS"' in notice


@pytest.mark.parametrize("filename,expected_sha256", (
    ("LICENSE.txt", "33cab23f5ab68cde3a44257bd2f85c5ff362b7d0fcc748e45dbe3a938263ac3f"),
    ("LICENSE-ZARR.txt", "0d038dce45623e550909105c405333a3e10c1681d957be88298625e40cb496a5"),
))
def test_restored_notices_match_pinned_upstream(filename, expected_sha256):
    """Hashes cover pyfive v1.0.1 and Zarr v2.17.0 notices, respectively."""
    # Git may check out text with CRLF on Windows; compare the notice content.
    notice = files(VENDOR + ".pyfive").joinpath(filename).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(notice).hexdigest() == expected_sha256


def test_source_and_wheel_manifests_include_notices():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "setup.py").read_text(encoding="utf-8"))
    setup = next(node for node in tree.body if isinstance(node, ast.Expr)
                 and isinstance(node.value, ast.Call)
                 and isinstance(node.value.func, ast.Name)
                 and node.value.func.id == "setup").value
    package_data = ast.literal_eval(next(keyword.value for keyword in setup.keywords
                                         if keyword.arg == "package_data"))
    manifest = (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    for package, filename, _ in NOTICES:
        assert filename in package_data[package]
        assert f"include {package.replace('.', '/')}/{filename}" in manifest
