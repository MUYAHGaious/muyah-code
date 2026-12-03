"""The credit the author asks for has to travel with every copy: the licence, the NOTICE and the citation file."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/MUYAHGaious/muyah-code"


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_the_licence_is_apache_2_and_the_notice_names_the_author_and_the_repository():
    assert "Apache License" in read("LICENSE") and "Version 2.0, January 2004" in read("LICENSE")
    assert "MUYAHGaious" in read("NOTICE") and REPO in read("NOTICE")


def test_the_package_ships_both_files():
    project = read("pyproject.toml")
    assert 'license = "Apache-2.0"' in project
    assert 'license-files = ["LICENSE", "NOTICE"]' in project


def test_the_citation_file_and_the_readme_say_how_to_credit():
    citation = yaml.safe_load(read("CITATION.cff"))
    assert citation["repository-code"] == REPO and citation["license"] == "Apache-2.0"
    assert citation["authors"] == [{"name": "MUYAHGaious"}]
    assert "## How to credit" in read("README.md") and "MIT licensed" not in read("README.md")
