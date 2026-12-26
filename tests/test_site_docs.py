"""Source checks for guides and public API documentation."""

from pathlib import Path

import pytest

from scripts import check_docs

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "overview.md"


def test_guides_have_titles_and_resolvable_source_links():
    guides = sorted((ROOT / "docs").rglob("*.md"))
    assert GUIDE in guides
    for source in guides:
        assert "roadmap" not in source.stem and source.stem != "delivery-history"
        assert not check_docs.guide_errors(source, source.read_text(encoding="utf-8"), ROOT)


def test_links_resolve_from_the_guide_without_a_generated_tree():
    source = ROOT / "docs" / "benchmarks" / "README.md"
    text = """# Benchmarks

[Suite](./md-suite.md)
[Guide](../units.md#units)
[Source](../../src/mlx_atomistic/core.py)
[Fragment](#benchmarks)
[Web](https://appautomaton.com/mlx-atomistic/)
"""
    assert check_docs.guide_errors(source, text, ROOT) == []


@pytest.mark.parametrize("heading", ["", "# ", "## Nested", "Missing heading"])
def test_guide_requires_a_nonempty_title(heading):
    errors = check_docs.guide_errors(GUIDE, f"{heading}\n# Later title", ROOT)
    assert len(errors) == 1 and "docs/overview.md" in errors[0]


def test_bad_destinations_report_the_source_and_original_target():
    text = "# Guide\n[Missing](unknown.md#section) and [Escape](../../)"
    assert check_docs.guide_errors(GUIDE, text, ROOT) == [
        "docs/overview.md: broken relative link ../../",
        "docs/overview.md: broken relative link unknown.md#section",
    ]
