import os
import re
import subprocess
import sys

from molecule_generation.experiment import ROOT
from molecule_generation.report import TABLES, blocks_in, load_results, render

README = ROOT / "README.md"
FIGURES = ROOT / "results" / "figures"
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d[\d,]*(?:\.\d+)?")
# Perplexities of Sahoo et al., Tables 1 and 2, and the gaps derived from them
# as the log of the ratio: ln(27.04 / 22.32) and ln(23.21 / 17.54).
SOURCE_NUMBERS = {"27.04", "22.32", "23.21", "17.54", "0.192", "0.280"}


def numbers(text: str) -> set[str]:
    return {n.rstrip(",") for n in NUMBER.findall(text)}


def section(text: str, start: str, end: str) -> str:
    return text[text.index(start) : text.index(end)]


def without_blocks(text: str) -> str:
    for block in blocks_in(text).values():
        text = text.replace(block, "")
    return re.sub(
        r"^\[table-[a-z_]+(-end)?\]: # \((begin|end)\)$", "", text, flags=re.M
    )


def test_every_readme_table_is_the_rendering_of_the_result_files():
    found = blocks_in(README.read_text())
    rendered = render(load_results())
    assert set(found) == set(TABLES)
    for name, text in rendered.items():
        assert found[name] == text, f"README block {name} is out of date"


def test_the_report_script_agrees_with_the_readme():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "report.py"), "--check"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_numbers_in_the_reading_text_come_from_the_tables_or_the_protocol():
    text = README.read_text()
    allowed = numbers(" ".join(blocks_in(text).values())) | SOURCE_NUMBERS
    allowed |= numbers(section(text, "## Protocol and method notes", "## Limits"))
    allowed |= numbers((ROOT / "tests" / "test_diffusion.py").read_text())
    for head, tail in (
        ("## Results", "## Protocol and method notes"),
        ("## Limits", "## What is in"),
    ):
        prose = without_blocks(section(text, head, tail))
        unknown = sorted(numbers(prose) - allowed)
        assert not unknown, (
            f"numbers not found in a table or in the protocol: {unknown}"
        )


def test_the_readme_has_no_placeholder_left():
    text = README.read_text()
    assert "@@" not in text
    assert "placeholder" not in text


def test_there_are_at_most_three_small_figures():
    pictures = sorted(FIGURES.glob("*.png"))
    assert 1 <= len(pictures) <= 3
    assert all(p.stat().st_size < 300_000 for p in pictures)


def test_the_result_files_stay_under_three_megabytes():
    files = (p for p in (ROOT / "results").rglob("*") if p.is_file())
    assert sum(p.stat().st_size for p in files) < 3_000_000


def test_every_figure_is_shown_in_the_readme():
    text = README.read_text()
    for picture in FIGURES.glob("*.png"):
        assert f"results/figures/{picture.name}" in text
