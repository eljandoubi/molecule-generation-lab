import math
import os
import re
import subprocess
import sys

from molecule_generation import experiment as ex
from molecule_generation.experiment import ROOT
from molecule_generation.report import (
    TABLES,
    blocks_in,
    load_results,
    padding_statistics,
    render,
)

README = ROOT / "README.md"
FIGURES = ROOT / "results" / "figures"
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d[\d,]*(?:\.\d+)?")
# Diffusion bound against autoregressive baseline, as perplexities, in Table 1
# (LM1B) and Table 2 (OpenWebText) of Sahoo et al.
SOURCE_PERPLEXITIES = {"lm1b": (27.04, 22.32), "openwebtext": (23.21, 17.54)}
# The gaps the README derives from them, as the log of each ratio.
SOURCE_GAPS = {"lm1b": 0.192, "openwebtext": 0.280}
# Their context lengths, and the range of the ratios of the measured gaps to the
# two derived gaps, which the README prints.
SOURCE_NUMBERS = {"27.04", "22.32", "23.21", "17.54", "0.192", "0.280", "1,024"}
RATIO_RANGE = ("2.4", "4.6")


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


def test_the_source_gaps_are_the_logs_of_the_published_perplexity_ratios():
    text = README.read_text()
    for corpus, (bound, autoregressive) in SOURCE_PERPLEXITIES.items():
        gap = SOURCE_GAPS[corpus]
        assert round(math.log(bound / autoregressive), 3) == gap
        assert f"{gap:.3f}" in text


def test_the_printed_ratio_range_is_the_measured_gaps_over_the_source_gaps():
    results = load_results()
    measured = [
        round(padding_statistics(results, representation)["gap"], 3)
        for representation in ex.REPRESENTATIONS
    ]
    ratios = [gap / source for gap in measured for source in SOURCE_GAPS.values()]
    low, high = f"{min(ratios):.1f}", f"{max(ratios):.1f}"
    assert (low, high) == RATIO_RANGE
    assert f"between {low} and {high} times" in README.read_text()


def test_numbers_in_the_reading_text_come_from_the_tables_or_the_protocol():
    text = README.read_text()
    allowed = numbers(" ".join(blocks_in(text).values())) | SOURCE_NUMBERS
    allowed |= set(RATIO_RANGE)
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
