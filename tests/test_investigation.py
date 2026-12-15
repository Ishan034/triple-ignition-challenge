"""The one-click investigation report: content rules and both output formats."""

from pathlib import Path

import pytest

from contamination.investigation import DISCLAIMER, demo_report

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "synthetic" / "measurements.csv").exists(),
    reason="synthetic data not generated",
)


@pytest.fixture(scope="module")
def report():
    return demo_report(ROOT / "data" / "synthetic", "B031")


def test_sections_in_order(report):
    md = report.to_markdown()
    headings = [line for line in md.splitlines() if line.startswith("## ")]
    assert headings == [
        "## 1. Summary",
        "## 2. Timeline",
        "## 3. Explanations and evidence",
        "## 4. Possible sources and scope (leads, not proof)",
        "## 5. Checks, actions and alert feedback",
        "## 6. Recommended next steps",
        "## 7. Scientist sign-off",
        "## Audit trail",
    ]


def test_content_for_a_confirmed_case(report):
    md = report.to_markdown()
    assert "Synthetic data" in md  # synthetic results labelled as a demonstration
    assert "| Contamination evidence | confirmed by independent test |" in md
    assert "| Process deviation |" in md  # kept as a separate line
    assert "medium lot M-12" in md and "(strong lead)" in md
    assert "| 32 | check result | Microscopy / Gram stain" in md
    assert "operator note" in md
    assert "became the leading explanation" in md
    from contamination.detectors import ALGORITHM_VERSION

    assert f"| Algorithm version | {ALGORITHM_VERSION} |" in md
    assert DISCLAIMER in md


def test_no_probability_or_organism_claims(report):
    md = report.to_markdown().lower()
    for line in md.splitlines():
        if "probabilit" in line:
            assert "not a probability" in line or "not probabilities" in line, line
    assert "e. coli" not in md and "escherichia" not in md


def test_timeline_is_in_time_order(report):
    md = report.to_markdown()
    section = md.split("## 2. Timeline")[1].split("## 3.")[0]
    hours = [
        float(r.split("|")[1])
        for r in section.splitlines()
        if r.startswith("| ") and r[2].isdigit()
    ]
    assert hours == sorted(hours) and hours[0] == 0


def test_pdf_renders(report):
    pdf = report.to_pdf()
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 20_000  # includes the signal chart


def test_batch_record_reports_only_genealogy_fields():
    """IndPenSim's batch table has a control_strategy column that names the fault:
    the report must not print it (outcomes stay out of the evidence)."""
    from contamination.investigation import batch_resources
    from contamination.pipeline import load_campaign

    campaign = load_campaign(ROOT / "data" / "indpensim")
    fields = batch_resources(campaign.batches, "P091", campaign.kb)
    assert "fault" not in " ".join(fields.values()).lower()
    assert all(v != "not recorded" for v in fields.values())


def test_brand_assets_ship_with_the_package():
    from PIL import Image

    from contamination import brand

    for path in (brand.LOGO, brand.LOGO_MONO, brand.LOGO_PRINT, brand.MARK):
        assert path.exists()
        Image.open(path).verify()
