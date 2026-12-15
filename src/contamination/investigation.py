"""One-click investigation report: a draft of the write-up a scientist would otherwise
assemble by hand after a contamination alert.

It gathers what the system already holds for one batch (assessment, timeline of
signals, notes, checks and the explanations that led, ranked explanations with their
evidence, possible sources and the batches at risk through them, checks and actions
taken, next steps, what is still unknown) and an audit trail, then renders it as
Markdown and as a PDF with the signal chart.

Rules kept from the rest of the system: rankings are not probabilities, contamination
evidence and process deviation stay separate, and no organism is named from process
variables. The report is a draft for scientist review and sign-off.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .brand import LOGO_PRINT, NAME
from .detectors import ALGORITHM_VERSION
from .plots import ALERT, BAND, GRID, INK, INK_2, OBSERVED, SURFACE, _break_gaps
from .reference import batch_phase_shift

DISCLAIMER = (
    "Decision support only. Explanations are ranked for review; their scores are not "
    "probabilities. Contamination evidence and process deviation are assessed separately. "
    "No organism is identified from process variables (pH, temperature, dissolved oxygen); "
    "only a laboratory test can confirm one."
)
SIGN_OFF = [
    "Reviewed by: ____________________   Date: ____________",
    "Root cause (confirmed / probable / not found): ____________________",
    "Batch disposition (release / hold / rework / discard): ____________",
    "Corrective and preventive actions: ____________________",
]
ASSESSMENT_LABELS = {
    "leading_explanation": "Leading explanation",
    "contamination_evidence": "Contamination evidence",
    "process_deviation": "Process deviation",
    "confidence": "Confidence",
    "quality_impact": "Quality impact",
    "affected_scope": "Affected scope",
}


@dataclass
class Block:
    kind: str  # h1 | meta | h2 | h3 | p | bullets | table | figure | note
    text: str = ""
    items: list = field(default_factory=list)  # bullets, or table rows
    header: list = field(default_factory=list)  # table header
    widths: tuple = ()  # relative column widths for the PDF table
    image: bytes | None = None


@dataclass
class InvestigationReport:
    batch_id: str
    blocks: list[Block]

    def to_markdown(self) -> str:
        out: list[str] = []
        for b in self.blocks:
            if b.kind == "h1":
                out += [f"# {b.text}", ""]
            elif b.kind == "meta":
                out += [f"*{b.text}*", ""]
            elif b.kind == "h2":
                out += [f"## {b.text}", ""]
            elif b.kind == "h3":
                out += [f"### {b.text}", ""]
            elif b.kind == "p":
                out += [b.text, ""]
            elif b.kind == "note":
                out += [f"> {b.text}", ""]
            elif b.kind == "bullets":
                out += [f"- {i}" for i in b.items] + [""]
            elif b.kind == "table":
                out.append("| " + " | ".join(b.header) + " |")
                out.append("|" + "---|" * len(b.header))
                out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in b.items]
                out.append("")
            elif b.kind == "figure":
                out += [f"*{b.text} (chart in the PDF version)*", ""]
        return "\n".join(out).rstrip() + "\n"

    def to_pdf(self) -> bytes:
        return _render_pdf(self)


def _cell(v) -> str:
    return str(v).replace("|", "/").replace("\n", " ")


def _h(x) -> str:
    return f"{x:g} h" if x is not None and pd.notna(x) else "n/a"


# --------------------------------------------------------------------------- figure


def signal_figure(
    scores: pd.DataFrame, alerts: list, reference, batch_id: str, checks: pd.DataFrame, max_vars=4
) -> bytes | None:
    """PNG of the variables that alerted (earliest first) against the reference band,
    with alert points and the times check results came back."""
    first: dict[str, float] = {}
    for a in sorted(alerts, key=lambda a: a.first_raised_h):
        if a.detector != "linked_shift":
            first.setdefault(a.variable, a.first_raised_h)
    variables = list(first)[:max_vars]
    s = scores[scores["batch_id"] == batch_id]
    if not variables or s.empty:
        return None
    fig, axes = plt.subplots(
        len(variables), 1, figsize=(7.5, 1.25 * len(variables) + 0.6), sharex=True, squeeze=False
    )
    fig.patch.set_facecolor(SURFACE)
    for ax, var in zip(axes[:, 0], variables):
        ax.set_facecolor(SURFACE)
        ref = reference.stats[reference.stats["variable"] == var].sort_values("hour")
        ref = ref.assign(hour=ref["hour"] + batch_phase_shift(scores, batch_id))
        ax.fill_between(
            ref["hour"],
            ref["median"] - 3 * ref["scale"],
            ref["median"] + 3 * ref["scale"],
            color=BAND,
            linewidth=0,
            label="Reference ±3 robust SD",
        )
        ax.plot(ref["hour"], ref["median"], color=INK_2, lw=1, ls=(0, (4, 3)), label="Median")
        g = s[s["variable"] == var].sort_values("elapsed_h")
        x, y = _break_gaps(g["elapsed_h"].to_numpy(), g["value"].to_numpy())
        ax.plot(x, y, color=OBSERVED, lw=1.6, label="Observed")
        for a in alerts:
            if a.variable == var:
                pts = g[(g["elapsed_h"] >= a.start_h) & (g["elapsed_h"] <= a.end_h)]
                ax.scatter(pts["elapsed_h"], pts["value"], s=10, color=ALERT, zorder=3)
        for h in checks.get("recorded_h", pd.Series(dtype=float)).dropna():
            ax.axvline(float(h), color=INK_2, lw=0.8, ls=":")
        ax.set_ylabel(var, fontsize=8, color=INK)
        ax.tick_params(labelsize=7, colors=INK_2)
        ax.grid(color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].legend(fontsize=7, ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.35))
    axes[-1, 0].set_xlabel(
        "Elapsed time (h)  ·  orange: alert points  ·  dotted: check result", fontsize=8
    )
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------- content


def _timeline(report, measurements, batch_record, checks, check_names, first_named) -> list:
    rows: list[tuple[float, str, str]] = []
    if batch_record:
        res = ", ".join(f"{k} {v}" for k, v in batch_record.items())
        rows.append((0.0, "batch record", f"Batch started{': ' + res if res else ''}"))
    by_var: dict[str, list] = {}
    for a in report.alerts:
        if a.detector == "linked_shift":
            rows.append(
                (
                    a.start_h,
                    "signals",
                    f"Linked signals moved together ({a.detail.split(': ', 1)[-1]})",
                )
            )
        else:
            by_var.setdefault(a.variable, []).append(a)
    for var, al in by_var.items():
        start = min(al, key=lambda a: a.start_h)
        first = min(al, key=lambda a: a.first_raised_h)
        peak = max(al, key=lambda a: abs(a.robust_z_at_peak))
        rows.append(
            (
                start.start_h,
                "signals",
                (
                    f"{var} left its normal range ({peak.direction}; peak {peak.observed_at_peak:.3g} "
                    f"vs normal {peak.reference_median_at_peak:.3g})"
                ),
            )
        )
        rows.append((first.first_raised_h, "alert", f"Alert raised on {var} ({first.detector})"))
    if measurements is not None and "observation" in measurements:
        notes = measurements[
            measurements["observation"].notna()
            & (measurements["observation"].astype(str).str.strip() != "")
        ]
        for r in notes.itertuples(index=False):
            rows.append((float(r.elapsed_h), "operator note", f'"{r.observation}"'))
    for r in checks.itertuples(index=False):
        name = check_names.get(r.check_id, r.check_id)
        note = f" · {r.note}" if isinstance(r.note, str) and r.note else ""
        rows.append((float(r.recorded_h), "check result", f"{name}: **{r.result}**{note}"))
    if first_named is not None:
        for r in first_named.itertuples(index=False):
            rows.append(
                (
                    float(r.hour),
                    "assessment",
                    f"{r.leading_explanation} became the leading explanation",
                )
            )
    order = {
        "batch record": 0,
        "signals": 1,
        "operator note": 2,
        "alert": 3,
        "check result": 4,
        "assessment": 5,
    }
    rows.sort(key=lambda r: (r[0], order.get(r[1], 9)))
    return [[f"{h:g}", kind, text] for h, kind, text in rows]


def batch_resources(batches: pd.DataFrame, batch_id: str, kb) -> dict[str, str]:
    """The genealogy fields of one batch (the resources source tracing links on), by label.
    Only these are reported: other batch-record columns can carry outcome information."""
    resources = (kb.source_tracing or {}).get("resources", {})
    row = (
        batches.set_index("batch_id").loc[batch_id]
        if batch_id in set(batches["batch_id"])
        else None
    )
    if row is None:
        return {}
    return {
        label: str(row[col])
        for col, label in resources.items()
        if col in row.index and pd.notna(row[col]) and str(row[col]) != "not recorded"
    }


def build_investigation_report(
    report,
    *,
    scores: pd.DataFrame,
    reference,
    measurements: pd.DataFrame | None = None,
    batch_record: dict | None = None,
    checks: pd.DataFrame | None = None,
    check_names: dict | None = None,
    actions: pd.DataFrame | None = None,
    feedback: pd.DataFrame | None = None,
    at_risk: dict[str, list[str]] | None = None,
    first_named: pd.DataFrame | None = None,
    priority: tuple[str, str] | None = None,
    context: dict | None = None,
    include_figure: bool = True,
) -> InvestigationReport:
    """Assemble the report for one batch from what the system already holds.

    ``at_risk`` maps other batch ids to the resources that link them (from
    :func:`contamination.triage.at_risk`); only those sharing a source listed for this
    batch are reported. ``context`` holds dataset, plant, budget, n_reference,
    reference_source, review_status and synthetic (bool)."""
    ctx = context or {}
    bid = report.batch_id
    checks = checks if checks is not None else pd.DataFrame(columns=["batch_id"])
    checks = (
        checks[checks["batch_id"] == bid]
        if len(checks)
        else checks.reindex(columns=["batch_id", "check_id", "result", "recorded_h", "note"])
    )
    check_names = {
        k: (v["name"] if isinstance(v, dict) else v) for k, v in (check_names or {}).items()
    }
    a = report.assessment
    ev = report.evidence
    blocks: list[Block] = []

    when = f"data as of {report.as_of_h:g} h" if report.as_of_h is not None else "full batch record"
    blocks.append(Block("h1", f"Contamination investigation report: batch {bid}"))
    meta = [
        "Draft for scientist review",
        f"generated {datetime.now():%Y-%m-%d %H:%M}",
        when,
    ]
    if ctx.get("dataset"):
        meta.append(str(ctx["dataset"]))
    if ctx.get("plant"):
        meta.append(str(ctx["plant"]))
    blocks.append(Block("meta", " · ".join(meta)))
    if ctx.get("synthetic"):
        blocks.append(
            Block(
                "note",
                "Synthetic data: this report is a software demonstration on simulated batches, "
                "not real-world detection performance.",
            )
        )

    # 1. Summary
    blocks.append(Block("h2", "1. Summary"))
    rows = []
    if priority:
        rows.append(["Review priority", f"{priority[0]}: {priority[1]}"])
    rows += [[label, str(a.get(k, "n/a"))] for k, label in ASSESSMENT_LABELS.items()]
    blocks.append(Block("table", header=["", "Assessment"], items=rows, widths=(1, 3)))
    signal_alerts = [x for x in report.alerts if x.detector != "linked_shift"]
    if report.alerts:
        start = min(x.start_h for x in report.alerts)
        variables = sorted(
            {x.variable for x in signal_alerts},
            key=lambda v: min(x.start_h for x in signal_alerts if x.variable == v),
        )
        lead = report.leading
        text = (
            f"From {start:g} h, {len(variables)} variable{'s' if len(variables) != 1 else ''} "
            f"left the range seen in approved normal batches ({', '.join(variables) or 'linked signals'}). "
        )
        text += (
            f"The leading explanation is **{lead.name}** (ranked for review, score {lead.score:+d}; "
            "not a probability). "
            if lead
            else "No single explanation leads yet. "
        )
        text += f"Contamination evidence: {a.get('contamination_evidence', 'n/a')}."
        blocks.append(Block("p", text))
    else:
        blocks.append(Block("p", "No alerts: the batch stayed within the reference profile."))
    if include_figure:
        png = signal_figure(scores, report.alerts, reference, bid, checks)
        if png:
            blocks.append(
                Block("figure", "Signals that alerted, against the reference band", image=png)
            )

    # 2. Timeline
    blocks.append(Block("h2", "2. Timeline"))
    tl = _timeline(report, measurements, batch_record or {}, checks, check_names, first_named)
    if tl:
        blocks.append(
            Block("table", header=["Hour", "Type", "Event"], items=tl, widths=(0.6, 1.1, 4.3))
        )
        blocks.append(
            Block(
                "p",
                "Hours are elapsed time from batch start. Alerts are timed when the result was "
                "available, so a lab value can alert later than the sample was taken.",
            )
        )
    else:
        blocks.append(Block("p", "Nothing recorded."))

    # 3. Explanations and evidence
    blocks.append(Block("h2", "3. Explanations and evidence"))
    shown = [h for h in report.hypotheses if h.tier != "not supported"]
    for h in shown:
        blocks.append(Block("h3", f"{h.name} ({h.tier}, score {h.score:+d})"))
        items = [f"For: {ev[e].name}. {ev[e].detail}" for e in h.supporting if e in ev]
        items += [f"Against: {ev[e].name}. {ev[e].detail}" for e in h.contradicting if e in ev]
        items += [f"Not yet known: {ev[m].name if m in ev else m}" for m in h.missing]
        blocks.append(Block("bullets", items=items or ["No evidence either way yet."]))
    hidden = [h.name for h in report.hypotheses if h.tier == "not supported"]
    if hidden:
        blocks.append(Block("p", "Not supported by the evidence: " + ", ".join(hidden) + "."))

    # 4. Likely source and scope
    blocks.append(Block("h2", "4. Possible sources and scope (leads, not proof)"))
    if report.sources:
        blocks.append(
            Block(
                "bullets",
                items=[
                    f"**{s['resource']}** ({s['tier']}): {s['explanation']}"
                    + (
                        f" Suggested check: {s['suggested_check']}"
                        if s.get("suggested_check")
                        else ""
                    )
                    for s in report.sources
                ],
            )
        )
    else:
        blocks.append(
            Block(
                "p",
                "No source leads: source tracing found none, or contamination is not suspected.",
            )
        )
    resources = {s["resource"] for s in report.sources}
    linked = {
        b: [w for w in why if w.split(" (")[0] in resources]
        for b, why in (at_risk or {}).items()
        if b != bid
    }
    linked = {b: w for b, w in linked.items() if w}
    if linked:
        blocks.append(
            Block("p", "Batches at risk through the same resources (no contamination call yet):")
        )
        blocks.append(
            Block(
                "table",
                header=["Batch", "Linked through"],
                items=[[b, ", ".join(w)] for b, w in sorted(linked.items())],
                widths=(1, 4),
            )
        )

    # 5. Checks and actions
    blocks.append(Block("h2", "5. Checks, actions and alert feedback"))
    if len(checks):
        blocks.append(
            Block(
                "table",
                header=["Check", "Result", "Result at (h)", "Note"],
                items=[
                    [
                        f"{r.check_id} {check_names.get(r.check_id, '')}".strip(),
                        r.result,
                        f"{float(r.recorded_h):g}",
                        r.note if isinstance(r.note, str) else "",
                    ]
                    for r in checks.itertuples(index=False)
                ],
                widths=(2.4, 0.9, 0.9, 2.2),
            )
        )
    else:
        blocks.append(Block("p", "No check results recorded yet."))
    acts = actions[actions["batch_id"] == bid] if actions is not None and len(actions) else None
    if acts is not None and len(acts):
        blocks.append(
            Block(
                "table",
                header=["Action", "Detail", "Logged", "Status"],
                items=[
                    [r.action, r.detail, str(r.created_at)[:16], r.status]
                    for r in acts.itertuples(index=False)
                ],
                widths=(1.1, 3, 1.2, 0.7),
            )
        )
    else:
        blocks.append(Block("p", "No actions logged for this batch yet."))
    fb = feedback[feedback["batch_id"] == bid] if feedback is not None and len(feedback) else None
    if fb is not None and len(fb):
        blocks.append(
            Block(
                "table",
                header=["Alert", "Verdict", "Note"],
                items=[
                    [
                        f"{r.variable} · {r.detector} · from {float(r.start_h):g} h",
                        r.verdict,
                        r.note if isinstance(r.note, str) else "",
                    ]
                    for r in fb.itertuples(index=False)
                ],
                widths=(2.5, 1, 2.5),
            )
        )

    # 6. Next steps and gaps
    blocks.append(Block("h2", "6. Recommended next steps"))
    steps = [
        f"{c['name']} (about {c['turnaround_h']:g} h, {c['relative_cost']} cost): {c['reason']}"
        for c in report.next_checks
    ]
    if acts is not None and len(acts):
        steps += [
            f"Close open action: {r.action} ({r.detail})"
            for r in acts.itertuples()
            if r.status == "open"
        ]
    if linked:
        steps.append(
            f"Check the {len(linked)} batch{'es' if len(linked) != 1 else ''} at risk listed in section 4."
        )
    blocks.append(Block("bullets", items=steps or ["No further checks suggested."]))
    missing = sorted({m for h in shown[:2] for m in h.missing})
    blocks.append(Block("h3", "Not yet known"))
    blocks.append(
        Block(
            "bullets",
            items=[f"{ev[m].name}: {ev[m].detail}" if m in ev else m for m in missing]
            or ["Nothing flagged as missing for the leading explanations."],
        )
    )

    # 7. Sign-off and audit trail
    blocks.append(Block("h2", "7. Scientist sign-off"))
    blocks.append(Block("bullets", items=SIGN_OFF))
    blocks.append(Block("h2", "Audit trail"))
    warnings = sorted({w for x in report.alerts for w in x.data_quality_warnings})
    audit = [
        ["Algorithm version", ALGORITHM_VERSION],
        ["Reference version", report.reference_version or getattr(reference, "version", "")],
        [
            "Reference batches",
            f"{ctx.get('n_reference', len(getattr(reference, 'batch_ids', ())))}"
            + (f" ({ctx['reference_source']})" if ctx.get("reference_source") else ""),
        ],
        ["False-alarm budget", f"{ctx['budget']:.0%}" if ctx.get("budget") is not None else "n/a"],
        [
            "Alerts",
            f"{len(report.alerts)} ({', '.join(sorted({x.detector for x in report.alerts})) or 'none'})",
        ],
        ["Knowledge base", ctx.get("review_status", report.review_status)],
        ["Data-quality warnings", "; ".join(warnings) or "none"],
    ]
    blocks.append(Block("table", header=["Item", "Value"], items=audit, widths=(1.3, 4)))
    blocks.append(Block("note", DISCLAIMER))
    return InvestigationReport(bid, blocks)


# --------------------------------------------------------------------------- PDF


def _font_dir() -> Path:
    return Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def _render_pdf(rep: InvestigationReport) -> bytes:
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=15)
    d = _font_dir()
    pdf.add_font("DejaVu", "", str(d / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(d / "DejaVuSans-Bold.ttf"))
    pdf.add_font("DejaVu", "I", str(d / "DejaVuSans-Oblique.ttf"))
    pdf.set_title(f"Investigation report {rep.batch_id}")
    pdf.alias_nb_pages()

    def footer():
        pdf.set_y(-12)
        pdf.set_font("DejaVu", "", 7)
        pdf.set_text_color(110, 110, 110)
        pdf.cell(
            0,
            5,
            f"{NAME} · batch {rep.batch_id} · draft for scientist review · "
            f"page {pdf.page_no()}/{{nb}}",
            align="C",
        )

    pdf.footer = footer
    pdf.add_page()
    if LOGO_PRINT.exists():  # brand mark top right of the first page
        logo_w = 26
        pdf.image(str(LOGO_PRINT), x=pdf.w - pdf.r_margin - logo_w, y=8, w=logo_w)
        pdf.set_y(max(pdf.get_y(), 8 + logo_w * 687 / 800 + 2))
    w = pdf.epw
    ink = (20, 20, 20)
    for b in rep.blocks:
        pdf.set_text_color(*ink)
        if b.kind in ("h2", "h3") and pdf.get_y() > pdf.h - pdf.b_margin - 30:
            pdf.add_page()  # keep a heading with what follows it
        if b.kind == "h1":
            pdf.set_font("DejaVu", "B", 16)
            pdf.multi_cell(w, 8, b.text, align="L", new_x="LMARGIN", new_y="NEXT")
        elif b.kind == "meta":
            pdf.set_font("DejaVu", "I", 8.5)
            pdf.set_text_color(90, 90, 90)
            pdf.multi_cell(w, 5, b.text, align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif b.kind == "h2":
            pdf.ln(3)
            pdf.set_font("DejaVu", "B", 12)
            pdf.multi_cell(w, 7, b.text, align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.set_draw_color(200, 200, 200)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + w, pdf.get_y())
            pdf.ln(1.5)
        elif b.kind == "h3":
            pdf.ln(1)
            pdf.set_font("DejaVu", "B", 9.5)
            pdf.multi_cell(w, 5.5, b.text, align="L", new_x="LMARGIN", new_y="NEXT")
        elif b.kind == "p":
            pdf.set_font("DejaVu", "", 9)
            pdf.multi_cell(w, 5, b.text, markdown=True, align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        elif b.kind == "note":
            pdf.set_font("DejaVu", "I", 8.5)
            pdf.set_fill_color(246, 244, 238)
            pdf.multi_cell(
                w, 4.8, b.text, fill=True, align="L", new_x="LMARGIN", new_y="NEXT", padding=2
            )
            pdf.ln(2)
        elif b.kind == "bullets":
            pdf.set_font("DejaVu", "", 9)
            for item in b.items:
                pdf.set_x(pdf.l_margin + 2)
                pdf.multi_cell(
                    w - 2, 5, f"•  {item}", markdown=True, align="L", new_x="LMARGIN", new_y="NEXT"
                )
            pdf.ln(1)
        elif b.kind == "table":
            pdf.set_font("DejaVu", "", 8)
            widths = b.widths or tuple(1 for _ in b.header)
            with pdf.table(
                col_widths=widths,
                text_align="LEFT",
                line_height=4.4,
                markdown=True,
                headings_style=FontFace(emphasis="BOLD", fill_color=(236, 234, 228)),
                borders_layout="HORIZONTAL_LINES",
                padding=1.2,
            ) as table:
                hdr = table.row()
                for h in b.header:
                    hdr.cell(h)
                for r in b.items:
                    row = table.row()
                    for c in r:
                        row.cell(str(c))
            pdf.ln(2)
        elif b.kind == "figure" and b.image:
            img = io.BytesIO(b.image)
            pdf.image(img, w=w)
            pdf.set_font("DejaVu", "I", 8)
            pdf.set_text_color(90, 90, 90)
            pdf.multi_cell(w, 4.5, b.text, align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
    return bytes(pdf.output())


def demo_report(path: str | Path = "data/synthetic", batch_id: str = "B031") -> InvestigationReport:
    """Build the report for one batch of a campaign folder with default settings
    (used by tests and for a quick look from the command line)."""
    from .pipeline import diagnosis_timeline, first_named, fit, load_campaign, run_campaign
    from .triage import at_risk

    campaign = load_campaign(path)
    reference = fit(campaign)
    result = run_campaign(campaign, reference)
    report = result.diagnosis.reports[batch_id]
    return build_investigation_report(
        report,
        scores=result.diagnosis.monitor_result.scores,
        reference=reference,
        measurements=campaign.measurements[campaign.measurements["batch_id"] == batch_id],
        batch_record=batch_resources(campaign.batches, batch_id, campaign.kb),
        checks=campaign.investigations,
        check_names=campaign.kb.checks,
        at_risk=at_risk(result.trace, set(campaign.monitored_ids)),
        first_named=first_named(
            diagnosis_timeline(campaign, reference, batch_id, campaign.investigations)
        ),
        context={
            "dataset": Path(path).name,
            "n_reference": len(campaign.reference_ids),
            "reference_source": campaign.reference_source,
            "review_status": campaign.kb.review_status,
            "synthetic": "synthetic" in str(path),
        },
    )


if __name__ == "__main__":  # python -m contamination.investigation [folder] [batch]
    import sys

    rep = demo_report(*sys.argv[1:3])
    Path(f"{rep.batch_id}_investigation.pdf").write_bytes(rep.to_pdf())
    Path(f"{rep.batch_id}_investigation.md").write_text(rep.to_markdown())
    print(f"wrote {rep.batch_id}_investigation.pdf and .md")
