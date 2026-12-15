<p align="center"><img src="src/contamination/assets/tracepoint-logo.png" alt="Tracepoint: from anomaly to source" width="260"></p>

# Triple Ignition Challenge

**Tracepoint** is a contamination monitoring and diagnosis system for **MaverickX**, an enzyme company, to help address contamination in its enzyme production.

## Goal

Build a decision-support prototype that analyses enzyme-production batch data to:

1. **Detect** batches that deviate from their normal production profile.
2. **Trace** plausible contamination sources from batch history (inputs, equipment, process steps, timing).
3. **Assess** confidence and severity as separate dimensions.
4. **Recommend** the next confirmatory check, leaving final decisions to scientists.

The system investigates contamination; it does not predict future contamination or replace laboratory confirmation. See [`docs/project-context.md`](docs/project-context.md) for the full background, architecture, MVP scope and validation plan.

## Status

The MVP works end to end on **synthetic** α-amylase fermentation data with simulated bacterial (*E. coli*) contamination: anomaly detection, diagnosis, source tracing and an investigation dashboard. It has also been evaluated on external data: the IndPenSim industrial penicillin simulation (100 batches, labelled equipment faults) and 406 real erythromycin plant batches. See [`docs/external-validation.md`](docs/external-validation.md). Real MaverickX batch data has been requested. Synthetic results and design decisions are in [`docs/mvp-results.md`](docs/mvp-results.md). Deadline: 28 October 2026.

**Documents:** [`docs/technical-document.pdf`](docs/technical-document.pdf) explains the whole system (frameworks, data processing, algorithms, calibration, diagnosis, tracing, evaluation and the dashboard); [`docs/Contamination-Model-Team-Update.pdf`](docs/Contamination-Model-Team-Update.pdf) is the short team update.

## Investigation dashboard

```bash
python -m contamination.demo        # once, to generate data/synthetic/
streamlit run app/dashboard.py      # opens http://localhost:8501
```

The sidebar follows one workflow, **Monitor → Investigate → Diagnose → Act → Evaluate**, with a **Next →** button at the end of each step. Investigate, Diagnose and Act share the selected batch.

1. **Monitor**: a banner saying how many batches need attention (only *act now* and *review*: alerts not explained as expected variation; slow starters *to watch* and batches *at risk* through a shared source are listed apart, at lower levels), three counts (monitored, need attention, contamination suspected; more behind *Show details*), the batches to act on now with an **Investigate** button each, batches **at risk** because they used a resource source tracing ranks as a lead, and a colour-coded review queue (act now / review / watch / at risk / no action; an order for review, not a probability).
2. **Investigate**: why the batch was flagged, the signal timelines against the reference band, what changed (one line per variable), the full alerts table and any data-quality warnings. A **replay** toggle shows what the system knew at any hour.
3. **Diagnose**: leading explanation, contamination evidence, process deviation and confidence (kept separate), quality impact and scope; ranked explanations with the evidence for, against and still missing; possible sources; **how the assessment developed** (replayed hour by hour); the full report; and the next check.
4. **Act**: **generate the investigation report** (one click: a PDF and Markdown draft of the investigation write-up with summary, timeline of signals, notes, checks and assessments, explanations with evidence for and against, possible sources and batches at risk, checks and actions so far, next steps, what is still unknown, a sign-off block and an audit trail; [sample](docs/sample-investigation-report-B031.pdf)), request a check, **record a check result** (the assessment updates immediately), **alert feedback** (real issue / false alarm / not sure), flag batches at risk through the same source, **escalate** (a plain-text summary to copy or download; nothing is sent from the dashboard), and the campaign-wide actions log.
5. **Evaluate**: **detection timing** (hours from onset to first alert and lead over today's method, beside the false-alarm rate: the calibration rate on approved batches, the rate on held-out normal batches with its 95% interval and how many batches it comes from, and deliberate process-variation batches shown apart), **source-tracing patterns** (genealogy graph, clusters, candidate table), the **estimated operational value** (a yearly estimate from the plant's own figures, pre-filled from demo placeholders or the MaverickX draft profile, which lists every number MaverickX has not confirmed yet) and the count of scientist feedback on alerts.

Under **Setup**:

- **Load your data**: a **guided column mapper**: upload the exports, and each file's role (online signals, lab results, batch records, outcomes, operator notes), each column and each test name gets a suggested meaning to confirm or change, with new variables defined in the table. No YAML needed; the resulting `mapping.yaml` can be downloaded for reuse. Then convert, see the readiness report, and monitor. Uploading a hand-written `mapping.yaml` still works. The [data template](docs/data-template/) shows example exports.
- **How it works**: the five-step map, a plain-language explanation and the system's limits.

Pick the dataset in the sidebar's **Settings**: the **synthetic demo**, **IndPenSim** (100 simulated industrial penicillin batches with labelled equipment faults, `data/indpensim/`) or the **erythromycin plant** (406 real batches without labels, `data/erythromycin/`). Both external datasets are CC BY 4.0 and ship as converted campaign folders, so nothing needs downloading; each folder's `reference_batches.txt` lists the batches approved as normal (the same split as the evaluation), and `reference_profile.json` caches the fitted reference. Data loaded through **Load your data** appears in the list too (it is kept out of git).

A "Show known outcomes" toggle shows the answers for evaluation (simulated truth, fault labels, or final potency). The model never sees them.

A **false-alarm budget** slider (1–20%, default 5%) sets how tight the alert limits are: the share of new normal batches expected to alert on any detector. It is checked on the approved batches, each against limits set without it (nested leave-one-out), and the rate on held-out normal batches is shown beside it on **Evaluate**. With fewer than 20 approved batches a 5% budget cannot be checked, so at least one approved batch is allowed to alert (about 1 in N) and **Evaluate** says so. A new setting recalibrates once and is cached. **Compare batches by** switches between clock time (the default) and **growth phase** (experimental): each batch is compared with the approved batches at the same stage of growth once its growth marker is seen, so a slow start is not mistaken for a problem. With fewer than 15 approved batches the model runs in **small-reference mode**, and every alert says so; see [`docs/small-data.md`](docs/small-data.md). **Check results, alert feedback and actions are saved** per dataset in `data/records/` (kept out of git) and reloaded next time; the *Saved records* panel in **Settings** downloads them and restores them from a downloaded file (needed on Streamlit Cloud, whose disk is wiped when the app restarts).

### Deploying (Streamlit Community Cloud)

On [share.streamlit.io](https://share.streamlit.io), create an app from this repo: branch `main`, main file `app/dashboard.py`, Python 3.13 (under Advanced settings). Dependencies come from `requirements.txt`, and the simulated campaign in `data/synthetic/` is committed, so nothing else is needed. Set sharing to invite-only to keep it to the team.

## Loading MaverickX data

```bash
python -m contamination.importer convert path/to/mapping.yaml --out data/maverickx/campaign
python -m contamination.importer readiness data/maverickx/campaign
```

`docs/data-template/` has example exports in common plant layouts and an annotated `mapping.yaml`. The dashboard's *Load your data* page builds the same mapping interactively. The **MaverickX profile** (`knowledge/profiles/maverickx.yaml`, `use: maverickx`) is a draft: it maps the rule book's roles, lists the export names we expect, and holds value-estimate defaults, each marked with its source and *not confirmed* until MaverickX gives the number. The readiness report says which process roles are measured, how many approved normal batches and confirmed contamination cases there are, whether result times and genealogy are recorded, and what is missing.

## Running the demo

```bash
python -m contamination.demo                      # writes data/synthetic/ and outputs/
python -m contamination.robustness --seeds 11 31  # multi-seed evaluation (~4 min)
```

The demo generates synthetic batches, validates them, fits a frozen reference on the 30 earliest (normal) batches, monitors and diagnoses the 25 later batches, evaluates against the separate outcomes table, and writes `outputs/alerts.csv`, `batch_summary.csv`, `detector_comparison.csv`, `diagnosis.csv`, `diagnosis_evaluation.csv`, `batch_statuses.csv`, `source_candidates.csv`, `reference_profile.json`, one investigation report per flagged batch in `outputs/reports/`, and figures in `outputs/figures/`. Results on synthetic data show the software behaves as intended. They are **not** real-world detection performance.

## Code map

| Module | Layer | What it does |
|---|---|---|
| `schema.py` | data model | Variables, units, allowed codes; measurements / outcomes / batches schemas |
| `synthetic.py` | data | Synthetic batches: normal, slow growth, contamination, pH sensor spike, DO probe drift, missing-data gaps |
| `ingest.py` | 1 · evidence acquisition | Loads CSVs; flags (never deletes) missing, suspect, duplicate and wrong-unit readings |
| `reference.py` | 3 · reference memory | Robust per-hour reference (median, 1.4826·MAD), frozen and versioned; optional growth-phase alignment (causal phase marker) |
| `detectors.py` | 4 · anomaly detection | Robust z threshold, EWMA, two-sided CUSUM, linked-signal shift (two or more linked signals changing together from the batch's own past), control-loop check (a controlled variable drifting while its controller does not respond); optional single-signal shift detector |
| `monitor.py` | 4 · anomaly detection | Leave-one-out limit calibration under a batch-level false-alarm budget for any alert (checked by nested leave-one-out); scoring; structured alerts; batch summary; `as_of_h` replay |
| `alerts.py` | 4 · output | `Alert` object: evidence, persistence, corroboration, data-quality warnings, versions |
| `diagnosis.py` | 5 · diagnostic reasoning, 3 · confidence/severity, 4 · next checks | Evidence items (present/absent/unknown), including controller-output evidence; transparent hypothesis ranking, safety rule, investigation reports |
| `knowledge/catalogue.yaml` | 5 · knowledge base | Hypotheses, evidence matrix, weights, checks: a **draft** for scientist review |
| `tracing.py` | 2 · source tracing | Batch genealogy graph (NetworkX); candidate sources ranked by over-representation (Fisher's exact test, Bonferroni, confounding check); clusters; affected scope |
| `datasets/indpensim.py`, `datasets/erythromycin.py` | external data | Download and convert external datasets into campaign folders; evaluate on them |
| `importer.py` | 1 · evidence acquisition | Convert a plant's own exports (any layout, described by `mapping.yaml` or the dashboard's column mapper) into a campaign; column and outcome suggestions; readiness report |
| `value.py` | decision support | Yearly value estimate from the plant's own figures |
| `investigation.py` | decision support | One-click investigation report for a batch (Markdown and PDF with the signal chart): everything the system holds, plus sign-off and audit trail |
| `records.py` | decision support | Check results, alert feedback and actions (check requested, flagged at risk, escalated) recorded in the dashboard, saved per campaign |
| `triage.py` | decision support | Review priority per batch (act now / review / watch / at risk / no action; only act now and review count as needing attention), batches at risk through a lead resource, escalation summary |
| `plant.py` | decision support | A profile's plant section: wording, expected export names, value-estimate defaults with source and confirmation status |
| `knowledge/profiles/*.yaml` | 5 · knowledge base | Process profiles mapping the rule book's roles (biomass, oxygen, pH, product, temperature) to each process's variables |
| `robustness.py` | validation | Multi-seed evaluation of detection and diagnosis |
| `smalldata.py` | validation | How few approved batches are needed: refits on 5, 10, 20, 30 random approved batches, with clock-time or growth-phase comparison |
| `multivariate.py` | validation | PCA (Hotelling T² / SPE) benchmark under the same false-alarm budget: comparison only |
| `datasets/contaminate.py` | validation | Semi-synthetic test: simulated contaminant effects added to held-out IndPenSim batches |
| `uncertainty.py` | validation | 95% ranges for reported counts (Wilson) and medians (bootstrap) |
| `refresh.py` | 3 · reference memory | Reference refresh: propose newly approved batches, show how "normal" would move, keep a version history |
| `evaluate.py` | validation | Sensitivity, specificity, precision, false alerts per batch, lead time vs today's method |
| `pipeline.py` | orchestration | Load a campaign folder; run detection → diagnosis → tracing; per-batch replay and diagnosis timeline |
| `app/dashboard.py` | 6 · decision support | Streamlit investigation dashboard |
| `plots.py` | reporting | Reference band vs observed trajectory with alerts |

## Structure

```
data/        Synthetic and (later) authorised batch data
notebooks/   Exploration and experiments
src/         Ingestion, preprocessing, anomaly detection and diagnostic rules
app/         Streamlit investigation dashboard
tests/       pytest suite
docs/        Project context and technical notes
```

## Stack

Python, pandas, NumPy/SciPy, pandera, scikit-learn (comparison only), NetworkX, PyYAML, Streamlit, Plotly, Matplotlib, pytest, ruff.

## Getting started

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.lock   # exact pinned versions
pip install -e ".[dev]"            # installs the project package
pytest                             # run tests
```

Dependencies are declared in `pyproject.toml`; `requirements.lock` pins the versions the team uses.

## Contributors

- Ishan Singh ([@Ishan034](https://github.com/Ishan034))
- Aisha Jawad
- Beren Abedan
- Trisha
