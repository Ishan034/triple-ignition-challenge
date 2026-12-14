# How few approved batches does the model need?

MaverickX runs few prototype batches, and they change from run to run, so "normal" may have
to be defined from 5–10 approved runs instead of 30 or more. This page measures what happens
as the reference shrinks, describes the **small-reference mode** that was added because of it,
and evaluates an experimental **growth-phase alignment** option.

> **Simulated data only.** All figures come from the synthetic demo, IndPenSim (simulated
> penicillin with equipment faults) and IndPenSim with a simulated contaminant. They show how
> the software behaves as the reference shrinks, not real-world detection performance.

Reproduce with `python -m contamination.smalldata` (add `--align auto` for growth-phase
alignment). Results are written to `outputs/small_data/`.

## Method

For each reference size (5, 10, 20, 30 approved batches) the model is refitted on a random
subset of the campaign's approved batches, five times with different subsets, and the **same**
held-out batches are scored each time, so only the size of the reference changes. Counts are
pooled over the five draws (hence 65 or 150 normal batches); ranges are 95% intervals.

* Synthetic: 30 approved batches to draw from; 13 held-out normal batches (3 of them slow
  starters), 6 contaminated, 6 sensor faults.
* IndPenSim: 60 approved batches to draw from; 30 held-out normal batches and 10 equipment
  faults. The contaminated set adds a simulated contaminant (+20% and +40% effect sizes) to
  copies of the 30 held-out normal batches.

## 1. What breaks: five reference batches

With the model as it was (version 0.4.0), five approved batches did not work at all: **every
normal batch was flagged** (65/65 synthetic, 150/150 IndPenSim). The cause was calibration.
Limits are calibrated leave-one-out, so with 5 approved batches each calibration reference has
4, while an hour needed 5 reference batches to be scored. Calibration saw nothing and the
limits stayed at their textbook defaults, which are too tight. (The "detections" at that size
were meaningless: everything alerted within 0–3 h.)

From 10 approved batches upward the model behaved normally.

## 2. Small-reference mode (version 0.5.0)

Below 15 approved batches the model now runs in **small-reference mode**: an hour needs all
but one reference batch to be scored (never fewer than 3), so leave-one-out calibration works,
and every alert carries the warning *"small reference: only N approved batches define
normal"*. With 15 or more approved batches nothing changes; the default references of all
three datasets have 30 or more, and their statistics, limits and version hashes are identical
to before.

| Normal batches flagged | 5 batches, before | 5 batches, small-reference mode | 10 batches | 20 batches | 30 batches |
|---|---|---|---|---|---|
| Synthetic | 65/65 (100%) | **31/65 (48%)** | 16/65 (25%) | 15/65 (23%) | 3/13 (23%) |
| IndPenSim | 150/150 (100%) | **91/150 (61%)** | 29/150 (19%) | 15/150 (10%) | 27/150 (18%) |

With small-reference mode at 5 batches, detection is preserved:

* Synthetic contamination: 30/30 caught, about 7 h after onset, contamination the leading
  explanation in 30/30 (the same as with 10–30 batches).
* IndPenSim equipment faults: 50/50 caught, 2 h after onset.
* IndPenSim simulated contaminant: +40% caught 150/150 in about 13 h; +20% caught 146/150 in
  about 20 h. Contamination is named less often than with more batches (+40%: 111/150 vs
  117–135/150).
* Contamination wrongly leading on a normal batch: 1/150 (IndPenSim), 0/65 (synthetic).

**Reading.** Five approved runs is the floor: the model runs and catches clear problems, but
about half of normal batches get at least one alert to review, so treat its output as "worth
a look" and expect to approve more runs quickly. **About ten approved runs is the practical
minimum**: false alarms fall to about one batch in five, close to what 20–30 batches give.
On synthetic data most remaining flags at 10+ batches are the slow starters, which section 3
addresses. (With random subsets of 30, IndPenSim flags more normal batches than with its full
60-batch reference, 1/30: more approved batches still help.)

## 3. Growth-phase alignment (experimental, off by default)

**Compare batches by: growth phase** (dashboard Settings) compares each batch with the approved
batches at the same stage of growth instead of the same clock hour. Each batch's *phase
marker* is the first time a marker signal has moved 20% of the way from its starting level to
its extreme in the approved batches (two readings in a row): dissolved oxygen falling in the
synthetic process, oxygen uptake rising in IndPenSim. Once the marker is seen, the batch is
lined up with the approved batches' median marker time (at most ±12 h). Before it is seen,
the batch is compared with the end of the normal lag phase, but only up to the latest
plausible marker time, so a batch that never starts growing still alerts. Only results
available at each moment are used; alerts keep real elapsed hours; the reference records the
alignment, and the version hash changes.

| | Synthetic, clock time | Synthetic, growth phase | IndPenSim, clock time | IndPenSim, growth phase |
|---|---|---|---|---|
| Normal batches flagged, 5 batches | 31/65 | 48/65 | 91/150 | 106/150 |
| Normal batches flagged, 10 batches | 16/65 | **13/65** | 29/150 | 36/150 |
| Normal batches flagged, 20 batches | 15/65 | **10/65** | 15/150 | 24/150 |
| Normal batches flagged, 30 batches | 3/13 | **1/13** | 27/150 | 21/150 |
| Contamination caught, 20 batches | 30/30 in 7.3 h | 30/30 in 8.1 h | +20%: 130/150 in 18 h | +20%: **80/150** in 24 h |
| Contamination leading, 20 batches | 30/30 | 30/30 | +40%: 135/150 | +40%: 116/150 |

**Synthetic: it helps from 10 batches up** (with 5, the marker time itself is estimated from
too few runs and alignment flags more batches, not fewer). Slow starters (simulated with a lag of 7.5–9 h instead of 3–5 h)
stop being flagged: with the full reference, two of the three are within reference
(previously all three were "substantially abnormal"), the diagnosis still notes the late start
(evidence E04), and contamination detection and naming are unchanged apart from about 1 h.

**IndPenSim: it hurts.** More normal batches are flagged at 10–20 batches, and the +20%
contaminant is caught far less often and later. The likely reason: IndPenSim's batches start
growing within a narrow window (6–11 h), so there is little timing variation to remove, while
its feeding follows a clock-time recipe, so lining batches up on early growth misplaces the
later, schedule-driven phases.

**Decision.** Clock time stays the default. Growth-phase alignment is worth testing where runs
genuinely differ in lag and later phases follow the culture rather than a fixed schedule, which
may be true of MaverickX prototype runs. It should be switched on only after this evaluation
has been repeated on MaverickX's own approved runs (`python -m contamination.smalldata` on an
imported campaign folder, once there are enough runs to hold some out).

## 4. Calibrating for new batches (version 0.6.0)

Version 0.6.0 checks the false-alarm budget on each approved batch against limits set
without it, for any alert on any detector (see `docs/external-validation.md`, section 8).
With fewer than 20 approved batches a 5% budget would allow no approved batch to alert at
all, so at least one is allowed: the effective budget is never below 1 in N, and the
dashboard says so. Same draws and test batches as above:

| IndPenSim (150 test batches per size) | 5 batches | 10 | 20 | 30 |
|---|---|---|---|---|
| Normal batches flagged, 0.5.0 → **0.6.0** | 91 → **49** | 29 → **11** | 15 → **3** | 27 → **6** |
| Equipment faults caught (of 50) | 50 → 49 | 50 → 49 | 50 → 50 | 50 → 50 |
| Contaminant +40% caught | 150 → 148 | 147 → 114 | 150 → 149 | 150 → 150 |
| Contaminant +20% caught | 146 → 125 | 107 → 78 | 130 → 71 | 119 → 36 |

| Synthetic (65 test batches per size, 15 of them slow starters) | 5 | 10 | 20 | 30 |
|---|---|---|---|---|
| Normal-category batches flagged | 31 → 30 | 16 → 15 | 15 → 15 | 3/13 → 3/13 |
| Contamination caught, onset to alert | 30/30, 7.0 → 6.9 h | 30/30, 7.3 → 7.8 h | 30/30, 7.3 → 8.2 h | 6/6, 7.7 → 9.0 h |

On synthetic data the only normal batches still flagged from 10 batches up are the slow
starters, which the dashboard puts on *watch*.

**Reading.** False alarms fall by a factor of two to five at every size on IndPenSim. The
price is the weakest contaminant: at +20% the old limits caught more because they were
looser (they also flagged 10–20% of normal batches). With 10 approved batches, two of the
five draws contained one unusual approved batch; widening limits until it no longer
alerts also hid most +40% contaminants in those draws (114/150 overall). That is the
practical risk with very small references: one odd approved batch sets the limits. Review
the approved list with that in mind, and add runs as they are approved. Two other ways
of spending the budget were tried and rejected: an equal split between detectors (the
+20% contaminant on the full IndPenSim reference fell to 0/30), and loosening the
detector cheapest to loosen (as loose as 0.5.0 on small references: 110/150 normal
batches flagged with 5 batches, 41/150 with 10).

## Limits

* Simulated processes only; MaverickX's real batch-to-batch variation is unknown.
* The held-out normal batches are few (13 synthetic, 30 IndPenSim); pooling over draws
  increases the counts but not the variety of batches.
* The phase marker is a simple threshold on one signal. A process without a clear growth
  signal, or one where the marker itself is disturbed by the problem being detected, is not
  helped by it.
