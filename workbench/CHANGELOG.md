# CDI Workbench changelog

Releases of CDI Workbench (`workbench.__version__`, tags `workbench-vX.Y.Z`), following
[semantic versioning](https://semver.org): a new major version changes the outputs or the
configuration incompatibly, a new minor version adds features (e.g. a detector code), a patch
fixes bugs. Each release states whether the processing outputs change. The k2rNN models
(`k2rnn.__version__`) stay at 1.0.x, the version of the paper (tag `paper-arxiv-2026`).

## 1.3.0 (2026-12-12)

The GUI only: the processing outputs and the configuration values do not change.

- Every image viewer expands to the browser window (⤢ at the image's top right; back with *✕ close*): the same view, so Refine's mask and support
  edits, the tools and undo work there too, with a colour bar of value ticks and the data's histogram
  (drag the handles for min / max or the band to shift the range; double-click: auto).
- While a polygon is drawn (mask and support editing), Backspace removes its last vertex (again and
  again: back to none); Esc no longer cancels it, as Esc also ends a browser's full screen.

- Every list sorts names in one order: Hits' order *name*, the filter lists and *Send the ticked to
  Refine* now agree (numbers as numbers; a name before its longer versions: Au < Au2 < Au10 <
  Au_1; the filter lists used the browser's collation, which put Au_1 before Au2).
- Clearer drop-down choices, the same stored values: *Add hits…* trials *all* / *with trials* /
  *without trials*; Hits' orders *lowest fitted ⟨RF⟩q first*, *name (prefix, run, shot)*,
  *processing order* (was "as stored"), with tooltips on the priority orders; groups as
  "group 3: name (120 hits, excluded)"; case counts as "(120 hits)"; Groups' *full-data groups
  (step 7a)* / *per-case groups (step 7b, optional)*; the queue filter's *all prefixes* / *all
  runs* / *all shots*; binnings as "2 × 2" (configuration and Run viewer); saturation unit, embedding
  scaling, VLM precision and engine with short descriptions; Refine's *k2rNN (with your mask)* and
  *support cut (zero outside, no iterations)* (one name everywhere); the export's *one file per hit* / *one file for all
  hits*.
- Every text of the GUI reviewed for clarity, consistency and accuracy, visible texts kept as short
  as before (details in tooltips). Corrected: tooltips that described the step-5 pool as a
  "white-background" pool (it is the run's background pool; *White* is only the run label), the
  delay-tree clicks, the uses of reference labels, the assistant's GPU dialog, the RAAR "beta
  evolves" option (a smooth early rise, not steps), when the fitted internal error is computed, the
  "no GPU has room" advice, the speckle test of step 5 (fringes and speckles), the delay unit (any
  unit in the column name), the empty-field placeholder, and the confirmation of an optional step's
  first run. Clearer: refused actions without "ValueError:", settings named by their labels in
  messages, the reason "the kept / excluded groups changed" (was "keep"), the run counts of an
  update, group −2 called "no excess photons" (Non-hit is the label only), "prefix" for the run
  file-name prefix in the GUI (*Log column: prefix (series)*, *Prefixes to include*; the data files
  keep the column `series`), buttons starting with a capital, and the Delay tree presented as a basic
  overview, not a finished analysis. Refine's binning note says when a run has no background
  template (was "pool of 0 shots"); the trial messages say "seed" as the panel does.
- The assistant's proposed actions read in words next to Apply (e.g. "set Largest group share
  (k_min) = 0.15", "label 2 hits Multiple (…)", "run step 5 (Background templates and hits)"),
  the exact action in the tooltip; was the raw JSON of the action.

## 1.2.0 (2026-12-11)

The GUI only: the processing outputs do not change. With k2rnn 1.0.2 (an engine loaded
with `EngineModel(..., graph=False)` and never called no longer crashes the interpreter at its exit).

- Hits: a filter line under the selection (prefix, run, shot; each list offers what the listed hits
  contain, in ascending order with numbers compared as numbers); the order *name* (prefix, run,
  shot ascending); the selection *labelled multiples* (yours + reference) next to the labelled
  singles; tick boxes on the thumbnails (key T, "all shown" / "none") and *Send the ticked to
  Refine*.
- Refine: *Add hits…* replaces "+ all labelled singles" and "+ all with trials": a dialog adds the
  hits of a selection or group and a case, with or without refinement trials, in ascending order
  (the two former choices are its quick choices); a queue filter (case, prefix, run, shot); the
  New trial card shows the hit on display with its fluence, delay, group and label.

## 1.1.0 (2026-12-09)

Step 5 changes its outputs (the default method is new; version 1.0 stays available).

- Step 5 keeps the background template pool strictly clean and works at any hit rate: four tests
  against the template (⟨D⟩q, speckle correlation, radial-profile bump against a running baseline,
  angular streak; the speckle and streak tests away from the beamstop and gap edges), global
  thresholds from the cleanest shots of every window (the ⟨D⟩q threshold never looser than
  version 1.0; the structure thresholds as the 25th percentile over 200 resamples of the windows,
  stable and on the safe side), windows that grow until they hold clean backgrounds, and every
  shot outside the pool a hit. `shots.csv` gains the columns `speckle`, `bump`, `streak`,
  `run_label` and `label` (the labels that change step 5's result); `hits_summary.json` the thresholds and window
  statistics.
- Step 5 method (configuration *Step 5 method*, `--method`): ⟨D⟩q + structure tests (default),
  ⟨D⟩q with a pool threshold (about as fast as version 1.0), or ⟨D⟩q with the all-shot threshold
  (version 1.0's method: the same result as version 1.0 without labels). Existing processings show
  step 5 as outdated until the all-shot method is chosen for them (or labels added since then
  count). This is a minor version: the new default changes the hits, but version 1.0's method
  stays available and the outputs keep their format (new columns only).
- Labels for step 5: *Non-hit* (key H) in Hits and the Run viewer next to Single and Multiple;
  Single / Multiple shots are always hits, Non-hit shots always background. Changing them marks
  step 5 as outdated.
- Run labels in the Run viewer's run table: *White background* (never a hit, never in a template;
  reported against the nearest template) and *Dark background* (left out), with each run's median
  photons per shot. Kept in `run_labels.csv`; `--run-labels`.
- Runs with no background candidates take the template of the nearest White run (else nothing is
  subtracted); every shot of such a run is a hit.
- Step 5 is faster: a window shared by several runs is computed once, windows are put together on
  the GPU, the radial and angular sums are matrix products, and the structure statistics are
  computed only for shots within the ⟨D⟩q threshold while the pool is refined (the others are
  filled in at the end, with the same values).
- The GUI server refuses requests that do not come from its own page on this computer (another
  web page in the same browser, DNS rebinding): the Host and the Origin must be localhost.
- Label values are checked (1, 0, -1); the Hits tab shows Non-hit labels correctly.
- The assistant's guidance prompt describes step 5's methods, the labels and the run labels, with
  common questions; it is shorter (about 14 % fewer words).
- With k2rNN 1.0.1 (`k2rnn.__version__`; the released models and their GPU outputs unchanged): on
  the CPU the models give their trained outputs (cuFFT's inverse rFFT edge columns, as the
  engines), a NaN at an unmeasured pixel is ignored, PhaseRetrieval is pinned to the tested
  commit, and training gains `--photons` and seeds the parameter initialization.

## 1.0.0

First public release, with the k2rNN paper.

- The seven processing steps from the raw detector frames to grouped reconstructions (k2rNN
  1.0.0), hit ranking, shape and delay-tree analyses, labelling (single / multiple), iterative
  refinement, export, the run viewer, the run-log import from Google Sheets and the optional
  assistant (local Qwen3.5-9B).
- Detector codes for the JUNGFRAU 4M at PAL-XFEL: `jf4m_palxfel_v1` (2020A–2023B),
  `jf4m_palxfel_v2` (2024A–2024B), `jf4m_palxfel_v3` (2025A–2026B, the default).
- The real-space embeddings of step 6 from the Qwen3.5-9B vision encoder alone (0.85 GiB;
  `python -m workbench.lib.vlm get-encoder`), independent of the optional full VLM (assistant,
  group names); without an encoder, k2rNN's pattern features.
- Detector-code checker (`python -m workbench.detectors.check`, and *Check* in the GUI) and a
  template for new detectors (8 modules per shot).
- Run-log columns named in the configuration (default `Prefix`, `Run #`, `Fluence`, `Delay`).
- The GUI header, the exports and `recon_summary.json` record the versions of CDI Workbench and
  k2rnn.

Known limitation: the steps assume 8 detector modules per shot.
