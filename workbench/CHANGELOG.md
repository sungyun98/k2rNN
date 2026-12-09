# CDI Workbench changelog

Releases of CDI Workbench (`workbench.__version__`, tags `workbench-vX.Y.Z`), following
[semantic versioning](https://semver.org): a new major version changes the outputs or the
configuration incompatibly, a new minor version adds features (e.g. a detector code), a patch
fixes bugs. Each release states whether the processing outputs change. The k2rNN models
(`k2rnn.__version__`) stay at 1.0.x, the version of the paper (tag `paper-arxiv-2026`).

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
