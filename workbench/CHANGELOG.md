# CDI Workbench changelog

Releases of CDI Workbench (`workbench.__version__`, tags `workbench-vX.Y.Z`), following
[semantic versioning](https://semver.org): a new major version changes the outputs or the
configuration incompatibly, a new minor version adds features (e.g. a detector code), a patch
fixes bugs. Each release states whether the processing outputs change. The k2rNN models
(`k2rnn.__version__`) stay at 1.0.x, the version of the paper (tag `paper-arxiv-2026`).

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
