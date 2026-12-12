# CDI Workbench

CDI Workbench is a local web application that processes single-shot coherent diffraction imaging
(CDI) data from raw detector frames to reconstructed, grouped and labelled particles. It
reconstructs every hit with k2rNN, scores each reconstruction with the data-consistency metrics
⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub> and ⟨<i>D</i>⟩<sub><i>q</i></sub>, and lets you inspect, label, refine and export the hits. It ships with detector
codes for the JUNGFRAU 4M at PAL-XFEL; other detectors need a detector code of their own
([Detector codes](#detector-codes)).

The application runs on the GPU server that holds the data. You open it in a browser on your own
computer through an SSH tunnel.

## Contents

- [Installation](#installation)
- [Launch](#launch)
- [Security](#security)
- [The tabs](#the-tabs)
- [The processing steps](#the-processing-steps)
- [Configuration](#configuration)
- [Environment variables](#environment-variables)
- [The assistant (optional VLM)](#the-assistant-optional-vlm)
- [Run logs from Google Sheets (optional)](#run-logs-from-google-sheets-optional)
- [Detector codes](#detector-codes)
- [Files](#files)

## Installation

From the repository root:

```bash
pip install -e ".[workbench]"        # required: the GUI, the steps and k2rNN
pip install -e ".[vlm]"              # optional: the assistant and the VLM embedding of step 6
pip install -e ".[sheets]"           # optional: run-log import from Google Sheets
```

You also need:

- **The k2rNN checkpoint.** Put the weights at `pretrained/k2rnn.pt` (see the main README), or set
  the configuration field *k2rNN checkpoint*.
- **An NVIDIA GPU and `nvidia-smi`.** k2rNN runs in BF16 autocast on GPUs with native BF16
  (compute capability 8.0 or higher) and in FP32 on older GPUs.
- **Optionally, a local Qwen3.5-9B checkpoint** (Hugging Face format) for the assistant
  ([The assistant](#the-assistant-optional-vlm)).
- **Optionally, vLLM.** It is a faster engine for the assistant. Install it in a separate Python
  environment, because its pinned PyTorch version may differ from this one:

  ```bash
  python -m venv ~/venvs/vllm && ~/venvs/vllm/bin/pip install vllm transformers pillow
  ```

  Then set *vLLM Python* to `~/venvs/vllm/bin/python`.

## Launch

On the GPU server, start the application from the repository root:

```bash
python -m workbench.app --state ~/workbench/state --logs ~/workbench/logs --port 8765 --host 127.0.0.1
```

| option | default | meaning |
|---|---|---|
| `--state` | `$CDI_WORKBENCH_STATE`, else `./workbench_state` | configuration, refinement trials, assistant conversation, exports |
| `--logs` | `$CDI_WORKBENCH_LOGS`, else `./workbench_logs` | the log of every step and of the vLLM server |
| `--port` | 8765 | HTTP port |
| `--host` | 127.0.0.1 | bind address; keep it local ([Security](#security)) |

On your computer, open a tunnel and then open the page:

```bash
ssh -L 8765:localhost:8765 user@gpu-server
# then open http://localhost:8765 in the browser
```

The steps run as subprocesses (`python -m workbench.steps.<step>`) with the Python that runs the
application, from the repository root. To use another Python for the steps, set
`CDI_WORKBENCH_PYTHON`. Several people can use their own instances on one server: give each
instance its own port and state directory.

## Security

- **No authentication.** Anyone who can reach the port can use the application with your account's
  rights. It can start jobs, read data and write into the configured directories.
- **Bind to 127.0.0.1** (the default) and reach it only through an SSH tunnel. Never bind it to a
  public address.
- **The file browser lists the server's directories.** The dialog that picks paths can list every
  directory your account can read on the server.
- **Writes are confined.** The application writes only inside its state and log directories and the
  configured data, cache, run-viewer-cache and CSV directories. These cover labels, names,
  comments, exports, run-log CSVs and new folders. A write directory may not lie inside a raw data
  directory. New folders can also be made inside your home directory or the directory the server
  was started from, to create the data directory itself.
- **Delete is limited.** The *Files* dialog deletes only items the steps or the GUI made, inside
  those directories. The raw data are never written.
- **No external services.** The application contacts nothing except Google Sheets, when you use
  the run-log import. The vLLM server runs offline with usage statistics disabled.

## The tabs

- **Pipeline.** The configuration, the numbered steps with progress, ETA, logs and Stop, and *Run
  the needed steps*. It also holds the *Files* dialog (sizes and deletion of the steps' outputs), a
  resource monitor and the assistant.
- **Groups.** The k-means groups of step 7, with representatives, names and the default exclusion.
  Keep or exclude groups for the later steps. Groups can be shown per case (fluence + delay), with
  the full-data groups or with the optional per-case grouping (step 7b).
- **Image viewers.** Every viewer expands to the browser window (⤢; back with *✕ close*) with a
  colour bar to drag the value range, e.g. for mask edits in Refine.
- **Hits.** One hit at a time: its reconstruction and pattern in interactive viewers, plus a strip
  of the hits of a group or selection (e.g. the labelled singles or multiples) in a chosen order
  (e.g. the recommendation's priority, or by name: prefix, run and shot in ascending order),
  filtered by prefix, run or shot if needed. Label hits *Single*, *Multiple* or *Non-hit* (keys
  S / M / H, C clears, arrows move). The recommendation for each hit comes from the + step. Step 5
  uses the labels: Single and Multiple shots are always hits, Non-hit shots always background.
  Send the shown hit to Refine (key R), or tick hits on the strip (key T) and send them together.
- **Refine.** Iterative refinement of queued hits with the `phaseretrieval` package (GPS-R, GPS-F,
  HIO, RAAR). Hits join the queue from Hits or by *Add hits* (a selection or group, a case, with or
  without trials); a filter (case, prefix, run, shot) shows part of a long queue. Trials start
  from k2rNN's output (or random phases) with an editable support and pattern mask. Every trial is kept with its fitted ⟨<i>D</i>⟩<sub><i>q</i></sub> and ⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub> until you remove it, and a trial
  can become the hit's final image. A hit can also be made at another binning: its template, its
  pattern and k2rNN's output are made again from the raw data. Export the ticked hits as HDF5,
  MATLAB, NumPy or PyTorch files, with every trial, its parameters and its metrics.
- **Delay tree.** A basic first overview of the labelled singles per fluence and delay, by shape
  class and orientation, with the optimal transport between consecutive delays and the population
  statistics. The assistant writes comments on its panels. It is not a finished analysis and may
  not show what you are looking for: scientific conclusions need an analysis tuned to the data.
- **Run viewer.** One or several runs, read from the photon cache, the viewer's own cache or the raw
  files. It shows photons and the hit fraction, sets the centre by hand or automatically, changes
  the binning and reconstructs with one click. Its labels go to `labels_viewer.csv`, which can be
  used as a reference label file. Its run table shows each run's median photons per shot (marked
  below step 5's dark level) and takes **run labels**: *White background* (X-rays without sample:
  never a hit, never in a background pool; its template stands in for a run without background
  candidates, and step 5 reports how well the nearest run's template fits it) and *Dark background* (no X-rays: left out of step 5 and everything after it). They are kept
  in `run_labels.csv` next to your labels.

## The processing steps

The steps run in order; *Run the needed steps* finds what must run, and why, after any change of
the configuration or the data. Steps 4-6 update only new or changed runs when possible.

| step | module | what it does |
|---|---|---|
| 1 | `index_cache index` | indexes the shots of every run in the run logs (`<data>/index.csv`) |
| 2a | `index_cache config` | calibrates the detector from sampled shots: module offsets, provisional gain, bad-value cut |
| 2b | `beam_centre` | finds the beam centre from the brightest shots (Friedel symmetry) |
| 3a / 3b | `index_cache cache` | builds the photon cache: crops around the beam centre, binned, one compressed HDF5 file per run (3b: chosen runs only) |
| 4 | `photon_stats` | estimates the global gain and the photons of every shot |
| 5 | `hits` | makes per-run background templates from strictly clean shots and finds the hits (every shot outside its run's background pool; see below) |
| 6 | `reconstruct` | reconstructs every hit with k2rNN, computes ⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub> and ⟨<i>D</i>⟩<sub><i>q</i></sub> (coherence fitted, the run template as known background) and the real-space and pattern embeddings |
| 7a | `grouping group` | k-means grouping of the reconstructions, with k chosen by clustering stability, and the default exclusion |
| 7b | `grouping condition` | optional: the same per case (fluence + delay) |
| + | `recommend` | ranks the unlabelled hits by p(single), from a logistic regression on the embeddings trained on your labels |
| + | `delay_tree` | builds the delay tree and shape analysis of the labelled singles |

Steps 5-6 use every selected GPU. Steps 7a, 7b and the + steps each take one GPU, in the order
started, and wait in a queue when none is free.

### Step 5: background templates and hits

A run's background template is subtracted from every pattern of the run, so a hit inside the
background pool distorts them all, while a background taken for a hit only costs a little time later
(step 7 groups such shots apart). Step 5 therefore keeps the pool strictly clean and calls every
other shot a hit. It assumes nothing about the hit rate: it works when most shots are backgrounds
and when nearly all are weak hits.

**Method** (configuration *Step 5 method*, `--method`; each choice has a tooltip):

| Method | What it does |
|---|---|
| ⟨<i>D</i>⟩<sub><i>q</i></sub> + structure tests (`dq_structure`, default) | the four tests below; a strict pool at any hit rate; the slowest |
| ⟨<i>D</i>⟩<sub><i>q</i></sub> — pool threshold (`dq_pool`) | ⟨<i>D</i>⟩<sub><i>q</i></sub> alone, threshold from the cleanest shots (never looser than the all-shot one); about as fast as version 1.0; where most shots are weak hits, some can enter the template |
| ⟨<i>D</i>⟩<sub><i>q</i></sub> — all-shot threshold (`dq_all`) | ⟨<i>D</i>⟩<sub><i>q</i></sub> alone, one threshold from all shots: the method of version 1.0 (to reproduce earlier results); fails where most shots are hits |

The method `dq_structure`:

- **Four tests**, each against the template (so a streak or ring arc present in every background
  is part of the template and passes): ⟨<i>D</i>⟩<sub><i>q</i></sub> (shell-averaged Poisson deviance), the speckle correlation
  (fine fringes and speckles), the radial-profile bump (rings and fringes of the first or higher
  order; the zeroth may lie behind the beamstop; against a running baseline of the radial profile, so
  that smooth shape changes of the background halo do not count) and the angular streak (streaks and
  narrow lobes).
  The speckle and streak tests leave out the bins next to the beamstop and the detector gaps,
  whose scatter changes from shot to shot.
- **Global thresholds (pass 1).** Each window of neighbouring runs gives its ten cleanest shots
  (the fewest photons, refined by all four tests). The ⟨<i>D</i>⟩<sub><i>q</i></sub> threshold is the lowest of three
  estimates (all shots, as version 1.0; and two sets of cleanest shots), so it is never looser than
  version 1.0; each structure threshold comes from the cleanest shots within that ⟨<i>D</i>⟩<sub><i>q</i></sub>
  threshold, as the 25th percentile of its estimates over 200 resamples of the windows, so that it does
  not hang on a few windows (it errs to the safe side; with fewer than 50 distinct windows, as when
  nearly every shot is a hit, the estimate from all windows).
- **Pool per run (pass 2).** The window around each run grows (doubling, at most `--max-span`
  minutes) until most of its ten cleanest shots pass all four tests; the pool is then every
  candidate within all four thresholds, the template rebuilt until the pool is stable, and the
  window grows further until the pool has `--min-pool` shots. Runs that share the same window are
  computed once.
- **No background candidates.** A run whose largest window holds no background candidates (e.g.
  every shot labelled Single / Multiple) takes the template of the White run nearest in time (the
  beamline background without a sample: its background is underestimated rather than
  overestimated); without White runs nothing is subtracted. Every shot of such a run is a hit.
- **Labels.** Single / Multiple shots are never in a pool, Non-hit shots always are; White and Dark
  run labels as in the Run viewer. Shots below 1 % of the 90th-percentile photons (unlabelled runs)
  are dark frames and left out.
- **Outputs** (`processing/<name>/`): `templates.h5` (per run, with its pool), `shots.csv` (per
  shot: dark, ⟨<i>D</i>⟩<sub><i>q</i></sub>, pool, hit, the structure statistics, the run label, the labels that change step 5's result) and `hits_summary.json`
  (all thresholds, window and pool statistics, runs whose windows never found clean shots, the
  White-run report).
- **Options** (`python -m workbench.steps.hits -h`): `--method`, `--seed`, `--min-pool`, `--max-span`,
  `--max-bg-photons`, `--min-template`, `--labels`, `--run-labels`; `--add` updates only the runs whose
  window changed (with the method of the last full call).

## Configuration

The configuration is stored in `<state>/project.json` and edited in the Pipeline tab. Every field
has a help text there. Only the data directory has a default location (`~/cdi_workbench`, made when the
first step runs); the other empty paths have no default location on your system, and the file and
folder browsers start in your home directory.

| field | default | meaning |
|---|---|---|
| `data_dir` | `~/cdi_workbench` | where the steps write their outputs |
| `cache_dir` | empty: `<data>/cache` | the photon cache; your labels (`labels_user.csv`) |
| `viewer_cache_dir` | empty: `<data>/viewer_cache` | the run viewer's own cache and labels |
| `raw_dir` | none | directories that contain the run directories (read only) |
| `run_log` | none | run-log CSV files (one row per run) |
| `log_col_series`, `log_col_run`, `log_col_fluence`, `log_col_delay` | `Prefix`, `Run #`, `Fluence`, `Delay` | the run-log columns: the prefix of the run's raw file names (the series of the label and export files), the run number, the pump fluence (any unit; 0 = no pump) and the delay (any unit given in the column name, e.g. `Delay (fs)`; without one, ps) |
| `sample_filter` | none (all runs) | keep only series that contain one of these texts |
| `detector_code` | `jf4m_palxfel_v3` (the latest bundled code) | a detector code file or bundled name ([Detector codes](#detector-codes)) |
| `reference_labels` | none | earlier label files (CSV: series, run, shot, label) |
| `model_path` | empty: `$CDI_WORKBENCH_MODEL`, else `pretrained/k2rnn.pt` | the k2rNN checkpoint (relative to the repository root) |
| `encoder_path` | empty: `$CDI_WORKBENCH_ENCODER`, else `vlm_path`; none: k2rNN pattern features | the Qwen3.5-9B vision encoder for step 6 (`get-encoder`) |
| `vlm_path` | empty: `$CDI_WORKBENCH_VLM`; none: assistant off | a local Qwen3.5-9B checkpoint |
| `vllm_python` | empty: `$CDI_WORKBENCH_VLLM_PYTHON`; none: transformers only | the Python of a vLLM environment |
| `gs_key`, `gs_document`, `gs_sheets`, `gs_csv_dir` | empty | Google Sheets import ([Run logs from Google Sheets](#run-logs-from-google-sheets-optional)) |
| `binning` | 2 | pixels per bin of the 512 x 512 model input |
| `saturation`, `saturation_unit` | none, `raw` | saturation mask of the photon cache |
| `cache_workers`, `workers` | 8; a quarter of the CPUs (2-32) | CPU worker processes |
| `processing` | `main` | the name of one processing of steps 5-7 and + |
| `hit_method` | `dq_structure` | step 5's method: `dq_structure`, `dq_pool` or `dq_all` (see Step 5) |
| `excess_sigma` | 0 | step 6: hits without excess photons over the template become group −2 |
| `kmin_share`, `kmax` | 0.2, 32 | step 7: the range of k |
| `pattern_weight`, `pattern_prep` | none, `z` | step 7: weight and scaling of the pattern embedding |
| `centre_file`, `grouping` | empty, `realspace` | advanced: another beam centre; the grouping shown |
| `recommend_pattern_weight` | 0.5 | the recommendations' pattern-embedding weight |
| `tree_*` | see the help texts | the delay tree's settings |
| `gpus` | every GPU of the server | the GPUs of every task; the first one for the work inside the GUI and the VLM |
| `vlm_precision`, `vlm_engine` | `auto`, `auto` | the assistant's precision and engine |

## Environment variables

| variable | meaning |
|---|---|
| `CDI_WORKBENCH_STATE`, `CDI_WORKBENCH_LOGS` | defaults of `--state` and `--logs` |
| `CDI_WORKBENCH_MODEL` | the k2rNN checkpoint when `model_path` is empty |
| `CDI_WORKBENCH_ENCODER` | the vision encoder directory when `encoder_path` is empty |
| `CDI_WORKBENCH_VLM` | the VLM weights directory when `vlm_path` is empty |
| `CDI_WORKBENCH_VLLM_PYTHON` | the vLLM Python when `vllm_python` is empty |
| `CDI_WORKBENCH_PYTHON` | the Python that runs the steps (default: the GUI's) |
| `CDI_WORKBENCH_NO_RECORDS` | if set, the GUI never writes `<data>/workbench_steps.json` (e.g. a test instance on shared data) |
| `CDI_WORKBENCH_LABELS`, `CDI_WORKBENCH_VIEWER_LABELS` | other label files (e.g. for a test instance; they must lie inside the configured directories) |
| `CDI_WORKBENCH_RUN_LABELS` | another run-label file (White / Dark runs; default `<cache>/run_labels.csv`) |
| `CDI_WORKBENCH_VLLM_TP` | `2`: run the vLLM engine on two GPUs (tensor parallel) |

The GUI passes the configuration to the steps through the `CDI_*` variables of
`workbench.lib.paths`: `CDI_DATA`, `CDI_CACHE`, `CDI_RAW`, `CDI_LOG`, `CDI_LOG_COLS`, `CDI_FILTER`,
`CDI_REFLABELS`, `CDI_DETECTOR`, `CDI_MODEL`, `CDI_ENCODER_PATH` and `CDI_VLM_PATH` (and, for a
shell, `CDI_ENCODER` / `CDI_VLM` = `auto`, `on` or `off`; `workbench.lib.vlm`). To run a step from a shell, set
the same variables and call `python -m workbench.steps.<step> --help` from the repository root.

## The assistant (optional VLM)

The assistant is a local vision-language model (Qwen3.5-9B). Its tasks:

- answer questions on the program, the data and the physics, and propose actions that run only
  when you press Apply (each shown in words, e.g. "set Binning = 3 × 3"; the exact action in its
  tooltip);
- look at a group, a hit or a delay-tree panel;
- propose group names and descriptions, saved on Apply;
- write comments on the delay tree.

Its system prompt is [`assistant_guide.md`](assistant_guide.md). The vision encoder of the same
checkpoint makes the real-space embedding of step 6.

**The vision encoder alone (the standard setup).** The real-space embeddings of step 6, on which
the grouping (step 7), the recommendations and the delay tree work, need only the vision encoder
of Qwen3.5-9B (456 M parameters, 0.85 GiB), not the full model (18 GiB). Extract it once:

```bash
python -m workbench.lib.vlm get-encoder --out models/qwen35_9b_encoder
```

This downloads from the Hugging Face Hub only the encoder's part of the checkpoint (about 0.9 GB,
with HTTP range requests; `--source DIR` extracts from a full local copy instead) and writes the
encoder, whose embeddings equal those of the full model. Then set the *vision encoder* directory in
the configuration (or `CDI_ENCODER_PATH`) before step 6. Step 6 runs the encoder in FP32, as for
the paper (`--vision-prec auto`: BF16 on GPUs with native BF16, faster, with slightly different
embeddings). The Qwen3.5 weights are under the Apache License 2.0.

- **A lighter encoder.** `get-encoder --repo Qwen/Qwen3.5-0.8B` extracts the smaller encoder of
  Qwen3.5-0.8B. Its embeddings differ: on the paper's data its grouping chose fewer groups and
  merged some multi-particle groups, so check the stability plot of step 7a and compare k with the
  next larger k.
- **No encoder.** Without a vision encoder, step 6 stores k2rNN's pattern features of each hit
  instead. They describe the diffraction pattern rather than the reconstruction, so the groups
  differ from those of the paper (a last resort).
- **Reproducibility.** The k chosen in step 7a can change with small numerical differences, e.g.
  embeddings or k-means computed on the CPU instead of a GPU (on the paper's data the CPU chose
  10 groups instead of 9, with the same split otherwise). Compare the neighbouring k in the
  stability plot when the choice is close.

- **Off (the default).** With no VLM weights directory set, the assistant tile says why the
  assistant is unavailable. *Load*, the chat, *Name groups* and *Write comment* are disabled, and
  everything else works.
- **On.** Download Qwen3.5-9B (Hugging Face format), install the `[vlm]` extra and set *VLM weights
  directory*. Press *Load* in the assistant tile.
- **Engines.**
  - *transformers* runs in the GUI's process: BF16 on GPUs with native BF16, otherwise FP32
    (spread over the selected GPUs) or FP16.
  - *vllm* is faster and runs as a separate server process ([vlm_server.py](vlm_server.py)) with
    the Python set as *vLLM Python*, in BF16 on one GPU, or two GPUs when one lacks the memory.
  - *auto* picks vllm when *vLLM Python* is set and the GPU has native BF16, else transformers.
- **Unloading.** The VLM is never unloaded without asking. A GPU step that would share its GPU asks
  whether to run alongside it or to unload it first.

## Run logs from Google Sheets (optional)

The run-log import reads a Google spreadsheet with your own Google service account, read only, and
writes one CSV per sheet (tab), which is added to the run logs.

1. In the Google Cloud console, create a project and enable the *Google Sheets API* and the *Google
   Drive API*.
2. Create a service account and a JSON key for it, and download the key file. Keep it private and
   outside the repository; never commit it.
3. Share the spreadsheet with the service account's e-mail address (`client_email` in the key
   file), with viewer rights.
4. Install the `[sheets]` extra. In the *Browse…* dialog of *Run logs (CSV)*, tab *Google Sheet*,
   set the key file, then choose the document and the sheets.

The sheets need the four run-log columns named in the configuration (`log_col_*`; default `Prefix`,
`Run #`, `Fluence` and `Delay`), and the CSV is written with the same names. The CSV adds
`Cached` (the run's photon cache exists) and `Log`, which collects what to check before a run is
used: changed values, missing or unreadable raw files, duplicates, and runs no longer in the sheet.
Nothing is ever written to Google.

## Detector codes

A detector code is a Python file that describes the detector geometry and the raw-file layout.
Choose a bundled one or any file as *Detector code*. Bundled codes for the JUNGFRAU 4M at PAL-XFEL
(`workbench/detectors/`):

| file | period | raw files | frame |
|---|---|---|---|
| `jf4m_palxfel_v1.py` | 2020A-2023B | one stacked file per position | pinwheel, 2129 x 2129 |
| `jf4m_palxfel_v2.py` | 2024A-2024B | one file per chip | pinwheel, 2129 x 2129 |
| `jf4m_palxfel_v3.py` | 2025A-2026B | one file per chip | two columns, 2204 x 2120 |

Steps 1-3, the run viewer and Refine use only the names below to read raw data. Everything after
the photon cache is detector independent.

| name | content |
|---|---|
| `CHIPS` | the chips (files) opened per shot, in module order; `(0,)` for one file holding all modules |
| `DAQ_FLAG` | the raw value of pixels without data (the steps also mask pixels by setting them to it) |
| `CROP` | the default 1024 x 1024 crop `(r0, c0, 1024)` around the beam in the assembled frame |
| `module_valid(shape)` | the valid pixels of one module (borders, double pixels masked); `bool` |
| `assemble(modules)` | the 8 raw modules of one shot `(8, rows, cols)` -> the assembled frame (float32, NaN where invalid or `DAQ_FLAG`) |
| `crop_for_centre(row, col, w, binning)` | the crop that puts the beam centre at the centre of the binned 512 x 512 input |
| `crop_module_map(binning, crop)` | the module index of every bin of a binned crop (-1 on gaps) |
| `run_dir(raw, series, run)` | a run's directory under the raw data directories (or None) |
| `positions(d)` | a run's files (positions) in acquisition order |
| `chip_file(d, chip, pos)` | the file of one chip at one position |
| `shot_keys(h5)` | the shots (dataset keys) of an open file, in acquisition order |
| `pulse_id(key)` | the pulse id in a shot key (unique, increasing) |
| `read_shot(files, key)` | the raw modules of one shot `(8, rows, cols)` float32 from the open files |

The steps hold 8 modules per shot (one offset and one histogram per module in steps 2a and 3a).

### Adding a detector or facility

1. **Copy the template.** `workbench/detectors/template.py` is a commented skeleton: every name
   with its inputs, outputs, shapes, dtypes and conventions (module order, raw orientation, frame
   coordinates, the no-data flag, how runs and shots are found), with examples. Copy it under a
   new name, e.g. `my_detector.py` (the template itself is not offered as a detector code, and
   the checker fails on it until it is filled in). The bundled codes are complete examples.
2. **Fill it in.** Every `FILL IN`: the constants (now `None`) and the functions (now raising
   `NotImplementedError`). `crop_for_centre` and `crop_module_map` are generic and usually stay as
   they are. For `CROP`, start from `crop_for_centre(row, col)` of the nominal beam position.
3. **Check it.** From the repository root (CPU only; the raw data are only read):

   ```bash
   python -B -m workbench.detectors.check my_detector.py                 # interface and geometry
   python -B -m workbench.detectors.check my_detector.py \
       --raw-dir /path/to/raw --series NAME --run 12 --shots 8 --out check  # + one real run
   ```

   `CODE` is a file or a bundled name. The checker prints one PASS / FAIL / WARN line per check
   (WARN: worth a look, not an error) and exits with 0 only if nothing failed; `--json FILE` also
   writes the report, and `workbench.detectors.check.CheckDetector(...)` returns it as a dict. In
   the GUI, press *Check* next to *Detector code* (Pipeline, Data): it checks the code in the
   field (also before saving) on the CPU, with the first run of the run logs under the raw-data
   directories (another run can be entered), and shows the report and both images.
4. **Look at the images** in `--out` (default `./detector_check`): `layout.png`, the module index
   map with the module numbers, the raw pixel (0, 0) of each module (dot) and its raw column
   direction (arrow), and `CROP` (dashed); `mean_frame.png`, the mean of the shots read on a log
   scale with the module boundaries, the beam centre (+) and the `CROP` centre (x).
5. **Run the steps.** Choose the file as *Detector code* (`CDI_DETECTOR`) and run steps 1-3.

What the checks mean, and typical failures:

| layer | check | a failure usually means |
|---|---|---|
| interface | every name present; the functions accept the steps' calls (`inspect.signature`); `CHIPS`, `DAQ_FLAG`, `CROP` well formed | a name missing or misspelt, a parameter missing (e.g. `crop_for_centre` without `w` / `binning` keywords), `CROP` not `(r0, c0, 1024)`, a template stub not filled in |
| geometry | `assemble` of 8 synthetic modules: the frame's shape, float32 | the module stack has another shape than `module_valid()`, or another count than 8 |
| geometry | pixel mapping: a unique id per module pixel lands in exactly one frame pixel, values unchanged, invalid pixels NaN | two modules at one position (overlap), a module (partly) outside the frame, interpolation or scaling in `assemble`, `module_valid` not applied |
| geometry | no-data flag: pixels equal to `DAQ_FLAG` (or NaN) become NaN | `assemble` does not mask `DAQ_FLAG` |
| geometry | `CROP` inside the frame; `crop_for_centre` puts a centre on bin 256 of the binned crop (binnings 1-4); `crop_module_map` agrees with `assemble` | a hand-made `CROP` off the frame, an off-by-one crop, a module map with another module order |
| real run | `run_dir` finds the run; every `chip_file` of every position exists; `shot_keys` lists shots; pulse ids unique and increasing | the directory pattern or series name, the chip numbering, shots not in acquisition order |
| real run | `read_shot` of `--shots` shots spread over the run: shape, float32, value range, share of `DAQ_FLAG` and non-finite pixels | a wrong dataset path, a wrong module count or orientation in the file, a wrong `DAQ_FLAG` value (WARN when most pixels carry it) |
| real run | the beam centre as in step 2b (Friedel symmetry of the brightest shots around the `CROP` centre; WARN when it lies far from it) and the Friedel correlation of the mean frame about it, overall and per module (WARN below 0.8, or for a module far below the others) | a module misplaced, flipped or rotated (its own score drops, e.g. from 0.97 to about 0), or `CROP` far from the beam; weak or few shots lower all scores alike (read more with `--shots`) |

The checker does not prove the module orientation: a geometry that is self-consistent but
mirrored as a whole passes. Compare `layout.png` with the detector's documentation and
`mean_frame.png` with a known pattern (e.g. a sample of known shape).

## Files

```
<data>/index.csv, calibration.json, beam_centre.json          steps 1-2
<cache>/<series>_<run:05d>.h5, labels_user.csv                 step 3; your labels
<cache>/run_labels.csv                                          your White / Dark run labels (step 5)
<data>/photon_stats/                                            step 4
<data>/processing/<name>/                                       steps 5-7, +
    templates.h5, shots.csv, hits_summary.json                  5
    recon.npy, view.npy, quality.csv, emb_*.npy, recon_summary.json   6
    grouping/<grouping>/ (groups.csv, summary.json, names.json, cases_*)   7a / 7b, names
    recommend/, delay_tree/ (tree.json, comments.json)          +
<data>/workbench_steps.json                                     the GUI's record of the finished steps
<state>/project.json, assistant.json, tree_reps.json            configuration, conversation, chosen tree images
<state>/labels_step5.csv                                        the labels step 5 was given
<state>/refine/<processing>/<hit>/                              refinement trials
<state>/exports/                                                exported hits
<logs>/<step>_<time>.log, vlm_server_<time>.log                 job logs
```

Label files are CSV files with the columns `series, run, shot, label, time, source`, where label
is `Single`, `Multiple` or `Non-hit` (a background for step 5). Older files that use `Non-single` are read as
`Multiple`, `Background` as `Non-hit`.
