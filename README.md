# GeoQ

Geometry-aware quantum and classical learning on EEG covariance manifolds.

GeoQ is the research code behind two manuscripts on cross-subject
motor-imagery decoding:

- **Paper 1**: why Riemannian re-centring (alignment) helps some
  cross-subject decoders and not others. The benefit is predicted by
  inter-subject displacement on the SPD manifold, not by manifold dimension
  or covariance conditioning.
- **Paper 2** ("Where Entanglement Matters in Quantum Classifiers for EEG"):
  a data re-uploading quantum classifier against matched-input classical
  baselines, with entanglement ablations, readout controls, fidelity kernels,
  standard Riemannian decoders, finite-shot and hardware-noise evaluation,
  and a 54-subject replication.

The package (`src/geoq`) implements SPD geometry from scratch, verified
against pyRiemann. The experiment drivers are in `scripts/`. Every
experiment is evaluated across subjects, and the Riemannian reference is
fitted inside each fold unless a script says otherwise.

## Installation

Python 3.10 to 3.12.

```bash
git clone https://github.com/syedMubashir171/GeoQ.git
cd GeoQ
pip install -e ".[all]"
```

The extras are `ml` (scikit-learn, pandas), `eeg` (MNE, pyRiemann, MOABB),
`quantum` (PennyLane) and `dev` (testing and linting). The base install needs
only NumPy and SciPy.

All reported results were produced on Google Colab (Python 3.13). The core
packages are pinned in `requirements.txt`, and the full Colab package list is
in `requirements-colab.txt`:

```bash
pip install -r requirements.txt && pip install -e . --no-deps
```

On Colab, the first cell of a notebook is:

```python
!git clone https://github.com/syedMubashir171/GeoQ.git /content/GeoQ 2>/dev/null || (cd /content/GeoQ && git pull)
%run /content/GeoQ/scripts/colab_setup.py
%cd /content/GeoQ
```

## Workspace

The scripts read datasets from, and write results to, one workspace folder.
On Colab this is `/content/drive/MyDrive/GeoQ_workspace` (Drive mounted).
Anywhere else, set `GEOQ_WORKSPACE` before running:

```bash
export GEOQ_WORKSPACE=$HOME/geoq_workspace          # Linux / macOS
$env:GEOQ_WORKSPACE = "D:/geoq_workspace"           # Windows PowerShell
```

```
cache/             downloaded datasets and derived covariances
results/paper1/    Paper 1 tables
results/paper2/    Paper 2 tables
results/block5/    re-uploading and kernel diagnostics used by Paper 2
```

Paper 1's YAML configs carry `runtime.output_root`; set it to your
workspace's `results` folder when running outside Colab.

Long scripts save progress after every fold and skip completed work when
rerun, so an interrupted run resumes where it stopped.

## Data

All datasets are public. MOABB downloads them on first use.

| Dataset | MOABB class | Subjects | EEG channels | Used in |
|---|---|---|---|---|
| BCI Competition IV 2a (left vs right hand) | `BNCI2014_001` | 9 | 22 | Papers 1 and 2 |
| BCI Competition IV 2b | `BNCI2014_004` | 9 | 3 | Papers 1 and 2 |
| PhysioNet EEG Motor Movement/Imagery | `PhysionetMI` | see Paper 1 | 64 | Paper 1 (cross-dataset) |
| Lee et al. (2019) | `Lee2019_MI` | 54 | 62 (and a 20-channel sensorimotor montage) | Paper 2 (replication) |

Preprocessing is the same for every dataset: 8–30 Hz band-pass, 0.5–2.5 s
after the cue, EEG channels only, OAS covariance estimates.
`scripts/provenance.py` records how each dataset was loaded, filtered and
epoched.

## Reproducing Paper 2

Run from the repository root, in the order below; later steps read files
written by earlier ones. Outputs go to `results/paper2/` unless noted.

| Manuscript content | Script | Main outputs |
|---|---|---|
| Data provenance, artifact and EOG handling | `provenance.py` | printed record |
| Fixed-architecture comparison | `hybrid.py`, then `seeds_stats.py` | `hybrid_vs_classical.csv`, `seeds_{dataset}.csv`, `paired_tests.csv`, `per_subject_{dataset}.csv` |
| Second-dataset replication and uncertainty | `replicate.py` | `replicate_{name}.csv`, `paired_comparisons.csv` |
| Entanglement ablation and parameter-matched controls | `ablations.py` | `ablations.csv` |
| Routing control (product state, all-qubit readout) | `readout_control.py` | `readout_{dataset}.csv`, `readout_tests.csv` |
| Fold-wise vs transductive reference | `inductive_reference.py core`, then `summary` | `inductive_{dataset}.csv`, `inductive_vs_transductive.csv`, `inductive_tests.csv` |
| Nested selection of depth and MLP width | `nested_selection.py`, then `summary` | `nested_{dataset}.csv`, `nested_inner_{dataset}.csv`, `nested_tests.csv` |
| Depth and optimiser | `depth_qng.py`, `depth_extend.py` | `depth_sweep.csv`, `optimiser_comparison.csv`, `optimiser_9layer.csv` |
| Gradient variance | `reuploading.py` | `results/block5/gradient_variance.csv` |
| Kernel spectra and bandwidth | `kernel_spectra.py` | `results/block5/kernel_bandwidth.csv`, `kernel_drift.csv` |
| Classical capacity check | `mlp_baseline.py` | `results/block5/mlp_vs_forest.csv` |
| Fidelity kernels, per-fold bandwidth, tuned C | `kernel_nested.py`, then `c_boundary.py` | `kernel_nested.csv`, `kernel_nested_summary.csv`, `c_boundary.csv` |
| Finite shots | `shot_noise.py` | `shot_noise.csv` |
| Gate and readout noise | `noise_robustness.py` | `noise_robustness.csv`, `noise_params/` |
| Standard Riemannian decoders (TS+LR, TS+sLDA, MDM) | `standard_baselines.py` (after `inductive_reference.py`) | `standard_baselines.csv`, `standard_baselines_tests.csv` |
| 54-subject replication (Lee2019) | `lee2019_prepare.py`, `lee2019_diagnose.py`, then `lee2019_experiment.py core motor20`, `controls motor20`, `seeds34 motor20` | `lee2019_diagnose.csv`, `lee2019_motor20_runs.csv`, `lee2019_motor20_tests.csv`; the 62-channel runs are `lee2019_runs.csv`, `lee2019_tests.csv` |
| Figures 2–5 | <!-- TODO: add the Paper 2 figure script --> | |

`lee2019_prepare.py` streams the roughly 130 GB of raw data one subject at
a time, keeps only the covariance matrices, and deletes each subject's raw
files before fetching the next. `quantum_experiment.py` and `cohort_probe.py`
are exploratory checks; no reported table comes from them.

## Reproducing Paper 1

The baseline and aligned decoders are specified as validated YAML configs in
`configs/paper1/` and run through the package runner:

```python
from geoq.runtime.config import load_config
from geoq.runtime.runner import run_experiment

run_experiment(load_config("configs/paper1/ts_lda_aligned_loso.yaml"))
```

| Manuscript content | Code | Outputs (`results/paper1/`) |
|---|---|---|
| Alignment gain per decoder and dataset | `configs/paper1/*.yaml` <!-- TODO: driver that writes A_gain_*.csv --> | `A_gain_*.csv` |
| Residual rotation after re-centring | `rotation_residual.py` (functions) <!-- TODO: driver that writes B2_rotation_*.csv --> | `B2_rotation_*.csv` |
| Covariance estimator | <!-- TODO: driver that writes C_estimator.csv --> | `C_estimator.csv` |
| Channel-count sweep | `alignment_sweep.py` (functions) <!-- TODO: driver that writes E_channel_sweep.csv --> | `E_channel_sweep.csv` |
| Cross-dataset displacement vs benefit | `cross_dataset.py`, `figure4.py` | `F_cross_*.csv`, `figure4_cross_dataset.pdf` |
| Subject-level analysis | `subject_level.py` | `G_subject_*.csv` |
| Split-sample robustness | `split_sample.py` | `H_split_*.csv` |
| Riemannian Procrustes analysis | `rpa.py` | `I_rpa_*.csv` |
| Confidence intervals | `intervals.py` | printed |
| Figures 1–3 | `make_figures.py` | `fig1_*.pdf`, `fig2_*.pdf`, `fig3_*.pdf` |
| Regenerate every number in the Results section | `verify_results.py` | printed |

## Tests

```bash
pytest -q                 # full suite
pytest -q -m regression   # parity against pyRiemann
```

CI runs the suite on Linux and Windows (Python 3.10 and 3.12), on a
NumPy+SciPy-only install, and against pyRiemann.

## Citation

See `CITATION.cff`. Each manuscript cites the tagged release and Zenodo DOI
of the code version it reports.

## License

MIT. See `LICENSE`.
