# Physics-prior two-stage acoustic computed tomography for sparse-path temperature-field reconstruction

 This package contains the synthetic data generator, Siddon projection and reconstruction code, trained
models, normalization settings, and evaluation commands. Materials are provided
by arrangement with the corresponding author. Access and redistribution should
be agreed with the authors; the package does not carry an open-source license.

Factory-layout synthetic data and
their model settings are described in `FACTORY.md`.

### The full files are at [BaiduDisk](https://pan.baidu.com/s/1v6e1VEavu9FIoZnYSMwWZQ?pwd=ptsa)

## Citation

If you use these materials, models, or results in your work, please cite the
article:

```bibtex
@article{feng2027physics,
  author  = {Feng, Zhigang and Wang, Xin},
  title   = {Physics-prior two-stage acoustic computed tomography for sparse-path temperature-field reconstruction},
  journal = {Measurement},
  volume  = {299},
  pages   = {124287},
  year    = {2027},
  doi     = {10.1016/j.measurement.2026.124287}
}
```

Or in plain text:

> Zhigang. Feng, Xin. Wang, Physics-prior two-stage acoustic computed tomography for
> sparse-path temperature-field reconstruction, Measurement 299 (2027) 124287.
> https://doi.org/10.1016/j.measurement.2026.124287

## Paper overview

The paper addresses acoustic computed tomography (acoustic CT) temperature-field
reconstruction from sparse acoustic time-of-flight (TOF) measurements. In a
16-transducer benchmark, 120 pairwise paths in a 20 m × 20 m monitoring region
constrain a 32 × 32 = 1024-pixel field, so the 120 × 1024 projection matrix has
numerical rank 96 and a right-null-space dimension of 928. Instead of mapping
the TOF vector directly to a full temperature image, the proposed framework
splits the problem into two stages:

- **Stage 1, physics-prior initialization:** a Siddon ray-tracing projection
  matrix is built from the sensor and path geometry; a Tikhonov-regularized
  inversion on a 16 × 16 coarse grid produces a stable low-frequency temperature
  topology, which is upsampled to 32 × 32 as the physics-derived prior
  `T_stage1`.
- **Stage 2, attention-guided residual refinement:** a lightweight AttentionUNet
  (669,718 trainable parameters; three-level encoder-decoder with a 4 × 4
  bottleneck, CBAM recalibration and attention-gated skip connections) predicts
  the normalized residual field `ΔT` instead of the full temperature map. The
  final estimate is `T_pred = T_stage1 + ΔT`.

![Physics-prior two-stage residual reconstruction architecture](docs/figures/fig2_two_stage_architecture.jpg)

*Fig. 2 of the paper: physics-prior two-stage residual reconstruction
architecture. Stage 1 solves a Tikhonov-regularized coarse-grid inverse problem
from TOF data and upsamples the result to the 32 × 32 prior `T_stage1`; Stage 2
uses AttentionUNet to estimate the residual field `ΔT`, and the final
reconstruction is `T_pred = T_stage1 + ΔT`.*

Key results reported in the paper (synthetic benchmark; 1200 independently
generated test fields: 400 single-peak, 400 dual-peak, and 400 triple-peak):

- The two-stage method reaches an average normalized RMSE of **0.5497% ± 0.0007%**
  (mean ± population standard deviation over three training seeds), a 71.30%
  relative reduction from the Stage 1 value of 1.9153%.
- Direct end-to-end baselines with 0.60M–4.56M parameters remain above 3% average
  RMSE (3.13%–4.25%), whereas the 0.67M-parameter two-stage model reaches 0.55%.
  Against a TV-regularized reconstruction baseline (1.6803%), the two-stage
  method lowers RMSE by 67.3%.
- Ablations support the roles of the Tikhonov initialization (vs. RBF), residual
  learning (vs. direct field prediction), and attention-guided refinement;
  additional tests examine TOF noise, reduced path coverage, and coarse-grid
  resolution.
- In the factory-layout study (8 sensors, 24 paths, approximately 14.6 m × 14.6 m
  domain), factory-geometry synthetic fields with known ground truth give a
  full-field RMSE of 21.81 °C for Stage 1 and 9.95 ± 0.08 °C after residual
  refinement (54.35% ± 0.39% reduction). Real factory acoustic-path records are
  used for path-level all-path replay and high-running hidden-path prediction
  (e.g., hidden-path MAE from 122.34 °C to 114.88 °C over six four-path masks);
  these records provide path-average temperatures, not measured 2-D full-field
  ground truth.

![Representative reconstruction and error maps](docs/figures/fig5_reconstruction_error_maps.jpg)

*Fig. 5 of the paper: representative reconstruction and error maps for
single-peak, dual-peak, and triple-peak fields. The two-stage output sharpens
peak amplitudes and local edges while preserving the global heat-source
locations.*

![End-to-end comparison on the synthetic test set](docs/figures/fig8_end_to_end_comparison.jpg)

*Fig. 8 of the paper: average RMSE of end-to-end baselines versus the two-stage
method on the synthetic test set (bars: three-seed mean; error bars: population
standard deviation; dots: individual seeds).*

![Factory-geometry synthetic reconstruction and true error maps](docs/figures/fig14_factory_synthetic_results.jpg)

*Fig. 14 of the paper: factory-geometry synthetic reconstruction and true error
maps for the three phantom families. The first three columns show ground truth,
the Stage 1 estimate, and the Stage 2 estimate; the last two columns show
absolute error against ground truth.*

## Contents

| Material | Location |
|---|---|
| Command-line interface | `run.py` |
| Generation, reconstruction, inference, and metrics | `repro/` |
| Physics and network definitions | `vendor/` |
| Model and evaluation settings | `configs/` |
| Synthetic data, weights, and reference solutions | `assets/` |
| Tests | `tests/` |
| Numerical validation record | `VALIDATION.json` |
| File origins and checksums | `SOURCE_MAP.json`, `MANIFEST_SHA256.csv` |

The main benchmark contains 4,800 training fields, 1,200 validation fields, and
1,200 independently generated test fields, with weights for three training seeds.
Comparison materials include five direct networks, a dual-input reference,
17 ablation configurations, three RBF-based models, and TV reference solutions.
Separate high-temperature and full-range factory-layout synthetic datasets and
models are also included.

Industrial measurements, measured-path derivative tables, interface images,
manuscript files, and reviewer correspondence are excluded. This release supports
synthetic-data generation and evaluation with trained models. It does not include
a complete workflow for retraining every configuration or reproducing all
manuscript figures, real-record displays, timing tests, and spectral analyses.

## Environment

The numerical checks used Python 3.9.2 and the versions in `requirements.txt`.
Install them in a compatible Python environment:

```text
python -m pip install -r requirements.txt
```

The default device is CPU. GPU evaluation requires a compatible PyTorch/CUDA
installation and the option `--device cuda`.

## Quick start

Open a terminal in this package directory and run:

```text
python run.py verify
python run.py normalization --output outputs/normalization_check
python run.py generate --count-per-family 3 --output outputs/generator_check
python run.py evaluate --suite main --output outputs/main_test
```

Each output path must be a new subdirectory of `outputs/`. Existing directories
are not overwritten; choose a different name when repeating a command.

The full main evaluation uses 1,200 test fields and all three model seeds. The
reference mean normalized RMSE is 1.9153% for Stage 1 and 0.5497% for the two-stage
method. The population standard deviation across the three two-stage seed means
is approximately 0.0007 percentage points. Families receive equal weight; these
statistics are not computed from an ensemble of averaged temperature fields.

To regenerate all test fields, including the fixed noise stream:

```text
python run.py generate --count-per-family 400 --output outputs/generated_test
```

The command also exports coarse/fine projection matrices, sensor coordinates,
and ordered ray pairs in `geometry.npz`. Packaged data and weights remain unchanged.

## Prediction with new inputs

Supply an NPZ file containing either `T_stage1` of shape `(N,32,32)` or `tof` of
shape `(N,120)`, in seconds. If both arrays are present, `T_stage1` is used.
The TOF input must correspond to the supplied main-benchmark sensor layout and
path order. `T_true` is not required or read during prediction.

```text
python run.py predict --input my_measurements.npz --seed 42 --output outputs/prediction
```

Input normalization and residual rescaling use fixed, saved constants. Those
constants equal the global extrema of the training data. The historical data
preparation also scanned the validation fields; excluding them gives the same
values. The `normalization` command checks this provenance without using test
truth. Evaluation reads ground truth separately to calculate errors.

## Other evaluations

```text
python run.py evaluate --suite baselines --output outputs/baselines
python run.py evaluate --suite ablations --output outputs/ablations
python run.py evaluate --suite factory --output outputs/factory
python run.py evaluate --suite all --device cuda --output outputs/all_evaluations
```

`--limit-per-family 3` selects a small execution check. Omit this option for the
full reported evaluations. Direct networks, the dual-input reference, and Stage 2
ablation models are inferred from their weights. Alternative-grid and RBF Stage 1
fields are supplied as deterministic reference inputs; their reconstruction
functions are in `repro/physics.py`.

The baseline suite calculates TV metrics from the 1,200 supplied converged
solutions. To run the TV optimizer for an individual test field:

```text
python run.py tv-solve --family single_peak --index 0 --output outputs/tv_example
```

The optimizer uses the supplied regularization and stopping settings. A full
optimization of all 1,200 TV cases is separate from the default evaluation.
The dual-input comparator is the study-specific reference described in the
manuscript. Its tensor-only weights reproduce the original saved model states;
model settings are stored separately in JSON.

## Metrics and numerical precision

- Main normalized RMSE divides pooled pixelwise RMSE by each family's mean true
  temperature in degrees Celsius; the reported mean gives each family equal weight.
- MAE and MaxAE are in degrees Celsius; ARE and L2-RER are percentages.
- Main-benchmark and controlled-comparison PSNR uses the fixed reference range,
  approximately 1251.371 degrees Celsius. Historical reference JSON may contain
  older PSNR values; the evaluation commands calculate the revised metric.
- Factory-layout synthetic evaluation retains its original metric definitions,
  including maximum-true-temperature PSNR. Its principal comparison is RMSE in
  degrees Celsius. See `FACTORY.md` for aggregation details.
- Synthetic full-field results use Stage 1 and raw residual Stage 2, without DC
  or display priors. Factory synthetic validation is distinct from real-record
  replay and is not an independent test set.

Small differences can arise across devices and numerical libraries. Under the
original TF32 settings, changing GPU inference batches from 64 fields to three
fields produced a largest observed pixelwise difference of about 0.056 degrees C.
The prediction check with and without ground truth used identical inputs and
batch shapes. Full numerical check results and their scope are in `VALIDATION.json`.

## File integrity and access

`python run.py verify` checks the distributed files against
`MANIFEST_SHA256.csv`. The ZIP is accompanied by a separate SHA-256 checksum.
`SOURCE_MAP.json` records relative file origins and any packaging adaptations;
data and model tensors retain their original numerical values.

Requests for these materials or for separately authorized industrial data should
be directed to the corresponding author identified in the manuscript.
