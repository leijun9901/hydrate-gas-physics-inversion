# Hydrate–Gas Physics-Constrained Inversion: Core Workflow

This repository presents the network architecture, supervised and physics-constrained loss functions, fixed-frame rock-physics response, and evaluation definitions used in our manuscript on hydrate and free-gas characterization from post-stack seismic data.

The files are focused extracts from the research implementation. `physical_losses.py` calls the Wood response directly, preserving the manuscript configuration; data-loading, training orchestration and historical alternatives are omitted. `metrics.py` implements pooled counts over valid pixels: pass AI in MRayl, Vp in m/s, and remove padding before evaluation.

## Demonstration

The example was tested locally with Python 3.12.4, NumPy 2.0.1, PyTorch 2.5.1, and scikit-image 0.25.2. `requirements.txt` pins these direct dependencies; it is not a fully locked environment. Install a PyTorch build appropriate to your platform. Colab may need a compatible Python runtime. Then run:

```bash
python demo.py
python verify_metrics.py
python verify_aggregation.py
```

For an executable browser-based walkthrough, open `workflow_demo.ipynb` in Google Colab using the badge below. The metric check uses a small hand-constructed example with known expected results.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leijun9901/hydrate-gas-physics-inversion/blob/main/workflow_demo.ipynb)

The demo uses randomly initialized weights and artificial tensors. It only checks interface compatibility and finite outputs. It is not a scientific benchmark and cannot reproduce the article's numerical results.

## Matched fine-tuning objective

`pcft_objective.py` shows the manuscript's six-epoch continuation objective: supervised loss plus weighted rock-physics and sign losses. For full PCFT the rock-physics weights are 0.01, 0.02, 0.03, 0.04, 0.05, 0.05; the sign weight is 0.05 in each epoch. The four branches `SC`, `SC + RP`, `SC + Sign`, and `Full PCFT` set disabled terms to zero while retaining the enabled-term schedules. The trained study selected checkpoints using supervised validation loss. The function demonstrates the objective, not the optimizer, checkpoint selection, data-loading or an entire training run.

`batch` needs a valid-pixel `mask` excluding padding; normalized elastic targets and reference saturation fields for supervised loss; and the known synthetic background `vp0`, `ai0`, `rho0`, `vs0`, `phi`, and `kdry` for enabled physics terms. Elastic network outputs are normalized using the constants in `model.py`. `ai0` is in Rayl for the loss functions; `kdry` is in Pa. This synthetic background is not the regional low-frequency prior and is not assumed known for field inference.

## Metric aggregation

`metrics.counts_for` accumulates counts and absolute-error sums for one section after excluding padding. In the main benchmark tables, add these records across all test sections and call `finalize` once: Dice is computed from pooled TP, FP and FN, elastic and positive-region errors from pooled sums and counts. SSIM is computed per section with a 7×7 window and fixed data ranges (750 m/s for Vp and 2.4 MRayl for AI), then averaged across sections. For the morphology comparison, first calculate Dice for each of the 15 sections in a morphology, then average those sectionwise scores per training run. These two Dice aggregates are generally different. Scores for an empty denominator are `None` in `finalize`; the morphology set in the study has reference-positive sections. `verify_aggregation.py` illustrates the difference with artificial masks.

All evaluation arrays passed to `counts_for` use Vp in m/s and AI in MRayl, unlike `ai0` in the loss input. The reported standard deviation is across three independently trained runs, not across sections. The code here does not load the test set or generate the tables.

## Availability and scope

The repository does not contain training or test datasets, trained model weights, the full dataset generator, experiment orchestration, or field seismic data. The full implementation, synthetic datasets, experimental configurations, and trained model weights are available from the corresponding author upon reasonable request, as stated in the manuscript. Third-party datasets remain subject to their providers' terms.

The physics response uses the known synthetic brine background during training; that background is not presumed available at field inference. The implementation concerns conditional fixed-frame assumptions, not a universal rock-physics law.

No results, trained parameters or example benchmark data are included. Citation and licensing details will be supplied when confirmed by the authors.
