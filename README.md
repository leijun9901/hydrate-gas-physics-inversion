# NGH-Seis core workflow

This repository presents the network architecture, supervised and physics-constrained loss functions, fixed-frame rock-physics response, and evaluation definitions used in our manuscript on hydrate and free-gas characterization from post-stack seismic data.

The files are focused extracts from the research implementation. `physical_losses.py` calls the Wood response directly, preserving the manuscript configuration; data-loading, training orchestration and historical alternatives are omitted. `metrics.py` implements pooled counts over valid pixels: pass AI in MRayl, Vp in m/s, and remove padding before evaluation.

## Demonstration

Install Python dependencies from `requirements.txt`, then run:

```bash
python demo.py
```

The demo uses randomly initialized weights and artificial tensors. It only checks interface compatibility and finite outputs. It is not a scientific benchmark and cannot reproduce the article's numerical results.

## Availability and scope

The repository does not contain training or test datasets, trained model weights, the full dataset generator, experiment orchestration, or field seismic data. Full synthetic datasets, experimental configurations, and trained model weights are available from the corresponding author upon reasonable request, as stated in the manuscript. Third-party datasets remain subject to their providers' terms.

The physics response uses the known synthetic brine background during training; that background is not presumed available at field inference. The implementation concerns conditional fixed-frame assumptions, not a universal rock-physics law.

No results, trained parameters or example benchmark data are included. Citation and licensing details will be supplied when confirmed by the authors.
