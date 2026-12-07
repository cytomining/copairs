# copairs

copairs finds pairs of profiles using metadata and measures how well profiles
retrieve related profiles using average precision (AP) and mean average
precision (mAP).

## Installation

copairs requires Python 3.11 or newer.

```bash
pip install copairs
```

## Guides

- [mAP null distributions](map-nulls.md) for choosing a null model and working
  with pair metadata, multilabel profiles, and resource limits.
- [AP null sampling](ap-null-sampling.md) for seeded results and optional
  acceleration.
- [AP performance](ap-performance.md) for accelerating AP computation.
- [GPU acceleration](cuda.md) for CUDA installation and usage.
- [Migrating to 0.7.0](migration-0.7.0.md) for seeded result and API changes.
- [Examples](examples/README.md) for finding pairs and running AP and mAP
  analyses.

## Citation
If you find this work useful for your research, please cite our [paper](https://doi.org/10.1038/s41467-025-60306-2):

Kalinin, A.A., Arevalo, J., Serrano, E., Vulliard, L., Tsang, H., Bornholdt, M., Muñoz, A.F., Sivagurunathan, S., Rajwa, B., Carpenter, A.E., Way, G.P. and Singh, S., 2025. A versatile information retrieval framework for evaluating profile strength and similarity. _Nature Communications_ 16, 5181. doi:10.1038/s41467-025-60306-2

BibTeX:
```
@article{kalinin2025versatile,
  author       = {Kalinin, Alexandr A. and Arevalo, John and Serrano, Erik and Vulliard, Loan and Tsang, Hillary and Bornholdt, Michael and Muñoz, Alán F. and Sivagurunathan, Suganya and Rajwa, Bartek and Carpenter, Anne E. and Way, Gregory P. and Singh, Shantanu},
  title        = {A versatile information retrieval framework for evaluating profile strength and similarity},
  journal      = {Nature Communications},
  year         = {2025},
  volume       = {16},
  number       = {1},
  pages        = {5181},
  doi          = {10.1038/s41467-025-60306-2},
  url          = {https://doi.org/10.1038/s41467-025-60306-2},
  issn         = {2041-1723}
}
```
