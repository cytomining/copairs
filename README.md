# copairs

copairs is a Python package for comparing profiles from experiments. It finds
pairs using metadata and measures how well profiles retrieve related profiles
using average precision (AP) and mean average precision (mAP).

## Install

copairs requires Python 3.11 or newer.

```bash
pip install copairs
```

## Documentation

- [Example notebooks](https://cytomining.github.io/copairs/examples/) for finding pairs and measuring
  phenotypic activity and consistency.
- [mAP null distributions](https://cytomining.github.io/copairs/map-nulls/) for choosing a statistical model.
- [AP null sampling](https://cytomining.github.io/copairs/ap-null-sampling/) for reproducibility and faster
  sampling.
- [AP performance](https://cytomining.github.io/copairs/ap-performance/) for optional acceleration.
- [API reference](https://cytomining.github.io/copairs/api/) for functions and parameters.
- [Contributing](https://github.com/cytomining/copairs/blob/main/CONTRIBUTING.md) for development and testing.

## Citation

If you use copairs in your research, cite [Kalinin et al., *Nature Communications*
(2025)](https://doi.org/10.1038/s41467-025-60306-2). [BibTeX](https://cytomining.github.io/copairs/#citation)
