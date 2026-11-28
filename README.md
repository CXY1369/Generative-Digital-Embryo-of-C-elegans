# Generative Digital 4D Embryo of *C. elegans*

An in-progress project for generating whole, lineage-resolved 4D *C. elegans* embryos as a sampleable distribution of nuclear positions and, later, cell shapes.

## Status

- M0: data registration, body-axis coordinates, event/trajectory tables, and quality control complete.
- M1: stereotypy audit, baselines, and embryo-level evaluation suite complete.
- M2 Level 1: division and neighbour-aware migration operators are implemented; evaluation is in progress.

Model numbers and M2 results are preliminary.

## Repository layout

- `src/embryo4d/`: package code for data, models, and evaluation.
- `scripts/`: analysis and experiment runners.
- `tests/`: unit and integration tests.
- `configs/`: experiment configuration templates.

The source imaging data and generated run outputs are not included in this repository. See the project documentation and local data workspace for dataset-specific instructions.

## Setup

This project requires Python 3.11 or newer. Install the package and development dependencies in a virtual environment, then run:

```bash
python -m pytest
```

The Colab-oriented dependency list is in `requirements-colab.txt`.
