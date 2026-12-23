# Generative Digital 4D Embryo of *C. elegans*

An in-progress project for generating whole, lineage-resolved 4D *C. elegans* embryos as a sampleable distribution of nuclear positions and, later, cell shapes.

## Status

- M0: data registration, body-axis coordinates, event/trajectory tables, and quality control complete.
- M1: stereotypy audit, baselines, and embryo-level evaluation suite complete.
- M2 Level 1: division and neighbour-aware migration operators implemented and evaluated on a locked internal gate; this stage is closed.
- Nuclear-position follow-ups: locked one-shot tests of neighbour-correlated lookup baselines on external tracking datasets, and of pairwise nuclear mechanics.
- Level 2 (cell shapes): power-diagram reconstruction, foreground screen and shape-feedback dynamics evaluated on CShaper segmentations.
- Data harmonization: a common-format export of the open embryos from all sources (field dictionary, QC index), with no cross-source rescaling.
- Visualization: a browser viewer for a real embryo over a draggable timeline, and a geometry-baseline demo (`viewer/`).
- CMap confirmation: locked one-shot test on the CMap wild-type embryos completed (unsealed once under a verified lock).
- In progress: the paper.

Results are unpublished; registered verdicts and their limits will be reported in the paper.

## Repository layout

- `src/embryo4d/`: package code for data, models, and evaluation.
- `scripts/`: analysis and experiment runners.
- `tests/`: unit and integration tests.
- `configs/`: experiment configuration templates.
- `viewer/`: static browser viewer (three.js) and demo pages; display data is generated locally and not tracked.

The source imaging data and generated run outputs are not included in this repository. See the project documentation and local data workspace for dataset-specific instructions.

## Setup

This project requires Python 3.11 or newer. Install the package and development dependencies in a virtual environment, then run:

```bash
python -m pytest
```

The Colab-oriented dependency list is in `requirements-colab.txt`.
