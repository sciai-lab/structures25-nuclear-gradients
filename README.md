<div align="center">

# Analytic nuclear gradients for machine-learned orbital-free DFT

[![paper](https://img.shields.io/badge/-JCTC_2026-007b42?logo=doi&logoColor=white)](https://doi.org/10.1021/acs.jctc.6c01673)
[![python](https://img.shields.io/badge/-Python_3.11--3.13-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/-PyTorch_2.8-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![lightning](https://img.shields.io/badge/-Lightning_2.5-792ee5?logo=lightning&logoColor=white)](https://lightning.ai/docs/pytorch/stable/)
[![hydra](https://img.shields.io/badge/-Hydra_1.3-006577?logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAMAAABF0y%2BmAAAAIGNIUk0AAHomAACAhAAA%2BgAAAIDoAAB1MAAA6mAAADqYAAAXcJy6UTwAAAB7UExURQAAABNwgxRwgTGBlARneniqsz2Jl4S0vWmfqrHO1AprfQ5tgMzg5Nzq7SZ8jxl0iEKNo1qbtGejvFOWqxl0hPz9%2Fcfd4WymwDWEmXSrwpa%2Fx%2B309kuSqCV7kECLmht0iBZyhYyzwQVneSl%2Bkxp0iD2KoF%2Bet4yrscbR0zfIr%2BcAAAABdFJOUwBA5thmAAAAAWJLR0QAiAUdSAAAAAd0SU1FB%2BoICQ46C46WvPQAAAFBSURBVCjPhdLbeoMgDABgKXWeqoVklqzDqVAP7%2F%2BEk3qgdBfLFfp%2FSUg0iv4LdvJnfn7D%2BMOfkzS0UxZHUc4YKxxeigCLS1ldhQSJomJJ%2BRngOatvCMoFICEL66Z1XX6pNYDekN2%2Fs%2BW9FAJAI51CJJcH%2BpZpfS%2BxCbAC11HGdQ2U1Qnlr9g8u%2BHPvY7bLut10JU%2FUZruFpNJJNhXpPWe1sQaiFDJxx9UkgSotf3V47CNCGoPWYUoNUrl9agsNvSZSultFWe91hx85jjIbsV8Qd1YPAiJjODb98Rl3URerbEWNywcpoR2LzsYrqB6wYmjaLdcEPK4ULFk0IS07E%2FvF8Z9lAIc9lZyY6ybB0Zx7J4tz8OUCRobw5uu4RU7PlrRLiimGVoNI%2Fi9rZNYh%2FHctw%2FSTf6GfNBKpHNvozz8Z38BX7cmFbu2T9kAAAAASUVORK5CYII%3D)](https://hydra.cc/)
[![pre-commit](https://img.shields.io/badge/-pre--commit-fab040?logo=precommit&logoColor=white)](.pre-commit-config.yaml)

</div>

<p align="center">
  <img src="docs/toc.png" alt="Geometry optimization in ML-OFDFT with analytic nuclear gradients" width="75%">
</p>

This repository provides data-generation, training, density-optimization, and geometry-optimization
workflows for developing and evaluating machine-learned orbital-free density functional theory
(ML-OFDFT).
It accompanies the paper
[*Analytic nuclear gradients for machine-learned orbital-free DFT*](https://doi.org/10.1021/acs.jctc.6c01673),
published in the Journal of Chemical Theory and Computation.
The code builds on [STRUCTURES25](https://github.com/sciai-lab/structures25)
([Remme et al., *J. Am. Chem. Soc.* 2025](https://doi.org/10.1021/jacs.5c06219)).

## Quickstart

Clone the repository:

```bash
git clone git@github.com:sciai-lab/structures25-nuclear-gradients.git
cd structures25-nuclear-gradients
```

Install the GPU-enabled environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra cuda --extra dev
```

For a CPU-only environment, replace `cuda` with `cpu`. Add the `docs` extra to build the
documentation.

Set the data and model directories before running the workflows:

```bash
export DFT_DATA="/path/to/data"
export DFT_MODELS="/path/to/models"
```

Trained model checkpoints are available on
[Hugging Face](https://huggingface.co/sciai-lab/structures25-nuclear-gradients).

## Usage

The main command-line entry points are:

- `mldft_ks`: generate Kohn-Sham DFT reference data
- `mldft_labelgen`: generate training labels
- `mldft_train`: train ML-OFDFT models
- `mldft_denop`: optimize electron densities
- `mldft_geomopt`: optimize molecular geometries

Activate the environment and run an entry point, for example:

```bash
source .venv/bin/activate
mldft_geomopt
```

The workflows are configured with [Hydra](https://hydra.cc/) through the configuration files in
[`configs`](configs).

Benchmark inputs, numerical results, and reproduction commands are provided in
[`evaluation`](evaluation).

## Documentation

Install the `docs` extra and build the documentation locally:

```bash
uv sync --extra cuda --extra docs
make docs
```

The generated documentation is available at `docs/build/html/index.html`.

## Citation

If you use this code or the trained models, please cite:

```bibtex
@article{kaczun2026analytic,
  title   = {{Analytic Nuclear Gradients for Machine-Learned Orbital-Free DFT}},
  author  = {Kaczun, Tobias and Gehrig, Christof A. and Klockow, Manuel V. and Hamprecht, Fred A. and Dreuw, Andreas},
  journal = {J. Chem. Theory Comput.},
  year    = {2026},
  doi     = {10.1021/acs.jctc.6c01673},
  url     = {https://doi.org/10.1021/acs.jctc.6c01673}
}
```

## Third-party licenses

This code adapts code from the following third party libraries:

- [pytorch_geometric](https://github.com/pyg-team/pytorch_geometric)
- [equiformer_v2](https://github.com/atomicarchitects/equiformer_v2)

These are distributed under the

<details>
  <summary>MIT License</summary>
  <p>
    Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

</p>
</details>
