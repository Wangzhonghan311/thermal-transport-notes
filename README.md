# Transport and equilibrium

**Zhonghan Wang · 31 December 2026 · Collection v1.2.0**

How much can a local observation tell us about heat transport? The papers study the statistics needed to predict a response, the behavior of specific chains, and bounds on quantum equilibrium fluctuations.

[Read the collection](https://wangzhonghan311.github.io/research/thermal-transport/) · [Original seven papers](https://github.com/Wangzhonghan311/thermal-transport-notes/releases/download/v1.0.1/Transport-and-equilibrium.pdf) · [Original release](https://github.com/Wangzhonghan311/thermal-transport-notes/releases/tag/v1.0.1)

| Paper | Manuscript | Companion calculations |
| --- | --- | --- |
| [A five-twelfths lower bound for heat transport in a quartic chain with momentum exchange](https://wangzhonghan311.github.io/research/fput-exchange/) | [PDF](fput-exchange/fput-exchange.pdf) · [Source](fput-exchange/paper.tex) · [DOI](https://doi.org/10.5281/zenodo.25797701) | [Checks](fput-exchange/checks/) |
| [A low-temperature lower bound on the Abel conductivity of the deterministic beta-FPUT chain](https://wangzhonghan311.github.io/research/fput-low-temperature/) | [PDF](fput-low-temperature/fput-low-temperature.pdf) · [Source](fput-low-temperature/paper.tex) · [DOI](https://doi.org/10.5281/zenodo.25797703) | [Checks](fput-low-temperature/checks/) |
| [Sharp window lengths for the energy-current response of disordered XX chains](https://wangzhonghan311.github.io/research/window-laws/) | [PDF](window-laws/window-laws.pdf) · [Source](window-laws/paper.tex) | [Finite-window estimator and a rational lower bound above 2.552% for 23 labels](window-laws/checks/) |
| [Thermal covariance bounds for sparse observables on arbitrary quantum spin graphs](https://wangzhonghan311.github.io/research/gibbs-covariance/) | [PDF](gibbs-covariance/gibbs-covariance.pdf) · [Source](gibbs-covariance/paper.tex) | [Small-system covariance and comparison with the symmetrized variance](gibbs-covariance/checks/) |
| [Optimal bath friction for an anharmonic oscillator pair at every positive temperature](https://wangzhonghan311.github.io/research/bath-friction/) | [PDF](bath-friction/bath-friction.pdf) · [Source](bath-friction/paper.tex) | [Rational design, Hermite witnesses, peak enclosures and a quadrature check](bath-friction/checks/) |
| [Exact thresholds and onset densities for phonon number change in a pinned chain](https://wangzhonghan311.github.io/research/phonon-thresholds/) | [PDF](phonon-thresholds/phonon-thresholds.pdf) · [Source](phonon-thresholds/paper.tex) | [Critical couplings, onset coefficients and separate numerical tests of a sextic model](phonon-thresholds/checks/) |
| [Sharp dimension-free powers for correlations between ordered regions of long-range Gibbs chains](https://wangzhonghan311.github.io/research/gibbs-tails/) | [PDF](gibbs-tails/gibbs-tails.pdf) · [Source](gibbs-tails/paper.tex) | [Asymptotic sharpness example for trace norm and relative entropy in both directions](gibbs-tails/checks/) |
| [Linear second moments without a diffusive heat profile in a connected anharmonic chain](https://wangzhonghan311.github.io/research/renewal-chain/) | [PDF](renewal-chain/renewal-chain.pdf) · [Source](renewal-chain/paper.tex) | [Local charge identities and the coefficient of a separate pinned-model prediction](renewal-chain/checks/) |
| [Binary harmonic chains with identical three-site laws and different low-frequency scattering orders](https://wangzhonghan311.github.io/research/binary-masses/) | [PDF](binary-masses/binary-masses.pdf) · [Source](binary-masses/paper.tex) | [Parity classes, mass correlations, modular polynomial certificate and a series network](binary-masses/checks/) |

## New research note

[Which density-dependent diffusivities can a single exclusion medium realize?](density-profiles/density-profiles.pdf) · [Source](density-profiles/paper.tex) · [Finite checks](density-profiles/checks)

The note studies the two-time covariance of equilibrium density fluctuations in a fixed random medium. It allows arbitrarily small local rates and classifies bounded nonnegative upper semicontinuous profiles. It makes no claim about a nonlinear hydrodynamic limit for discontinuous coefficients. The proof awaits independent review. Run `python3 -B reproduce.py density-profiles` with a standard Python 3.11+ installation. For the PDF use `SOURCE_DATE_EPOCH=1798675200 tectonic paper.tex` in the new directory.

## Scope

The papers give their own hypotheses. In particular, the window result uses a known distribution of consecutive bonds. The single-peak conductance guarantee is for a specified pair of oscillators. The phonon resonance calculation does not derive a fractional heat equation. The pinned-chain coefficient is a prediction for a different model from the unpinned example.

## Author contribution and use of AI

For the first nine papers, Zhonghan Wang conceived and led the research, defined the objectives and verification standards, reviewed and verified the arguments and results, and takes full responsibility for the manuscript. AI assistance (OpenAI Codex) was used for mathematical derivation, literature checking, numerical and symbolic calculations, drafting, and internal verification.

For the density-profiles research note, Zhonghan Wang directed the project and set the objectives. OpenAI Codex assisted with the arguments, literature comparisons, writing and checks. No independent verification of this proof is claimed.

## Run the checks

The recorded environment used CPython 3.14.10, NumPy 2.6.0 and SciPy 1.18.1. From the repository root, in a fresh checkout or an extracted release, run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

To run one paper, pass its directory name, for example `.venv/bin/python reproduce.py window-laws`. The launcher first verifies the SHA-256 manifest. It reads each `checks/run.json`, runs the listed programs with assertions enabled and compares their output with the saved `.out` files. It saves differences under `rerun/`. Floating-point digits may vary between platforms. The rational checks and numerical illustrations test particular steps. They do not verify a proof in full.

For the two FPUT papers, Google Gemini was also used for independent cross-model verification and prior-art checking.

## Build an individual paper

Each folder contains a self-contained `paper.tex` with an inline bibliography. For example, with Tectonic 0.17.0 installed, run

```sh
cd window-laws
SOURCE_DATE_EPOCH=1798560000 tectonic paper.tex
```

Use SOURCE_DATE_EPOCH=1798646400 for the two FPUT papers. This writes `paper.pdf`. The distributed PDF in the same folder is named after the paper directory. The build may download standard TeX packages on first use.

## Citation

Use the individual manuscript title, Zhonghan Wang, 2026, version 1.0.0 for the new note and the two FPUT papers and version 1.0.1 for the other seven, and the paper page linked in the table. The citation file identifies the computational supplement.
