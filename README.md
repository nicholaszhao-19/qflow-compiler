# QFlow Compiler

Reversible phase oracles in Qiskit for learned potentials used in wavefunction flows, with benchmarks against QROM, SelectSwap, Walsh and Fourier circuits. The precision-aware tensor-train (TT) compiler reduced projected T count by 20.9% to 60.6% against uniform-precision TT at matched error targets.

## Overview

The benchmark tests whether storing a potential as a tensor train lowers the logical circuit cost once arithmetic, workspace and uncomputation are counted. The compiler uses signed fixed-point arithmetic with per-core precision and data-dependent register widths. It is compared with uniform-precision TT, QROM, SelectSwap, Walsh and, where the potential permits it, direct Fourier circuits.

Every input address was checked in 252 oracle circuits, for 15,600 checks in total. Small state-preparation and amplitude-amplification circuits were also simulated.

## Key results

1. **The precision-aware TT compiler reduced projected T count by 20.9% to 60.6%** relative to the uniform-precision implementation. This compares the cheapest candidate in each TT family at the same error target, across eight cases and two tolerances.
2. **SelectSwap or Walsh had the lowest projected T count in all 16 comparisons.** In a separate baseline sweep, uniform-precision TT used 12.7 to 53.2 times the projected T count of the cheapest alternative across four grids and two tolerances.
3. **On the 8×8 grid with 64 steps**, the precision-aware compiler reduced the TT circuit from 307 to 267 logical qubits and from 34.43 million to 29.56 million projected T gates per preparation. Walsh used 1.92 million projected T gates. The new TT circuit had an observed total variation distance of 2.41 × 10⁻⁵ and a certified native circuit bound of 0.006121, both relative to the same product formula on that grid.

![Logical qubits and projected T gates at matched error targets, with a precision sweep at fixed rank](figures/v03_oracle_frontier.png)

The left panel pools candidates that meet the error target for their case. The right panel varies precision at fixed rank. Recorded data: [oracle records](results/v03/oracles.csv), [preparation records](results/v03/preparation.json), [baseline sweep](results/oracle-study/matched.csv).

## Repository layout

```text
src/floworaclebench/   compiler, baselines and resource model (Python package)
tests/                 correctness tests
scripts/               reproduction, plotting and release-check scripts
configs/               benchmark and training settings
data/                  model checkpoints and saved circuits
results/               recorded outputs (CSV and JSON)
figures/               benchmark figure
docs/                  method notes, error accounting, reproduction guide
vendor/                pinned upstream source with its licence
```

See [docs/README.md](docs/README.md) for a guide to the documents.

## Install

Use Python 3.12. The commands below use the macOS ARM64 lockfile. On Linux x86-64, use `requirements.lock.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos-arm64.lock.txt
python -m pip install --no-deps --no-build-isolation -e .
```

## Tests

```bash
python -m pytest -q
python scripts/check_release_claims.py
```

## Reproduce

Run the following in a separate checkout to regenerate the oracle and preparation results and the benchmark figure. See the [reproduction guide](docs/reproduction.md) for the other studies.

```bash
bash scripts/reproduce_v03.sh
```

## Methods and limits

The certificates apply to the binary64 input tables and the emitted gate angles. The preparation certificate compares circuits that use the same source and kinetic blocks. The [error analysis](docs/error_accounting.md) separates this comparison from continuum discretisation, time stepping, model fit and shot noise. The [resource model](docs/resource_model.md) estimates logical Clifford+T costs. The experiments do not establish an end-to-end quantum advantage.

- [Precision analysis](docs/v03_precision.md) covers integer ranges, rounding and uncomputation.
- [Validation record](docs/release_audit.md) gives the test results, platform differences and provenance.
- [Literature and comparison methods](docs/v03_literature.md) explains the relationship to Layden et al., the Sygaldry checkpoint from Kodama et al., and Che and af Klinteberg.
- [Third-party notices](THIRD_PARTY_NOTICES.md) lists attribution and licences.

QFlow Compiler continues the FlowOracleBench experiments, so the Python package is still imported as `floworaclebench`. See the [benchmark provenance](docs/archive/README.md) for the original studies.

## Citation

See [CITATION.cff](CITATION.cff), or use:

```bibtex
@software{zhao_qflow_compiler,
  author = {Zhao, Nicholas},
  title  = {QFlow Compiler},
  version = {1},
  url    = {https://github.com/nicholaszhao-19/qflow-compiler}
}
```

## Licence

MIT. Vendored upstream code keeps its own licence; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contact

Nicholas Zhao, Imperial College London. [nickzhao.works@gmail.com](mailto:nickzhao.works@gmail.com) · [ORCID 0009-0002-0281-2435](https://orcid.org/0009-0002-0281-2435) · [nicholaszhao-19.github.io](https://nicholaszhao-19.github.io/)
