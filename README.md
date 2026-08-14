# Material-Aware Inverse Design of Rectangular Dielectric Resonator Antennas Using Machine Learning

Benchmark-first, permittivity-co-optimized machine-learning pipeline for the
inverse design of Rectangular Dielectric Resonator Antennas (RDRAs) at
13.5 GHz (SHF band).

This repository accompanies the manuscript *"Material-Aware Inverse Design of Rectangular Dielectric Resonator Antennas Using Machine Learning"* (currently under
submission — see [Citing this work](#citing-this-work)).

## What this pipeline does

1. **Parametric HFSS simulation** — sweeps a rectangular DRA over relative
permittivity ($\\varepsilon\_r$) and three geometric dimensions ($a$, $b$,
$d$), applying quality-filtering criteria to retain only clean,
single-mode resonances.
2. **Benchmark of ML surrogates** — compares MLP, Random Forest and Gradient
Boosting under a pre-registered 10-fold cross-validation protocol,
selecting the best model by Mean Absolute Error (MAE) on resonant
frequency, rather than assuming a neural network by convention.
3. **Multi-output surrogate + inverse design** — trains a multi-output
regressor (5 simultaneous targets: $f\_{res}$, $S\_{11,min}$, Re($Z\_{11}$),
Im($Z\_{11}$), VSWR) and uses Differential Evolution to search for
geometries that jointly satisfy a target frequency and permittivity.
4. **HFSS validation** — re-simulates the returned candidates in full-wave
HFSS and reports the surrogate-vs-simulation error.

## Repository structure

```
.
├── src/
│   └── pipeline\\\_antena\\\_shf.py   # full pipeline (Parts 1-5)
├── notebooks/
│   └── hfss\\\_parametric\\\_mlid.ipynb  # exploratory notebook (Parts 3-5 executed)
├── data/
│   ├── dataset\\\_treinamento.csv        # 1,074 quality-filtered training points
│   ├── candidatos\\\_inverse\\\_design.csv  # 6 inverse-designed candidates (surrogate)
│   ├── validacao\\\_inverse\\\_design.csv   # same candidates, HFSS-validated
│   └── LICENSE-DATA.txt               # CC BY 4.0 (data only)
├── requirements.txt
├── LICENSE                # MIT (code)
├── CITATION.cff
└── README.md
```

## Installation

```bash
git clone https://github.com/SEU-USUARIO/rdra-shf-inverse-design.git
cd rdra-shf-inverse-design
pip install -r requirements.txt
```

The benchmark and inverse-design stages (Parts 3–4) only need the packages
above. The HFSS-dependent stages (Parts 2 and 5) additionally require a
local ANSYS Electronics Desktop license and the `pyaedt` package (see
comment in `requirements.txt`); they cannot be run without access to that
software and are **not required** to reproduce the ML results below.

## Reproducing the paper's results

The two ML-only stages can be reproduced directly from the datasets already
included in `data/`, with no HFSS installation required:

```bash
# Table 3: 10-fold CV benchmark of MLP / Random Forest / Gradient Boosting
python src/pipeline\\\_antena\\\_shf.py --parte benchmark

# Table 2 + Table 4 (candidate geometries): multi-output training +
# Differential Evolution inverse design
python src/pipeline\\\_antena\\\_shf.py --parte inverse --f-res-alvo 13.5 \\\\
    --er-alvos 9.0 9.2 9.4 9.6 9.8 10.0
```

Running `--parte benchmark` reproduces the exact numbers reported in the
paper: MLP MAE = 9.7 MHz (vs 72.7 MHz for Random Forest and 26.0 MHz for
Gradient Boosting), and permutation importances of 20.7% ($\\varepsilon\_r$),
15.0% ($a$), 29.8% ($b$) and 34.6% ($d$).

The HFSS-only stages are exposed for completeness and transparency:

```bash
# Requires a local HFSS project (.aedt) and a valid ANSYS license.
# Point HFSS\\\_PROJECT\\\_PATH to your own copy; the reference geometry is
# described in Table 1 of the paper.
export HFSS\\\_PROJECT\\\_PATH=/path/to/your/RDRA\\\_SHF.aedt
python src/pipeline\\\_antena\\\_shf.py --parte simulacao   # regenerates data/dataset\\\_treinamento.csv
python src/pipeline\\\_antena\\\_shf.py --parte validacao    # regenerates data/validacao\\\_inverse\\\_design.csv
```

The proprietary `.aedt` HFSS project file itself is **not** distributed in
this repository (see [Data availability](#data-availability) below); the
geometry needed to rebuild it is fully specified in Table 1 of the paper.

## Data availability

|File|Description|Rows|
|-|-|-|
|`data/dataset\\\_treinamento.csv`|Quality-filtered parametric HFSS dataset used to train and benchmark all surrogate models (Section 3–4 of the paper)|1,074|
|`data/candidatos\\\_inverse\\\_design.csv`|The six best inverse-designed ($\\varepsilon\_r$, $a$, $b$, $d$) candidates returned by the Differential Evolution optimizer, with surrogate-predicted metrics|6|
|`data/validacao\\\_inverse\\\_design.csv`|The same six candidates, independently re-simulated in HFSS, with surrogate-vs-HFSS error columns (Table 6 of the paper)|6|

All three files are released under CC BY 4.0 (see `data/LICENSE-DATA.txt`).

## Citing this work

This manuscript is currently under submission and does not yet have a
journal DOI. If you use this code or data, please cite the software release
itself using the metadata in [`CITATION.cff`](./CITATION.cff) (GitHub and
Zenodo both render this automatically as a "Cite this repository" button).

Once the associated paper is published, this section and `CITATION.cff`
will be updated with the full journal reference and DOI.

## License

* Code (`src/`, `notebooks/`): [MIT License](./LICENSE)
* Data (`data/`): [CC BY 4.0](./data/LICENSE-DATA.txt)

## Contact

Marcos Gabriel Santos — Graduate Program in Electrical Engineering,
Universidade Federal do Pará (UFPA), Belém, PA, Brazil.

