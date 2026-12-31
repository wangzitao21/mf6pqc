<p align="center">
  <img src=".github/assets/mf6pqc-logo.webp" width="100%" alt="mf6pqc" />
</p>
<p align="center">A modular MODFLOW 6–PhreeqcRM framework for variable-density reactive transport with evolving porosity and hydraulic conductivity</p>

<p align="center">
  <a href="https://pypi.org/project/mf6pqc/"><img src="https://img.shields.io/pypi/v/mf6pqc?color=087e8b" alt="PyPI" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-164b68" alt="Python 3.11+" /></a>
  <a href="https://github.com/MODFLOW-ORG/modflow6/releases/tag/6.8.0"><img src="https://img.shields.io/badge/MODFLOW-6.8.0-087e8b" alt="MODFLOW 6.8.0" /></a>
  <a href="https://pypi.org/project/phreeqcrm/0.0.17/"><img src="https://img.shields.io/badge/PhreeqcRM-0.0.17-164b68" alt="PhreeqcRM 0.0.17" /></a>
  <a href="https://github.com/wangzitao21/mf6pqc/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/wangzitao21/mf6pqc/ci.yml?branch=main&amp;label=CI" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-d69b39" alt="GPL 3.0" /></a>
  <a href="https://doi.org/10.5281/zenodo.25787757"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25787757-087e8b" alt="Zenodo DOI" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#examples-and-publication-figures">Examples & Publication Figures</a> ·
  <a href="#extending-your-own-model">Extend Your Own Model</a>
</p>

MF6PQC couples groundwater flow and solute transport in MODFLOW 6 with geochemical calculations in PhreeqcRM while preserving the familiar modeling workflows of FloPy and PHREEQC. Time integration is performed using SNIA, SIA, or Strang splitting. Depending on the configuration of each example, density, porosity, hydraulic conductivity, and diffusion coefficients can be updated dynamically, enabling comparisons of different coupling algorithms and physical-property feedback mechanisms.

<table>
  <tr>
    <th width="33%">Heterogeneous Reactive Transport</th>
    <th width="33%">Evaporation-Driven Density Circulation</th>
    <th width="33%">Preferential Pathways and Feedback Response</th>
  </tr>
  <tr>
    <td align="center" valign="middle"><a href=".github/assets/ex010-reactive-transport.png"><img src=".github/assets/ex010-reactive-transport.png" width="280" alt="PHT3D 10: multicomponent distributions in a heterogeneous aquifer and comparison with reference results" /></a></td>
    <td align="center" valign="middle"><a href=".github/assets/ex018-density-circulation.png"><img src=".github/assets/ex018-density-circulation.png" width="280" alt="Hamann 2015: temporal evolution of density distributions and groundwater streamlines under evaporative concentration" /></a></td>
    <td align="center" valign="middle"><a href=".github/assets/ex020-brine-feedback.png"><img src=".github/assets/ex020-brine-feedback.png" width="280" alt="Brine feedback case: hydraulic conductivity changes, preferential pathways, and overall responses under four feedback scenarios" /></a></td>
  </tr>
  <tr>
    <td align="center"><a href="examples/ex010_PHT3D_10/plot.py"><b>ex010 · PHT3D 10</b></a><br/>Multicomponent transport and benchmark comparison</td>
    <td align="center"><a href="examples/ex018_Hamann2015/plot.py"><b>ex018 · Hamann 2015</b></a><br/>Brine plume and long-term density circulation</td>
    <td align="center"><a href="examples/ex020_Brine_Feedback2D/plot.py"><b>ex020 · Brine Feedback</b></a><br/>Mineral dissolution and evolution of hydraulic properties</td>
  </tr>
</table>

## How the Models Are Coupled

```mermaid id="mf6pqc-coupling"
flowchart LR
    A["FloPy<br/>Grid, boundaries, and transport parameters"] --> B["MODFLOW 6<br/>GWF · GWT"]
    C["PHREEQC input<br/>Solutions, minerals, and reaction kinetics"] --> D["PhreeqcRM<br/>Cell-by-cell geochemical reactions"]
    B -->|Transported component concentrations| D
    D -->|Reacted component concentrations| B
    D --> E["Density and medium-property updates"]
    E -->|Density · Porosity · Hydraulic conductivity · Diffusion coefficient| B
    F["MF6PQC<br/>Time integration, coupling strategies, and result management"] -.-> B
    F -.-> D
```

| Capability                | Description                                                                                                                                                              |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Coupling algorithms       | Compares SNIA, Strang splitting, and SIA in terms of accuracy, iteration counts, and runtime. SIA supports Aitken relaxation and Anderson acceleration.                  |
| Geochemical processes     | Uses PhreeqcRM to manage PHREEQC solutions, equilibrium phases, kinetics, and other supported reaction entities                                                          |
| Density feedback          | Passes solution density calculated by the geochemical model to the MODFLOW 6 density-coupling pathway                                                                    |
| Medium evolution          | Updates porosity from changes in mineral volume and can also update hydraulic conductivity, diffusion coefficients, specific storage, and specific yield                 |
| Temperature and viscosity | Optional GWE/VSC pathways; thermal-coupling examples (under active development) demonstrate interactions among temperature, reaction rates, and viscosity                |
| Result management         | Stores component lists, simulation times, reaction results, and enabled physical properties; new runs include summaries of the computational environment and input files |

## Quick Start

### Install the Python Environment

Python 3.11 or later is required. To install the released package:

```bash id="install-mf6pqc"
python -m pip install mf6pqc
```

> MF6PQC requires `phreeqcrm==0.0.17`, as specified in [pyproject.toml](pyproject.toml). We observed reduced native multithreading performance with PhreeqcRM 0.0.18 in Python/OpenMP configurations due to GIL lock contention.

To reproduce the examples included in this repository, clone the full repository and install the example dependencies:

```bash id="install-examples"
git clone https://github.com/wangzitao21/mf6pqc.git
cd mf6pqc
python -m pip install -e ".[examples]"
```

### Configure MODFLOW 6

MF6PQC was tested with MODFLOW 6.8.0. Download the appropriate distribution for your operating system from the [official USGS MODFLOW 6.8.0 release page](https://github.com/MODFLOW-ORG/modflow6/releases/tag/6.8.0), and place the dynamic library and executable in the repository's `bin/mf6.8.0/` directory.

| Operating System | Dynamic Library | Executable |
| ---------------- | --------------- | ---------- |
| Windows          | `libmf6.dll`    | `mf6.exe`  |
| Linux            | `libmf6.so`     | `mf6`      |
| macOS            | `libmf6.dylib`  | `mf6`      |

For `ex001`–`ex020`, use `MF6PQC_BIN` to specify the directory containing the binaries, or set `MF6PQC_LIBMF6` and `MF6PQC_MF6_EXE` separately. For `ex999`, use `MF6PQC_LIBMF6` to override the library path. The following PowerShell example runs `ex001`.

```powershell id="configure-mf6"
$env:MF6PQC_BIN = 'C:\modflow\mf6.8.0\bin'
python examples/ex001_PHT3D_01/run.py
```

### Run an Example

From the repository root, run the simulation first, then plot the saved results.

```bash id="run-example"
python examples/ex001_PHT3D_01/run.py
python examples/ex001_PHT3D_01/plot.py
```

Alternatively, enter the example directory and run `python run.py` followed by `python plot.py`. The first example saves its figure as `output/ex001.png`.

## Examples and Publication Figures

The `examples/` directory contains 21 examples. Each example includes `input_data/` and three Python scripts. The run creates `output/` and, where needed, `simulation/`.

```text id="example-structure"
example_name/
├── input_data/       # PHREEQC input, databases, initial fields, and reference data
├── simulation/       # MODFLOW 6 input files and simulation results
├── output/           # MF6PQC results and exported PNG figures
├── modflow_model.py  # Grid, boundaries, physical parameters, and MODFLOW model
├── run.py            # Geochemical initialization, coupling configuration, and simulation entry point
└── plot.py           # Read saved results and generate PNG figures
```

## Extending Your Own Model

Under `examples/`, copy a complete example directory representing a similar physical process and rename it, for example, `ex021_MyCase`.

1. Configure the model grid, boundary conditions, hydraulic parameters, time discretization, and transport packages in `modflow_model.py`.
2. Configure the geochemical database, PHREEQC input, initial fields, and reference data in `input_data/`.
3. Configure geochemical zoning, component mapping, the coupling algorithm, and physical-property feedback in `run.py`.
4. Adapt `plot.py` to the saved variables and output times.

## License

MF6PQC is licensed under [GPL-3.0-only](LICENSE). MODFLOW 6, PhreeqcRM, geochemical databases, and benchmark studies retain their respective authorship attribution and applicable terms.