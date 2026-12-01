# Achedmy.jl -- Adaptive CHEmical Dynamics using MemorY

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) 
[![Julia](https://img.shields.io/badge/Julia-1.12+-9558B2.svg)](https://julialang.org/) 
[![Docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://btemoshir.github.io/Achedmy.jl/stable/) 
[![CI](https://github.com/btemoshir/Achedmy.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/btemoshir/Achedmy.jl/actions/workflows/CI.yml) 
[![arXiv](https://img.shields.io/badge/arXiv-2611.25491-b31b1b.svg)](https://arxiv.org/abs/2611.25491) 

A Julia package implementing **memory-corrected dynamics** for chemical reaction networks (CRNs) with discrete molecular number fluctuations. Achedmy captures the effects of intrinsic noise that become significant in the regime of small molecule numbers or large fluctuations, going far beyond standard mean-field approximations.

**Author:** Moshir Harsh  
**Email:** btemoshir@gmail.com  
**Paper:** M. Harsh and P. Sollich, [*Dynamical Variational Theory of Stochastic Reaction Networks*](https://arxiv.org/abs/2611.25491), arXiv:2611.25491 (2026)

## Overview

Chemical reaction networks in biological systems often involve small numbers of molecules, leading to significant stochastic fluctuations. Traditional mean-field approaches (Mass Action Kinetics) fail to capture these effects accurately. Achedmy implements a hierarchy of approximations based on **dynamical variational free energy approximation** with **Plefka-type expansion** that systematically incorporates memory corrections to the dynamics.

The CRNs are defined using [`Catalyst.jl`](https://docs.sciml.ai/Catalyst/stable/), and the resulting two-time equations are solved with adaptive time steps by [`KadanoffBaym.jl`](https://nonequilibriumdynamics.github.io/KadanoffBaym.jl/stable/). Achedmy computes:

- **Mean molecular numbers** $\langle n_i(t) \rangle = \mu_i(t)$ over time
- **Response functions** $R_{ij}(t,t')$: how perturbations propagate
- **Correlation functions** $C_{ij}(t,t')$: connected correlations
- **Number-number correlations** $N_{ij}(t,t') = \langle \delta n_i(t) \delta n_j(t') \rangle$, including equal-time variances and covariances
- **Self-energies** $\Sigma_{ij}(t,t')$ encoding the memory effects

with four approximation schemes of increasing accuracy and cost:

- **MAK**: mass-action kinetics, mean-field without memory
- **MCA**: mode coupling approximation
- **SBR**: self-consistent bubble resummation
- **gSBR**: generalized SBR, with cross-reaction and cross-species corrections (recommended)

The approximations apply to arbitrary CRNs with polynomial propensities and at most binary reactions.

## Installation

Achedmy needs Julia 1.12 or later. In the Julia REPL:

<!-- readme-test: skip -->
```julia
using Pkg
Pkg.add("Achedmy")
Pkg.add("Catalyst")  # to define reaction networks
```

For the latest development version, install from GitHub instead:

<!-- readme-test: skip -->
```julia
Pkg.add(url="https://github.com/btemoshir/Achedmy.jl")
```

## Quick Start

A minimal example computing the dynamics of a gene regulation system:

```julia
using Achedmy
using Catalyst
using LinearAlgebra  # for diag

# Define the reaction network using Catalyst
gene_system = @reaction_network begin
    @species G(t)=0 P(t)=10
    @parameters k_on=0.1 k_off=1.0 k_p=10.0 k_d=1.0
    (k_on, k_off), 0 <--> G
    k_p, G --> G + P
    k_d, P --> 0
end

# Create structure and variables
structure = Achedmy.ReactionStructure(gene_system)
variables = Achedmy.ReactionVariables(structure, "cross")

# Solve dynamics using gSBR approximation
sol = Achedmy.solve_dynamics!(
    structure, 
    variables,
    selfEnergy = "gSBR",
    tmax = 10.0,
    tstart = 0.0,
    atol = 1e-3,
    rtol = 1e-2
)

# Access results
times = sol.t                                      # Adaptive time grid
mean_proteins = variables.μ[2, :]                  # Mean protein number over time
variance_proteins = diag(variables.N[2, 2, :, :])  # Variance over time
```

## Documentation

The [documentation](https://btemoshir.github.io/Achedmy.jl/stable/) has:

- a [tutorial](https://btemoshir.github.io/Achedmy.jl/stable/tutorial/): defining networks, solving, reading the results, choosing an approximation method, and troubleshooting;
- the [theory](https://btemoshir.github.io/Achedmy.jl/stable/theory/) behind the approximations;
- worked [examples](https://btemoshir.github.io/Achedmy.jl/stable/examples/), parameter sweeps, and how to run the example notebooks in [`examples/`](examples/);
- the [API reference](https://btemoshir.github.io/Achedmy.jl/stable/api/).

To contribute or run the tests, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use Achedmy.jl or the gSBR/SBR methods in your research, please cite:

M. Harsh and P. Sollich, [*Dynamical Variational Theory of Stochastic Reaction Networks*](https://arxiv.org/abs/2611.25491), arXiv:2611.25491 (2026)

```bibtex
@misc{harsh2026dynamical,
  title={Dynamical Variational Theory of Stochastic Reaction Networks},
  author={Harsh, Moshir and Sollich, Peter},
  year={2026},
  eprint={2611.25491},
  archivePrefix={arXiv},
  primaryClass={cond-mat.stat-mech},
  url={https://arxiv.org/abs/2611.25491}
}
```

## License

This project is licensed under the MIT License; see the [LICENSE](LICENSE) file for details.
