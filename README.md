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

## How it works

![Schematic of the dynamical variational theory implemented in Achedmy.jl](docs/src/assets/method_schematic.png)

**Dynamical variational theory of stochastic reaction networks** (Fig. 1 of the [paper](https://arxiv.org/abs/2611.25491)).
**(a)** A reaction network, here $X_1+X_2\to X_3$, $X_3\to X_1$, $\varnothing\to X_2$, with stoichiometric matrix $S_{i\beta}=s_i^\beta-r_i^\beta$ and possibly time-dependent rates $k_\beta(\tau)$. The stochastic dynamics produces discrete copy-number trajectories $n_i(\tau)$, their means $\mu_i(\tau)$ and a time-dependent distribution $P(\mathbf{n},\tau)$. Mass-action kinetics (MAK, dashed) neglects fluctuations and, at low copy numbers, departs from the true means.
**(b)** The Doi–Peliti mapping replaces each $n_i(\tau)$ by a pair of fields $\phi_i,\tilde\phi_i$. Birth and death reactions give a Gaussian action $S_0$; all other reactions give interactions $S_{\rm int}$, scaled by $\alpha$. A Legendre transform gives the extended Plefka free energy $\Gamma$, the path integral constrained to fixed means $\mu$, two-time correlations $C$ and causal responses $R$. The interacting system ($\alpha=1$) is matched to a Gaussian system with effective fields ($\alpha=0$) that has the same $\mu$, $C$ and $R$.
**(c)** $\Gamma$ as a landscape over trajectories of $\mu$, $C$, $R$. Its slope gives the conjugate fields, and the physical dynamics sits at its stationary point, $\delta\Gamma/\delta(\mu,C,R)=0$.
**(d)** The Plefka expansion $\Gamma_\alpha=\Gamma^0+\alpha\Gamma^1+\frac{\alpha^2}{2}\Gamma^2+\cdots$ at fixed $\mu$, $C$, $R$. The effective fields tilt the Gaussian landscape $\Gamma^0$ and move its stationary point towards that of the exact $\Gamma$: partly for the MAK field, much closer for the gSBR fields.
**(e)** The effective fields carry memory: the kernel $\hat R^{\rm eff}(\tau,\tau')$ feeds the past $\tau'<\tau$ back into the dynamics at time $\tau$. The closures in Achedmy are MAK [$O(\alpha)$], MCA [$O(\alpha^2)$, a single bubble] and gSBR, which resums an infinite subseries of bubble chains (SBR is its single-species variant).
**(f)** $\mu$, $C$ and $R$ determine the effective fields, which in turn determine $\mu$, $C$ and $R$. Achedmy integrates these self-consistent two-time equations forward in time with adaptive steps, using KadanoffBaym.jl.
**(g)** The outputs: means and variances, non-stationary lagged correlations $\langle\delta n_i(\tau)\,\delta n_j(\tau')\rangle$, and self- and cross-responses $R_{ij}(\tau,\tau')$, available as `variables.μ`, `variables.N` and `variables.R` after `solve_dynamics!`. Curves in (c)–(g) are schematic.
