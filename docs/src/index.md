# Achedmy.jl Documentation

**Achedmy.jl** is a Julia package for simulating chemical reaction network dynamics using memory-corrected equations of motion derived from the Plefka expansion. The package provides fast, accurate approximations to the exact stochastic dynamics without requiring computationally expensive Gillespie simulations.

The theory and methods are described in M. Harsh and P. Sollich, [*Dynamical Variational Theory of Stochastic Reaction Networks*](https://arxiv.org/abs/2611.25491), arXiv:2611.25491 (2026).

## Overview

Achedmy implements several approximation schemes for computing two-time response and correlation functions:

- **MAK (Mass-Action Kinetics)**: Mean-field, no memory; fastest
- **MCA (Mode Coupling Approximation)**: O(α²) perturbative expansion
- **SBR (Self-consistent Bubble Resummation)**: Single-species self-energies, ignores cross-reaction fluctuations
- **gSBR (Generalized SBR)**: Full cross-species and cross-reaction corrections (most accurate)

## Key Features

- 🚀 **Fast**: Much faster than Gillespie for accurate one and two-time quantities in the regime of small copy numbers or large intrinsic noise
- 📊 **Accurate**: Captures memory effects and fluctuations beyond mean-field
- 🔧 **Flexible**: Works with any Catalyst.jl reaction network with polynomial propensities and at most binary reactions
- 📈 **Adaptive**: Automatic time-grid refinement via KadanoffBaym.jl
- 🧮 **Complete**: Computes responses, correlations, and equal-time variances

## Quick Example

```julia
using Catalyst, Achedmy

# Define enzyme kinetics network. Achedmy reads the rates and the initial
# mean copy numbers from the network's default values.
rn = @reaction_network begin
    @species S(t)=1.0 E(t)=0.9 SE(t)=0.1 P(t)=0.0
    @parameters k1=1.0 k2=0.1 k3=1.0
    k1, S + E --> SE
    k2, SE --> S + E
    k3, SE --> P + E
end

# Set up system
structure = ReactionStructure(rn)
variables = ReactionVariables(structure, "cross")

# Solve with gSBR approximation
sol = solve_dynamics!(structure, variables,
                     selfEnergy="gSBR",
                     tmax=5.0,
                     atol=1e-3, rtol=1e-2)

# Access results
means = variables.μ         # μ[i, t]: mean copy numbers
correlations = variables.N  # N[i, j, t, t′]: two-time number-number correlations
responses = variables.R     # R[i, j, t, t′]: two-time responses
```

## Installation

```julia
using Pkg
Pkg.add("Achedmy")
```

For the latest development version, install from GitHub instead:

```julia
Pkg.add(url="https://github.com/btemoshir/Achedmy.jl")
```

## Documentation Structure

```@contents
Pages = [
    "tutorial.md",
    "theory.md",
    "examples.md",
    "api.md"
]
Depth = 2
```

## Citation

If you use Achedmy.jl in your research, please cite:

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

## How it works

![Schematic of the dynamical variational theory implemented in Achedmy.jl](assets/method_schematic.png)

**Dynamical variational theory of stochastic reaction networks** (Fig. 1 of the [paper](https://arxiv.org/abs/2611.25491); see [Mathematical Theory](@ref) for the equations).
**(a)** A reaction network, here $X_1+X_2\to X_3$, $X_3\to X_1$, $\varnothing\to X_2$, with stoichiometric matrix $S_{i\beta}=s_i^\beta-r_i^\beta$ and possibly time-dependent rates $k_\beta(\tau)$. The stochastic dynamics produces discrete copy-number trajectories $n_i(\tau)$, their means $\mu_i(\tau)$ and a time-dependent distribution $P(\mathbf{n},\tau)$. Mass-action kinetics (MAK, dashed) neglects fluctuations and, at low copy numbers, departs from the true means.
**(b)** The Doi–Peliti mapping replaces each $n_i(\tau)$ by a pair of fields $\phi_i,\tilde\phi_i$. Birth and death reactions give a Gaussian action $S_0$; all other reactions give interactions $S_{\rm int}$, scaled by $\alpha$. A Legendre transform gives the extended Plefka free energy $\Gamma$, the path integral constrained to fixed means $\mu$, two-time correlations $C$ and causal responses $R$. The interacting system ($\alpha=1$) is matched to a Gaussian system with effective fields ($\alpha=0$) that has the same $\mu$, $C$ and $R$.
**(c)** $\Gamma$ as a landscape over trajectories of $\mu$, $C$, $R$. Its slope gives the conjugate fields, and the physical dynamics sits at its stationary point, $\delta\Gamma/\delta(\mu,C,R)=0$.
**(d)** The Plefka expansion $\Gamma_\alpha=\Gamma^0+\alpha\Gamma^1+\frac{\alpha^2}{2}\Gamma^2+\cdots$ at fixed $\mu$, $C$, $R$. The effective fields tilt the Gaussian landscape $\Gamma^0$ and move its stationary point towards that of the exact $\Gamma$: partly for the MAK field, much closer for the gSBR fields.
**(e)** The effective fields carry memory: the kernel $\hat R^{\rm eff}(\tau,\tau')$ feeds the past $\tau'<\tau$ back into the dynamics at time $\tau$. The closures in Achedmy are MAK [$O(\alpha)$], MCA [$O(\alpha^2)$, a single bubble] and gSBR, which resums an infinite subseries of bubble chains (SBR is its single-species variant).
**(f)** $\mu$, $C$ and $R$ determine the effective fields, which in turn determine $\mu$, $C$ and $R$. Achedmy integrates these self-consistent two-time equations forward in time with adaptive steps, using KadanoffBaym.jl.
**(g)** The outputs: means and variances, non-stationary lagged correlations $\langle\delta n_i(\tau)\,\delta n_j(\tau')\rangle$, and self- and cross-responses $R_{ij}(\tau,\tau')$, available as `variables.μ`, `variables.N` and `variables.R` after `solve_dynamics!`. Curves in (c)–(g) are schematic.

## Author and Acknowledgments

Achedmy.jl is written by Moshir Harsh ([@btemoshir](https://github.com/btemoshir)).
The work was done at the Institute for Theoretical Physics, University of
Göttingen; current affiliation: Harvard Medical School, Harvard University.
Please report bugs and request features on the
[GitHub Issues](https://github.com/btemoshir/Achedmy.jl/issues) page.

Achedmy builds on [Catalyst.jl](https://docs.sciml.ai/Catalyst/stable/) from the
SciML ecosystem and uses
[KadanoffBaym.jl](https://nonequilibriumdynamics.github.io/KadanoffBaym.jl/stable/)
to integrate the memory equations.

## Index

```@index
```
