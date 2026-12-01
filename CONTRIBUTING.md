# Contributing to Achedmy.jl

Contributions are welcome. Please report bugs and request features on the
[GitHub Issues](https://github.com/btemoshir/Achedmy.jl/issues) page.

## Development Setup

Achedmy needs Julia 1.12 or later. Clone the repository, install its
dependencies and run the tests:

```bash
git clone https://github.com/btemoshir/Achedmy.jl.git
cd Achedmy.jl
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

To use your checkout from another environment:

```julia
using Pkg
Pkg.develop(path="/path/to/Achedmy.jl")
```

## Package Structure

```
Achedmy.jl/
├── src/
│   ├── Achedmy.jl              # Main module
│   ├── Cmn.jl                  # Coefficient calculations (c_mn)
│   ├── SelfEnergy.jl           # Self-energy Σ computations
│   ├── Struct.jl               # ReactionStructure type definitions
│   ├── BlockOp.jl              # Block operator definitions
│   ├── Dynamics.jl             # Runs the dynamics and integrates the self-energies
│   └── Var.jl                  # ReactionVariables type definitions
├── test/
│   ├── runtests.jl             # Main test suite entry point
│   ├── test_structure.jl       # Tests for ReactionStructure
│   ├── test_variables.jl       # Tests for ReactionVariables
│   ├── test_dynamics.jl        # Tests for solve_dynamics!
│   └── test_readme.jl          # Runs the README's code blocks
├── docs/
│   ├── Project.toml            # Documentation environment
│   ├── make.jl                 # Documenter build script
│   └── src/                    # Documentation pages
├── examples/
│   ├── Project.toml            # Environment for the notebooks
│   ├── enzyme_kinetics.ipynb
│   ├── gene_regulation.ipynb
│   └── SIR_infection_dynamics.ipynb
├── extras/
│   └── other_dynamics/
│       ├── cheMASTER/          # Master equation solver (Python)
│       └── emre/               # EMRE/LNA solver (Python)
├── .github/
│   └── workflows/
│       ├── CI.yml              # Tests and documentation
│       └── TagBot.yml          # Tags and GitHub releases for registered versions
├── LICENSE                     # MIT License
├── Project.toml                # Package dependencies
└── README.md
```

- **`Achedmy.jl`**: main entry point, exports the primary functions
- **`Struct.jl`**: parses Catalyst reactions into stoichiometry matrices, rates, etc.
- **`Var.jl`**: storage for means, correlations, responses, self-energies and all other dynamic variables
- **`SelfEnergy.jl`**: core algorithm, computes the memory kernels Σ
- **`Dynamics.jl`**: integrates the two-time equations with the KadanoffBaym.jl solvers
- **`BlockOp.jl`**: block operators for efficient matrix operations
- **`Cmn.jl`**: helper functions for the coefficient calculations

The [internal functions](https://btemoshir.github.io/Achedmy.jl/stable/api/#Internal-Functions)
section of the API reference maps each approximation method to its
self-energy function.

## Tests

Run the full test suite from the repository root:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

To run a single test file:

```julia
using Pkg
Pkg.activate(".")
using Test, Achedmy, Catalyst, LinearAlgebra  # runtests.jl normally loads these
include("test/test_structure.jl")
```

The test suite covers:
- module loading and exports
- reaction network structure creation (birth-death, gene regulation, enzyme kinetics)
- variable initialization (cross and single response)
- dynamics for all methods (MAK, MCA, SBR, gSBR), including their self-energies
- physical constraints (non-negative means and variances)
- the effect of the solver tolerances and the `verbose` keyword
- the README examples: `test/test_readme.jl` runs every ```` ```julia ```` block
  in the README. Mark a block that must not run (e.g. `Pkg` commands) by putting
  `<!-- readme-test: skip -->` on the line just above it.

To add tests for a new feature, create `test/test_newfeature.jl`, add
`include("test_newfeature.jl")` to `test/runtests.jl`, and group the tests in
`@testset` blocks:

```julia
using Test

@testset "New Feature Tests" begin
    @test 1 + 1 == 2
    @test_throws ErrorException error("expected error")
end
```

## Continuous Integration

GitHub Actions (`.github/workflows/CI.yml`) runs the tests on Julia 1.12 and the
latest release on Ubuntu, macOS and Windows, and builds the documentation. A
push to `main` deploys the development docs; a release tag deploys the stable
docs.

## Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a pull request

## Roadmap

- [ ] Implement proper handling of initial correlations $C_{ij}(0,0)$
- [ ] Implement the `Correlation` symmetry type for the `"cross"` correlation `C`
- [ ] Add GPU acceleration for large systems
- [ ] Extend to time-dependent parameters
- [ ] Add more benchmark examples
- [ ] Create a Python wrapper for broader accessibility
- [ ] Optimize memory allocation in two-time loops
