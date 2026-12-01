# Run the README's ```julia blocks, in order, as one script in a temporary folder,
# so the README examples can't silently break. A block preceded by the line
# `<!-- readme-test: skip -->` is not run (Pkg commands, code that needs the repo
# checkout). Non-Julia blocks (```bash, ```text, ```math) are never run.
@testset "README examples" begin
    # Windows checkouts may have CRLF line endings; the pattern below expects \n
    readme = replace(read(joinpath(@__DIR__, "..", "README.md"), String), "\r\n" => "\n")
    blocks = [m[2] for m in eachmatch(r"(<!-- readme-test: skip -->\n)?```julia\n(.*?)```"s, readme)
              if m[1] === nothing]
    @test !isempty(blocks)  # at least the Quick Start

    mktempdir() do dir
        path = joinpath(dir, "readme_examples.jl")
        write(path, join(blocks, "\n"))
        # A fresh module, so the examples see only what they load themselves
        cd(() -> Base.include(Module(:ReadmeExamples), path), dir)
    end
end
