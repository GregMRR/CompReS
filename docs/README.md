<!-- verified: 878a7cb 2026-12-10 -->
# CompReS documentation

- [Getting started](src/getting_started.md)
- [Equations and conventions](src/equations.md)
- [Output format and restart](src/output.md)
- [Increment and circulation statistics](src/statistics.md)
- [Tests, GPU backends, and benchmarks](src/tests_and_gpu.md)
- [API reference](src/api.md)
- [Work plan and open items](../PLAN.md)

Build the documentation with `julia --project=docs docs/make.jl`.
Documenter.jl expands the API docstrings and the architecture decision record index in the built site.
