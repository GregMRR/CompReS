# Entry point of the CompReS package: each source file is included in dependency order, followed by its exports.
"""
    CompReS

Pseudospectral solver for forced-dissipated 2D turbulence, compressible (low Mach) and
incompressible, on CPU threads, NVIDIA GPUs and AMD GPUs.
"""
module CompReS

using KernelAbstractions
using AbstractFFTs: plan_rfft, plan_brfft
using FFTW: FFTW
using LinearAlgebra: mul!
using Random: Xoshiro, randn!
using NCDatasets: NCDataset, defDim, defVar, dimnames, sync
using TimerOutputs: TimerOutput, @timeit, print_timer, reset_timer!
using TOML: TOML
using UUIDs: uuid4

export CPU

include("grid.jl")
export Grid

include("transforms.jl")
export Transforms, to_spectral!, to_physical!, truncate!, ∂x!, ∂y!, helmholtz_split!, project_solenoidal!,
    enforce_hermitian!

include("eos.jl")
export Isothermal, Polytropic, convert_float, pressure, enthalpy, internal_energy, sound_speed²,
    density_from_enthalpy

include("state.jl")
export State, Workspace

include("initial_conditions.jl")
export random_velocity, kolmogorov, crossed_kolmogorov, uniform_density

include("linear.jl")
export LargeScaleDissipation, Incompressible, Compressible, linear_rates, linear_tendency!, propagate!

include("nonlinear_incompressible.jl")
export Problem, NoForcing, rhs!

include("forcing.jl")
export band, modes, support, KolmogorovForcing, OUForcing, RandomPhaseForcing, FixedAmplitudeForcing, mode_count

include("nonlinear_compressible.jl")

include("diagnostics/registry.jl")
export Diagnostic, register_diagnostic!, select_diagnostics, default_diagnostics, record_injection!

include("diagnostics/incompressible.jl")
include("diagnostics/compressible.jl")

include("timestepping.jl")
export RungeKuttaScheme, Euler, RK2, SSPRK3, RK4, step!

include("balanced_density.jl")
export balanced_density

include("statistics/observables.jl")
include("statistics/bins.jl")
include("statistics/core.jl")
include("statistics/reduction.jl")
export StatObservable, ParallelIncrement, TransverseIncrement, Circulation, directions, multipliers,
    observable_field!, register_observable!, StatBins, LinearBins, LogBins, ExplicitBins, bin_edges, separations,
    StatisticsWorkspace, StatisticsAccumulator, ObservableAccumulator, sample_statistics!

include("io.jl")
export Output, selected_diagnostics, parameters, write_parameters, open_global, write_global!, open_spectral,
    write_spectral!, write_snapshot, read_snapshot!
export read_velocity!, snapshot_grid, read_run_id

include("statistics/storage.jl")
export StatisticsFile, create_statistics, write_statistics!, continue_statistics, read_statistics

include("statistics/online.jl")
export StatisticsOutput

include("statistics/offline.jl")
export gather_statistics

include("statistics/bins_estimate.jl")
export estimate_bins, write_bins, read_bins

include("simulation.jl")
export Simulation, set_initial_condition!, run!, restart!

include("plotting.jl")
export plot_field, plot_spectrum, plot_global, animate_snapshots, plot_statistics, stop_watch

end
