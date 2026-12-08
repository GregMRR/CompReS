# Tests of the online driver of the increment and circulation statistics (plan statistics.md, sections Online
# driver, Sampling period check, Final snapshot and Restart rule; ADR-0033, ADR-0035): sample times on the
# period grid, the live file, the unchanged GLOBAL and SPECTRAL files, restart and continuation rules, the
# final snapshot, the period warning and the :cpu_async device, at N = 16 with a few samples.
#
# The :cpu_async test needs a CUDA GPU and two threads: `julia -t 2 --project=test test/runtests.jl
# statistics_online`, or `julia -t 2 --project -e 'using Pkg; Pkg.test()'` (Pkg.test passes the thread count
# of the calling session to the test process). With one thread it is skipped with a message.
module Statistics_onlineTests

using Test
using KernelAbstractions
using NCDatasets: NCDataset
using CompReS

const SPECTRUM = k -> k^4 * exp(-k^2 / 8)
const P = (du_par = (signed = 1:3, abs = [2.0]), Gamma = (signed = [2], abs = [2.0, 3.5]))
const BINS = (du_par = LinearBins(8, 30.0), Gamma = LinearBins(8, 60.0))
const PERIOD = 0.05

model_of(compressible) =
    compressible ? Compressible(; eos = Isothermal(cs = 10), μ = 0.01, ζ = 0.005) : Incompressible(; ν = 0.01)

statistics(; period = PERIOD, kwargs...) = StatisticsOutput(; period, p = P, l = [2π / 16, 4π / 16], bins = BINS, kwargs...)

# A forced N = 16 simulation with U_rms ≈ 10, so that T_eddy = 2π/(k̄_f U_rms) ≈ 0.2 and PERIOD lies in
# [0.1, 1]·T_eddy. `fresh = false` leaves the state at rest, for a restart.
function simulation(backend, outdir; T = Float64, Δt = 0.005, compressible = false, E_kin = 50, fresh = true,
                    forced = true, kwargs...)
    g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, T, backend)
    forcing = forced ? OUForcing(g, band(2, 4); ε = 1.0, τ_f = 0.2, seed = 3) : CompReS.NoForcing()
    sim = Simulation(g, model_of(compressible); forcing, Δt, outdir, kwargs...)
    fresh && set_initial_condition!(sim, random_velocity(g; spectrum = SPECTRUM, E_kin, seed = 2))
    return sim
end

snapshots(outdir) = sort!(filter(startswith("snap_"), readdir(joinpath(outdir, "fields"))))
snapshot_step(outdir, name) = NCDataset(ds -> Int(ds["n"][]), joinpath(outdir, "fields", name))
stats(outdir, file = "statistics.nc") = read_statistics(joinpath(outdir, file))

# Each moment of a and b agrees to atol = rtol·σ^p, with σ² the moment ⟨|f|²⟩ of a at each separation.
function moments_agree(a, b; rtol)
    for name in keys(a.observables)
        oa, ob = a.observables[name], b.observables[name]
        σ = sqrt.(oa.abs[findfirst(==(2.0), oa.p_abs), :])
        for (ps, ma, mb) in ((oa.p_signed, oa.signed, ob.signed), (oa.p_abs, oa.abs, ob.abs)), (q, p) in enumerate(ps),
            li in eachindex(σ)
            abs(ma[q, li] - mb[q, li]) <= rtol * σ[li]^p || return false
        end
    end
    return true
end

same_histograms(a, b) = all(name -> a.observables[name].hist == b.observables[name].hist &&
                                    a.observables[name].under == b.observables[name].under &&
                                    a.observables[name].over == b.observables[name].over, keys(a.observables))

# All variables of a NetCDF file, for a comparison of the data.
variables(path) = NCDataset(ds -> Dict(name => Array(ds[name]) for name in keys(ds)), path)

function run_tests(backend)
    @testset "statistics online driver" begin
        @testset "argument checks" begin
            @test_throws ArgumentError StatisticsOutput(; period = 0.1)
            @test_throws ArgumentError statistics(; period = 0)
            @test_throws ArgumentError statistics(; mode = :full)
            @test_throws ArgumentError statistics(; device = :gpu)
            @test_throws ArgumentError statistics(; t_start = -1)
            @test_throws ArgumentError statistics(; n_l = 1, l = nothing)
            @test_throws ArgumentError StatisticsOutput(; period = 0.1, p = (du_par = (signed = [0],),), bins = BINS)
            mktempdir() do dir
                @test_throws ArgumentError simulation(backend, dir; outputs = (STATISTICS = Output(period = 0.1),))
                @test_throws ArgumentError simulation(backend, dir; outputs = (GLOBAL = statistics(),))
                # Edges for an observable that p selects are required.
                @test_throws ArgumentError simulation(backend, dir; outputs = (STATISTICS = StatisticsOutput(;
                    period = 0.1, p = P, l = [2π / 16], bins = (du_par = LinearBins(8, 30.0),)),))
                if Threads.nthreads() < 2
                    @test_throws ArgumentError statistics(; device = :cpu_async)
                elseif backend isa CPU
                    @test_throws ArgumentError simulation(backend, dir; outputs = (STATISTICS = statistics(; device = :cpu_async),))
                end
                # The statistics scratch is a Workspace field only for device = :stepper.
                @test simulation(backend, dir).workspace.statistics === nothing
                ws = simulation(backend, dir; outputs = (STATISTICS = statistics(),)).workspace
                @test size(ws.statistics) == (9, 16) && eltype(ws.statistics) == ComplexF64
            end
        end

        @testset "samples on the period grid, live file, final snapshot: $T" for T in (Float64, Float32)
            mktempdir() do dir
                sim = simulation(backend, dir; T, outputs = (STATISTICS = statistics(; mode = :medium),))
                @test_logs run!(sim; t_end = 0.25)
                @test sort!(readdir(dir)) == ["fields", "params.toml", "run.log", "statistics.nc", "statistics_live.nc"]
                r = stats(dir)
                Δt = Float64(T(0.005))
                @test r.n_samples == 5 && r.last_step == 50 && r.last_index == 5
                @test r.step == 10:10:50 && r.index == 1:5 && r.time == (10:10:50) .* Δt
                @test r.attributes["run_id"] == sim.run_id && r.attributes["period"] == PERIOD
                live = stats(dir, "statistics_live.nc")
                @test live.mode === :light && live.n_samples == 5 && live.last_step == 50
                @test live.observables.du_par.signed == r.observables.du_par.signed
                # The run ends at t_end with a snapshot of its last step.
                @test snapshots(dir) == ["snap_000000.nc"] && snapshot_step(dir, "snap_000000.nc") == 50
                @test occursin("statistics: medium mode", read(joinpath(dir, "run.log"), String))
                @test eltype(r.observables.du_par.max) == T
            end
        end

        @testset "compressible model" begin
            mktempdir() do dir
                sim = simulation(backend, dir; compressible = true, E_kin = 2,
                                 outputs = (STATISTICS = statistics(; period = 0.25),))
                @test_logs run!(sim; t_end = 0.5)
                @test stats(dir).n_samples == 2
            end
        end

        @testset "global.nc and spectral.nc are identical with and without STATISTICS" begin
            mktempdir() do dir
                outputs = (GLOBAL = Output(period = 0.025), SPECTRAL = Output(period = PERIOD))
                run!(simulation(backend, joinpath(dir, "plain"); outputs); t_end = 0.25)
                run!(simulation(backend, joinpath(dir, "stat"); outputs = merge(outputs, (STATISTICS = statistics(),)));
                     t_end = 0.25)
                for file in ("global.nc", "spectral.nc")
                    a, b = variables(joinpath(dir, "plain", file)), variables(joinpath(dir, "stat", file))
                    @test keys(a) == keys(b)
                    @test all(name -> isequal(a[name], b[name]), keys(a))
                end
            end
        end

        @testset "a continued run gives the statistics of an uninterrupted run" begin
            mktempdir() do dir
                outputs = (STATISTICS = statistics(; mode = :medium),)
                run!(simulation(backend, joinpath(dir, "straight"); outputs); t_end = 0.25)
                split = joinpath(dir, "split")
                run!(simulation(backend, split; outputs); t_end = 0.12)
                @test stats(split).index == 1:2 && snapshot_step(split, "snap_000000.nc") == 24
                resumed = simulation(backend, split; outputs, fresh = false)
                restart!(resumed, joinpath(split, "fields", "snap_000000.nc"))
                run!(resumed; t_end = 0.25)
                a, b = stats(split), stats(joinpath(dir, "straight"))
                @test a.step == b.step == 10:10:50 && a.index == 1:5 && a.n_samples == 5
                @test moments_agree(a, b; rtol = 1e-9) && same_histograms(a, b)
            end
        end

        @testset "a continuation with another Δt neither loses nor repeats a period multiple" begin
            mktempdir() do dir
                outputs = (STATISTICS = statistics(; mode = :medium),)
                run!(simulation(backend, dir; outputs); t_end = 0.12)
                resumed = simulation(backend, dir; outputs, Δt = 0.003, fresh = false)
                restart!(resumed, joinpath(dir, "fields", "snap_000000.nc"))
                run!(resumed; t_end = 0.25)
                r = stats(dir)
                @test r.index == 1:5
                @test r.step == [10, 20, 34, 51, 67]
                @test r.time ≈ [0.05, 0.1, 0.15, 0.201, 0.249]
            end
        end

        @testset "restart from an earlier snapshot: light and medium reject, heavy rebuilds" begin
            mktempdir() do dir
                for mode in (:light, :medium, :heavy)
                    out = joinpath(dir, String(mode))
                    outputs = (FIELDS = Output(period = 0.1), STATISTICS = statistics(; mode))
                    run!(simulation(backend, out; outputs); t_end = 0.25)
                    @test snapshots(out) == ["snap_000000.nc", "snap_000001.nc", "snap_000002.nc", "snap_000003.nc"]
                    resumed = simulation(backend, out; outputs, fresh = false)
                    restart!(resumed, joinpath(out, "fields", "snap_000001.nc"))
                    @test resumed.state.n == 20
                    if mode === :heavy
                        straight = stats(out)
                        run!(resumed; t_end = 0.25)
                        r = stats(out)
                        @test r.step == 10:10:50 && r.index == 1:5 && r.n_samples == 5
                        @test moments_agree(r, straight; rtol = 1e-9) && same_histograms(r, straight)
                    else
                        @test_throws ArgumentError run!(resumed; t_end = 0.25)
                        @test stats(out).n_samples == 5
                    end
                end
            end
        end

        @testset "another run_id throws" begin
            mktempdir() do dir
                sim = simulation(backend, dir; outputs = (STATISTICS = statistics(),))
                run!(sim; t_end = 0.1)
                sim.run_id = "another run"
                @test_throws ArgumentError run!(sim; t_end = 0.2)
            end
        end

        @testset "t_start > 0 skips the earlier period multiples" begin
            mktempdir() do dir
                run!(simulation(backend, dir; outputs = (STATISTICS = statistics(; mode = :medium, t_start = 0.15),));
                     t_end = 0.25)
                r = stats(dir)
                @test r.index == 3:5 && r.step == 30:10:50
                @test r.attributes["t_start"] == 0.15
            end
        end

        @testset "a segment without steps writes no second snapshot" begin
            mktempdir() do dir
                outputs = (STATISTICS = statistics(),)
                sim = simulation(backend, dir; outputs)
                run!(sim; t_end = 0.1)
                @test snapshots(dir) == ["snap_000000.nc"]
                run!(sim; t_end = 0.1)
                @test snapshots(dir) == ["snap_000000.nc"]
                resumed = simulation(backend, dir; outputs, fresh = false)
                restart!(resumed, joinpath(dir, "fields", "snap_000000.nc"))
                run!(resumed; t_end = 0.1)
                @test snapshots(dir) == ["snap_000000.nc"]
                # A walltime stop at the first step of a continued run.
                stopped = simulation(backend, dir; outputs, fresh = false, max_walltime = 0)
                restart!(stopped, joinpath(dir, "fields", "snap_000000.nc"))
                run!(stopped; t_end = 0.25)
                @test snapshots(dir) == ["snap_000000.nc"] && stopped.state.n == 20
                @test stats(dir).n_samples == 2
            end
        end

        @testset "sampling period check" begin
            mktempdir() do dir
                # T_eddy ≈ 0.2: the period 0.005 is too short; the run warns once.
                sim = simulation(backend, joinpath(dir, "short"); outputs = (STATISTICS = statistics(; period = 0.005),))
                @test_logs (:warn, r"statistics period 0.005 lies outside") run!(sim; t_end = 0.015)
                @test stats(joinpath(dir, "short")).n_samples == 3
                # The next segment warns again.
                @test_logs (:warn, r"statistics period") run!(sim; t_end = 0.025)
                # Without forcing, no check.
                sim = simulation(backend, joinpath(dir, "free"); forced = false,
                                 outputs = (STATISTICS = statistics(; period = 0.005),))
                @test_logs run!(sim; t_end = 0.015)
            end
        end

        @testset ":cpu_async agrees with :stepper" begin
            if backend isa CPU
                # The :cpu_async device needs a GPU stepper (see "argument checks").
            elseif Threads.nthreads() < 2
                @info "skipped the :cpu_async test: it needs 2 threads (julia -t 2)"
                @test_skip false
            else
                mktempdir() do dir
                    for device in (:stepper, :cpu_async)
                        sim = simulation(backend, joinpath(dir, String(device));
                                         outputs = (STATISTICS = statistics(; mode = :medium, device),))
                        device === :cpu_async && @test sim.workspace.statistics === nothing
                        run!(sim; t_end = 0.25)
                    end
                    a, b = stats(joinpath(dir, "cpu_async")), stats(joinpath(dir, "stepper"))
                    @test a.step == b.step == 10:10:50 && a.index == 1:5
                    @test moments_agree(a, b; rtol = 1e-10) && same_histograms(a, b)
                    @test occursin("STATISTICS wait", read(joinpath(dir, "cpu_async", "run.log"), String))
                end
            end
        end
    end
end

end
