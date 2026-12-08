# Tests of the offline driver of the increment and circulation statistics (plan statistics.md, sections Offline
# driver and Acceptance checks; ADR-0033, ADR-0035): agreement with the online statistics of the same states,
# the selection by stride and t_start, the continuation of an existing file, the run_id check and the warning
# for unequally spaced snapshots, at N = 16 with a few snapshots.
module Statistics_offlineTests

using Test
using KernelAbstractions
using NCDatasets: NCDataset
using CompReS

const SPECTRUM = k -> k^4 * exp(-k^2 / 8)
const P = (du_par = (signed = 1:3, abs = [2.0]), Gamma = (signed = [2], abs = [2.0, 3.5]))
const L = [2π / 16, 4π / 16]
const BINS = (du_par = LinearBins(8, 30.0), Gamma = LinearBins(8, 60.0))
const PERIOD = 0.05

# A forced incompressible N = 16 simulation that writes a snapshot every PERIOD (snapshot 0 at t = 0).
function simulation(backend, outdir; T = Float64, outputs = (;))
    g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, T, backend)
    forcing = OUForcing(g, band(2, 4); ε = 1.0, τ_f = 0.2, seed = 3)
    sim = Simulation(g, Incompressible(; ν = 0.01); forcing, Δt = 0.005, outdir,
                     outputs = merge((FIELDS = Output(period = PERIOD),), outputs))
    set_initial_condition!(sim, random_velocity(g; spectrum = SPECTRUM, E_kin = 50, seed = 2))
    return sim
end

gather(dir; kwargs...) = gather_statistics(dir; p = P, l = L, bins = BINS, kwargs...)
stats(path) = read_statistics(path)
snapshot_paths(dir) = sort!(filter(startswith("snap_"), readdir(joinpath(dir, "fields"); join = false)))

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

# The running sums, counts and maxima of the files a and b are equal.
same_light(a, b) = a.n_samples == b.n_samples && a.last_step == b.last_step && same_histograms(a, b) &&
                   all(name -> a.observables[name].signed == b.observables[name].signed &&
                               a.observables[name].abs == b.observables[name].abs &&
                               a.observables[name].max == b.observables[name].max, keys(a.observables))

function run_tests(backend)
    @testset "statistics offline driver" begin
        @testset "offline agrees with online on the same states: $T" for T in (Float64, Float32)
            mktempdir() do dir
                sim = simulation(backend, dir; T,
                                 outputs = (STATISTICS = StatisticsOutput(; period = PERIOD, p = P, l = L, bins = BINS,
                                                                          mode = :medium),))
                run!(sim; t_end = 0.25)
                @test length(snapshot_paths(dir)) == 6
                path = @test_logs gather(dir; mode = :medium, t_start = PERIOD / 2, device = backend)
                @test path == joinpath(dir, "statistics_offline.nc")
                @test isfile(joinpath(dir, "statistics_offline_live.nc"))
                off, on = stats(path), stats(joinpath(dir, "statistics.nc"))
                @test off.step == on.step == 10:10:50
                @test off.index == 1:5 && off.n_samples == 5 && off.last_step == 50
                @test isapprox(off.time, on.time; rtol = T === Float64 ? 0 : 1e-6)
                @test off.attributes["run_id"] == sim.run_id
                @test off.attributes["stride"] == 1 && off.attributes["t_start"] == PERIOD / 2
                rtol = T === Float64 ? 1e-10 : 1e-4
                @test moments_agree(off, on; rtol) && same_histograms(off, on)
                @test eltype(off.observables.du_par.max) == T
                # The log holds one U_rms line per snapshot.
                log = read(joinpath(dir, "statistics_offline.log"), String)
                @test count("U_rms", log) == 5
                # The CPU agrees with the stepper device.
                if !(backend isa CPU)
                    cpu = gather(dir; mode = :medium, t_start = PERIOD / 2, device = :cpu, out = "cpu.nc")
                    @test moments_agree(stats(cpu), on; rtol) && same_histograms(stats(cpu), on)
                end
            end
        end

        @testset "stride and t_start select the snapshots" begin
            mktempdir() do dir
                run!(simulation(backend, dir); t_end = 0.25)
                r = stats(gather(dir; mode = :medium, stride = 2, t_start = 0.09, device = backend))
                @test r.step == [20, 40] && r.index == [2, 4] && r.n_samples == 2
                r = stats(gather(dir; mode = :medium, stride = 3, out = "s3.nc", device = backend))
                @test r.step == [0, 30] && r.index == [0, 3]
                # Another stride or t_start on the existing file throws.
                @test_throws ArgumentError gather(dir; mode = :medium, stride = 1, t_start = 0.09, device = backend)
                @test_throws ArgumentError gather(dir; mode = :medium, stride = 2, t_start = 0.0, device = backend)
                @test_throws ArgumentError gather(dir; stride = 2, t_start = 0.09, device = backend)
                # No snapshot at or after t_start throws.
                @test_throws ArgumentError gather(dir; t_start = 1.0, out = "none.nc", device = backend)
            end
        end

        @testset "a second call adds only the new snapshots" begin
            mktempdir() do dir
                sim = simulation(backend, dir)
                run!(sim; t_end = 0.15)
                n_first = length(snapshot_paths(dir))
                for stride in (1, 2)
                    r = stats(gather(dir; mode = :medium, stride, out = "inc$stride.nc", device = backend))
                    @test r.n_samples == length(1:stride:n_first)
                end
                run!(sim; t_end = 0.25)
                # The continued segment repeats the snapshot of step 30; the selection drops the copy.
                @test n_first == 4 && length(snapshot_paths(dir)) == 7
                for stride in (1, 2)
                    a = stats(gather(dir; mode = :medium, stride, out = "inc$stride.nc", device = backend))
                    b = stats(gather(dir; mode = :medium, stride, out = "all$stride.nc", device = backend))
                    @test a.step == b.step == collect(0:10:50)[1:stride:end]
                    @test same_light(a, b)
                    # A third call without new snapshots adds nothing.
                    @test stats(gather(dir; mode = :medium, stride, out = "inc$stride.nc", device = backend)).step == a.step
                end
            end
        end

        @testset "another run_id throws" begin
            mktempdir() do dir
                run!(simulation(backend, dir); t_end = 0.1)
                gather(dir; device = backend)
                names = snapshot_paths(dir)
                NCDataset(ds -> ds.attrib["run_run_id"] = "another run", joinpath(dir, "fields", names[end]), "a")
                # Snapshots of two runs in one selection.
                @test_throws ArgumentError gather(dir; out = "mixed.nc", device = backend)
                for name in names
                    NCDataset(ds -> ds.attrib["run_run_id"] = "another run", joinpath(dir, "fields", name), "a")
                end
                @test_throws ArgumentError gather(dir; device = backend)
                @test stats(gather(dir; out = "other.nc", device = backend)).attributes["run_id"] == "another run"
            end
        end

        @testset "unequally spaced snapshots warn" begin
            mktempdir() do dir
                run!(simulation(backend, dir); t_end = 0.2)
                rm(joinpath(dir, "fields", "snap_000002.nc"))
                r = @test_logs (:warn, r"not equally spaced") gather(dir; device = backend)
                @test stats(r).n_samples == 4
            end
        end
    end
end

end
