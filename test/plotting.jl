# Tests of the plotting extensions (WP-15, ADR-0012, ADR-0029): each plotting function returns a figure in
# CompReSMakieExt (through CairoMakie) and CompReSPlotsExt (through Plots with the headless GR backend), and
# animate_snapshots writes a file; plot_statistics (Makie only) plots a light and a medium statistics file and
# updates its panels in watch mode. Plotting runs on the CPU, so the tests run on the CPU backend only.
module PlottingTests

ENV["GKSwstype"] = "100"   # GR without a display

using Test
using CompReS
import CairoMakie
import Plots

# A tiny incompressible and a tiny compressible crossed Kolmogorov run with all three output classes.
function tiny_run(dir; compressible)
    g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16)
    model = compressible ? Compressible(; eos = Isothermal(cs = 5), μ = 0.05, ζ = 0) : Incompressible(; ν = 0.05)
    sim = Simulation(g, model; Δt = 0.01, outdir = dir,
                     outputs = (GLOBAL = Output(period = 0.02), SPECTRAL = Output(period = 0.05),
                                FIELDS = Output(period = 0.05)))
    ic = crossed_kolmogorov(g; A1 = 1, k1 = 1, A2 = 1, k2 = 2)
    set_initial_condition!(sim, compressible ? merge(ic, uniform_density(g)) : ic)
    run!(sim; t_end = 0.15)
    return dir
end

# A statistics file of mode `mode` and its live file in `dir`, with `n` samples of a field of three modes whose
# amplitudes depend on the sample; returns the open file and what write_sample! needs to add a sample.
function statistics_files(dir; mode, n = 2)
    g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16)
    sw = StatisticsWorkspace(g; p = (du_par = (signed = 1:4, abs = [1.0, 2.0]), Gamma = (signed = [2],)),
                             l = [2π / 16, 4π / 16], bins = (du_par = LinearBins(200, 6.0), Gamma = LinearBins(200, 6.0)))
    acc = StatisticsAccumulator(sw)
    parameters = Dict{String,Any}("float_type" => "Float64", "model" => Dict{String,Any}("type" => "IncompressibleModel"))
    sf = create_statistics(joinpath(dir, "statistics.nc"), acc; mode, parameters,
                           live = joinpath(dir, "statistics_live.nc"))
    for k in 1:n
        write_sample!(sf, acc, sw, g, k)
    end
    return sf, acc, sw, g
end

function write_sample!(sf, acc, sw, g, k)
    ux = zeros(ComplexF64, 9, 16)
    uy = zeros(ComplexF64, 9, 16)
    ux[2, 1] = (1 + k / 4) / 2
    ux[3, 2] = cis(0.3k) * 0.6 / 2
    uy[1, 3] = uy[1, 15] = 0.5k / 2
    sample_statistics!(acc, enforce_hermitian!(ux, g), enforce_hermitian!(uy, g), sw)
    write_statistics!(sf, acc; time = 0.1k, step = 10k, index = k)
    return sf
end

# Title of the first axis of a Makie figure.
first_title(fig) = only(filter(c -> c isa CairoMakie.Axis, fig.content[1:1])).title[]

function run_tests(backend)
    Main.is_cpu(backend) || return
    @testset "plotting" begin
        @testset "vorticity of a snapshot" begin
            mktempdir() do dir
                tiny_run(dir; compressible = false)
                # The crossed Kolmogorov flow has ω = -A₁k₁ cos(k₁y) + A₂k₂ cos(k₂x); after the start time the
                # nonlinear term changes it, so the check uses snapshot 0.
                (; x, y, values) = CompReS.snapshot_field(joinpath(dir, "fields", "snap_000000.nc"), :omega)
                @test values ≈ [-cos(yj) + 2cos(2xi) for xi in x, yj in y] atol = 1e-12
                @test CompReS.color_range(:omega, 0.0, 0.0) == ((-1.0, 1.0), true)
            end
        end
        @testset "both extensions loaded: library is required" begin
            mktempdir() do dir
                tiny_run(dir; compressible = false)
                @test_throws ArgumentError plot_field(dir)
            end
        end
        @testset "plot_statistics" begin
            for mode in (:light, :medium)
                mktempdir() do dir
                    sf, = statistics_files(dir; mode)
                    close(sf)
                    for file in ("statistics_live.nc", "statistics.nc"), kind in (:signed, :abs)
                        fig = plot_statistics(dir; observable = :du_par, l = 0.4, kind, file, library = :Makie)
                        @test fig isa CairoMakie.Figure
                        # The medium file adds the panel of the running moments.
                        @test count(c -> c isa CairoMakie.Axis, fig.content) == (mode === :medium ? 3 : 2)
                    end
                    d = CompReS.statistics_plot_data(dir, "statistics_live.nc", :du_par, 0.4, [2, 4], :signed)
                    @test d.l ≈ 2π / 16
                    @test d.p == [2, 4]
                    @test d.n_samples == 2
                    @test all(r -> abs(r - 1) < 0.05, d.ratio)
                    @test all(g -> maximum(abs, g) ≈ 1, d.density)
                    a = CompReS.statistics_plot_data(joinpath(dir, "statistics.nc"), "", :du_par, 0.8, nothing, :abs)
                    @test a.p == [1.0, 2.0] && a.l ≈ 4π / 16
                    if mode === :medium
                        @test a.running.n == [1, 2] && all(v -> v[end] ≈ 1, a.running.values)
                    else
                        @test a.running === nothing
                    end
                    @test plot_statistics(joinpath(dir, "statistics.nc"); observable = :Gamma, l = 0.2, library = :Makie) isa
                          CairoMakie.Figure
                    @test_throws ArgumentError plot_statistics(dir; observable = :du_perp, l = 0.4, library = :Makie)
                    @test_throws ArgumentError plot_statistics(dir; observable = :du_par, l = 0.4, p = [7], library = :Makie)
                    @test_throws ArgumentError plot_statistics(dir; observable = :du_par, l = 0.4, kind = :odd, library = :Makie)
                    @test_throws ArgumentError plot_statistics(dir; observable = :du_par, l = 0.4, library = :Plots)
                end
            end
            @testset "watch mode" begin
                mktempdir() do dir
                    sf, acc, sw, g = statistics_files(dir; mode = :medium)
                    fig = plot_statistics(dir; observable = :du_par, l = 0.4, watch = 0.1, library = :Makie)
                    @test occursin("2 samples", first_title(fig))
                    write_sample!(sf, acc, sw, g, 3)
                    for _ in 1:100
                        occursin("3 samples", first_title(fig)) && break
                        sleep(0.1)
                    end
                    @test occursin("3 samples", first_title(fig))
                    @test count(c -> c isa CairoMakie.Axis, fig.content) == 3
                    @test stop_watch(fig) >= 1
                    @test isempty(CompReS.PLOT_WATCHES)
                    @test stop_watch(fig) == 0
                    close(sf)
                end
            end
        end
        @testset "$library, compressible = $compressible" for library in (:Makie, :Plots), compressible in (false, true)
            figure_type = library === :Makie ? CairoMakie.Figure : Plots.Plot
            mktempdir() do dir
                tiny_run(dir; compressible)
                field_plot = plot_field(dir; library)
                @test field_plot isa figure_type
                @test plot_field(joinpath(dir, "fields", "snap_000001.nc"); field = :ux, library) isa figure_type
                compressible && (@test plot_field(dir; field = :rho, library) isa figure_type)
                spectrum_plot = plot_spectrum(dir; library)
                @test spectrum_plot isa figure_type
                if library === :Makie
                    heatmap = only(p for p in first(field_plot.content).scene.plots if p isa CairoMakie.Heatmap)
                    gradient = heatmap.colormap[]
                    RGB = CairoMakie.RGBf
                    axis = first(spectrum_plot.content)
                    @test axis.xminorticksvisible[] && axis.yminorticksvisible[]
                    @test axis.xminorticks[].n == axis.yminorticks[].n == 9
                else
                    gradient = first(field_plot.series_list)[:fillcolor]
                    RGB = Plots.RGB{Float32}
                    @test spectrum_plot[1][:xaxis][:minorticks] == spectrum_plot[1][:yaxis][:minorticks] == 9
                end
                @test RGB(gradient[0.18]) ≈ RGB(124 / 255, 157 / 255, 150 / 255)
                @test RGB(gradient[0.5]) ≈ RGB(30 / 255, 31 / 255, 41 / 255)
                @test RGB(gradient[0.8]) ≈ RGB(219 / 255, 19 / 255, 167 / 255)
                snapshot = joinpath(dir, "fields", "snap_000000.nc")
                (; values) = CompReS.snapshot_field(snapshot, :omega)
                pixels = plot_field(snapshot; pixels = true, library)
                @test size(pixels) == reverse(size(values))
                limit = maximum(abs, values)
                expected = [gradient[0.5 + values[i, j] / (2 * limit)]
                            for j in reverse(axes(values, 2)), i in axes(values, 1)]
                @test all(isapprox.(pixels, expected))
                png = joinpath(dir, "pixels.png")
                CairoMakie.save(png, pixels)
                @test size(CairoMakie.Makie.FileIO.load(png)) == size(pixels)
                @test plot_spectrum(joinpath(dir, "spectral.nc"); names = (:E_kin_inc_k,), time = 0.05, library) isa
                      figure_type
                @test plot_global(dir; library) isa figure_type
                @test plot_global(joinpath(dir, "global.nc"); names = (:E_kin, :Z), library) isa figure_type
                @test_throws ArgumentError plot_spectrum(dir; names = (:Pi_kin,), library)
                @test_throws ArgumentError plot_field(dir; field = :pressure, library)
                for name in ("anim.mp4", "anim.gif")
                    output = joinpath(dir, name)
                    @test animate_snapshots(dir, output; framerate = 5, library) == output
                    @test filesize(output) > 0
                end
            end
        end
    end
end

end
