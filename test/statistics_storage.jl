# Tests of the storage of the increment and circulation statistics (plan statistics.md, sections Storage, Live
# file and Restart rule): layout per mode, equal totals, heavy-mode rebuild, continuation checks, live file and
# the normalisation of read_statistics, at N = 16 with a few samples of known fields.
module Statistics_storageTests

using Test
using KernelAbstractions
using NCDatasets
using CompReS

device(backend, a) = copyto!(KernelAbstractions.allocate(backend, eltype(a), size(a)), a)

# Spectral velocity of sample k: three modes set in spectral space, amplitudes and phases depending on k.
function sample_fields(g::Grid{T}, k) where {T}
    ux = zeros(Complex{T}, g.Nx ÷ 2 + 1, g.Ny)
    uy = zeros(Complex{T}, g.Nx ÷ 2 + 1, g.Ny)
    ux[2, 1] = (1 + k / 4) / 2                      # (1 + k/4) cos x
    ux[3, 2] = cis(T(0.3k)) * T(0.6) / 2             # 0.6 cos(2x + y + 0.3k)
    uy[1, 3] = uy[1, g.Ny - 1] = T(0.5k) / 2         # 0.5k cos 2y
    return (ux = enforce_hermitian!(device(g.backend, ux), g), uy = enforce_hermitian!(device(g.backend, uy), g))
end

const P = (du_par = (signed = 1:3, abs = [0.5, 2.0]), Gamma = (signed = [2],))
bins() = (du_par = [LinearBins(4, 5.0), LinearBins(8, 5.0)], Gamma = LogBins(3, 0.01, 50.0))

function workspace(g; p = P, l = [2π / 16, 4π / 16], b = bins())
    sw = StatisticsWorkspace(g; p, l, bins = b)
    return sw, StatisticsAccumulator(sw)
end

params(; T = "Float64", ν = 1e-3, Nx = 16, seed = 7, run_id = "run-A", dt = 0.01) =
    Dict{String,Any}("float_type" => T, "model" => Dict{String,Any}("type" => "IncompressibleModel", "ν" => ν),
                     "grid" => Dict{String,Any}("type" => "Grid", "Lx" => 2π, "Nx" => Nx),
                     "forcing" => Dict{String,Any}("type" => "WhiteForcing", "seed" => seed, "on" => true),
                     "run" => Dict{String,Any}("run_id" => run_id, "dt" => dt))

const SETTINGS = (period = 0.1, t_start = 0.0)

# Add the samples ks to acc and to the file sf: sample k at time 0.1k, step 10k, period index k.
function add_samples!(sf, acc, sw, g, ks)
    for k in ks
        u = sample_fields(g, k)
        sample_statistics!(acc, u.ux, u.uy, sw)
        write_statistics!(sf, acc; time = 0.1k, step = 10k, index = k)
    end
    return sf
end

function new_file(path, g, mode, ks; live = nothing)
    sw, acc = workspace(g)
    sf = create_statistics(path, acc; mode, parameters = params(), settings = SETTINGS, live)
    add_samples!(sf, acc, sw, g, ks)
    close(sf)
    return acc
end

const LIGHT = ["hist_du_par", "under_du_par", "over_du_par", "max_du_par", "sum_du_par_signed", "sum_du_par_abs",
               "hist_Gamma", "under_Gamma", "over_Gamma", "max_Gamma", "sum_Gamma_signed"]

light_values(path) = NCDataset(path) do ds
    Dict(name => Array(ds[name][:]) for name in vcat(LIGHT, ["n_samples", "last_step", "last_index"]))
end

function run_tests(backend)
    @testset "statistics storage" begin
        g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)

        @testset "layout per mode" begin
            mktempdir() do dir
                for mode in (:light, :medium, :heavy)
                    path = joinpath(dir, "$mode.nc")
                    new_file(path, g, mode, 1:2)
                    NCDataset(path) do ds
                        @test ds.attrib["mode"] == String(mode)
                        @test ds.attrib["run_id"] == "run-A"
                        @test ds.attrib["model"] == "IncompressibleModel"
                        @test ds.attrib["output_class"] == "STATISTICS"
                        @test ds.attrib["period"] == 0.1 && ds.attrib["t_start"] == 0.0
                        @test ds.attrib["model_ν"] == 1e-3 && ds.attrib["grid_Nx"] == 16
                        @test ds.attrib["forcing_on"] == 1
                        @test ds.dim["l"] == 2 && ds.dim["dir"] == 2
                        @test ds.dim["bin_du_par"] == 8 && ds.dim["edge_du_par"] == 9 && ds.dim["bin_Gamma"] == 7
                        @test ds["p_du_par_signed"][:] == [1, 2, 3] && ds["p_du_par_abs"][:] == [0.5, 2.0]
                        @test ds["p_Gamma_signed"][:] == [2]
                        @test !haskey(ds, "p_Gamma_abs") && !haskey(ds, "sum_Gamma_abs")
                        @test all(name -> haskey(ds, name), LIGHT)
                        @test ds["n_samples"][] == 2 && ds["last_step"][] == 20 && ds["last_index"][] == 2
                        @test haskey(ds.dim, "time") == (mode !== :light)
                        @test haskey(ds, "moment_du_par_signed") == (mode !== :light)
                        @test haskey(ds, "moment_du_par_abs_dir") == (mode !== :light)
                        @test !haskey(ds, "moment_Gamma_signed_dir")
                        @test haskey(ds, "max_Gamma_t") == (mode !== :light)
                        @test haskey(ds, "hist_du_par_t") == (mode === :heavy)
                        if mode !== :light
                            @test ds.dim["time"] == 2
                            @test ds["step"][:] == [10, 20] && ds["index"][:] == [1, 2] && ds["time"][:] ≈ [0.1, 0.2]
                            @test size(ds["moment_du_par_signed_dir"]) == (3, 2, 2, 2)
                        end
                        mode === :heavy && @test NCDatasets.deflate(ds["hist_du_par_t"].var)[3] == 4
                    end
                end
                # Float32: the running maximum has the float type of the grid.
                g32 = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, T = Float32, backend)
                sw, acc = workspace(g32)
                sf = create_statistics(joinpath(dir, "f32.nc"), acc; mode = :medium, parameters = params(; T = "Float32"))
                add_samples!(sf, acc, sw, g32, 1:1)
                @test eltype(sf.ds["max_du_par"].var) == Float32 && eltype(sf.ds["max_du_par_t"].var) == Float32
                close(sf)
                # Flattened attributes, as a snapshot holds them, give the same parameter attributes.
                flat = NCDataset(ds -> Dict(ds.attrib), joinpath(dir, "light.nc"))
                flat["snapshot_index"] = 3
                sw, acc = workspace(g)
                sf = create_statistics(joinpath(dir, "flat.nc"), acc; parameters = flat, settings = SETTINGS)
                @test sf.attributes["run_id"] == "run-A" && !haskey(sf.attributes, "snapshot_index")
                close(sf)
                sw, acc = workspace(g)
                @test_throws ArgumentError create_statistics(joinpath(dir, "x.nc"), acc; mode = :full, parameters = params())
                u = sample_fields(g, 1)
                sample_statistics!(acc, u.ux, u.uy, sw)
                @test_throws ArgumentError create_statistics(joinpath(dir, "x.nc"), acc; parameters = params())
            end
        end

        @testset "light, medium and heavy give the same totals" begin
            mktempdir() do dir
                accs = [new_file(joinpath(dir, "$mode.nc"), g, mode, 1:3) for mode in (:light, :medium, :heavy)]
                values = [light_values(joinpath(dir, "$mode.nc")) for mode in (:light, :medium, :heavy)]
                @test values[1] == values[2] == values[3]
                a = accs[1][:du_par]
                @test values[1]["sum_du_par_signed"] == vec(a.sum_signed)
                @test values[1]["hist_du_par"] == vec(a.hist) && values[1]["n_samples"] == [3]
                @test sum(a.hist[:, 1]) + a.under[1] + a.over[1] == 3 * 2 * 256
            end
        end

        @testset "heavy mode drops and rebuilds" begin
            mktempdir() do dir
                short, long = joinpath(dir, "short.nc"), joinpath(dir, "long.nc")
                acc_short = new_file(short, g, :heavy, 1:3)
                new_file(long, g, :heavy, 1:5)
                @test light_values(long) != light_values(short)
                sw, acc = workspace(g)
                sf = continue_statistics(long, acc; mode = :heavy, parameters = params(; dt = 0.02), settings = SETTINGS,
                                         n₀ = 30)
                @test sf.last_step == 30 && sf.last_index == 3
                @test acc.n_samples == 3
                for (a, b) in zip(acc.observables, acc_short.observables)
                    @test a.sum_signed == b.sum_signed && a.sum_abs == b.sum_abs && a.hist == b.hist && a.max == b.max
                    @test a.under == b.under && a.over == b.over
                end
                close(sf)
                @test light_values(long) == light_values(short)
                @test !isfile(long * ".tmp")
                NCDataset(long) do ds
                    @test ds.dim["time"] == 3 && ds["step"][:] == [10, 20, 30]
                end
                # Both files continue with the same samples and stay equal.
                for path in (short, long)
                    sw, acc = workspace(g)
                    sf = continue_statistics(path, acc; mode = :heavy, parameters = params(), settings = SETTINGS)
                    add_samples!(sf, acc, sw, g, 4:5)
                    close(sf)
                end
                @test light_values(long) == light_values(short)
                # Without kept records, the file restarts from last_index_start.
                sw, acc = workspace(g)
                sf = continue_statistics(long, acc; mode = :heavy, parameters = params(), settings = SETTINGS, n₀ = 5)
                @test acc.n_samples == 0 && sf.last_step == -1 && sf.last_index == -1 && all(iszero, acc[:du_par].hist)
                close(sf)
            end
        end

        @testset "light and medium restart rule" begin
            mktempdir() do dir
                for mode in (:light, :medium)
                    path = joinpath(dir, "$mode.nc")
                    acc0 = new_file(path, g, mode, 1:3)
                    sw, acc = workspace(g)
                    err = try
                        continue_statistics(path, acc; mode, parameters = params(), settings = SETTINGS, n₀ = 20)
                    catch e
                        e
                    end
                    @test err isa ArgumentError
                    @test occursin("at or after step 30", err.msg) && occursin("heavy mode", err.msg)
                    sf = continue_statistics(path, acc; mode, parameters = params(), settings = SETTINGS, n₀ = 30)
                    @test acc.n_samples == 3 && sf.last_step == 30 && sf.last_index == 3
                    @test acc[:du_par].sum_signed == acc0[:du_par].sum_signed && acc[:Gamma].hist == acc0[:Gamma].hist
                    add_samples!(sf, acc, sw, g, 4:4)
                    close(sf)
                    @test read_statistics(path).n_samples == 4
                    mode === :medium && @test read_statistics(path).step == [10, 20, 30, 40]
                end
            end
        end

        @testset "every mismatch throws" begin
            mktempdir() do dir
                path = joinpath(dir, "s.nc")
                new_file(path, g, :heavy, 1:2)
                cont(; mode = :heavy, parameters = params(), settings = SETTINGS, ws = workspace(g)) =
                    (close(continue_statistics(path, ws[2]; mode, parameters, settings)); nothing)
                @test cont() === nothing
                @test cont(; parameters = params(; dt = 0.5)) === nothing
                function mismatch(name; kw...)
                    e = try
                        cont(; kw...)
                    catch e
                        e
                    end
                    return e isa ArgumentError && occursin(name, e.msg)
                end
                @test mismatch("run_id"; parameters = params(; run_id = "run-B"))
                @test mismatch("mode"; mode = :medium)
                @test mismatch("period"; settings = (period = 0.2, t_start = 0.0))
                @test mismatch("t_start"; settings = (period = 0.1, t_start = 1.0))
                @test mismatch("settings"; settings = (stride = 1, t_start = 0.0))
                @test mismatch("observables"; ws = workspace(g; p = (du_par = P.du_par,), b = (du_par = bins().du_par,)))
                @test mismatch("separations"; ws = workspace(g; l = [2π / 16, 6π / 16]))
                @test mismatch("p_du_par_abs"; ws = workspace(g; p = (du_par = (signed = 1:3, abs = [0.5]), Gamma = P.Gamma)))
                @test mismatch("p_Gamma_signed"; ws = workspace(g; p = (du_par = P.du_par, Gamma = (signed = [4],))))
                @test mismatch("edges_du_par"; ws = workspace(g; b = (du_par = LinearBins(8, 5.0), Gamma = bins().Gamma)))
                @test mismatch("edges_Gamma"; ws = workspace(g; b = (du_par = bins().du_par, Gamma = LogBins(3, 0.02, 50.0))))
                @test mismatch("model_ν"; parameters = params(; ν = 2e-3))
                @test mismatch("grid_Nx"; parameters = params(; Nx = 32))
                @test mismatch("forcing_seed"; parameters = params(; seed = 8))
                @test mismatch("float_type"; parameters = params(; T = "Float32"))
                # The file is still usable after a rejected continuation.
                @test read_statistics(path).n_samples == 2
            end
        end

        @testset "live file" begin
            mktempdir() do dir
                path, live = joinpath(dir, "statistics.nc"), joinpath(dir, "statistics_live.nc")
                sw, acc = workspace(g)
                sf = create_statistics(path, acc; mode = :heavy, parameters = params(), settings = SETTINGS, live)
                @test isfile(live) && read_statistics(live).n_samples == 0
                add_samples!(sf, acc, sw, g, 1:2)
                @test isfile(live) && !isfile(live * ".tmp")
                r = read_statistics(live)
                @test r.n_samples == 2 && r.last_step == 20 && r.mode === :light && r.time === nothing
                NCDataset(live) do ds
                    @test !haskey(ds.dim, "time") && ds["hist_du_par"][:, :] == acc[:du_par].hist
                end
                close(sf)
                sw, acc = workspace(g)
                sf = continue_statistics(path, acc; mode = :heavy, parameters = params(), settings = SETTINGS, n₀ = 10, live)
                @test read_statistics(live).n_samples == 1
                close(sf)
            end
        end

        @testset "read_statistics normalisation and edges" begin
            mktempdir() do dir
                path = joinpath(dir, "s.nc")
                sw, acc = workspace(g)
                sf = create_statistics(path, acc; mode = :light, parameters = params())
                # Hand-set running values: du_par at l = Δx has the edges -5, -2.5, 0, 2.5, 5 (4 bins).
                a, Γ = acc[:du_par], acc[:Gamma]
                acc.n_samples = 2
                a.sum_signed[1, 1] = 3.0
                a.sum_abs[2, 2] = 7.0
                a.hist[1:4, 1] = [1, 2, 3, 4]
                a.under[1], a.over[1] = 2, 3
                Γ.hist[:, 2] = 1:7
                write_statistics!(sf, acc; time = 1.0, step = 5, index = 1)
                close(sf)
                r = read_statistics(path)
                d = r.observables.du_par
                @test d.p_signed == [1, 2, 3] && d.p_abs == [0.5, 2.0] && r.l ≈ [2π / 16, 4π / 16]
                @test d.signed[1, 1] == 1.5 && d.abs[2, 2] == 3.5 && d.signed[2, 1] == 0
                @test d.edges[1] == [-5.0, -2.5, 0.0, 2.5, 5.0] && d.edges[2] == bin_edges(LinearBins(8, 5.0))
                @test d.pdf[1] ≈ [1, 2, 3, 4] ./ 15 ./ 2.5
                @test d.abs_edges[1] == [0.0, 2.5, 5.0] && d.pdf_abs[1] ≈ [5, 5] ./ 15 ./ 2.5
                @test all(isnan, d.pdf[2])
                # Odd bin count: the central bin [-x_min, x_min) becomes the |f| bin [0, x_min).
                G = r.observables.Gamma
                e = bin_edges(LogBins(3, 0.01, 50.0))
                @test G.p_abs == Float64[] && size(G.abs) == (0, 2) && G.edges[2] == e
                @test G.pdf[2] ≈ (1:7) ./ 28 ./ diff(e)
                @test G.abs_edges[2] == vcat(0.0, e[5:8])
                @test G.pdf_abs[2] ≈ [4, 8, 8, 8] ./ 28 ./ diff(vcat(0.0, e[5:8]))
                # The file pads the edges of the smaller bin count with NaN.
                NCDataset(path) do ds
                    E = ds["edges_du_par"][:, :]
                    @test E[1:5, 1] == [-5.0, -2.5, 0.0, 2.5, 5.0] && all(isnan, E[6:9, 1])
                end
                # Records of a medium file.
                m = joinpath(dir, "m.nc")
                acc_m = new_file(m, g, :medium, 1:2)
                r = read_statistics(m)
                @test r.step == [10, 20] && r.index == [1, 2]
                rec = r.observables.du_par.records
                @test rec.moment_signed[:, :, 2] == acc_m[:du_par].moment_signed && rec.hist === nothing
                @test rec.moment_abs_dir[:, :, :, 2] == acc_m[:du_par].moment_abs_dir
                @test r.observables.du_par.signed ≈ acc_m[:du_par].sum_signed ./ 2
                @test r.observables.Gamma.records.moment_signed_dir === nothing
                h = joinpath(dir, "h.nc")
                acc_h = new_file(h, g, :heavy, 1:2)
                @test read_statistics(h).observables.Gamma.records.hist[:, :, 2] == acc_h[:Gamma].hist_sample
            end
        end
    end
end

end
