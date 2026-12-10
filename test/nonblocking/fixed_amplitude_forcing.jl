# Report late-time energy and enstrophy flux for fixed-amplitude forcing with viscosity only.
module FixedAmplitudeForcingNonblocking

using CompReS
using CUDA: CUDA, CUDABackend
using NCDatasets: NCDataset

function report()
    N = 256
    Δt = 1 / 64
    amplitude = 0.08
    τ_r = 1.0
    seed = 41
    ν = 6e-4
    t_average = 128.0
    t_end = 512.0
    backend = CUDA.functional() ? CUDABackend() : CPU()
    grid = Grid(; Lx = 2π, Ly = 2π, Nx = N, Ny = N, T = Float32, backend)
    forcing = FixedAmplitudeForcing(grid, band(1, 2); amplitude, τ_r, seed)
    model = Incompressible(; ν)
    # Sample across the redraw cycle. The sampling strides and the redraw stride are coprime.
    output = (GLOBAL = Output(; period = 25Δt, diagnostics = (:E_kin, :inj_E_kin, :dissS_E_kin,
                                                               :inj_Z, :dissS_Z)),
              SPECTRAL = Output(; period = 125Δt, diagnostics = (:Pi_Z,)))

    println("Fixed-amplitude forcing on $(typeof(backend)) at N = $N, band 1–2, Δt = $Δt, amplitude = $amplitude, ",
            "τ_r = $τ_r, seed = $seed, ν = $ν, averaging window [$t_average, $t_end]")
    mktempdir() do outdir
        sim = Simulation(grid, model; forcing, Δt, outdir, outputs = output)
        run!(sim; t_end)
        NCDataset(joinpath(outdir, "global.nc")) do ds
            times = ds["time"][:]
            energies = ds["E_kin"][:]
            late = findall(>=(t_average), times)
            half = (t_average + t_end) / 2
            first_half = findall(t -> t_average <= t < half, times)
            second_half = findall(>=(half), times)
            println("Energy trace (time, E_kin)")
            trace_stride = cld(length(times), 80)
            for i in 1:trace_stride:length(times)
                println((times[i], energies[i]))
            end
            println("Late energy range ", extrema(energies[late]), " and half-window means ",
                    sum(energies[first_half]) / length(first_half), ", ",
                    sum(energies[second_half]) / length(second_half))
            for name in ("inj_E_kin", "dissS_E_kin", "inj_Z", "dissS_Z")
                println("Late mean ", name, " = ", sum(ds[name][late]) / length(late))
            end
        end
        NCDataset(joinpath(outdir, "spectral.nc")) do ds
            late = findall(>=(t_average), ds["time"][:])
            edges = ds["shell_edge"][:]
            flux = vec(sum(ds["Pi_Z"][:, late]; dims = 2)) ./ length(late)
            println("Late mean enstrophy flux above the forcing band (shell edge, Pi_Z)")
            for i in eachindex(edges)
                2 < edges[i] <= grid.k_max && println((edges[i], flux[i]))
            end
        end
    end
    return nothing
end

report()

end
