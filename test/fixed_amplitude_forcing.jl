module Fixed_amplitude_forcingTests

using Test
using KernelAbstractions
using NCDatasets: NCDataset
using CompReS
using CompReS: forcing_state, ExactRedrawClock, advance_redraw_clock!, store_clock_ticks!

function velocity(g::Grid{T}, entries = ()) where {T}
    ux = zeros(Complex{T}, g.Nx ÷ 2 + 1, g.Ny)
    uy = similar(ux)
    fill!(uy, 0)
    for (i, j, x, y) in entries
        row = mod(j, g.Ny) + 1
        ux[i + 1, row] = x
        uy[i + 1, row] = y
    end
    return (ux = CompReS.to_device(g.backend, ux), uy = CompReS.to_device(g.backend, uy))
end

function physical_invariants(state, ws)
    tr, scratch = ws.transforms, ws.physical.ux
    square_mean(û) = sum(abs2, Array(to_physical!(scratch, û, tr))) / length(scratch)
    (; ux, uy) = state.fields
    dx, dy = similar(uy), similar(ux)
    ∂x!(dx, uy, tr)
    ∂y!(dy, ux, tr)
    return (square_mean(ux) + square_mean(uy)) / 2, square_mean(dx .- dy) / 2
end

fields_on_host(state) = map(Array, state.fields)

function state_error(a, b)
    total = sum(k -> sum(abs2, Array(b.fields[k])), keys(b.fields))
    error = sum(k -> sum(abs2, Array(a.fields[k]) .- Array(b.fields[k])), keys(b.fields))
    return sqrt(error / total)
end

function two_pairs(g, A; τ_r = 0.375)
    return FixedAmplitudeForcing(g, modes([(0, 1), (2, 0)]); amplitude = A, τ_r, seed = 41)
end

function redraw_case(g, A)
    forcing = two_pairs(g, A)
    problem = Problem(g, Incompressible(; ν = 0.0, nonlinear = false), forcing)
    # One axis pair gains energy, the other loses energy. The mean is outside the support.
    state = State(velocity(g, [(0, 0, 0.125, 0), (0, 1, 0.25, 0), (0, -1, 0.25, 0), (2, 0, 0, 0.75im)]))
    return forcing, problem, state, Workspace(g, state)
end

function run_clock_tests()
    # Include the documented case where the rounded period exceeds three exact steps.
    for (period, h, draws) in ((0.375f0, 0.125f0, [1, 4, 7]), (0.25f0, 0.1f0, [1, 4, 6]),
                               (0.1f0, 0.125f0, collect(1:7)), (Inf32, 0.125f0, Int[]),
                               (3 * 0.1, 0.1, [1, 5]))
        clock = ExactRedrawClock(period)
        @test [n for n in 1:7 if advance_redraw_clock!(clock, period, h)] == draws
    end

    clock = ExactRedrawClock(0.25)
    @test advance_redraw_clock!(clock, 0.25, 1.0)
    @test advance_redraw_clock!(clock, 0.25, 1.0)
    @test !advance_redraw_clock!(clock, 0.25, 0.125)
    @test advance_redraw_clock!(clock, 0.25, 0.125)

    # Seed with the exact age after 2^55 steps of length 2^-110 without taking those steps.
    clock = ExactRedrawClock(1.0)
    @test advance_redraw_clock!(clock, 1.0, 1.0)
    store_clock_ticks!(clock.phase, 1.0 - 2.0^-40)
    @test !advance_redraw_clock!(clock, 1.0, 2.0^-55)
    @test !advance_redraw_clock!(clock, 1.0, 2.0^-109)
    @test advance_redraw_clock!(clock, 1.0, 2.0^-40 - 2.0^-56)

    period = 1e300
    clock = ExactRedrawClock(period)
    @test advance_redraw_clock!(clock, period, 0.125)
    @test !advance_redraw_clock!(clock, period, 0.125)
    @test !advance_redraw_clock!(clock, period, period / 2)
    @test advance_redraw_clock!(clock, period, period / 2)
end

function run_restart_tests(g, A, h)
    model = Incompressible(; ν = 0.0, nonlinear = false)
    outputs = (FIELDS = Output(; period = h), GLOBAL = Output(; period = h))
    mktempdir() do dir
        source = Simulation(g, model; Δt = h, forcing = two_pairs(g, A), outdir = joinpath(dir, "source"), outputs)
        run!(source; t_end = 3h)
        path = joinpath(source.outdir, "fields", "snap_000003.nc")
        NCDataset(joinpath(source.outdir, "global.nc")) do ds
            @test ds["step"][:] == 0:3
            @test ds["time"][:] == (0:3) .* h
            @test isnan(ds["inj_E_kin"][1]) && isnan(ds["inj_Z"][1])
            @test ds["inj_E_kin"][2] ≈ 2A^2 / h
            @test ds["inj_Z"][2] ≈ 5A^2 / h
        end
        continued = Simulation(g, model; Δt = h, forcing = two_pairs(g, A), outdir = joinpath(dir, "continued"), outputs)
        restart!(continued, path)
        @test continued.run_id == source.run_id
        @test continued.state.t == source.state.t && continued.state.n == source.state.n
        @test state_error(continued.state, source.state) ≤ 10eps(Float64)
        @test forcing_state(continued.problem.forcing) == forcing_state(source.problem.forcing)
        # Compare directly after every step so a missed or additional draw cannot escape the check.
        for n in 4:8
            for sim in (source, continued)
                step!(sim.state, sim.problem, sim.workspace, h)
            end
            @test forcing_state(source.problem.forcing) == forcing_state(continued.problem.forcing)
            @test forcing_state(continued.problem.forcing).t_reset == (n < 7 ? 4h : 7h)
            @test source.problem.forcing.phase_host == continued.problem.forcing.phase_host
        end
        run_path = Simulation(g, model; Δt = h, forcing = two_pairs(g, A), outdir = joinpath(dir, "run_path"), outputs)
        restart!(run_path, path)
        run!(run_path; t_end = 8h)
        @test run_path.state.n == source.state.n == 8
        @test run_path.problem.forcing.phase_host == source.problem.forcing.phase_host
        @test forcing_state(run_path.problem.forcing) == forcing_state(source.problem.forcing)

        smaller = Simulation(g, model; Δt = h / 2, forcing = two_pairs(g, A), outdir = joinpath(dir, "smaller"))
        restart!(smaller, path)
        run!(smaller; t_end = 3.5h)
        @test forcing_state(smaller.problem.forcing).t_reset == h
        run!(smaller; t_end = 4h)
        @test forcing_state(smaller.problem.forcing).t_reset == 4h

        # Same-population support, amplitude, period and seed are independent compatibility checks.
        candidates = (FixedAmplitudeForcing(g, modes([(0, 1), (3, 0)]); amplitude = A, τ_r = 3h, seed = 41),
                      two_pairs(g, 2A), two_pairs(g, A; τ_r = 6h),
                      FixedAmplitudeForcing(g, modes([(0, 1), (2, 0)]); amplitude = A, τ_r = 3h, seed = 42))
        for forcing in candidates
            dest = Simulation(g, model; Δt = h, forcing, outdir = joinpath(dir, "guard"))
            set_initial_condition!(dest, velocity(g, [(1, 0, 0, 0.25im)]))
            step!(dest.state, dest.problem, dest.workspace, h)
            before = fields_on_host(dest.state)
            old_forcing = forcing_state(dest.problem.forcing)
            @test_throws ArgumentError restart!(dest, path)
            @test fields_on_host(dest.state) == before
            @test forcing_state(dest.problem.forcing) == old_forcing
            @test dest.state.n == 1 && dest.state.t == h
        end

        damaged = cp(path, joinpath(dir, "damaged.nc"))
        NCDataset(damaged, "a") do ds
            ds["forcing_clock_words"][:] = fill(typemax(UInt64), length(ds["forcing_clock_words"]))
        end
        before = fields_on_host(continued.state)
        old_forcing = forcing_state(continued.problem.forcing)
        @test_throws ArgumentError restart!(continued, damaged)
        @test fields_on_host(continued.state) == before
        @test continued.state.n == 8 && continued.state.t == 8h
        @test forcing_state(continued.problem.forcing) == old_forcing

        fine = Grid(; Lx = 2π, Ly = 2π, Nx = 32, Ny = 32, backend = g.backend)
        refined = Simulation(fine, model; Δt = h, forcing = two_pairs(fine, A), outdir = joinpath(dir, "fine"))
        restart!(refined, path; upscale = true)
        @test refined.state.n == 3 && refined.state.t == 3h
        @test abs(Array(refined.state.fields.ux)[1, 2]) ≈ A
        @test abs(Array(refined.state.fields.uy)[3, 1]) ≈ A
        @test forcing_state(refined.problem.forcing).t_reset == h
        step!(refined.state, refined.problem, refined.workspace, h)
        @test forcing_state(refined.problem.forcing).t_reset == 4h

        changed = FixedAmplitudeForcing(fine, modes([(0, 1), (3, 0)]); amplitude = A, τ_r = 3h, seed = 41)
        mismatch = Simulation(fine, model; Δt = h, forcing = changed, outdir = joinpath(dir, "different"))
        step!(mismatch.state, mismatch.problem, mismatch.workspace, h)
        @test forcing_state(mismatch.problem.forcing).t_reset == h
        @test_logs (:warn, r"forcing support") restart!(mismatch, path; upscale = true)
        @test forcing_state(mismatch.problem.forcing).t_reset == -Inf
        step!(mismatch.state, mismatch.problem, mismatch.workspace, h)
        @test forcing_state(mismatch.problem.forcing).t_reset == 4h

        compressible = Problem(g, Compressible(; eos = Isothermal(cs = 1), μ = 0.0, ζ = 0.0), NoForcing())
        cstate = State(merge(velocity(g, [(1, 0, 0.25, 0)]), uniform_density(g)))
        cpath = write_snapshot(dir, 0, cstate, compressible, Workspace(g, cstate))
        before = fields_on_host(refined.state)
        @test_throws ArgumentError restart!(refined, cpath; upscale = true)
        @test_throws ArgumentError restart!(continued, cpath; restore_forcing = false)
        @test fields_on_host(refined.state) == before && refined.state.n == 4
    end
end

function run_precision_restart_test(g, A)
    period, old_h, new_h = 2.0^-147, 2.0^-151, 2f0^-149
    model = Incompressible(; ν = 0.0, nonlinear = false)
    source = Problem(g, model, two_pairs(g, A; τ_r = period))
    state = State(velocity(g))
    ws = Workspace(g, state)
    for _ in 1:6
        step!(state, source, ws, old_h)
    end
    fine = Grid(; Lx = 2π, Ly = 2π, Nx = 32, Ny = 32, backend = g.backend, T = Float32)
    refined = Problem(fine, model, two_pairs(fine, A; τ_r = period))
    new_state = State(velocity(fine))
    new_ws = Workspace(fine, new_state)
    mktempdir() do dir
        path = write_snapshot(dir, 0, state, source, ws)
        read_snapshot!(new_state, refined, new_ws, path; upscale = true)
        before = forcing_state(refined.forcing).t_reset
        for _ in 1:2
            step!(new_state, refined, new_ws, new_h)
            @test forcing_state(refined.forcing).t_reset === before
        end
        step!(new_state, refined, new_ws, new_h)
        @test new_state.n == 9
        @test forcing_state(refined.forcing).t_reset === new_state.t
        @test forcing_state(refined.forcing).t_reset != before
    end
end

function run_forcing_switch_tests(g, A, h)
    model = Incompressible(; ν = 0.0, nonlinear = false)
    mktempdir() do dir
        stats = StatisticsOutput(; period = h, l = [2π / g.Nx, 4π / g.Nx],
                                 p = (du_par = (signed = [2],),), bins = (du_par = LinearBins(8, 4.0),))
        outputs = (FIELDS = Output(; period = h), GLOBAL = Output(; period = h), SPECTRAL = Output(; period = h),
                   STATISTICS = stats)
        old = OUForcing(g, modes([(1, 0)]); ε = 0.01, τ_f = 0.5, seed = 31)
        original_dir = joinpath(dir, "original")
        original = Simulation(g, model; Δt = h, forcing = old, outdir = original_dir, outputs)
        @test_logs (:warn, r"statistics period") run!(original; t_end = 4h)
        path = joinpath(original_dir, "fields", "snap_000002.nc")

        same_dir = Simulation(g, model; Δt = h, forcing = two_pairs(g, A), outdir = original_dir, outputs)
        restart!(same_dir, path; restore_forcing = false)
        files = [joinpath(d, f) for (d, _, fs) in walkdir(original_dir) for f in fs]
        before = Dict(f => read(f) for f in files)
        @test_throws ArgumentError run!(same_dir; t_end = 4h)
        @test all(f -> read(f) == before[f], files)

        switched_dir = joinpath(dir, "switched")
        switched = Simulation(g, model; Δt = h, forcing = two_pairs(g, A), outdir = switched_dir, outputs)
        step!(switched.state, switched.problem, switched.workspace, h)
        @test forcing_state(switched.problem.forcing).t_reset == h
        restart!(switched, path; restore_forcing = false)
        @test switched.run_id != original.run_id
        @test switched.state.n == 2 && switched.state.t == 2h && switched.next_snapshot == 3
        @test forcing_state(switched.problem.forcing).t_reset == -Inf
        @test_logs (:warn, r"statistics period") run!(switched; t_end = 3h)
        @test forcing_state(switched.problem.forcing).t_reset == 3h
        last_snapshot = last(sort(readdir(joinpath(switched_dir, "fields"), join = true)))
        NCDataset(last_snapshot) do ds
            @test ds["n"][] == 3
            @test ds.attrib["run_run_id"] == switched.run_id
            @test ds.attrib["forcing_type"] == "FixedAmplitudeForcing"
            @test ds.attrib["forcing_amplitude"] == A
            @test !haskey(ds, "forcing_z")
        end
        from_new = Simulation(g, model; Δt = h, forcing = two_pairs(g, A), outdir = joinpath(dir, "plain"))
        restart!(from_new, last_snapshot)
        @test from_new.run_id == switched.run_id
        @test from_new.state.n == 3
        @test forcing_state(from_new.problem.forcing) == forcing_state(switched.problem.forcing)
    end
end

function run_tests(backend)
    g = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16, backend)
    A, h = 0.5, 0.125

    @testset "one mode on the constraint" for integrating_factor in (true, false)
        forcing = FixedAmplitudeForcing(g, modes([(1, 0)]); amplitude = A, τ_r = Inf, seed = 41)
        problem = Problem(g, Incompressible(; ν = 0.5, nonlinear = false), forcing)
        state = State(velocity(g, [(1, 0, 0, 0.25im)]))
        ws = Workspace(g, state; integrating_factor)
        @test Array(state.fields.uy)[2, 1] == 0.25im
        for _ in 1:32
            step!(state, problem, ws, h)
            @test Array(state.fields.uy)[2, 1] ≈ A * im atol = 8eps(A)
        end
        @test state.t == 32h
        @test forcing_state(forcing).t_reset == -Inf
    end

    @testset "start from rest without redraws" begin
        forcing = FixedAmplitudeForcing(g, modes([(1, 0)]); amplitude = A, τ_r = Inf, seed = 41)
        problem = Problem(g, Incompressible(; ν = 0.0, nonlinear = false), forcing)
        state = State(velocity(g))
        ws = Workspace(g, state)
        @test iszero(Array(state.fields.uy)[2, 1])
        step!(state, problem, ws, h)
        @test state.t == h
        @test Array(state.fields.uy)[2, 1] == A
        @test ws.diagnostics.injection[:inj_E_kin] ≈ A^2 / h
        @test ws.diagnostics.injection[:inj_Z] ≈ A^2 / h

        # A nonzero phase survives even when the unscaled squared norm underflows.
        copyto!(state.fields.uy, velocity(g, [(1, 0, 0, -1e-250im)]).uy)
        step!(state, problem, ws, h)
        @test Array(state.fields.uy)[2, 1] ≈ -A * im atol = 8eps(A)
    end

    @testset "redraws and signed injection" begin
        forcing, problem, state, ws = redraw_case(g, A)
        E, Z = physical_invariants(state, ws)
        @test mode_count(forcing) == 4
        @test CompReS.mean_forced_wavenumber(g, forcing) ≈ 1.5
        for n in 1:8
            step!(state, problem, ws, h)
            @test forcing_state(forcing).t_reset == (1 + 3fld(n - 1, 3)) * h
            (; ux, uy) = fields_on_host(state)
            @test ux[1, end] === conj(ux[1, 2]) && uy[1, end] === conj(uy[1, 2])
            @test ux[1, 1] == 0.125 && iszero(uy[1, 1])
            @test all(iszero, Array(g.kx) .* ux .+ Array(g.ky) .* uy)
            if n == 1
                E₁, Z₁ = physical_invariants(state, ws)
                @test ws.diagnostics.injection[:inj_E_kin] ≈ (E₁ - E) / h
                @test ws.diagnostics.injection[:inj_Z] ≈ (Z₁ - Z) / h
                @test ws.diagnostics.injection[:inj_E_kin] < 0
                if !(backend isa CPU)
                    cpu = Grid(; Lx = 2π, Ly = 2π, Nx = 16, Ny = 16)
                    f_cpu, p_cpu, s_cpu, ws_cpu = redraw_case(cpu, A)
                    step!(s_cpu, p_cpu, ws_cpu, h)
                    @test forcing.phase_host == f_cpu.phase_host
                    @test state_error(state, s_cpu) ≤ 16eps(A)
                    @test ws.diagnostics.injection[:inj_E_kin] ≈ ws_cpu.diagnostics.injection[:inj_E_kin]
                    @test ws.diagnostics.injection[:inj_Z] ≈ ws_cpu.diagnostics.injection[:inj_Z]
                end
            end
        end
    end

    @testset "viscous budget" for integrating_factor in (true, false)
        ν = 0.5
        forcing = FixedAmplitudeForcing(g, modes([(2, 0)]); amplitude = A, τ_r = Inf, seed = 41)
        problem = Problem(g, Incompressible(; ν, nonlinear = false), forcing)
        state = State(velocity(g, [(2, 0, 0, A)]))
        ws = Workspace(g, state; integrating_factor)
        step!(state, problem, ws, h)
        x = -4ν * h
        decay = integrating_factor ? exp(x) : sum(x^j / factorial(j) for j in 0:4)
        smooth_energy = A^2 * decay^2
        @test smooth_energy - A^2 + h * ws.diagnostics.injection[:inj_E_kin] ≈ 0 atol = 16eps(A)
        @test 4(smooth_energy - A^2) + h * ws.diagnostics.injection[:inj_Z] ≈ 0 atol = 64eps(A)
    end

    @testset "phase advection between redraws" begin
        forcing = FixedAmplitudeForcing(g, modes([(1, 0)]); amplitude = A, τ_r = 8h, seed = 41)
        problem = Problem(g, Incompressible(; ν = 0.0), forcing)
        U = 0.25
        state = State(velocity(g, [(0, 0, U, 0), (1, 0, 0, A)]))
        ws = Workspace(g, state)
        step!(state, problem, ws, h)
        initial = Array(state.fields.uy)[2, 1]
        step!(state, problem, ws, h)
        advected = Array(state.fields.uy)[2, 1]
        @test advected ≈ initial * cis(-U * h) atol = A * (U * h)^5 / 100
        @test forcing_state(forcing).t_reset == h
    end

    @testset "clock range and precision" begin
        run_clock_tests()
        small = Grid(; Lx = 2π, Ly = 2π, Nx = 8, Ny = 8, T = Float32, backend)
        forcing = two_pairs(small, A; τ_r = 3h)
        model = Incompressible(; ν = 0.0, nonlinear = false)
        problem = Problem(small, model, forcing)
        state = State(velocity(small); n = 2^24, t = 0f0)
        ws = Workspace(small, state)
        for n in 1:4
            step!(state, problem, ws, h)
            @test forcing_state(forcing).t_reset === Float32(n == 4 ? 4h : h)
            @test ws.diagnostics.injection[:inj_E_kin] isa Float32
            @test ws.diagnostics.injection[:inj_Z] isa Float32
        end
        @test eltype(forcing.phase_host) == ComplexF32
        @test eltype(forcing.phase) == ComplexF32
        @test all(v -> eltype(v) == Float32, (forcing.kx, forcing.ky))
        @test all(v -> eltype(v) == NTuple{2,Float32}, (forcing.jumps, forcing.partials, forcing.result))
        @test_throws ArgumentError step!(state, problem, ws, 1e-50)
        @test_throws ArgumentError step!(state, problem, ws, Inf)
        @test state.n == 2^24 + 4
        mktempdir() do dir
            @test_throws ArgumentError Simulation(small, model; Δt = 1e-50, forcing, outdir = dir)
            @test isempty(readdir(dir))
        end
    end

    @testset "forcing input checks" begin
        valid = modes([(1, 0)])
        for amplitude in (0, -A, Inf, NaN)
            @test_throws ArgumentError FixedAmplitudeForcing(g, valid; amplitude, τ_r = Inf, seed = 41)
        end
        for τ_r in (0, -1, -Inf, NaN)
            @test_throws ArgumentError FixedAmplitudeForcing(g, valid; amplitude = A, τ_r, seed = 41)
        end
        for s in (modes([]), modes([(0, 0)]), modes([(8, 0)]), modes([(6, 0)]))
            @test_throws ArgumentError FixedAmplitudeForcing(g, s; amplitude = A, τ_r = Inf, seed = 41)
        end
        forcing = FixedAmplitudeForcing(g, valid; amplitude = A, τ_r = Inf, seed = 41)
        @test_throws ArgumentError Problem(g, Compressible(; eos = Isothermal(cs = 1), μ = 0.0, ζ = 0.0), forcing)
    end

    @testset "snapshot continuation and upscaling" run_restart_tests(g, A, h)
    @testset "clock across precision changes" run_precision_restart_test(g, A)
    @testset "switch forcing and protect output files" run_forcing_switch_tests(g, A, h)
end

end
