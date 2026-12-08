# Probe: offline U_rms of the log vs the physical-space rms of the velocity field.
using CompReS, KernelAbstractions, NCDatasets
using CompReS: mean_square
g = Grid(; Lx = 2π, Ly = 2π, Nx = 32, Ny = 32)
sim_dir = mktempdir()
sim = Simulation(g, Incompressible(; ν = 0.01); Δt = 0.002, outdir = sim_dir, outputs = (FIELDS = Output(period = 0.05),))
set_initial_condition!(sim, random_velocity(g; spectrum = k -> k^4 * exp(-k^2 / 8), E_kin = 50, seed = 2))
run!(sim; t_end = 0.05)
f = sort(readdir(joinpath(sim_dir, "fields"); join = true))[1]
tr = Transforms(g); buf = zeros(32, 32)
fl = (ux = zeros(ComplexF64, 17, 32), uy = zeros(ComplexF64, 17, 32))
read_velocity!(fl, g, tr, buf, f)
ms = mean_square(fl.ux, g) + mean_square(fl.uy, g)
to_physical!(buf, fl.ux, tr); a = sum(abs2, buf) / 1024
to_physical!(buf, fl.uy, tr); b = sum(abs2, buf) / 1024
println("parseval ", ms, "  physical ", a + b)
