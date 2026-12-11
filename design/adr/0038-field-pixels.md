# Field images at grid resolution

Date: 2026-03-26. Status: accepted.

This decision extends ADR-0029 and ADR-0037. Both plotting extensions accept `pixels = true` in
`plot_field`. The function applies the field's colour scale to each sample on the snapshot grid.
It returns a colour matrix of size `(Ny, Nx)` with the largest `y` in the first row. Saving the
matrix directly to PNG preserves the image dimensions. Makie field panels explicitly disable
spatial interpolation. The spectrum of the stored field comes from the numerical snapshot data.
