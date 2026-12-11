# Vorticity palette and spectrum ticks

Date: 2026-03-26. Status: accepted.

This decision extends ADR-0029. Makie and Plots use the eight colours and stop positions from
`Projects/enstrophy-cascade/scripts/picture.jl` for vorticity fields. The colour range is symmetric about
zero so the dark centre of the Cyberpunk palette marks zero vorticity. A zero field uses limits of −1 and 1
to place zero at the centre of a non-degenerate range.

Both backends enable minor ticks on the two log axes of shell spectrum plots. The same plotting helpers
apply these defaults to snapshot animations.
