# Fused reductions of the statistics core (plan statistics.md, Moments and Histograms; ADR-0033).
#
# Per field f, two passes over the grid:
#   pass 1: Σ f² and max|f|                            -> stats[1, field], stats[2, field]
#   pass 2: Σ (f/σ)^p and Σ |f/σ|^p for every order p, -> stats[3:end, field]
#           and the histogram counts of f               -> counts[:, hcol]
# with σ = √(Σ f² / n) from pass 1. When σ == 0 exactly, pass 2 uses 1/σ := 0 and bins the value 0 at every
# point, so the moments are 0 and every point counts in the bin that holds 0.
#
# Two implementations:
# - KernelAbstractions kernels (any backend): each work group writes one partial sum per quantity to
#   `partials`, and a second small kernel reduces the partials in a fixed order. The histogram counts go to
#   a per-group histogram in local memory, then to `counts` with one atomic add per nonzero slot; above
#   STAT_LOCAL_SLOTS slots, every point adds to `counts` with a global atomic add.
# - A threaded loop for `Array` fields (the CPU): `Threads.@threads` over chunks of columns, with one partial
#   sum and one histogram per chunk, merged in chunk order. This method dispatches on the array type `Array`
#   of the host; it is no device-specific code in the sense of ADR-0001. On a 16-thread CPU it takes about
#   0.7 times the time of the kernels on the KernelAbstractions CPU backend (benchmark/statistics.jl).
# The kernels sum 8 points per work item up to n = 2^21, then n/2^18 points (64 at N = 4096), then a tree per
# work group. The threaded loop sums each column (Nx points) first, then the columns of a chunk.

const STAT_GROUPSIZE = 256
const STAT_MAX_GROUPS = 1024
const STAT_LOCAL_SLOTS = 2048

# Number of work groups of a pass over n points: about 8 points per work item, at most STAT_MAX_GROUPS.
stat_groups(n) = clamp(cld(n, STAT_GROUPSIZE * 8), 1, STAT_MAX_GROUPS)

# Number of chunks of columns of the threaded CPU passes.
stat_chunks() = 4 * Threads.nthreads()

# Terms x^p (p in S, integers) and |x|^p (p in A, reals) of one value x, as a tuple in the order of S, then A.
# An integer order uses repeated multiplication; the non-integer orders share one log|x| and use
# exp(p log|x|), which is 0 for x = 0 and p > 0.
@generated function moment_terms(x::T, ::Val{S}, ::Val{A}) where {T,S,A}
    integer_abs = [Int(p) for p in A if isinteger(p)]
    p_max = maximum(vcat(collect(Int, S), integer_abs); init = 0)
    power(k) = Symbol(:x_, k)
    body = Expr[]
    p_max >= 1 && push!(body, :($(power(1)) = x))
    for k in 2:p_max
        push!(body, :($(power(k)) = $(power(k - 1)) * x))
    end
    any(p -> !isinteger(p), A) && push!(body, :(lx = log(abs(x))))
    terms = Any[power(p) for p in S]
    for p in A
        push!(terms, isinteger(p) ? :(abs($(power(Int(p))))) : :(exp($(T(p)) * lx)))
    end
    return quote
        $(body...)
        return ($(terms...),)
    end
end

# Number of moment terms of the orders S, A.
n_terms(::Val{S}, ::Val{A}) where {S,A} = length(S) + length(A)

# Tree reduction of red[1:STAT_GROUPSIZE] with op inside a work group; the result is in red[1].
@inline function tree_reduce!(red, li, op)
    k = STAT_GROUPSIZE ÷ 2
    while k > 0
        @inbounds li <= k && (red[li] = op(red[li], red[li + k]))
        @synchronize()
        k >>= 1
    end
    return nothing
end

@kernel function sigma_kernel!(partials, @Const(f))
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    T = eltype(f)
    red = @localmem eltype(f) (STAT_GROUPSIZE,)
    big = @localmem eltype(f) (STAT_GROUPSIZE,)
    stride = @ndrange()[1]
    s2, mx = zero(T), zero(T)
    i = (gi - 1) * STAT_GROUPSIZE + li
    while i <= length(f)
        @inbounds x = f[i]
        s2 += x * x
        mx = max(mx, abs(x))
        i += stride
    end
    @inbounds red[li] = s2
    @inbounds big[li] = mx
    @synchronize()
    k = STAT_GROUPSIZE ÷ 2
    while k > 0
        if li <= k
            @inbounds red[li] += red[li + k]
            @inbounds big[li] = max(big[li], big[li + k])
        end
        @synchronize()
        k >>= 1
    end
    if li == 1
        @inbounds partials[1, gi] = red[1]
        @inbounds partials[2, gi] = big[1]
    end
end

@kernel function moments_kernel!(partials, counts, @Const(f), @Const(stats), field, hcol, @Const(edges), n_edges,
                                 orders_signed, orders_abs, local_hist)
    li = @index(Local, Linear)
    gi = @index(Group, Linear)
    T = eltype(f)
    red = @localmem eltype(f) (STAT_GROUPSIZE,)
    hist = @localmem Int32 (STAT_LOCAL_SLOTS,)
    stride = @ndrange()[1]
    n = length(f)
    n_slots = n_edges + 1
    @inbounds σ = sqrt(stats[1, field] / T(n))
    zero_σ = iszero(σ)
    s = zero_σ ? zero(T) : inv(σ)
    if local_hist
        k = li
        while k <= n_slots
            @inbounds hist[k] = Int32(0)
            k += STAT_GROUPSIZE
        end
    end
    @synchronize()
    acc = map(zero, moment_terms(zero(T), orders_signed, orders_abs))
    i = (gi - 1) * STAT_GROUPSIZE + li
    while i <= n
        @inbounds x = f[i]
        acc = map(+, acc, moment_terms(x * s, orders_signed, orders_abs))
        slot = bin_slot(zero_σ ? zero(T) : x, edges, n_edges)
        if local_hist
            KernelAbstractions.@atomic hist[slot] += Int32(1)
        else
            KernelAbstractions.@atomic counts[slot, hcol] += Int64(1)
        end
        i += stride
    end
    for q in 1:length(acc)
        @inbounds red[li] = acc[q]
        @synchronize()
        tree_reduce!(red, li, +)
        li == 1 && @inbounds(partials[q, gi] = red[1])
        @synchronize()
    end
    if local_hist
        k = li
        while k <= n_slots
            @inbounds c = hist[k]
            c != 0 && KernelAbstractions.@atomic counts[k, hcol] += Int64(c)
            k += STAT_GROUPSIZE
        end
    end
end

# stats[q0 + q, field] = the reduction over the n_groups partials[q, :], in a fixed order: the sum, or the
# maximum for q == q_max. One work group per q.
@kernel function finalize_kernel!(stats, @Const(partials), field, q0, n_groups, q_max)
    li = @index(Local, Linear)
    q = @index(Group, Linear)
    T = eltype(stats)
    red = @localmem eltype(stats) (STAT_GROUPSIZE,)
    use_max = q == q_max
    v = zero(T)
    j = li
    while j <= n_groups
        @inbounds p = partials[q, j]
        v = use_max ? max(v, p) : v + p
        j += STAT_GROUPSIZE
    end
    @inbounds red[li] = v
    @synchronize()
    k = STAT_GROUPSIZE ÷ 2
    while k > 0
        if li <= k
            @inbounds red[li] = use_max ? max(red[li], red[li + k]) : red[li] + red[li + k]
        end
        @synchronize()
        k >>= 1
    end
    li == 1 && @inbounds(stats[q0 + q, field] = red[1])
end

# Pass 1 of the field f: stats[1, field] = Σ f², stats[2, field] = max|f|.
field_sigma!(sw, f, field, backend) = field_sigma_kernel!(sw, f, field, backend)

function field_sigma_kernel!(sw, f, field, backend)
    G = stat_groups(length(f))
    sigma_kernel!(backend, STAT_GROUPSIZE)(sw.partials, f; ndrange = G * STAT_GROUPSIZE)
    finalize_kernel!(backend, STAT_GROUPSIZE)(sw.stats, sw.partials, field, 0, G, 2; ndrange = 2 * STAT_GROUPSIZE)
    return nothing
end

# Pass 2 of the field f: the moment sums to stats[3:end, field], the counts added to counts[:, hcol].
field_moments!(sw, f, field, hcol, edges, n_edges, orders_signed, orders_abs, backend) =
    field_moments_kernel!(sw, f, field, hcol, edges, n_edges, orders_signed, orders_abs, backend)

function field_moments_kernel!(sw, f, field, hcol, edges, n_edges, orders_signed, orders_abs, backend)
    G = stat_groups(length(f))
    nq = n_terms(orders_signed, orders_abs)
    moments_kernel!(backend, STAT_GROUPSIZE)(sw.partials, sw.counts, f, sw.stats, field, hcol, edges, n_edges,
                                             orders_signed, orders_abs, n_edges + 1 <= STAT_LOCAL_SLOTS;
                                             ndrange = G * STAT_GROUPSIZE)
    nq > 0 && finalize_kernel!(backend, STAT_GROUPSIZE)(sw.stats, sw.partials, field, 2, G, 0;
                                                        ndrange = nq * STAT_GROUPSIZE)
    return nothing
end

# --- Threaded CPU passes for Array fields --------------------------------------------------------------------

chunk_columns(c, n_chunks, Ny) = (div((c - 1) * Ny, n_chunks) + 1):div(c * Ny, n_chunks)

function sigma_chunk!(partials, c, f::Matrix{T}, columns) where {T}
    s2, mx = zero(T), zero(T)
    @inbounds for j in columns
        column_sum = zero(T)
        @simd for i in axes(f, 1)
            x = f[i, j]
            column_sum += x * x
            mx = max(mx, abs(x))
        end
        s2 += column_sum
    end
    @inbounds partials[1, c] = s2
    @inbounds partials[2, c] = mx
    return nothing
end

function field_sigma!(sw, f::Matrix{T}, field, ::CPU) where {T}
    partials, n_chunks = sw.partials, size(sw.chunk_counts, 2)
    Threads.@threads for c in 1:n_chunks
        sigma_chunk!(partials, c, f, chunk_columns(c, n_chunks, size(f, 2)))
    end
    s2, mx = zero(T), zero(T)
    @inbounds for c in 1:n_chunks
        s2 += partials[1, c]
        mx = max(mx, partials[2, c])
    end
    sw.stats[1, field] = s2
    sw.stats[2, field] = mx
    return nothing
end

function moments_chunk!(partials, chunk_counts, c, f::Matrix{T}, columns, s, zero_σ, edges, n_edges,
                        orders_signed, orders_abs) where {T}
    acc = map(zero, moment_terms(zero(T), orders_signed, orders_abs))
    @inbounds for k in 1:(n_edges + 1)
        chunk_counts[k, c] = 0
    end
    @inbounds for j in columns
        column_acc = map(zero, acc)
        for i in axes(f, 1)
            x = f[i, j]
            column_acc = map(+, column_acc, moment_terms(x * s, orders_signed, orders_abs))
            chunk_counts[bin_slot(zero_σ ? zero(T) : x, edges, n_edges), c] += 1
        end
        acc = map(+, acc, column_acc)
    end
    @inbounds for q in eachindex(acc)
        partials[q, c] = acc[q]
    end
    return nothing
end

function field_moments!(sw, f::Matrix{T}, field, hcol, edges, n_edges, orders_signed, orders_abs, ::CPU) where {T}
    partials, chunk_counts, n_chunks = sw.partials, sw.chunk_counts, size(sw.chunk_counts, 2)
    σ = sqrt(sw.stats[1, field] / T(length(f)))
    zero_σ = iszero(σ)
    s = zero_σ ? zero(T) : inv(σ)
    Threads.@threads for c in 1:n_chunks
        moments_chunk!(partials, chunk_counts, c, f, chunk_columns(c, n_chunks, size(f, 2)), s, zero_σ, edges,
                       n_edges, orders_signed, orders_abs)
    end
    @inbounds for q in 1:n_terms(orders_signed, orders_abs)
        v = zero(T)
        for c in 1:n_chunks
            v += partials[q, c]
        end
        sw.stats[2 + q, field] = v
    end
    @inbounds for c in 1:n_chunks, k in 1:(n_edges + 1)
        sw.counts[k, hcol] += chunk_counts[k, c]
    end
    return nothing
end
