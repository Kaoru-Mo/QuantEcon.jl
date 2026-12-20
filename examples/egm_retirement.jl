# Solve a deterministic model of consumption and retirement with the endogenous
# grid method for discrete-continuous choice (DC-EGM), and compare the result
# with value function iteration by exhaustive search.
#
# The model is that of Section 2.1 of
#
#   Iskhakov, Jorgensen, Rust and Schjerning (2017). The endogenous grid method
#   for discrete-continuous dynamic choice models with (or without) taste
#   shocks. Quantitative Economics, 8(2), 317-365.
#
# In each period t = 1, ..., T, an agent with resources m chooses consumption
# c <= m and whether to work (d = 1) or to retire (d = 0). The utility is
# log(c) - delta d, and the resources next period are m' = R (m - c) + y d.
# A retired agent cannot return to work. Everything is consumed in period T.
#
# Run from the repository root:
#     julia --project=. examples/egm_retirement.jl

using QuantEcon
using Printf

const par = (beta=0.98, R=1.0, y=20.0, delta=1.0, T=20)
const a_max = 500.0     # largest saving, above all retirement thresholds

# == Retiree ==============================================================
# With k periods left after the current one, consumption is m / B[k+1] with
# B[k+1] = 1 + beta + ... + beta^k, and the value is B[k+1] log(m) + C[k+1].
function retiree(par)
    (; beta, R, T) = par
    B, C = ones(T), zeros(T)
    for k in 1:T-1
        B[k+1] = 1 + beta * B[k]
        C[k+1] = -log(B[k+1]) +
                 beta * (B[k] * log(R * (1 - 1 / B[k+1])) + C[k])
    end
    return B, C
end

const B, C = retiree(par)
v_retire(t, m) = B[par.T-t+1] * log(m) + C[par.T-t+1]
c_retire(t, m) = m / B[par.T-t+1]

# == Worker, by DC-EGM ====================================================
# Value and saving at the resources ms, from the endogenous grid (m, a, v)

# with the upper envelope
envelope(m, a, v, ms) = QuantEcon.upper_envelope(m, a, v, ms)

# without it: plain linear interpolation, as in EGM without a discrete choice.
# The binary search in `_egm_interp` assumes an increasing grid. Where the
# endogenous grid turns back, it finds one of the segments that contain the
# point, which need not be the best one.
function no_envelope(m, a, v, ms)
    f(ys, x) = x < m[1] ? NaN : QuantEcon._egm_interp(m, ys, x)
    return [f(v, x) for x in ms], [f(a, x) for x in ms]
end

# Value and saving of working in the current period at the resources ms. Up to
# the first endogenous grid point, saving is zero and the value is
# log(m) + sol.v0.
function work(sol, ms, method)
    v, a = method(sol.m, sol.a, sol.v, ms)
    for i in eachindex(ms)
        v_zero = log(ms[i]) + sol.v0
        if ms[i] <= sol.m[1] && !(v[i] >= v_zero)
            v[i], a[i] = v_zero, 0.0
        end
    end
    any(isnan, v) && error("resources above the endogenous grid: raise a_max")
    return v, a
end

# Solve backward from period T - 1. sols[t] holds the endogenous grid of
# working in period t.
function solve_worker(par, a_grid; method=envelope)
    (; beta, R, y, delta, T) = par
    p = EGMProblem(; u=LogUtility(), transition=(a, z, e) -> R * a + y,
                   transition_a=(a, z, e) -> R, beta, a_grid)
    a = p.a_grid
    m_next = R .* a .+ y                            # resources next period
    v_next, a_next = log.(m_next), zero(m_next)     # period T: consume all

    sols = Vector{@NamedTuple{m::Vector{Float64}, a::Vector{Float64},
                              v::Vector{Float64}, v0::Float64}}(undef, T - 1)
    for t in T-1:-1:1
        # `_egm_step` is an internal function of QuantEcon, used here without
        # any change. It takes the policy next period as a function, which
        # it calls only at the points of m_next. `solve` and `egm_step` do not
        # apply, since they require an increasing endogenous grid.
        policy = (m, _) -> a_next[searchsortedfirst(m_next, m)]
        m = vec(QuantEcon._egm_step(p, policy))
        v = log.(m .- a) .- delta .+ beta .* v_next
        sols[t] = (; m, a, v, v0=beta * v_next[1] - delta)

        # The worker in period t works or retires, whichever is better
        v_next, a_next = work(sols[t], m_next, method)
        for i in eachindex(m_next)
            v_r = v_retire(t, m_next[i])
            if v_r > v_next[i]
                v_next[i] = v_r
                a_next[i] = m_next[i] - c_retire(t, m_next[i])
            end
        end
    end
    return sols
end

# == Worker, by value function iteration ==================================
# Value of the worker on the grid ms, trying every point of the saving grid as.
# V[t] is the value in period t.
function solve_vfi(par, ms, as)
    (; beta, R, y, delta, T) = par
    as = as[R .* as .+ y .<= ms[end]]               # m' stays on the grid
    V = Vector{Vector{Float64}}(undef, T)
    V[T] = log.(ms)
    for t in T-1:-1:1
        cont = beta .* interp(ms, V[t+1]).(R .* as .+ y) .- delta
        V[t] = map(ms) do m
            best = v_retire(t, m)
            for j in eachindex(as)
                as[j] < m || break
                best = max(best, log(m - as[j]) + cont[j])
            end
            best
        end
    end
    return V
end

# == Results ==============================================================
# Largest difference in the value of the worker over all periods and all ms
function max_diff(sols, V, ms, method)
    return maximum(eachindex(sols)) do t
        v_work, _ = work(sols[t], ms, method)
        maximum(abs.(max.(v_work, v_retire.(t, ms)) .- V[t]))
    end
end

# Resources above which the worker retires in period t, by bisection
function threshold(sols, t)
    lo, hi = 1.0, a_max
    while hi - lo > 1e-8
        m = (lo + hi) / 2
        v_work, _ = work(sols[t], [m], envelope)
        v_work[1] > v_retire(t, m) ? (lo = m) : (hi = m)
    end
    return (lo + hi) / 2
end

# The same in closed form: the worker is indifferent between retiring now and
# after one more period of work, B log((m + y / R) / m) = delta.
threshold_exact(t) = (par.y / par.R) / (exp(par.delta / B[par.T-t+1]) - 1)

num_folds(sols) = count(sol -> !issorted(sol.m), sols)

a_grid = QuantEcon.power_grid(1000, 0.0, a_max; k=1.5)
sols = solve_worker(par, a_grid)
sols_plain = solve_worker(par, a_grid; method=no_envelope)

@printf("beta = %.2f, R = %.1f, y = %.0f, delta = %.0f, T = %d\n", par.beta,
        par.R, par.y, par.delta, par.T)
@printf("DC-EGM with %d points for saving on [0, %.0f]\n", length(a_grid),
        a_max)

println("\n(a) Periods in which the endogenous grid is not monotone, ",
        "out of t = 1, ..., ", par.T - 1)
@printf("  %d\n", num_folds(sols))
println("  The fold is missed when the grid for saving is too coarse:")
@printf("  %8s  %14s  %18s\n", "points", "evenly spaced", "denser near zero")
for n in (200, 1000)
    folds = [num_folds(solve_worker(par, QuantEcon.power_grid(n, 0.0, a_max; k)))
             for k in (1.0, 1.5)]
    @printf("  %8d  %14d  %18d\n", n, folds...)
end

println("\n(b) The worker retires if m is at least the threshold")
@printf("  %4s  %10s  %12s\n", "t", "DC-EGM", "closed form")
for t in (1, 5, 10, 15)
    @printf("  %4d  %10.3f  %12.3f\n", t, threshold(sols, t), threshold_exact(t))
end
@printf("  %4d  %10.3f  %12s\n", par.T, 0.0, "-")
println("  In the last period work only has a cost, so the worker always retires.")

# The first run of each function includes compilation, so it is not timed
solve_vfi(par, range(1.0, a_max, length=10), range(0.0, a_max, length=10))
time_egm = minimum(@elapsed(solve_worker(par, a_grid)) for _ in 1:10)

println("\n(c) Largest difference in the value from value function iteration")
@printf("  DC-EGM takes %.4f seconds\n", time_egm)
@printf("  %10s  %12s  %17s  %12s\n", "VFI points", "DC-EGM",
        "without envelope", "VFI seconds")
for n in (500, 1000, 2000)
    ms = range(1.0, a_max, length=n)
    time_vfi = @elapsed V = solve_vfi(par, ms, range(0.0, a_max, length=n))
    @printf("  %10d  %12.2e  %17.2e  %12.3f\n", n,
            max_diff(sols, V, ms, envelope),
            max_diff(sols_plain, V, ms, no_envelope), time_vfi)
end

t_5 = par.T - 5
println("\n(d) Consumption with five periods left after the current one (t = ",
        t_5, ")")
@printf("  %8s  %8s  %12s\n", "m", "choice", "consumption")
for m in (10.0, 20.0, 50.0, 100.0, 104.0, 105.0, 120.0, 150.0)
    v_work, a_work = work(sols[t_5], [m], envelope)
    works = v_work[1] > v_retire(t_5, m)
    @printf("  %8.1f  %8s  %12.4f\n", m, works ? "work" : "retire",
            works ? m - a_work[1] : c_retire(t_5, m))
end
