#=
Endogenous grid method (EGM) for one-dimensional dynamic programming problems
whose action is the post-decision state.

References
----------
Carroll, C. D. (2006). The method of endogenous gridpoints for solving
dynamic stochastic optimization problems. Economics Letters, 91(3), 312-320.

https://julia.quantecon.org/dynamic_programming/egm_policy_iter.html
=#

@doc raw"""
    EGMProblem{TDR,TFI,TT,TDT,TMC,TE}

Dynamic programming problem that can be solved by the endogenous grid method.
In the endogenous state `m` and the exogenous state `z`, the agent chooses an
action `a`, which is also the post-decision state, and receives the reward
`r(m, z, a)`. The next period state is `m' = g(a, z', e')`, where `z` follows
a finite Markov chain and `e` is an IID shock. The problem is

```math
\max \; \mathbb{E} \sum_{t=0}^{\infty} \beta^t r(m_t, z_t, a_t)
\quad \text{s.t.} \quad
a_t \geq a_{\min}, \quad
m_{t+1} = g(a_t, z_{t+1}, e_{t+1}),
```

where the lower bound ``a_{\min}`` is the first point of the grid `a_grid`.
For consumption and saving, ``r(m, z, a) = u(m - a)``. At interior choices
the policy ``\sigma`` satisfies the Euler equation

```math
-r_a(m, z, a) =
\beta \mathbb{E} \left[ r_m(m', z', \sigma(m', z')) \, g_a(a, z', e')
\mid z \right],
\quad m' = g(a, z', e'),
```

where subscripts denote partial derivatives. For each point `a` of `a_grid`,
the right-hand side `x` is computed from the current policy, and the
endogenous grid point is `m = foc_inv(x, z, a)`. Where the constraint binds,
the action is `a_grid[1]`.

The marginal reward ``r_m`` is assumed to be positive (possibly infinite).
`solve` checks that ``r_m(g(a_{\min}, z', e'), z', a_{\min})`` is positive
(possibly infinite) for all ``z'`` and ``e'``, that is, that the action
``a_{\min}`` is feasible in every next period state reached from
``a_{\min}``. An infinite value arises, for example, as the marginal utility
of zero consumption next period. The shock `e` may be a number or
a tuple, for example a pair of a return shock and an income shock.

# Fields

- `dreward_dm::TDR`: Derivative of the reward with respect to `m`, called as `dreward_dm(m, z, a)`.
- `foc_inv::TFI`: Inverse of the first-order condition, called as `foc_inv(x, z, a)`; returns the `m` at which `-r_a(m, z, a) = x`.
- `transition::TT`: Next period state, called as `transition(a, z', e')`.
- `dtransition_da::TDT`: Derivative of `transition` with respect to `a`, called as `dtransition_da(a, z', e')`.
- `beta::Float64`: Discount factor.
- `a_grid::Vector{Float64}`: Increasing grid for the action. `a_grid[1]` is its lower bound.
- `mc::TMC`: Markov chain of the exogenous state. Its state values are passed to the functions as `z` and `z'`.
- `shocks::Vector{TE}`: Nodes of the IID shock. Each element is a number or a tuple.
- `weights::Vector{Float64}`: Weights of the nodes, summing to one.
"""
struct EGMProblem{TDR,TFI,TT,TDT,TMC<:MarkovChain,TE}
    dreward_dm::TDR
    foc_inv::TFI
    transition::TT
    dtransition_da::TDT
    beta::Float64
    a_grid::Vector{Float64}
    mc::TMC
    shocks::Vector{TE}
    weights::Vector{Float64}
end

"""
    EGMProblem(dreward_dm, foc_inv, transition, dtransition_da, beta, a_grid;
               mc, shocks, weights)

Construct an `EGMProblem` from the derivatives of the reward and the
transition, the discount factor and the grid for the action.

# Arguments

- `dreward_dm`: Derivative of the reward with respect to `m`, called as `dreward_dm(m, z, a)`. It must be positive (possibly infinite).
- `foc_inv`: Inverse of the first-order condition, called as `foc_inv(x, z, a)`; returns the `m` at which `-r_a(m, z, a) = x`.
- `transition`: Next period state, called as `transition(a, z', e')`.
- `dtransition_da`: Derivative of `transition` with respect to `a`, called as `dtransition_da(a, z', e')`.
- `beta::Real`: Discount factor.
- `a_grid::AbstractVector`: Increasing grid for the action. `a_grid[1]` is its lower bound, for example `-b` for a borrowing limit `b`.
- `;mc::MarkovChain`: Markov chain of the exogenous state. The default is a chain with the single state `0.0`.
- `;shocks::AbstractVector([0.0])`: Nodes of the IID shock. Each element is passed to `transition` and `dtransition_da` as is, so it can be a tuple when there are several shocks.
- `;weights::AbstractVector`: Weights of the nodes. The default is equal weights.

# Returns

- `p::EGMProblem`: The problem instance.
"""
function EGMProblem(dreward_dm, foc_inv, transition, dtransition_da,
                    beta::Real, a_grid::AbstractVector;
                    mc::MarkovChain=MarkovChain(ones(1, 1), [0.0]),
                    shocks::AbstractVector=[0.0],
                    weights::AbstractVector=
                        fill(1 / length(shocks), length(shocks)))
    e = collect(shocks)
    w = collect(Float64, weights)
    a = collect(Float64, a_grid)
    if length(w) != length(e) || !isapprox(sum(w), 1.0)
        throw(ArgumentError("weights must match shocks and sum to 1"))
    end
    if length(a) < 2 || !all(diff(a) .> 0)
        throw(ArgumentError("a_grid must be increasing with at least two points"))
    end
    return EGMProblem(dreward_dm, foc_inv, transition, dtransition_da,
                      Float64(beta), a, mc, e, w)
end

"""
    EGMProblem(transition, dtransition_da, beta, a_grid;
               u_prime, u_prime_inv, mc, shocks, weights)

Construct an `EGMProblem` for consumption and saving, with the reward
`u(m - a)`: the consumption is `m - a` and the action `a` is saving. The
derivative of the reward is `dreward_dm = (m, z, a) -> u_prime(m - a)` and the
inverse of the first-order condition is
`foc_inv = (x, z, a) -> a + u_prime_inv(x)`. For a utility type such as
`LogUtility` or `CRRAUtility`, the method `EGMProblem(u, transition,
dtransition_da, beta, a_grid)` can be used instead.

# Arguments

- `transition`: Next period state, called as `transition(a, z', e')`.
- `dtransition_da`: Derivative of `transition` with respect to `a`, called as `dtransition_da(a, z', e')`.
- `beta::Real`: Discount factor.
- `a_grid::AbstractVector`: Increasing grid for saving. `a_grid[1]` is its lower bound, for example `-b` for a borrowing limit `b`.
- `;u_prime`: Marginal utility, called as `u_prime(c)`. Required.
- `;u_prime_inv`: Inverse of `u_prime`, called as `u_prime_inv(x)`. Required.
- `;mc::MarkovChain`: Markov chain of the exogenous state. The default is a chain with the single state `0.0`.
- `;shocks::AbstractVector([0.0])`: Nodes of the IID shock.
- `;weights::AbstractVector`: Weights of the nodes. The default is equal weights.

# Returns

- `p::EGMProblem`: The problem instance.

# Examples

```julia
julia> mc = MarkovChain([0.6 0.4; 0.05 0.95], [-10.0, log(2.0)]);

julia> R, gamma = 1.01, 1.5;

julia> p = EGMProblem((a, z, e) -> R * a + exp(z), (a, z, e) -> R,
                      0.96, power_grid(16.0, 200);
                      u_prime=c -> c^(-gamma), u_prime_inv=x -> x^(-1 / gamma),
                      mc=mc);

julia> p.dreward_dm(3.0, 0.0, 2.0)  # u'(3 - 2)
1.0
```
"""
function EGMProblem(transition, dtransition_da, beta::Real,
                    a_grid::AbstractVector; u_prime, u_prime_inv, kwargs...)
    dreward_dm = (m, z, a) -> u_prime(m - a)
    foc_inv = (x, z, a) -> a + u_prime_inv(x)
    return EGMProblem(dreward_dm, foc_inv, transition, dtransition_da,
                      beta, a_grid; kwargs...)
end

"""
    EGMProblem(u, transition, dtransition_da, beta, a_grid; mc, shocks, weights)

Construct an `EGMProblem` for consumption and saving from a utility type, with
the reward `u(m - a)`: the consumption is `m - a` and the action `a` is
saving. The derivative of the reward is
`dreward_dm = (m, z, a) -> derivative(u, m - a)` and the inverse of the
first-order condition is `foc_inv = (x, z, a) -> a + derivativeinv(u, x)`.

Since the utility types extend `u` linearly below `1e-10`, `derivative(u, c)`
is positive even for negative consumption, and the check in `solve` that the
marginal reward is positive does not detect an infeasible lower bound of
saving. This constructor therefore checks that the consumption next period is
not negative when saving is at its lower bound, that is,
`transition(a_grid[1], z', e') - a_grid[1] >= 0` for all `z'` and `e'`, and
throws an `ArgumentError` otherwise.

# Arguments

- `u::AbstractUtility`: Utility function, such as `LogUtility()` or `CRRAUtility(gamma)`. The methods `derivative(u, c)` and `derivativeinv(u, x)` must be defined for it.
- `transition`: Next period state, called as `transition(a, z', e')`.
- `dtransition_da`: Derivative of `transition` with respect to `a`, called as `dtransition_da(a, z', e')`.
- `beta::Real`: Discount factor.
- `a_grid::AbstractVector`: Increasing grid for saving. `a_grid[1]` is its lower bound, for example `-b` for a borrowing limit `b`.
- `;mc::MarkovChain`: Markov chain of the exogenous state. The default is a chain with the single state `0.0`.
- `;shocks::AbstractVector([0.0])`: Nodes of the IID shock.
- `;weights::AbstractVector`: Weights of the nodes. The default is equal weights.

# Returns

- `p::EGMProblem`: The problem instance.

# Examples

```julia
julia> mc = MarkovChain([0.6 0.4; 0.05 0.95], [-10.0, log(2.0)]);

julia> R = 1.01;

julia> p = EGMProblem(CRRAUtility(1.5), (a, z, e) -> R * a + exp(z),
                      (a, z, e) -> R, 0.96, power_grid(16.0, 200); mc=mc);

julia> p.dreward_dm(3.0, 0.0, 2.0)  # derivative(u, 3 - 2)
1.0
```
"""
function EGMProblem(u::AbstractUtility, transition, dtransition_da,
                    beta::Real, a_grid::AbstractVector; kwargs...)
    dreward_dm = (m, z, a) -> derivative(u, m - a)
    foc_inv = (x, z, a) -> a + derivativeinv(u, x)
    p = EGMProblem(dreward_dm, foc_inv, transition, dtransition_da,
                   beta, a_grid; kwargs...)
    a_min = p.a_grid[1]
    for z in p.mc.state_values, e in p.shocks
        if !(p.transition(a_min, z, e) - a_min >= 0)
            throw(ArgumentError("lower bound of saving is not feasible: " *
                                "transition(a_grid[1], z', e') - a_grid[1] " *
                                "< 0 at z' = $z, e' = $e"))
        end
    end
    return p
end

"""
    EGMResult

Result of `solve` for an `EGMProblem`. Calling `res(m, j)` returns the action
at the endogenous state `m` and the `j`-th exogenous state, by linear
interpolation on the endogenous grid. Below the grid the action is `a[1, j]`,
the lower bound of the action, where the constraint binds; above the grid it
is extrapolated linearly.

# Fields

- `m::Matrix{Float64}`: Endogenous grid of the state, one column for each exogenous state.
- `a::Matrix{Float64}`: Action on the endogenous grid.
- `num_iter::Int`: Number of iterations.
- `converged::Bool`: Whether the iteration converged.
"""
struct EGMResult
    m::Matrix{Float64}
    a::Matrix{Float64}
    num_iter::Int
    converged::Bool
end

(res::EGMResult)(m::Real, j::Integer) =
    _egm_interp(view(res.m, :, j), view(res.a, :, j), m)

# Linear interpolation. Returns `ys[1]` below the grid and extrapolates
# linearly from the last two points above it.
function _egm_interp(xs::AbstractVector, ys::AbstractVector, x::Real)
    n = length(xs)
    x <= xs[1] && return float(ys[1])
    i = min(searchsortedlast(xs, x), n - 1)
    t = (x - xs[i]) / (xs[i+1] - xs[i])
    return (1 - t) * ys[i] + t * ys[i+1]
end

# The policy a = a_grid[1] in every state, as a pair (m, a). The values of m
# only need to be increasing, since the action is constant.
function _egm_initial_policy(p::EGMProblem)
    n_z = length(p.mc.state_values)
    m = repeat(p.a_grid, 1, n_z)
    return m, fill(p.a_grid[1], size(m))
end

# The action a_grid[1] must be feasible in every next period state reached
# from a_grid[1]: the marginal reward there must be positive. +Inf is
# allowed, as the marginal utility of zero consumption; NaN is not.
function _egm_check_feasible(p::EGMProblem)
    a_min = p.a_grid[1]
    for z in p.mc.state_values, e in p.shocks
        m_next = p.transition(a_min, z, e)
        d = try
            p.dreward_dm(m_next, z, a_min)
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        if !(d isa Real && !isnan(d) && d > 0)
            throw(ArgumentError("lower bound of the action is not feasible: " *
                                "dreward_dm(transition(a_min, z', e'), z', " *
                                "a_min) is not positive at " *
                                "z' = $z, e' = $e"))
        end
    end
    return nothing
end

"""
    power_grid(s_max, n; k=3.0, s_min=0.0)

Grid on `[s_min, s_max]` with points concentrated near `s_min`, given by
`s_min + (s_max - s_min) * ((i - 1) / (n - 1))^k` for `i = 1, ..., n`.

# Arguments

- `s_max::Real`: Largest grid point.
- `n::Integer`: Number of grid points.
- `;k::Real(3.0)`: Curvature. `k = 1` gives an evenly spaced grid.
- `;s_min::Real(0.0)`: Smallest grid point.

# Returns

- `grid::Vector{Float64}`: The grid.

# Examples

```julia
julia> power_grid(16.0, 5; k=2.0)
5-element Vector{Float64}:
  0.0
  1.0
  4.0
  9.0
 16.0
```
"""
power_grid(s_max::Real, n::Integer; k::Real=3.0, s_min::Real=0.0) =
    [s_min + (s_max - s_min) * ((i - 1) / (n - 1))^k for i in 1:n]

"""
    egm_step(p, m_in, a_in)

Apply the Coleman-Reffett operator once, using the endogenous grid method.
The current policy is given by the action `a_in` on the endogenous grid
`m_in`, with one column for each exogenous state.

# Arguments

- `p::EGMProblem`: The problem.
- `m_in::AbstractMatrix`: Current endogenous grid.
- `a_in::AbstractMatrix`: Current action on `m_in`.

# Returns

- `m_out::Matrix{Float64}`: Updated endogenous grid, with one row for each point of `p.a_grid`.
- `a_out::Matrix{Float64}`: Action on `m_out`, equal to `p.a_grid` in each column.
"""
function egm_step(p::EGMProblem, m_in::AbstractMatrix, a_in::AbstractMatrix)
    z_vals, P = p.mc.state_values, p.mc.p
    n_a, n_z, n_e = length(p.a_grid), length(z_vals), length(p.shocks)

    # q[i, k] = E_e[dtransition_da(a_i, z_k, e) dreward_dm(m', z_k, sigma(m', z_k))]
    # with m' = transition(a_i, z_k, e)
    q = zeros(n_a, n_z)
    for k in 1:n_z
        z_next = z_vals[k]
        m_k, a_k = view(m_in, :, k), view(a_in, :, k)
        for i in 1:n_a
            a = p.a_grid[i]
            acc = 0.0
            for l in 1:n_e
                e_next = p.shocks[l]
                m_next = p.transition(a, z_next, e_next)
                a_next = _egm_interp(m_k, a_k, m_next)
                acc += p.weights[l] * p.dtransition_da(a, z_next, e_next) *
                       p.dreward_dm(m_next, z_next, a_next)
            end
            q[i, k] = acc
        end
    end

    m_out = zeros(n_a, n_z)
    a_out = repeat(p.a_grid, 1, n_z)
    for j in 1:n_z, i in 1:n_a
        expectation = 0.0
        for k in 1:n_z
            expectation += P[j, k] * q[i, k]
        end
        m_out[i, j] = p.foc_inv(p.beta * expectation, z_vals[j], p.a_grid[i])
    end
    return m_out, a_out
end

"""
    solve(p; tol=1e-5, max_iter=1000)

Solve an `EGMProblem` by iterating `egm_step` from the policy
`a = p.a_grid[1]`, until the largest change in the endogenous grid at the
same point of `p.a_grid` is below `tol`. The first iteration is not checked
for convergence, since the initial policy has no endogenous grid. Before
iterating, check that the action `p.a_grid[1]` is feasible in every next period
state reached from it (see `EGMProblem`).

# Arguments

- `p::EGMProblem`: The problem.
- `;tol::Real(1e-5)`: Convergence tolerance.
- `;max_iter::Integer(1000)`: Maximum number of iterations.

# Returns

- `res::EGMResult`: The result.

# Examples

```julia
julia> mc = MarkovChain([0.6 0.4; 0.05 0.95], [-10.0, log(2.0)]);

julia> R = 1.01;

julia> p = EGMProblem(CRRAUtility(1.5), (a, z, e) -> R * a + exp(z),
                      (a, z, e) -> R, 0.96, power_grid(16.0, 200); mc=mc);

julia> res = solve(p);

julia> res.converged
true

julia> res.num_iter
79

julia> round(5.0 - res(5.0, 1), digits=4)  # consumption at m = 5 in the first state
1.1889
```
"""
function solve(p::EGMProblem; tol::Real=1e-5, max_iter::Integer=1000)
    _egm_check_feasible(p)
    m, a = _egm_initial_policy(p)
    for it in 1:max_iter
        m_new, a_new = egm_step(p, m, a)
        for j in axes(m_new, 2)
            if !issorted(view(m_new, :, j))
                throw(ArgumentError("endogenous grid is not monotone; " *
                                    "the problem is outside the scope of EGM"))
            end
        end
        err = it == 1 ? Inf : maximum(abs.(m_new .- m))
        m, a = m_new, a_new
        err < tol && return EGMResult(m, a, it, true)
    end
    return EGMResult(m, a, max_iter, false)
end
