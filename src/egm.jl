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
    EGMProblem{TRM,TFI,TT,TTA,TMC,TE}

Dynamic programming problem that can be solved by the endogenous grid method.
In the endogenous state `m` and the exogenous state `z`, the agent chooses an
action `a`, which is also the post-decision state, and receives the reward
`r(m, z, a)`. The next period state is `m' = g(a, z', e')`, where `z` follows
a finite Markov chain and `e` is an IID shock. The problem is

```math
\max \; \mathbb{E} \sum_{t=0}^{\infty} \beta^t r(m_t, z_t, a_t)
\quad \text{s.t.} \quad
a_t \geq a_{\min}(z_t), \quad
m_{t+1} = g(a_t, z_{t+1}, e_{t+1}),
```

where the lower bound ``a_{\min}(z)`` of the action may depend on the current
exogenous state, for example as a borrowing limit that depends on current
income. It is given by `a_min`: in the `j`-th exogenous state the lower bound
is `a_min[j]`, which must be one of the points of the grid `a_grid`. By
default it is `a_grid[1]` in every state. For consumption and saving,
``r(m, z, a) = u(m - a)``. At interior choices the policy ``\sigma`` satisfies
the Euler equation

```math
-r_a(m, z, a) =
\beta \mathbb{E} \left[ r_m(m', z', \sigma(m', z')) \, g_a(a, z', e')
\mid z \right],
\quad m' = g(a, z', e'),
```

where subscripts denote partial derivatives. In the `j`-th exogenous state,
only the points of `a_grid` from `a_min[j]` on are used. For each such point
`a`, the right-hand side `x` is computed from the current policy, and the
endogenous grid point is `m = foc_inv(x, z, a)`. Where the constraint binds,
the action is `a_min[j]`.

The marginal reward ``r_m`` is assumed to be positive (possibly infinite).
`solve` checks that ``r_m(g(a_{\min}(z), z', e'), z', a_{\min}(z'))`` is
positive (possibly infinite) for all ``e'`` and all pairs of ``z`` and ``z'``
such that the transition from ``z`` to ``z'`` has positive probability, that
is, that the lower bound ``a_{\min}(z')`` is feasible in every next period
state reached from the lower bound ``a_{\min}(z)``. An infinite value arises,
for example, as the marginal utility of zero consumption next period. The
shock `e` may be a number or a tuple, for example a pair of a return shock and
an income shock.

# Fields

- `reward_m::TRM`: Partial derivative of the reward `r` with respect to `m`, called as `reward_m(m, z, a)`.
- `foc_inv::TFI`: Inverse of the first-order condition, called as `foc_inv(x, z, a)`; returns the `m` at which `-r_a(m, z, a) = x`.
- `transition::TT`: Next period state, called as `transition(a, z', e')`.
- `transition_a::TTA`: Partial derivative of the transition with respect to `a`, called as `transition_a(a, z', e')`.
- `beta::Float64`: Discount factor.
- `a_grid::Vector{Float64}`: Increasing grid for the action.
- `a_min::Vector{Float64}`: Lower bound of the action in each exogenous state. Each element is a point of `a_grid`.
- `mc::TMC`: Markov chain of the exogenous state. Its state values are passed to the functions as `z` and `z'`.
- `shocks::Vector{TE}`: Nodes of the IID shock. Each element is a number or a tuple.
- `weights::Vector{Float64}`: Weights of the nodes, summing to one.
"""
struct EGMProblem{TRM,TFI,TT,TTA,TMC<:MarkovChain,TE}
    reward_m::TRM
    foc_inv::TFI
    transition::TT
    transition_a::TTA
    beta::Float64
    a_grid::Vector{Float64}
    a_min::Vector{Float64}
    mc::TMC
    shocks::Vector{TE}
    weights::Vector{Float64}
end

"""
    EGMProblem(; transition, transition_a, beta, a_grid,
               u, u_prime, u_prime_inv, reward_m, foc_inv,
               a_min, mc, shocks, weights)

Construct an `EGMProblem`. All arguments are keyword arguments. The reward is
given in exactly one of the following three ways; any other combination throws
an `ArgumentError`.

- `u`: a utility type such as `LogUtility()` or `CRRAUtility(gamma)`, for
  consumption and saving with the reward `u(m - a)`: the consumption is
  `m - a` and the action `a` is saving. Then
  `reward_m = (m, z, a) -> derivative(u, m - a)` and
  `foc_inv = (x, z, a) -> a + derivativeinv(u, x)`.
- `u_prime` and `u_prime_inv`: the marginal utility and its inverse, for the
  same reward `u(m - a)`. Then `reward_m = (m, z, a) -> u_prime(m - a)` and
  `foc_inv = (x, z, a) -> a + u_prime_inv(x)`.
- `reward_m` and `foc_inv`: the partial derivative of a general reward
  `r(m, z, a)` and the inverse of the first-order condition.

The lower bound of the action may differ across the exogenous states, for
example when the borrowing limit depends on current income. It is given by
`a_min`: in the `j`-th state the action must be at least `a_min[j]`. Each
`a_min[j]` must be equal to one of the points of `a_grid` other than the last
one, without rounding, so include the lower bounds when constructing the grid,
for example by `a_grid = sort(union(a_grid, a_min))`. An `ArgumentError` is
thrown otherwise.

When the reward is `u(m - a)`, that is, when `u` or the pair `u_prime` and
`u_prime_inv` is given, the constructor checks that the consumption next
period is not negative when saving is at its lower bound, that is,
`transition(a_min[j], z', e') - a_min[k] >= 0`, where `z'` is the `k`-th
state, for all `e'` and all `j` and `k` such that the transition probability
from the `j`-th to the `k`-th state is positive, and throws an `ArgumentError`
otherwise. The check in `solve` that the marginal reward is positive does not
detect every such lower bound, since the marginal utility can be positive even
for negative consumption: the utility types extend `u` linearly below `1e-10`,
and `u_prime(c) = c^(-2)` is positive for `c < 0`. For a utility function that
allows negative consumption, such as exponential utility, give `reward_m` and
`foc_inv` instead.

# Arguments

- `;transition`: Next period state, called as `transition(a, z', e')`. Required.
- `;transition_a`: Partial derivative of the transition with respect to `a`, called as `transition_a(a, z', e')`. Required.
- `;beta::Real`: Discount factor. Required.
- `;a_grid::AbstractVector`: Increasing grid for the action. Unless `a_min` is given, `a_grid[1]` is the lower bound of the action, for example `-b` for a borrowing limit `b`. Required.
- `;u::AbstractUtility`: Utility function. The methods `derivative(u, c)` and `derivativeinv(u, x)` must be defined for it.
- `;u_prime`: Marginal utility, called as `u_prime(c)`.
- `;u_prime_inv`: Inverse of `u_prime`, called as `u_prime_inv(x)`.
- `;reward_m`: Partial derivative of the reward `r` with respect to `m`, called as `reward_m(m, z, a)`. It must be positive (possibly infinite).
- `;foc_inv`: Inverse of the first-order condition, called as `foc_inv(x, z, a)`; returns the `m` at which `-r_a(m, z, a) = x`.
- `;a_min::AbstractVector`: Lower bound of the action in each exogenous state, with one element for each state of `mc`. Each element must be a point of `a_grid` other than the last one. The default is `a_grid[1]` in every state.
- `;mc::MarkovChain`: Markov chain of the exogenous state. The default is a chain with the single state `0.0`.
- `;shocks::AbstractVector([0.0])`: Nodes of the IID shock. Each element is passed to `transition` and `transition_a` as is, so it can be a tuple when there are several shocks.
- `;weights::AbstractVector`: Weights of the nodes. The default is equal weights.

# Returns

- `p::EGMProblem`: The problem instance.

# Examples

```julia
julia> mc = MarkovChain([0.6 0.4; 0.05 0.95], [-10.0, log(2.0)]);

julia> R, gamma = 1.01, 1.5;

julia> transition, transition_a = (a, z, e) -> R * a + exp(z), (a, z, e) -> R;

julia> a_grid = range(0.0, 16.0, length=200);

julia> p = EGMProblem(; u=CRRAUtility(gamma), transition, transition_a,
                      beta=0.96, a_grid, mc);

julia> p.reward_m(3.0, 0.0, 2.0)  # derivative(u, 3 - 2)
1.0

julia> p = EGMProblem(; u_prime=c -> c^(-gamma),
                      u_prime_inv=x -> x^(-1 / gamma),
                      transition, transition_a, beta=0.96, a_grid, mc);

julia> p.reward_m(3.0, 0.0, 2.0)  # u_prime(3 - 2)
1.0
```

A borrowing limit that depends on current income: up to 0.3 can be borrowed
when income is 1.0, and up to 1.0 when income is 2.0.

```julia
julia> mc = MarkovChain([0.6 0.4; 0.05 0.95], [1.0, 2.0]);

julia> a_min = [-0.3, -1.0];

julia> a_grid = sort(union(QuantEcon.power_grid(200, -1.0, 16.0), a_min));

julia> p = EGMProblem(; u=CRRAUtility(2.0),
                      transition=(a, z, e) -> 1.02 * a + z,
                      transition_a=(a, z, e) -> 1.02,
                      beta=0.96, a_grid, a_min, mc);

julia> res = solve(p);

julia> res(-0.1, 1), res(-0.1, 2)  # the constraint binds at m = -0.1
(-0.3, -1.0)
```
"""
function EGMProblem(; transition, transition_a, beta::Real,
                    a_grid::AbstractVector,
                    u::Union{Nothing,AbstractUtility}=nothing,
                    u_prime=nothing, u_prime_inv=nothing,
                    reward_m=nothing, foc_inv=nothing,
                    a_min::Union{Nothing,AbstractVector}=nothing,
                    mc::MarkovChain=MarkovChain(ones(1, 1), [0.0]),
                    shocks::AbstractVector=[0.0],
                    weights::AbstractVector=
                        fill(1 / length(shocks), length(shocks)))
    given = map(!isnothing, (u, u_prime, u_prime_inv, reward_m, foc_inv))
    if given == (true, false, false, false, false)
        r_m = (m, z, a) -> derivative(u, m - a)
        f_inv = (x, z, a) -> a + derivativeinv(u, x)
    elseif given == (false, true, true, false, false)
        r_m = (m, z, a) -> u_prime(m - a)
        f_inv = (x, z, a) -> a + u_prime_inv(x)
    elseif given == (false, false, false, true, true)
        r_m, f_inv = reward_m, foc_inv
    else
        throw(ArgumentError("exactly one of `u`, the pair `u_prime` and " *
                            "`u_prime_inv`, or the pair `reward_m` and " *
                            "`foc_inv` must be given"))
    end

    e_vals = collect(shocks)
    w = collect(Float64, weights)
    grid = collect(Float64, a_grid)
    if length(w) != length(e_vals) || !isapprox(sum(w), 1.0)
        throw(ArgumentError("weights must match shocks and sum to 1"))
    end
    if length(grid) < 2 || !all(diff(grid) .> 0)
        throw(ArgumentError("a_grid must be increasing with at least two points"))
    end
    n_z = length(mc.state_values)
    lbs = a_min === nothing ? fill(grid[1], n_z) : collect(Float64, a_min)
    _egm_check_a_min(lbs, grid, n_z)
    # The reward is u(m - a) unless `reward_m` is given
    if reward_m === nothing
        _egm_check_consumption(transition, lbs, mc, e_vals)
    end

    return EGMProblem(r_m, f_inv, transition, transition_a,
                      Float64(beta), grid, lbs, mc, e_vals, w)
end

# There must be one lower bound for each exogenous state, each a point of
# a_grid with at least one point above it, as interpolation needs two points.
function _egm_check_a_min(a_min, a_grid, n_z)
    if length(a_min) != n_z
        throw(ArgumentError("a_min must have one element for each exogenous " *
                            "state: expected $n_z, got $(length(a_min))"))
    end
    for (j, lb) in enumerate(a_min)
        if lb < a_grid[1]
            throw(ArgumentError("a_min[$j] = $lb is smaller than " *
                                "a_grid[1] = $(a_grid[1])"))
        elseif !(lb in a_grid)
            throw(ArgumentError("a_min[$j] = $lb is not a point of a_grid"))
        elseif lb == a_grid[end]
            throw(ArgumentError("a_min[$j] = $lb is the last point of " *
                                "a_grid; at least one point above it is " *
                                "needed"))
        end
    end
    return nothing
end

# Rows of the endogenous grid used in an exogenous state with the lower bound
# `a_min`: those of the points of `a_grid` from `a_min` on.
_egm_rows(a_grid::AbstractVector, a_min::Real) =
    findfirst(==(a_min), a_grid)::Int:length(a_grid)

# With the reward u(m - a), consumption next period must not be negative when
# saving is at its lower bound a_min[j] today and a_min[k] tomorrow, for each
# transition from j to k with positive probability.
function _egm_check_consumption(transition, a_min, mc::MarkovChain, shocks)
    z_vals, P = mc.state_values, mc.p
    for j in eachindex(a_min), k in eachindex(a_min)
        P[j, k] > 0 || continue
        for e in shocks
            if !(transition(a_min[j], z_vals[k], e) - a_min[k] >= 0)
                throw(ArgumentError("lower bound of saving is not feasible: " *
                                    "transition(a_min[$j], z', e') - " *
                                    "a_min[$k] < 0 at z' = $(z_vals[k]), " *
                                    "e' = $e"))
            end
        end
    end
    return nothing
end

"""
    EGMResult

Result of `solve` for an `EGMProblem`. Calling `res(m, j)` returns the action
at the endogenous state `m` and the `j`-th exogenous state, by linear
interpolation of `a_grid` on the endogenous grid `res.m[:, j]`, using only the
points of `a_grid` from `a_min[j]` on. Below the grid the action is
`a_min[j]`, the lower bound of the action, where the constraint binds; above
the grid it is extrapolated linearly.

# Fields

- `m::Matrix{Float64}`: Endogenous grid of the state. `m[i, j]` is the state at which the action is `a_grid[i]` in the `j`-th exogenous state, and `NaN` if `a_grid[i] < a_min[j]`.
- `a_grid::Vector{Float64}`: Grid for the action, a copy of that of the problem.
- `a_min::Vector{Float64}`: Lower bound of the action in each exogenous state, a copy of that of the problem.
- `num_iter::Int`: Number of iterations.
- `converged::Bool`: Whether the iteration converged.
"""
struct EGMResult
    m::Matrix{Float64}
    a_grid::Vector{Float64}
    a_min::Vector{Float64}
    num_iter::Int
    converged::Bool
end

function (res::EGMResult)(m::Real, j::Integer)
    rows = _egm_rows(res.a_grid, res.a_min[j])
    return _egm_interp(view(res.m, rows, j), view(res.a_grid, rows), m)
end

# Linear interpolation. Returns `ys[1]` below the grid and extrapolates
# linearly from the last two points above it.
function _egm_interp(xs::AbstractVector, ys::AbstractVector, x::Real)
    n = length(xs)
    x <= xs[1] && return float(ys[1])
    i = min(searchsortedlast(xs, x), n - 1)
    t = (x - xs[i]) / (xs[i+1] - xs[i])
    return (1 - t) * ys[i] + t * ys[i+1]
end

# For each transition from j to k with positive probability, the action
# a_min[k] must be feasible in every next period state reached from a_min[j]:
# the marginal reward there must be positive. +Inf is allowed, as the marginal
# utility of zero consumption; NaN is not. A DomainError from reward_m, as from
# a negative number raised to a non-integer power, also means that the action
# is not feasible; any other error is rethrown.
function _egm_check_feasible(p::EGMProblem)
    z_vals, P = p.mc.state_values, p.mc.p
    for j in eachindex(p.a_min), k in eachindex(p.a_min)
        P[j, k] > 0 || continue
        z = z_vals[k]
        for e in p.shocks
            m_next = p.transition(p.a_min[j], z, e)
            d = try
                p.reward_m(m_next, z, p.a_min[k])
            catch err
                err isa DomainError || rethrow()
                nothing
            end
            if !(d isa Real && !isnan(d) && d > 0)
                throw(ArgumentError("lower bound of the action is not " *
                                    "feasible: reward_m(transition(" *
                                    "a_min[$j], z', e'), z', a_min[$k]) is " *
                                    "not positive at z' = $z, e' = $e"))
            end
        end
    end
    return nothing
end

"""
    power_grid(n, lb, ub; k=3.0)

Grid of `n` points on `[lb, ub]` with points concentrated near `lb`, given by
`lb + (ub - lb) * ((i - 1) / (n - 1))^k` for `i = 1, ..., n`.

# Arguments

- `n::Integer`: Number of grid points.
- `lb::Real`: Smallest grid point.
- `ub::Real`: Largest grid point.
- `;k::Real(3.0)`: Curvature. `k = 1` gives an evenly spaced grid.

# Returns

- `grid::Vector{Float64}`: The grid.

# Examples

```julia
julia> QuantEcon.power_grid(5, 0.0, 16.0; k=2.0)
5-element Vector{Float64}:
  0.0
  1.0
  4.0
  9.0
 16.0
```
"""
power_grid(n::Integer, lb::Real, ub::Real; k::Real=3.0) =
    [lb + (ub - lb) * ((i - 1) / (n - 1))^k for i in 1:n]

"""
    egm_step(p, m_in)

Apply the Coleman-Reffett operator once, using the endogenous grid method.
The current policy is given by the endogenous grid `m_in`: in the `j`-th
exogenous state, the action is `p.a_grid[i]` at the state `m_in[i, j]`. Only
the rows with `p.a_grid[i] >= p.a_min[j]` are used; the other elements of the
`j`-th column of `m_in` are ignored, and those of the output are `NaN`.

# Arguments

- `p::EGMProblem`: The problem.
- `m_in::AbstractMatrix`: Current endogenous grid, with one row for each point of `p.a_grid` and one column for each exogenous state.

# Returns

- `m_out::Matrix{Float64}`: Updated endogenous grid, of the same size as `m_in`.
"""
function egm_step(p::EGMProblem, m_in::AbstractMatrix)
    expected = (length(p.a_grid), length(p.mc.state_values))
    if size(m_in) != expected
        throw(DimensionMismatch("m_in must be of size $expected, " *
                                "got $(size(m_in))"))
    end
    rows = [_egm_rows(p.a_grid, lb) for lb in p.a_min]
    return _egm_step(p, (m, k) -> _egm_interp(view(m_in, rows[k], k),
                                              view(p.a_grid, rows[k]), m))
end

# The same step from a policy given as a function: `policy(m, k)` is the action
# at the endogenous state `m` and the `k`-th exogenous state. `solve` uses it
# for the initial policy, which cannot be written as an endogenous grid.
# Transitions with zero probability are left out, not multiplied by zero: they
# are not covered by the feasibility check, so the marginal reward after them
# may be NaN or infinite, or throw a DomainError.
function _egm_step(p::EGMProblem, policy)
    z_vals, P = p.mc.state_values, p.mc.p
    n_a, n_z, n_e = length(p.a_grid), length(z_vals), length(p.shocks)
    rows = [_egm_rows(p.a_grid, lb) for lb in p.a_min]

    # q[i, k] = E_e[transition_a(a_i, z_k, e) reward_m(m', z_k, sigma(m', z_k))]
    # with m' = transition(a_i, z_k, e), computed only for the actions a_i
    # that can be chosen in some state from which z_k is reached
    q = fill(NaN, n_a, n_z)
    for k in 1:n_z
        z_next = z_vals[k]
        i_min = minimum(P[j, k] > 0 ? first(rows[j]) : n_a + 1 for j in 1:n_z)
        for i in i_min:n_a
            a = p.a_grid[i]
            acc = 0.0
            for l in 1:n_e
                e_next = p.shocks[l]
                m_next = p.transition(a, z_next, e_next)
                a_next = policy(m_next, k)
                acc += p.weights[l] * p.transition_a(a, z_next, e_next) *
                       p.reward_m(m_next, z_next, a_next)
            end
            q[i, k] = acc
        end
    end

    m_out = fill(NaN, n_a, n_z)
    for j in 1:n_z, i in rows[j]
        expectation = 0.0
        for k in 1:n_z
            P[j, k] > 0 || continue
            expectation += P[j, k] * q[i, k]
        end
        m_out[i, j] = p.foc_inv(p.beta * expectation, z_vals[j], p.a_grid[i])
    end
    return m_out
end

"""
    solve(p; tol=1e-5, max_iter=1000)

Solve an `EGMProblem` by iterating `egm_step`, starting from the policy that
chooses the lower bound `p.a_min[j]` of the action in the `j`-th exogenous
state, until the largest change in the endogenous grid at the same point of
`p.a_grid` is below `tol`. Only the points of `p.a_grid` from `p.a_min[j]` on
are used in the `j`-th state. The first iteration is not checked for
convergence, since the initial policy has no endogenous grid. Before
iterating, check that the lower bound of the action is feasible in every next
period state reached from the lower bound of this period (see `EGMProblem`).

# Arguments

- `p::EGMProblem`: The problem.
- `;tol::Real(1e-5)`: Convergence tolerance.
- `;max_iter::Integer(1000)`: Maximum number of iterations, at least 1.

# Returns

- `res::EGMResult`: The result.

# Examples

```julia
julia> mc = MarkovChain([0.6 0.4; 0.05 0.95], [-10.0, log(2.0)]);

julia> R = 1.01;

julia> p = EGMProblem(; u=CRRAUtility(1.5),
                      transition=(a, z, e) -> R * a + exp(z),
                      transition_a=(a, z, e) -> R,
                      beta=0.96, a_grid=QuantEcon.power_grid(200, 0.0, 16.0),
                      mc);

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
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1"))
    _egm_check_feasible(p)

    # First iteration: the action tomorrow is at its lower bound
    m = _egm_step(p, (m_next, k) -> p.a_min[k])
    _egm_check_monotone(p, m)

    for it in 2:max_iter
        m_new = egm_step(p, m)
        _egm_check_monotone(p, m_new)
        err = _egm_distance(p, m_new, m)
        m = m_new
        err < tol &&
            return EGMResult(m, copy(p.a_grid), copy(p.a_min), it, true)
    end
    return EGMResult(m, copy(p.a_grid), copy(p.a_min), max_iter, false)
end

# Largest difference between two endogenous grids, over the rows used in each
# exogenous state. A NaN in these rows is propagated, so that the iteration is
# not taken to have converged.
function _egm_distance(p::EGMProblem, m1::AbstractMatrix, m2::AbstractMatrix)
    return maximum(eachindex(p.a_min)) do j
        rows = _egm_rows(p.a_grid, p.a_min[j])
        maximum(i -> abs(m1[i, j] - m2[i, j]), rows)
    end
end

# Each column of the endogenous grid must be increasing over the rows used in
# that exogenous state.
function _egm_check_monotone(p::EGMProblem, m::AbstractMatrix)
    if !all(issorted(view(m, _egm_rows(p.a_grid, p.a_min[j]), j))
            for j in eachindex(p.a_min))
        throw(ArgumentError("endogenous grid is not monotone; " *
                            "the problem is outside the scope of EGM"))
    end
    return nothing
end
