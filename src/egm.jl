#=
Endogenous grid method (EGM) for one-dimensional dynamic programming problems
with a post-decision state.

References
----------
Carroll, C. D. (2006). The method of endogenous gridpoints for solving
dynamic stochastic optimization problems. Economics Letters, 91(3), 312-320.

https://julia.quantecon.org/dynamic_programming/egm_policy_iter.html
=#

@doc raw"""
    EGMProblem{TU,TG,TGS,TM,TE}

Dynamic programming problem with a post-decision state that can be solved by
the endogenous grid method. In the endogenous state `x` and the exogenous
state `z`, the agent chooses an action `a`, which yields the reward `u(a)`
and leaves the post-decision state `s = x - a`. The next period state is
`x' = Gamma(s, z', e')`, where `z` follows a finite Markov chain and `e` is an
IID shock. The problem is

```math
\max \; \mathbb{E} \sum_{t=0}^{\infty} \beta^t u(a_t)
\quad \text{s.t.} \quad
s_t = x_t - a_t \geq s_{\min}, \quad
x_{t+1} = \Gamma(s_t, z_{t+1}, e_{t+1}),
```

where the lower bound ``s_{\min}`` is the first point of the grid `s_grid`.
At interior choices the policy ``\sigma`` satisfies the Euler equation

```math
u'(\sigma(x, z)) =
\beta \mathbb{E} \left[ \Gamma_s(s, z', e') \, u'(\sigma(x', z')) \mid z \right],
```

where ``\Gamma_s`` is the derivative of ``\Gamma`` with respect to `s`. The
shock `e` may be a number or a tuple, for example a pair of a return shock
and an income shock.

# Fields

- `u::TU`: Reward function, such as `LogUtility` or `CRRAUtility`. The methods `derivative(u, a)` and `inv_derivative(u, m)` must be defined for it.
- `Gamma::TG`: Next period state, called as `Gamma(s, z', e')`.
- `Gamma_s::TGS`: Derivative of `Gamma` with respect to `s`, called as `Gamma_s(s, z', e')`.
- `beta::Float64`: Discount factor.
- `s_grid::Vector{Float64}`: Exogenous grid for the post-decision state. `s_grid[1]` is its lower bound.
- `mc::TM`: Markov chain of the exogenous state. Its state values are passed to `Gamma` and `Gamma_s` as `z'`.
- `shock_vals::Vector{TE}`: Nodes of the IID shock. Each element is a number or a tuple.
- `shock_weights::Vector{Float64}`: Weights of the nodes, summing to one.
"""
struct EGMProblem{TU,TG,TGS,TM<:MarkovChain,TE}
    u::TU
    Gamma::TG
    Gamma_s::TGS
    beta::Float64
    s_grid::Vector{Float64}
    mc::TM
    shock_vals::Vector{TE}
    shock_weights::Vector{Float64}
end

"""
    EGMProblem(u, Gamma, Gamma_s, beta, s_grid; mc, shock_vals, shock_weights)

Construct an `EGMProblem` from the reward function, the transition of the
endogenous state, the discount factor and the grid for the post-decision
state.

# Arguments

- `u`: Reward function, such as `LogUtility()` or `CRRAUtility(gamma)`. The methods `derivative(u, a)` and `inv_derivative(u, m)` must be defined for it.
- `Gamma`: Next period state, called as `Gamma(s, z', e')`.
- `Gamma_s`: Derivative of `Gamma` with respect to `s`, called as `Gamma_s(s, z', e')`.
- `beta::Real`: Discount factor.
- `s_grid::AbstractVector`: Increasing grid for the post-decision state. `s_grid[1]` is its lower bound, for example `-b` for a borrowing limit `b`.
- `;mc::MarkovChain`: Markov chain of the exogenous state. The default is a chain with the single state `0.0`.
- `;shock_vals::AbstractVector([0.0])`: Nodes of the IID shock. Each element is passed to `Gamma` and `Gamma_s` as is, so it can be a tuple when there are several shocks.
- `;shock_weights::AbstractVector`: Weights of the nodes. The default is equal weights.

# Returns

- `p::EGMProblem`: The problem instance.
"""
function EGMProblem(u, Gamma, Gamma_s, beta::Real, s_grid::AbstractVector;
                    mc::MarkovChain=MarkovChain(ones(1, 1), [0.0]),
                    shock_vals::AbstractVector=[0.0],
                    shock_weights::AbstractVector=
                        fill(1 / length(shock_vals), length(shock_vals)))
    e = collect(shock_vals)
    w = collect(Float64, shock_weights)
    s = collect(Float64, s_grid)
    if length(w) != length(e) || !isapprox(sum(w), 1.0)
        throw(ArgumentError("shock_weights must match shock_vals and sum to 1"))
    end
    if length(s) < 2 || !all(diff(s) .> 0)
        throw(ArgumentError("s_grid must be increasing with at least two points"))
    end
    return EGMProblem(u, Gamma, Gamma_s, Float64(beta), s, mc, e, w)
end

"""
    EGMSolution

Solution of an `EGMProblem`. Calling `sol(x, j)` returns the action at the
endogenous state `x` and the `j`-th exogenous state.

# Fields

- `x::Matrix{Float64}`: Endogenous grid of the state, one column for each exogenous state. The first row is the lower bound of the post-decision state `s_grid[1]`, where the action is zero.
- `sigma::Matrix{Float64}`: Action on the endogenous grid.
- `num_iter::Int`: Number of iterations.
- `converged::Bool`: Whether the iteration converged.
"""
struct EGMSolution
    x::Matrix{Float64}
    sigma::Matrix{Float64}
    num_iter::Int
    converged::Bool
end

(sol::EGMSolution)(x::Real, j::Integer) =
    _egm_interp(view(sol.x, :, j), view(sol.sigma, :, j), x)

# Linear interpolation. Returns `ys[1]` below the grid and extrapolates
# linearly from the last two points above it.
function _egm_interp(xs::AbstractVector, ys::AbstractVector, x::Real)
    n = length(xs)
    x <= xs[1] && return float(ys[1])
    i = min(searchsortedlast(xs, x), n - 1)
    t = (x - xs[i]) / (xs[i+1] - xs[i])
    return (1 - t) * ys[i] + t * ys[i+1]
end

# The policy that keeps the post-decision state at its lower bound,
# a = x - s_min, as a pair (x, sigma)
function _egm_initial_policy(p::EGMProblem)
    n_s, n_z = length(p.s_grid), length(p.mc.state_values)
    s_min = p.s_grid[1]
    g = collect(range(s_min, max(p.s_grid[end], s_min + 1.0), length=n_s + 1))
    x = repeat(g, 1, n_z)
    return x, x .- s_min
end

# The next period state must not fall below the lower bound of the
# post-decision state when the post-decision state is at the lower bound;
# otherwise the action would be negative.
function _egm_check_feasible(p::EGMProblem)
    s_min = p.s_grid[1]
    for z in p.mc.state_values, e in p.shock_vals
        if p.Gamma(s_min, z, e) < s_min - 1e-12
            throw(ArgumentError("lower bound of the post-decision state is " *
                                "too loose: Gamma(s_min, z', e') < s_min " *
                                "for some states"))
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
    egm_step(p, x_in, sigma_in)

Apply the Coleman-Reffett operator once, using the endogenous grid method.
The current policy is given by the action `sigma_in` on the endogenous grid
`x_in`, with one column for each exogenous state.

# Arguments

- `p::EGMProblem`: The problem.
- `x_in::AbstractMatrix`: Current endogenous grid.
- `sigma_in::AbstractMatrix`: Current action on `x_in`.

# Returns

- `x_out::Matrix{Float64}`: Updated endogenous grid. The first row is the lower bound of the post-decision state.
- `sigma_out::Matrix{Float64}`: Updated action on `x_out`.
"""
function egm_step(p::EGMProblem, x_in::AbstractMatrix, sigma_in::AbstractMatrix)
    z_vals, P = p.mc.state_values, p.mc.p
    n_s, n_z, n_e = length(p.s_grid), length(z_vals), length(p.shock_vals)

    # m[i, k] = E_e[Gamma_s(s_i, z_k, e) u'(sigma(Gamma(s_i, z_k, e), z_k))]
    m = zeros(n_s, n_z)
    for k in 1:n_z
        z_next = z_vals[k]
        x_k, sigma_k = view(x_in, :, k), view(sigma_in, :, k)
        for i in 1:n_s
            s = p.s_grid[i]
            acc = 0.0
            for l in 1:n_e
                e_next = p.shock_vals[l]
                a_next = _egm_interp(x_k, sigma_k, p.Gamma(s, z_next, e_next))
                acc += p.shock_weights[l] * p.Gamma_s(s, z_next, e_next) *
                       derivative(p.u, a_next)
            end
            m[i, k] = acc
        end
    end

    # first row: at x = s_min the action is zero, and the straight line to the
    # next point gives a = x - s_min where the constraint binds
    x_out = fill(p.s_grid[1], n_s + 1, n_z)
    sigma_out = zeros(n_s + 1, n_z)
    for j in 1:n_z, i in 1:n_s
        expectation = 0.0
        for k in 1:n_z
            expectation += P[j, k] * m[i, k]
        end
        a = inv_derivative(p.u, p.beta * expectation)
        sigma_out[i+1, j] = a
        x_out[i+1, j] = p.s_grid[i] + a
    end
    return x_out, sigma_out
end

"""
    solve(p; tol=1e-5, max_iter=1000)

Solve an `EGMProblem` by iterating `egm_step` from the policy that keeps the
post-decision state at its lower bound, until the largest change in the
action is below `tol`.

# Arguments

- `p::EGMProblem`: The problem.
- `;tol::Real(1e-5)`: Convergence tolerance.
- `;max_iter::Integer(1000)`: Maximum number of iterations.

# Returns

- `sol::EGMSolution`: The solution.

# Examples

```julia
julia> p = ifp_problem();

julia> sol = solve(p);

julia> sol.converged
true

julia> sol.num_iter
79

julia> round(sol(5.0, 1), digits=4)  # consumption at x = 5 in the first state
1.1886
```
"""
function solve(p::EGMProblem; tol::Real=1e-5, max_iter::Integer=1000)
    _egm_check_feasible(p)
    x, sigma = _egm_initial_policy(p)
    for it in 1:max_iter
        x_new, sigma_new = egm_step(p, x, sigma)
        for j in axes(x_new, 2)
            if !issorted(view(x_new, :, j))
                throw(ArgumentError("endogenous grid is not monotone; " *
                                    "the problem is outside the scope of EGM"))
            end
        end
        err = maximum(abs.(sigma_new .- sigma))
        x, sigma = x_new, sigma_new
        err < tol && return EGMSolution(x, sigma, it, true)
    end
    return EGMSolution(x, sigma, max_iter, false)
end

"""
    ifp_problem(; R, beta, gamma, mc, y, b, s_grid)

Income fluctuation problem with CRRA utility, as an `EGMProblem`. The state
`x` is cash on hand, the action is consumption `c`, the post-decision state is
savings `s = x - c >= -b`, and `x' = R * s + y(z')`. In the timing
`c + a' <= R * a + y(z)` with `a' >= -b`, this corresponds to
`x = R * a + y(z)` and `s = a'`.

# Arguments

- `;R::Real(1.01)`: Gross interest rate.
- `;beta::Real(0.96)`: Discount factor.
- `;gamma::Real(1.5)`: Coefficient of relative risk aversion. `gamma = 1` gives log utility.
- `;mc::MarkovChain`: Markov chain of the exogenous state.
- `;y(exp)`: Income as a function of the exogenous state.
- `;b::Real(0.0)`: Borrowing limit.
- `;s_grid::AbstractVector`: Grid for savings, starting at `-b`. The default is 200 evenly spaced points on `[-b, 16]`.

# Returns

- `p::EGMProblem`: The problem instance.

# Examples

```julia
julia> mc = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]));

julia> p = ifp_problem(; gamma=1.0, mc=mc, b=1.0,
                       s_grid=power_grid(16.0, 200; s_min=-1.0));

julia> sol = solve(p);

julia> round(sol(0.0, 1), digits=4)
0.7934
```
"""
function ifp_problem(; R::Real=1.01, beta::Real=0.96, gamma::Real=1.5,
                     mc::MarkovChain=MarkovChain([0.6 0.4; 0.05 0.95],
                                                 [-10.0, log(2.0)]),
                     y=exp, b::Real=0.0,
                     s_grid=range(-b, 16.0, length=200))
    beta * R < 1 ||
        throw(ArgumentError("stability condition beta * R < 1 violated"))
    isapprox(first(s_grid), -b) ||
        throw(ArgumentError("the first point of s_grid must be -b"))
    u = gamma == 1 ? LogUtility() : CRRAUtility(gamma)
    return EGMProblem(u, (s, z, e) -> R * s + y(z), (s, z, e) -> R,
                      beta, s_grid; mc=mc)
end
