#=
Upper envelope step of the endogenous grid method for problems with a discrete
choice (DC-EGM)

References
----------
Iskhakov, F., Jorgensen, T. H., Rust, J., and Schjerning, B. (2017). The
endogenous grid method for discrete-continuous dynamic choice models with (or
without) taste shocks. Quantitative Economics, 8(2), 317-365.
=#

"""
    upper_envelope(m, a, v, m_grid)

Upper envelope of the points returned by a step of the endogenous grid method
(EGM), evaluated at the points of `m_grid`. The `s`-th point says that the
action `a[s]` at the state `m[s]` satisfies the Euler equation and gives the
value `v[s]`, all conditional on one discrete choice. Each pair of consecutive
points is joined by a line segment. At each point of `m_grid`, among all
segments that contain it, the one with the largest value is chosen, and the
value and the action are interpolated linearly on that segment.

This is the idea of the upper envelope step of DC-EGM in Iskhakov, Jorgensen,
Rust and Schjerning (2017). When there is a discrete choice next period, the
value function next period is the maximum over the choices, so it has kinks and
is not concave. The Euler equation can then have several solutions at the same
state. EGM returns all of them, and the endogenous grid `m` turns back instead
of increasing. Only the solution with the largest value is optimal. The paper
drops the other points from the endogenous grid, whereas this function returns
the envelope at given points. As in the paper, the segments on which `m`
decreases are included in the comparison.

The intersections of the segments are not added to `m_grid`. The action jumps
there, so evaluate the function directly at the states where the solution is
needed, rather than interpolating its output again.

# Arguments

- `m::AbstractVector`: Endogenous grid of the state, in the order of the action grid. It need not be monotone.
- `a::AbstractVector`: Action at each point of `m`.
- `v::AbstractVector`: Value at each point of `m`, conditional on the discrete choice.
- `m_grid::AbstractVector`: States at which the envelope is evaluated, in increasing order.

The elements of `m`, `a` and `v` must be finite.

# Returns

- `v_env::Vector`: Value at each point of `m_grid`. It is `NaN` where no segment contains the point, for example below the smallest endogenous grid point, where the constraint on the action binds; the caller must fill in the value there.
- `a_env::Vector`: Action at each point of `m_grid`, `NaN` at the same points as `v_env`. If several segments give the same value, the action is that of the first one.

# Examples

The points below form the two lines `v = m` on `[0, 2]` and `v = 3m - 3` on
`[1, 3]`, which intersect at `m = 1.5`. The action jumps there from the first
line to the second. The state `4` is outside the endogenous grid.

```julia
julia> m, a, v = [0.0, 2.0, 1.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 0.0, 6.0];

julia> v_env, a_env = QuantEcon.upper_envelope(m, a, v, [0.5, 1.25, 1.75, 4.0]);

julia> v_env
4-element Vector{Float64}:
   0.5
   1.25
   2.25
 NaN

julia> a_env
4-element Vector{Float64}:
   0.25
   0.625
   2.375
 NaN
```
"""
function upper_envelope(m::AbstractVector, a::AbstractVector,
                        v::AbstractVector, m_grid::AbstractVector)
    n = length(m)
    if length(a) != n || length(v) != n
        throw(DimensionMismatch("m, a and v must have the same length, " *
                                "got $n, $(length(a)) and $(length(v))"))
    end
    n >= 2 || throw(ArgumentError("at least two points are needed"))
    # NaN in the output must mean only that no segment contains the point
    if !(all(isfinite, m) && all(isfinite, a) && all(isfinite, v))
        throw(ArgumentError("m, a and v must be finite"))
    end
    issorted(m_grid) ||
        throw(ArgumentError("m_grid must be in increasing order"))

    T = float(promote_type(eltype(m), eltype(a), eltype(v), eltype(m_grid)))
    v_env, a_env = fill(T(NaN), length(m_grid)), fill(T(NaN), length(m_grid))
    for s in 1:(n - 1)
        m0, m1 = m[s], m[s+1]
        lo, hi = minmax(m0, m1)
        for i in searchsortedfirst(m_grid, lo):searchsortedlast(m_grid, hi)
            # On a vertical segment, take the better of its two end points
            t = m0 == m1 ? T(v[s+1] > v[s]) : (m_grid[i] - m0) / (m1 - m0)
            v_i = (1 - t) * v[s] + t * v[s+1]
            if isnan(v_env[i]) || v_i > v_env[i]
                v_env[i] = v_i
                a_env[i] = (1 - t) * a[s] + t * a[s+1]
            end
        end
    end
    return v_env, a_env
end
