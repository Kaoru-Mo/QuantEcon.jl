# Income fluctuation problem with a borrowing limit that depends on current
# income, solved by the endogenous grid method.
#
# Model:
#
#     max  E sum_t beta^t u(c_t),     u(c) = c^(1 - gamma) / (1 - gamma)
#     s.t. c_t + a_t = m_t,
#          a_t >= a_min(z_t),
#          m_{t+1} = R a_t + z_{t+1},
#
# where m is cash on hand, a is saving (borrowing if negative), c is
# consumption, and income z follows a two-state Markov chain. The first-order
# condition is
#
#     u'(c_t) >= beta R E[u'(c_{t+1}) | z_t],
#
# with equality if a_t > a_min(z_t).
#
# Two cases are compared:
#
#   common:          a_min = -1.0 in both states
#   state-dependent: a_min = -0.3 when income is 1.0, -1.0 when income is 2.0
#
# Run from the repository root:
#     julia --project=. examples/egm_borrowing_limit.jl

using QuantEcon
using Printf

const R, beta, gamma = 1.02, 0.96, 2.0
const incomes = [1.0, 2.0]
const mc = MarkovChain([0.6 0.4; 0.05 0.95], incomes)
const cases = (("common", [-1.0, -1.0]), ("state-dependent", [-0.3, -1.0]))

# Each lower bound must be a point of the grid, so the grid is the union of two
# grids that start at -1.0 and -0.3. This also concentrates the points near both
# lower bounds, where the consumption function has kinks. The same grid is used
# in both cases.
const a_grid = sort(union(QuantEcon.power_grid(400, -1.0, 16.0),
                          QuantEcon.power_grid(400, -0.3, 16.0)))

problem(a_min) = EGMProblem(; u=CRRAUtility(gamma),
                            transition=(a, z, e) -> R * a + z,
                            transition_a=(a, z, e) -> R,
                            beta, a_grid, a_min, mc)

# Consumption m - a(m, z_j)
cons(res, m, j) = m - res(m, j)

# The first endogenous grid point in the j-th state: the constraint binds for
# m up to this point
first_point(res, j) = res.m[findfirst(==(res.a_min[j]), res.a_grid), j]

# Check of the first-order condition on the states ms: the largest relative
# error where the constraint does not bind, whether the inequality holds where
# it binds, and the number of points at which it binds
function euler_check(res, ms, j)
    worst, ineq_ok, n_bind = 0.0, true, 0
    for m in ms
        a = res(m, j)
        lhs = (m - a)^(-gamma)
        rhs = beta * R * sum(mc.p[j, k] * cons(res, R * a + incomes[k], k)^(-gamma)
                             for k in eachindex(incomes))
        if a > res.a_min[j] + 1e-10
            worst = max(worst, abs(lhs - rhs) / lhs)
        else
            ineq_ok = ineq_ok && lhs >= rhs * (1 - 1e-9)
            n_bind += 1
        end
    end
    return worst, ineq_ok, n_bind
end

function main()
    results = [solve(problem(a_min)) for (_, a_min) in cases]

    println("Convergence")
    for ((name, _), res) in zip(cases, results)
        @printf("  %-16s converged: %s, iterations: %d\n", name, res.converged,
                res.num_iter)
    end

    println("\nThe constraint binds for m up to")
    @printf("  %-16s  %8s  %8s  %10s\n", "case", "income", "a_min", "m")
    for ((name, _), res) in zip(cases, results), j in eachindex(incomes)
        @printf("  %-16s  %8.1f  %8.1f  %10.4f\n", name, incomes[j],
                res.a_min[j], first_point(res, j))
    end

    println("\nConsumption")
    @printf("  %6s  %27s  %27s\n", "", "income = 1.0", "income = 2.0")
    @printf("  %6s", "m")
    for _ in incomes
        @printf("  %10s %16s", "common", "state-dependent")
    end
    println()
    for m in (0.0, 0.5, 1.0, 3.0, 5.0)
        @printf("  %6.1f", m)
        for j in eachindex(incomes)
            @printf("  %10.4f %16.4f", (cons(res, m, j) for res in results)...)
        end
        println()
    end

    println("\nFirst-order condition (600 points of m from a_min + 0.05 to 15)")
    @printf("  %-16s  %8s  %12s  %16s  %16s\n", "case", "income",
            "max error", "binding points", "inequality holds")
    for ((name, _), res) in zip(cases, results), j in eachindex(incomes)
        ms = range(res.a_min[j] + 0.05, 15.0, length=600)
        worst, ineq_ok, n_bind = euler_check(res, ms, j)
        @printf("  %-16s  %8.1f  %12.2e  %16d  %16s\n", name, incomes[j], worst,
                n_bind, ineq_ok)
    end
end

main()
