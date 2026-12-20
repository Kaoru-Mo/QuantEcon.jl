@testset "Testing dcegm.jl" begin

    # Deterministic consumption and retirement model: utility
    # log(c) - delta * d, where d = 1 is working, m' = R (m - c) + y d,
    # saving >= 0, retirement is absorbing, and everything is consumed in the
    # last period T. k = T - t is the number of periods left after period t.
    par_dcegm = (beta=0.98, R=1.0, y=20.0, delta=1.0, T=20)
    grid_dcegm = QuantEcon.power_grid(1000, 0.0, 500.0; k=1.5)

    # The value of a retiree is B[k+1] log(m) + C[k+1], and consumption is
    # m / B[k+1] with B[k+1] = 1 + beta + ... + beta^k
    function retiree_dcegm(; beta, R, T, kwargs...)
        B, C = ones(T), zeros(T)
        for k in 1:T-1
            B[k+1] = 1 + beta * B[k]
            C[k+1] = -log(B[k+1]) +
                     beta * (B[k] * log(R * (1 - 1 / B[k+1])) + C[k])
        end
        return B, C
    end

    problem_dcegm(; beta, R, y, kwargs...) =
        EGMProblem(; u=LogUtility(), transition=(a, z, e) -> R * a + y,
                   transition_a=(a, z, e) -> R, beta, a_grid=grid_dcegm)

    # Value and saving at the states ms when working. v0 + log(m) is the value
    # of zero saving, which is optimal below the first endogenous grid point.
    function work_dcegm(sol, ms)
        v, a = QuantEcon.upper_envelope(sol.m, grid_dcegm, sol.v, ms)
        for i in eachindex(ms)
            v_zero = log(ms[i]) + sol.v0
            if ms[i] <= sol.m[1] && !(v[i] >= v_zero)
                v[i], a[i] = v_zero, 0.0
            end
        end
        return v, a
    end

    # Solve the problem of the worker by DC-EGM. sols[k] is the solution of
    # working with k periods left. If can_retire is false, the agent works in
    # every period but the last one.
    function solve_dcegm(par; can_retire=true)
        B, C = retiree_dcegm(; par...)
        p = problem_dcegm(; par...)
        m_next = par.R .* p.a_grid .+ par.y
        v_next, a_next = log.(m_next), zero(m_next)
        sols = []
        for k in 1:par.T-1
            # _egm_step calls the policy only at the points of m_next
            policy = (x, _) -> a_next[searchsortedfirst(m_next, x)]
            m = vec(QuantEcon._egm_step(p, policy))
            v = log.(m .- p.a_grid) .- par.delta .+ par.beta .* v_next
            push!(sols, (; m, v, v0=par.beta * v_next[1] - par.delta))
            v_next, a_next = work_dcegm(sols[k], m_next)
            if can_retire
                v_ret = B[k+1] .* log.(m_next) .+ C[k+1]
                retire = v_ret .> v_next
                v_next[retire] = v_ret[retire]
                a_next[retire] = (1 - 1 / B[k+1]) .* m_next[retire]
            end
        end
        return sols
    end

    # Value of the worker by value function iteration, with exhaustive search
    # over the saving grid a_vfi. V[k] is the value on m_vfi with k periods left.
    function vfi_dcegm(par, m_vfi, a_vfi)
        (; beta, R, y, delta, T) = par
        B, C = retiree_dcegm(; par...)
        a_vfi = a_vfi[R .* a_vfi .+ y .<= m_vfi[end]]
        V, v = [], log.(m_vfi)
        for k in 1:T-1
            cont = beta .* interp(m_vfi, v).(R .* a_vfi .+ y) .- delta
            v = map(m_vfi) do m
                best = B[k+1] * log(m) + C[k+1]
                for j in eachindex(a_vfi)
                    a_vfi[j] < m || break
                    best = max(best, log(m - a_vfi[j]) + cont[j])
                end
                best
            end
            push!(V, v)
        end
        return V
    end

    @testset "monotone input" begin
        rng = MersenneTwister(0)
        m, v = cumsum(0.1 .+ rand(rng, 50)), randn(rng, 50)
        a = cumsum(rand(rng, 50))
        ms = sort([m; range(m[1], m[end], length=301)])
        v_env, a_env = QuantEcon.upper_envelope(m, a, v, ms)
        @test v_env ≈ interp(m, v).(ms)
        @test a_env ≈ interp(m, a).(ms)
        # the values at the endogenous grid points are exact
        @test QuantEcon.upper_envelope(m, a, v, m) == (v, a)
        # the order of the points does not matter
        v_rev, a_rev = QuantEcon.upper_envelope(reverse(m), reverse(a),
                                                reverse(v), ms)
        @test v_rev ≈ v_env
        @test a_rev ≈ a_env
    end

    @testset "two lines" begin
        # v = m on [0, 2] and v = 3m - 3 on [1, 3] intersect at m = 1.5
        m, a, v = [0.0, 2.0, 1.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 0.0, 6.0]
        ms = [0.0, 0.5, 1.0, 1.25, 1.499, 1.501, 1.75, 2.0, 2.5, 3.0]
        v_env, a_env = QuantEcon.upper_envelope(m, a, v, ms)
        @test v_env ≈ max.(ms, 3 .* ms .- 3)
        first_line = ms .< 1.5
        @test a_env[first_line] ≈ ms[first_line] ./ 2
        @test a_env[.!first_line] ≈ 2 .+ (ms[.!first_line] .- 1) ./ 2
        # at the intersection the action is that of the first segment
        v_tie, a_tie = QuantEcon.upper_envelope(m, a, v, [1.5])
        @test v_tie ≈ [1.5]
        @test a_tie ≈ [0.75]
    end

    @testset "points outside and invalid input" begin
        m, a, v = [1.0, 3.0, 2.0, 4.0], [0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 1.0, 5.0]
        v_env, a_env = QuantEcon.upper_envelope(m, a, v, [0.5, 1.0, 4.0, 4.5])
        @test isnan.(v_env) == isnan.(a_env) == [true, false, false, true]
        @test v_env[2:3] == [1.0, 5.0]
        # a vertical segment gives the better of its end points
        @test QuantEcon.upper_envelope([1.0, 1.0], [0.0, 2.0], [3.0, 4.0],
                                       [1.0]) == ([4.0], [2.0])
        @test eltype(QuantEcon.upper_envelope([0, 1], [0, 1], [0, 1],
                                              [0, 1])[1]) == Float64

        @test_throws DimensionMismatch QuantEcon.upper_envelope(m, a[1:3], v, m[1:2])
        @test_throws DimensionMismatch QuantEcon.upper_envelope(m, a, v[1:3], m[1:2])
        @test_throws ArgumentError QuantEcon.upper_envelope([1.0], [1.0], [1.0], [1.0])
        @test_throws ArgumentError QuantEcon.upper_envelope(m, a, v, [2.0, 1.0])
        for bad in (NaN, -Inf)
            x_bad = [1.0, bad, 2.0, 4.0]
            @test_throws ArgumentError QuantEcon.upper_envelope(x_bad, a, v, [1.0])
            @test_throws ArgumentError QuantEcon.upper_envelope(m, x_bad, v, [1.0])
            @test_throws ArgumentError QuantEcon.upper_envelope(m, a, x_bad, [1.0])
        end
    end

    @testset "retirement model" begin
        (; beta, R, y, delta, T) = par_dcegm
        B, C = retiree_dcegm(; par_dcegm...)
        sols = solve_dcegm(par_dcegm)

        # With one period left, next period's value log(m') has no kink. With
        # more, it has one, and the endogenous grid turns back.
        @test issorted(sols[1].m)
        @test all(!issorted(sols[k].m) for k in 2:T-1)

        # The difference from value function iteration with 500 points is
        # about 1.4e-3, mostly the error of the value function iteration: it
        # shrinks to 5e-4 with 1000 points and 1.5e-4 with 2000 points.
        # Without the upper envelope, that is, with plain linear interpolation
        # on the endogenous grid, the difference is about 2.4e-2.
        m_vfi = range(1.0, 500.0, length=500)
        V = vfi_dcegm(par_dcegm, m_vfi, range(0.0, 500.0, length=500))
        v_retire(k, ms) = B[k+1] .* log.(ms) .+ C[k+1]
        for k in 1:T-1
            v_worker = max.(work_dcegm(sols[k], m_vfi)[1], v_retire(k, m_vfi))
            @test maximum(abs, v_worker .- V[k]) < 5e-3
        end

        # At the retirement threshold, the agent is indifferent between
        # retiring now and after one more period of work:
        # B log((m + y / R) / m) = delta
        for k in 1:T-1
            m_bar = (y / R) / (exp(delta / B[k+1]) - 1)
            ms = [m_bar - 0.01, m_bar + 0.01]
            gain = work_dcegm(sols[k], ms)[1] .- v_retire(k, ms)
            @test gain[1] > 0 > gain[2]
        end
    end

    @testset "no retirement" begin
        # Without the discrete choice, DC-EGM is the same as EGM without the
        # upper envelope
        (; beta, R, y, delta, T) = par_dcegm
        sols = solve_dcegm(par_dcegm; can_retire=false)
        p = problem_dcegm(; par_dcegm...)
        m_next = R .* grid_dcegm .+ y
        m, v_next = QuantEcon._egm_step(p, (x, _) -> 0.0), log.(m_next)
        for k in 1:T-1
            k > 1 && (m = QuantEcon.egm_step(p, m))
            m1 = m[:, 1]
            v = log.(m1 .- grid_dcegm) .- delta .+ beta .* v_next
            v0 = beta * v_next[1] - delta
            @test issorted(m1)
            @test sols[k].m ≈ m1 atol=1e-10
            @test sols[k].v ≈ v atol=1e-10
            v_next = [x <= m1[1] ? log(x) + v0 : interp(m1, v)(x)
                      for x in m_next]
        end
    end

end
