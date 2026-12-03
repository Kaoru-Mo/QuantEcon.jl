@testset "Testing egm.jl" begin

    @testset "interpolation" begin
        xs_egm, ys_egm = [0.0, 1.0, 2.0], [0.0, 1.0, 3.0]
        @test QuantEcon._egm_interp(xs_egm, ys_egm, 0.5) ≈ 0.5
        @test QuantEcon._egm_interp(xs_egm, ys_egm, 1.5) ≈ 2.0
        @test QuantEcon._egm_interp(xs_egm, ys_egm, 3.0) ≈ 5.0   # extrapolation
        @test QuantEcon._egm_interp(xs_egm, ys_egm, -1.0) ≈ 0.0
        @test QuantEcon._egm_interp([0.0, 0.0, 1.0], [0.0, 0.0, 2.0], 0.5) ≈ 1.0
    end

    @testset "power_grid" begin
        g_egm = power_grid(16.0, 5; k=2.0)
        @test g_egm ≈ [0.0, 1.0, 4.0, 9.0, 16.0]
        g2_egm = power_grid(3.0, 3; k=1.0, s_min=-1.0)
        @test g2_egm ≈ [-1.0, 1.0, 3.0]
    end

    @testset "constructor checks" begin
        G_egm, Gs_egm = (s, z, e) -> s, (s, z, e) -> 1.0
        @test_throws ArgumentError EGMProblem(LogUtility(), G_egm, Gs_egm,
                                              0.9, [1.0, 0.5])
        @test_throws ArgumentError EGMProblem(LogUtility(), G_egm, Gs_egm,
                                              0.9, [0.0, 1.0];
                                              shock_vals=[1.0, 2.0],
                                              shock_weights=[0.5, 0.6])
        @test_throws ArgumentError ifp_problem(; R=1.1, beta=0.96)
        @test_throws ArgumentError ifp_problem(; b=1.0, s_grid=0.0:0.1:16.0)
        # income 0.5 cannot repay the interest on a debt of 60 at r = 0.01
        p_loose_egm = ifp_problem(; gamma=1.0, b=60.0,
            mc=MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0])))
        @test_throws ArgumentError solve(p_loose_egm)
    end

    @testset "fields" begin
        mc_f_egm = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
        p_egm = ifp_problem(; mc=mc_f_egm)
        @test p_egm.mc === mc_f_egm
        @test p_egm.beta == 0.96
        @test p_egm.u isa CRRAUtility
        @test ifp_problem(; gamma=1.0).u isa LogUtility
        @test p_egm.shock_vals == [0.0]
        @test p_egm.shock_weights == [1.0]
    end

    @testset "optimal growth with log utility" begin
        alpha_egm, beta_egm = 0.4, 0.96
        shocks_egm = exp.(0.1 .* randn(MersenneTwister(1234), 250))
        p_egm = EGMProblem(LogUtility(),
                           (s, z, e) -> s^alpha_egm * e,
                           (s, z, e) -> alpha_egm * s^(alpha_egm - 1) * e,
                           beta_egm, range(1e-4, 4.0, length=120);
                           shock_vals=shocks_egm)
        sol_egm = solve(p_egm)
        @test sol_egm.converged
        x_egm, a_egm = sol_egm.x[2:end, 1], sol_egm.sigma[2:end, 1]
        # analytical solution sigma(x) = (1 - alpha beta) x
        @test maximum(abs.(a_egm .- (1 - alpha_egm * beta_egm) .* x_egm)) < 1e-4
    end

    @testset "cake eating as a special case of the IFP" begin
        for gamma_egm in (1.0, 1.5)
            beta_egm = 0.94
            p_egm = ifp_problem(; R=1.0, beta=beta_egm, gamma=gamma_egm,
                                y=z -> 0.0)
            sol_egm = solve(p_egm)
            @test sol_egm.converged
            # analytical solution c = (1 - beta^(1/gamma)) x
            errs_egm = [abs(sol_egm(x, 1) - (1 - beta_egm^(1 / gamma_egm)) * x)
                        for x in range(0.1, 15.0, length=50)]
            @test maximum(errs_egm) < 1e-3
        end
    end

    @testset "Euler equation in the IFP" begin
        R_egm, gamma_egm = 1.01, 1.5
        p_egm = ifp_problem(; s_grid=power_grid(16.0, 200))
        sol_egm = solve(p_egm)
        @test sol_egm.converged
        P_egm, z_egm = p_egm.mc.p, p_egm.mc.state_values
        max_res_egm = 0.0
        ineq_ok_egm = true
        for j in 1:2, a in range(0.01, 15.0, length=400)
            c = sol_egm(a, j)
            rhs = p_egm.beta * R_egm * sum(P_egm[j, k] *
                  sol_egm(R_egm * (a - c) + exp(z_egm[k]), k)^(-gamma_egm)
                  for k in 1:2)
            if c < a - 1e-10
                max_res_egm = max(max_res_egm,
                                  abs(c^(-gamma_egm) - rhs) / c^(-gamma_egm))
            else
                ineq_ok_egm = ineq_ok_egm && (c^(-gamma_egm) >= rhs - 1e-9)
            end
        end
        @test max_res_egm < 5e-3     # equality at interior choices
        @test ineq_ok_egm            # inequality where the constraint binds
    end

    @testset "stochastic returns" begin
        zeta_egm = exp.(0.16 .* randn(MersenneTwister(0), 200))
        p_egm = EGMProblem(CRRAUtility(1.5),
                           (s, z, e) -> e * s + exp(z),
                           (s, z, e) -> e,
                           0.9, range(0.0, 30.0, length=200);
                           mc=MarkovChain([0.9 0.1; 0.1 0.9], [0.0, 0.5]),
                           shock_vals=zeta_egm)
        sol_egm = solve(p_egm)
        @test sol_egm.converged
        @test all(issorted(sol_egm.x[:, j]) for j in 1:2)
    end

    # Largest relative Euler residual at interior choices, and whether the
    # Euler inequality holds where the constraint binds
    function euler_check_egm(p, sol, xs)
        s_min = p.s_grid[1]
        z_vals, P = p.mc.state_values, p.mc.p
        worst, ineq_ok = 0.0, true
        for j in eachindex(z_vals), x in xs
            a = sol(x, j)
            s = x - a
            rhs = 0.0
            for k in eachindex(z_vals), l in eachindex(p.shock_vals)
                e = p.shock_vals[l]
                rhs += P[j, k] * p.shock_weights[l] * p.Gamma_s(s, z_vals[k], e) *
                       derivative(p.u, sol(p.Gamma(s, z_vals[k], e), k))
            end
            rhs *= p.beta
            lhs = derivative(p.u, a)
            if s > s_min + 1e-10
                worst = max(worst, abs(lhs - rhs) / lhs)
            else
                ineq_ok = ineq_ok && lhs >= rhs * (1 - 1e-9)
            end
        end
        return worst, ineq_ok
    end

    @testset "borrowing limit" begin
        for b_egm in (1.0, 3.0)
            mc_b_egm = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
            p_egm = ifp_problem(; gamma=1.0, mc=mc_b_egm, b=b_egm,
                                s_grid=power_grid(16.0, 200; s_min=-b_egm))
            sol_egm = solve(p_egm)
            @test sol_egm.converged
            @test all(sol_egm.x[1, :] .== -b_egm)
            # spend down to the limit where the constraint binds
            x_low_egm = (-b_egm + sol_egm.x[2, 1]) / 2
            @test sol_egm(x_low_egm, 1) ≈ x_low_egm + b_egm
            worst_egm, ineq_ok_egm = euler_check_egm(
                p_egm, sol_egm, range(-b_egm + 0.05, 15.0, length=300))
            @test worst_egm < 1e-3
            @test ineq_ok_egm
        end
    end

    @testset "two IID shocks given as tuples" begin
        rng_egm = MersenneTwister(1234)
        zeta_egm = exp.(0.16 .* randn(rng_egm, 10))   # return shock
        eta_egm = randn(rng_egm, 10)                  # income shock
        pairs_egm = vec([(zeta, eta) for zeta in zeta_egm, eta in eta_egm])
        p_egm = EGMProblem(CRRAUtility(1.5),
                           (s, z, e) -> e[1] * s + exp(0.5 + 0.2 * e[2] + z),
                           (s, z, e) -> e[1],
                           0.9, power_grid(40.0, 200);
                           mc=MarkovChain([0.9 0.1; 0.1 0.9], [0.0, 0.5]),
                           shock_vals=pairs_egm)
        sol_egm = solve(p_egm)
        @test sol_egm.converged
        worst_egm, ineq_ok_egm = euler_check_egm(
            p_egm, sol_egm, range(0.1, 30.0, length=300))
        @test worst_egm < 1e-3
        @test ineq_ok_egm
    end

    # The four lecture models, with the default parameters of the lectures
    @testset "lecture models" begin
        # Optimal Growth II (Julia lecture): log utility, f(k) = k^alpha
        alpha_lec, beta_lec = 0.65, 0.95
        shocks_lec = exp.(0.1 .* randn(MersenneTwister(42), 250))
        p_lec = EGMProblem(LogUtility(),
                           (s, z, e) -> s^alpha_lec * e,
                           (s, z, e) -> alpha_lec * s^(alpha_lec - 1) * e,
                           beta_lec, range(1e-6, 4.0, length=200);
                           shock_vals=shocks_lec)
        sol_lec = solve(p_lec)
        @test sol_lec.converged
        errs_lec = [abs(sol_lec(y, 1) - (1 - alpha_lec * beta_lec) * y)
                    for y in range(0.05, 4.0, length=100)]
        @test maximum(errs_lec) < 1e-4

        # IFP III (Python lecture): values from the NumPy reference
        # implementation of the same algorithm
        sol_lec = solve(ifp_problem(; s_grid=power_grid(16.0, 200)))
        @test sol_lec.num_iter == 79
        ref_lec = [0.15296134945366843 0.3388851397592786;
                   0.2984629603484307 0.6310622198980002;
                   1.1888533426812482 1.6349370696860877;
                   1.8632328685900803 2.15840662211809]
        for (i, a) in enumerate((0.5, 1.0, 5.0, 10.0)), j in 1:2
            @test sol_lec(a, j) ≈ ref_lec[i, j] atol=1e-6
        end

        # Optimal Savings III (Julia lecture): log utility, income 0.5 and
        # 1.0, with borrowing limits b = 0 and b = 1
        mc_lec = MarkovChain([0.6 0.4; 0.05 0.95], log.([0.5, 1.0]))
        ref0_lec = [0.0 0.0;
                    0.8013443751427481 0.9676182760316792;
                    1.409099042458198 1.4704807122997703;
                    1.8016858317673554 1.8448767536477857]
        ref1_lec = [0.7934444420888815 0.9594835204912067;
                    1.0312290908317863 1.1448885448963744;
                    1.4865142607860091 1.5415297549775842;
                    1.856071234825249 1.8975335816424832]
        for (b_lec, refb_lec) in ((0.0, ref0_lec), (1.0, ref1_lec))
            sol_lec = solve(ifp_problem(; gamma=1.0, mc=mc_lec, b=b_lec,
                            s_grid=power_grid(16.0, 200; s_min=-b_lec)))
            @test sol_lec.converged
            for (i, x) in enumerate((0.0, 1.0, 5.0, 10.0)), j in 1:2
                @test sol_lec(x, j) ≈ refb_lec[i, j] atol=1e-6
            end
        end

        # IFP V (Python lecture): stochastic returns and income, with a
        # smaller number of shock draws than the lecture
        gamma_lec, ar_lec, br_lec, ay_lec, by_lec = 1.5, 0.16, 0.0, 0.2, 0.5
        rng_lec = MersenneTwister(1234)
        eta_lec, zeta_lec = randn(rng_lec, 20), randn(rng_lec, 20)
        p_lec = EGMProblem(CRRAUtility(gamma_lec),
            (s, z, e) -> exp(ar_lec * e[1] + br_lec) * s + exp(ay_lec * e[2] + z * by_lec),
            (s, z, e) -> exp(ar_lec * e[1] + br_lec),
            0.96, power_grid(100.0, 200);
            mc=MarkovChain([0.9 0.1; 0.1 0.9], [0.0, 1.0]),
            shock_vals=vec([(zeta, eta) for zeta in zeta_lec, eta in eta_lec]))
        sol_lec = solve(p_lec)
        @test sol_lec.converged
        worst_lec, ineq_ok_lec = euler_check_egm(
            p_lec, sol_lec, range(0.05, 60.0, length=200))
        @test worst_lec < 5e-3
        @test ineq_ok_lec
    end

end  # @testset
