using LinearAlgebra
using ProximalOperators: NormL1, SqrNormL2, ElasticNet, Translate
using ProximalAlgorithms
using Zygote
using DifferentiationInterface: AutoZygote

@testset "Elastic net ($T)" for T in [Float32, Float64, ComplexF32, ComplexF64]
    A = T[
        1.0 -2.0 3.0 -4.0 5.0
        2.0 -1.0 0.0 -1.0 3.0
        -1.0 0.0 4.0 -3.0 2.0
        -1.0 -1.0 -1.0 1.0 3.0
    ]
    b = T[1.0, 2.0, 3.0, 4.0]

    m, n = size(A)

    R = real(T)

    reg = ElasticNet(R(1), R(1))
    reg1 = NormL1(R(1))
    reg2 = SqrNormL2(R(1))
    loss = Translate(SqrNormL2(R(1)), -b)
    cost =
        ProximalAlgorithms.AutoDifferentiable(x -> (norm(A * x - b)^2) / 2, AutoZygote())

    Lf = opnorm(A)^2

    x_star = T[-0.6004983388704322, 0.0, 0.0, 0.195182724252491, 0.764119601328903]

    @testset "DavisYin" begin

        # with known initial iterate

        x0 = zeros(T, n)
        x0_backup = copy(x0)
        solver = ProximalAlgorithms.DavisYin(tol = R(1e-6))
        xf_dys, it_dys = @inferred solver(x0 = x0, f = cost, g = reg1, h = reg2, Lf = Lf)
        @test eltype(xf_dys) == T
        @test norm(xf_dys - x_star, Inf) <= 1e-3
        @test it_dys <= 140
        @test x0 == x0_backup

        # with random initial iterate

        x0 = randn(T, n)
        x0_backup = copy(x0)
        solver = ProximalAlgorithms.DavisYin(tol = R(1e-6))
        xf_dys, it_dys = @inferred solver(x0 = x0, f = cost, g = reg1, h = reg2, Lf = Lf)
        @test eltype(xf_dys) == T
        @test norm(xf_dys - x_star, Inf) <= 1e-3
        @test x0 == x0_backup

    end

    afba_test_params = [(2, 0, 130), (1, 1, 2000), (0, 1, 320), (0, 0, 194), (1, 0, 130)]

    @testset "AFBA" for (theta, mu, maxit) in afba_test_params

        # with known initial iterates

        x0 = zeros(T, n)
        x0_backup = copy(x0)
        y0 = zeros(T, m)
        y0_backup = copy(y0)

        solver = ProximalAlgorithms.AFBA(theta = theta, mu = mu, tol = R(1e-6))
        (x_afba, y_afba), it_afba = solver(
            x0 = x0,
            y0 = y0,
            f = ProximalAlgorithms.AutoDifferentiable(reg2, AutoZygote()),
            g = reg1,
            h = loss,
            L = A,
            beta_f = 1,
        )
        @test eltype(x_afba) == T
        @test eltype(y_afba) == T
        @test norm(x_afba - x_star, Inf) <= 1e-4
        @test it_afba <= maxit
        @test x0 == x0_backup
        @test y0 == y0_backup

        # with random initial iterates

        x0 = randn(T, n)
        x0_backup = copy(x0)
        y0 = randn(T, m)
        y0_backup = copy(y0)

        solver = ProximalAlgorithms.AFBA(theta = theta, mu = mu, tol = R(1e-6))
        (x_afba, y_afba), it_afba = solver(
            x0 = x0,
            y0 = y0,
            f = ProximalAlgorithms.AutoDifferentiable(reg2, AutoZygote()),
            g = reg1,
            h = loss,
            L = A,
            beta_f = 1,
        )
        @test eltype(x_afba) == T
        @test eltype(y_afba) == T
        @test norm(x_afba - x_star, Inf) <= 1e-4
        @test x0 == x0_backup
        @test y0 == y0_backup

    end

    adapdm_test_params = [(1.0, 1e-6, 450), (2.0, 1e-6, 450), (1.0, 1e-3, 450), (1.0, 1.0, 1000)]

    @testset "AdaPDM" for (t, epsil, maxit) in adapdm_test_params
        tmptol = T in [Float32, ComplexF32] ? R(1e-5) : R(1e-7)

        # with known initial iterates
        x0 = zeros(T, n)
        x0_backup = copy(x0)
        y0 = zeros(T, m)
        y0_backup = copy(y0)

        solver = ProximalAlgorithms.AdaptivePrimalDual(tol=tmptol)
        (x, y), it = solver(
            x0=x0,
            y0=y0,
            f=ProximalAlgorithms.AutoDifferentiable(reg2, AutoZygote()),
            g=reg1,
            h=loss,
            L=A,
            t=t,
            epsil=epsil,
        )
        @test eltype(x) == T
        @test eltype(y) == T
        @test norm(x - x_star, Inf) <= 1e-4
        @test it <= maxit
        @test x0 == x0_backup
        @test y0 == y0_backup

        # with random initial iterates
        x0 = randn(T, n)
        x0_backup = copy(x0)
        y0 = randn(T, m)
        y0_backup = copy(y0)

        solver = ProximalAlgorithms.AdaptivePrimalDual(tol=tmptol)
        (x, y), it = solver(
            x0=x0,
            y0=y0,
            f=ProximalAlgorithms.AutoDifferentiable(reg2, AutoZygote()),
            g=reg1,
            h=loss,
            L=A,
            t=t,
            epsil=epsil,
        )
        @test eltype(x) == T
        @test eltype(y) == T
        @test norm(x - x_star, Inf) <= 1e-4
        @test it <= maxit
        @test x0 == x0_backup
        @test y0 == y0_backup

        # with explicit Lopnorm::Float64 to test type stability
        (x, y), it = solver(
            x0=x0,
            y0=y0,
            f=ProximalAlgorithms.AutoDifferentiable(reg2, AutoZygote()),
            g=reg1,
            h=loss,
            L=A,
            t=t,
            epsil=epsil,
            Lopnorm=Float64(2*opnorm(A)),
        )
        @test eltype(x) == T
        @test eltype(y) == T
        @test norm(x - x_star, Inf) <= 1e-4
        @test it <= 2.2*maxit
        @test x0 == x0_backup
        @test y0 == y0_backup

        # input arguments
        @test_throws MethodError solver(x0=x0, y0=y0, f=cost, g=reg1, h=loss, L=A, epsil=0)
        @test_throws MethodError solver(x0=x0, y0=y0, f=cost, g=reg1, h=loss, L=A, t=0)
        @test_throws MethodError solver(x0=x0, y0=y0, f=cost, g=reg1, h=loss, L=A, nu=1)
        @test_throws ArgumentError solver(x0=x0, y0=y0, f=cost, g=reg1, h=loss, L=A, epsil=R(0))
        @test_throws ArgumentError solver(x0=x0, y0=y0, f=cost, g=reg1, h=loss, L=A, t=R(0))
        @test_throws ArgumentError solver(x0=x0, y0=y0, f=cost, g=reg1, h=loss, L=A, nu=R(1))
        @test_throws ArgumentError solver(x0=x0, y0=y0, f=cost, g=reg1, h=loss, L=A, Lopnorm=0)
    end

    @testset "ADMM" begin

        # with known initial iterate

        x0 = zeros(T, n)
        x0_backup = copy(x0)
        solver = ProximalAlgorithms.ADMM(tol = R(1e-6))
        x_admm, it_admm = @inferred solver(
            x0 = x0,
            A = A,
            b = b,
            g = (reg1, reg2),
            B = (I, I),
            rho = [R(1), R(1)],
        )
        @test eltype(x_admm) == T
        @test norm(x_admm - x_star, Inf) <= 1e-3
        @test it_admm <= 150
        @test x0 == x0_backup

        # with random initial iterate

        x0 = randn(T, n)
        x0_backup = copy(x0)
        solver = ProximalAlgorithms.ADMM(tol = R(1e-6))
        x_admm, it_admm = @inferred solver(
            x0 = x0,
            A = A,
            b = b,
            g = (reg1, reg2),
            B = (I, I),
            rho = [R(1), R(1)],
        )
        @test eltype(x_admm) == T
        @test norm(x_admm - x_star, Inf) <= 1e-3
        @test it_admm <= 150
        @test x0 == x0_backup

    end
end
