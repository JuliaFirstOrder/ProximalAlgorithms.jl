# Latafat, Themelis, Stella, Patrinos, "Adaptive proximal algorithms for convex optimization
# under local Lipschitz continuity of the gradient," Mathematical Programming, vol. 213, pp. 433–471 (2025).

using Base.Iterators
using ProximalAlgorithms.IterationTools
using ProximalCore: Zero
using LinearAlgebra
using Printf

"""
    AdaptiveProximalGradientIteration(; <keyword-arguments>)

Iterator implementing the adaptive proximal-gradient method [1].

This iterator solves convex optimization problems of the form

    minimize f(x) + g(x),

where `f` is smooth and `g` is prox-friendly.

See also: [`AdaptiveProximalGradient`](@ref).

# Arguments
- `x0`: initial point.
- `f=Zero()`: smooth objective term.
- `g=Zero()`: proximable objective term.
- `Lf=nothing`: Lipschitz constant estimate of the gradient of `f`.
- `gamma=nothing`: stepsize, defaults to `1/Lf` if `Lf` is set, and `nothing` otherwise.

# References
1. Latafat, Themelis, Stella, Patrinos, "Adaptive proximal algorithms for convex optimization under local Lipschitz continuity of the gradient" (2025).
"""
Base.@kwdef struct AdaptiveProximalGradientIteration{Tx,Tf,Tg,TLf,Tgamma}
    f::Tf = Zero()
    g::Tg = Zero()
    x0::Tx
    Lf::TLf = nothing
    gamma::Tgamma = Lf === nothing ? nothing : (1 / Lf)
end

Base.IteratorSize(::Type{<:AdaptiveProximalGradientIteration}) = Base.IsInfinite()

Base.@kwdef mutable struct AdaptiveProximalGradientState{R,Tx}
    x::Tx             # iterate
    f_x::R            # value f at x
    grad_f_x::Tx      # gradient of f at x
    gamma::R          # stepsize parameter of forward and backward steps
    y::Tx             # forward point
    z::Tx             # forward-backward point
    f_z::R            # value f at z
    g_z::R            # value of g at z
    grad_f_z::Tx      # gradient of f at z
    res::Tx           # fixed-point residual at iterate
    gamma_old::R      # previous stepsize parameter
end

function initial_stepsize(f, x, grad_f_x)
    R = real(eltype(x))
    L = lower_bound_smoothness_constant(f, I, x, grad_f_x)
    return (isfinite(L) && L > 0) ? 1/R(L) : one(R)
end

function Base.iterate(iter::AdaptiveProximalGradientIteration)
    x = copy(iter.x0)
    f_x, grad_f_x = value_and_gradient(iter.f, x)
    gamma = iter.gamma === nothing ? initial_stepsize(iter.f, x, grad_f_x) : iter.gamma
    y = x - gamma .* grad_f_x
    z, g_z = prox(iter.g, y, gamma)
    f_z, grad_f_z = value_and_gradient(iter.f, z)
    state = AdaptiveProximalGradientState(
        x=x,
        f_x=f_x,
        grad_f_x=grad_f_x,
        gamma=gamma,
        y=y,
        z=z,
        f_z=f_z,
        g_z=g_z,
        grad_f_z=grad_f_z,
        res=x - z,
        gamma_old=gamma,
    )
    return state, state
end

# stepsize rule as defined in Algorithm 2.1 of [1]
function get_stepsize(gamma, x, grad_x, gamma_old, x_old, grad_x_old)
    LC = norm(grad_x - grad_x_old)^2 / norm(x - x_old)^2 |> nan_to_zero
    L = real(dot(grad_x - grad_x_old, x - x_old)) / norm(x - x_old)^2 |> nan_to_zero
    D = gamma * max(0, gamma*LC - L)
    gamma_new = gamma * min(sqrt(1 + gamma / gamma_old), 1 / (2 * sqrt(D)))
    return gamma_new, gamma
end

function Base.iterate(
    iter::AdaptiveProximalGradientIteration,
    state::AdaptiveProximalGradientState{R,Tx},
) where {R,Tx}
    # estimate stepsize
    state.gamma, state.gamma_old = get_stepsize(state.gamma, state.z, state.grad_f_z, state.gamma_old, state.x, state.grad_f_x)
    # shift
    state.x .= state.z
    state.grad_f_x .= state.grad_f_z
    # compute new point
    state.y .= state.x .- state.gamma .* state.grad_f_x
    state.g_z = prox!(state.z, iter.g, state.y, state.gamma)
    state.f_z, state.grad_f_z = value_and_gradient(iter.f, state.z)
    state.res .= state.x .- state.z
    return state, state
end

default_stopping_criterion(
    tol,
    ::AdaptiveProximalGradientIteration,
    state::AdaptiveProximalGradientState,
) = norm(state.res, Inf) / state.gamma <= tol
default_solution(::AdaptiveProximalGradientIteration, state::AdaptiveProximalGradientState) = state.z
default_iteration_summary(it, ::AdaptiveProximalGradientIteration, state::AdaptiveProximalGradientState) =
    ("" => it, "γ" => state.gamma, "‖x - z‖/γ" => norm(state.res, Inf) / state.gamma)

"""
    AdaptiveProximalGradient(; <keyword-arguments>)

Constructs the adaptive proximal-gradient algorithm [1].

This algorithm solves convex optimization problems of the form

    minimize f(x) + g(x),

where `f` is locally smooth.

The returned object has type `IterativeAlgorithm{AdaptiveProximalGradientIteration}`,
and can be called with the problem's arguments to trigger its solution.

See also: [`AdaptiveProximalGradientIteration`](@ref), [`IterativeAlgorithm`](@ref).

# Arguments
- `maxit::Int=10_000`: maximum number of iteration
- `tol::1e-8`: tolerance for the default stopping criterion
- `stop::Function`: termination condition, `stop(::T, state)` should return `true` when to stop the iteration
- `solution::Function`: solution mapping, `solution(::T, state)` should return the identified solution
- `verbose::Bool=false`: whether the algorithm state should be displayed
- `freq::Int=100`: every how many iterations to display the algorithm state
- `summary::Function=default_iteration_summary`: function to generate iteration summaries, `summary(::Int, iter::T, state)` should return a summary of the iteration state
- `display::Function=default_display`: display function, `display(::Int, ::T, state)` should display a summary of the iteration state
- `kwargs...`: additional keyword arguments to pass on to the `AdaptiveProximalGradientIteration` constructor upon call

# References
1. Latafat, Themelis, Stella, Patrinos, "Adaptive proximal algorithms for convex optimization under local Lipschitz continuity of the gradient" (2025).
"""
AdaptiveProximalGradient(;
    maxit = nothing,
    tol = nothing,
    stop = nothing,
    solution = default_solution,
    verbose = false,
    freq = 100,
    summary = default_iteration_summary,
    display = default_display,
    kwargs...,
) = IterativeAlgorithm(
    AdaptiveProximalGradientIteration;
    termination_parameters(maxit, tol, stop; default_maxit = 10_000, default_tol = 1e-8)...,
    solution,
    verbose,
    freq,
    summary,
    display,
    kwargs...,
)

get_assumptions(::Type{<:AdaptiveProximalGradientIteration}) = AssumptionGroup(
    SimpleTerm(:f => (is_locally_smooth, is_convex)),
    SimpleTerm(:g => (is_proximable, is_convex))
)

# Aliases

const AdaPGMState = AdaptiveProximalGradientState
const AdaPGMIteration = AdaptiveProximalGradientIteration
const AdaPGM = AdaptiveProximalGradient