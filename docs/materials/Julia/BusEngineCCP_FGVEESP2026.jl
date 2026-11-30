using DelimitedFiles, LinearAlgebra, Optim, Plots, Printf, Random

# Bus engine replacement teaching illustration, not a Rust (1987) replication.
function simulate_static_logit(N, theta, xgrid)
    Random.seed!(2026)
    x = xgrid[rand(1:length(xgrid), N)]
    index = theta[1] .+ theta[2].*x
    decision = 1 .+ Int.(rand(N) .< 1 ./ (1 .+ exp.(-index)))
    return x, decision
end

function static_logit_nll(theta, x, decision)
    index = theta[1] .+ theta[2].*x
    softplus = max.(index,0) .+ log1p.(exp.(-abs.(index)))
    return -sum((decision .== 2).*index .- softplus)
end

Nstatic = 1000
x_static_grid = collect(0.0:0.9:18.0)
theta_static_true = [2.0, -0.15]
x_static, decision_static = simulate_static_logit(Nstatic,theta_static_true,x_static_grid)
static_result = optimize(t -> static_logit_nll(t,x_static,decision_static),[0.0,0.0],BFGS())
Optim.converged(static_result) || error("Static logit did not converge")
theta_static_hat = Optim.minimizer(static_result)

println("\nStatic random utility model")
println("             true   estimate")
for (name,t,h) in zip(("intercept","mileage"),theta_static_true,theta_static_hat)
    @printf("%-10s %8.4f %10.4f\n",name,t,h)
end

data_path = joinpath(@__DIR__, "..", "Data", "BusEngineCCP_data.csv")
data, _ = readdlm(data_path, ',', Float64, '\n'; header=true)
id = Int.(data[:,1]); period = Int.(data[:,2]); state = Int.(data[:,3])
mileage = data[:,4]; bus_type = Int.(data[:,5]); decision = Int.(data[:,6])

x = collect(0.0:0.9:18.0)
nx = length(x)
beta = 0.9
theta_true = [2.0, -0.15, 1.0]

bus1 = id .== 1
replace = bus1 .& (decision .== 1)
p = plot(period[bus1],mileage[bus1],marker=:circle,label="Mileage",
    xlabel="Period",ylabel="Mileage",title="Mileage and replacement decisions for bus 1")
scatter!(p,period[replace],mileage[replace],label="Replace",markersize=6)
display(p)

F1 = zeros(nx,nx)                    # replace: reset mileage
F1[:,1] .= 1.0
F2 = [(xp >= xt)*exp(-(xp-xt))*(1-exp(-0.9)) for xt in x, xp in x]
F2[:,end] .= 1 .- vec(sum(F2[:,1:end-1],dims=2))
@assert maximum(abs.(sum(F1,dims=2) .- 1)) < 1e-12
@assert maximum(abs.(sum(F2,dims=2) .- 1)) < 1e-12

println("\nTop-left block of replacement transition matrix F1")
show(stdout,"text/plain",F1[1:6,1:6]); println()
println("Top-left block of continuation transition matrix F2")
show(stdout,"text/plain",F2[1:6,1:6]); println()

function solve_model(theta,x,F1,F2,beta)
    gamma = 0.5772156649
    V = zeros(length(x),2)
    flow_continue = hcat(theta[1] .+ theta[2].*x,
        theta[1] .+ theta[2].*x .+ theta[3])
    for _ in 1:1000
        v1 = beta.*F1*V
        v2 = flow_continue + beta.*F2*V
        m = max.(v1,v2)
        Vnew = m .+ log.(exp.(v1-m) .+ exp.(v2-m)) .+ gamma
        maximum(abs.(Vnew-V)) < 1e-8 && return v1,v2
        V = Vnew
    end
    error("Value iteration did not converge")
end

function fiml(theta,state,bus_type,decision,x,F1,F2,beta)
    v1,v2 = solve_model(theta,x,F1,F2,beta)
    index = state + (bus_type .- 1).*length(x)
    value_diff = vec(v2-v1)[index]
    softplus = max.(value_diff,0) .+ log1p.(exp.(-abs.(value_diff)))
    return -sum((decision .== 2).*value_diff .- softplus)
end

objective(theta) = fiml(theta,state,bus_type,decision,x,F1,F2,beta)
result = optimize(objective,[1.0,-0.1,0.5],BFGS())
Optim.converged(result) || error("FIML did not converge")
theta_hat = Optim.minimizer(result)

println("\nDynamic model")
println("             true       FIML")
for (name,t,h) in zip(("intercept","mileage","type 2"),theta_true,theta_hat)
    @printf("%-10s %8.4f %10.4f\n",name,t,h)
end
