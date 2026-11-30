using Distributions, Optim, Plots, Printf, Random, Statistics

# Moral hazard: performance signals and incentive pay
# Teaching illustration inspired by Margiotta and Miller (2000).
# This is a static simulated example, not a replication of the paper.

function main()
    Random.seed!(2026)

    # 1. Parameters and performance distributions --------------------------
    N = 2500
    psi_true = -1.45
    mu_work_true = -0.05
    mu_shirk_true = -0.26
    sigma_true = 0.72
    rho_true = 1.07e-4
    a_work_true = 3.50
    a_shirk_true = 2.99
    r_true = a_work_true/a_shirk_true
    firm_value = 100000.0      # teaching scale for converting returns to money

    x_grid = collect(range(psi_true,mu_work_true+4*sigma_true,length=250))
    f_work_true = truncated_normal_pdf(x_grid,mu_work_true,sigma_true,psi_true)
    f_shirk_true = truncated_normal_pdf(x_grid,mu_shirk_true,sigma_true,psi_true)
    g_true_grid = likelihood_ratio(x_grid,mu_shirk_true,mu_work_true,
        sigma_true,psi_true)

    make_plots = isinteractive() || "--plots" in ARGS
    if make_plots
        p1 = plot(x_grid,f_work_true,lw=2,label="Work",xlabel="Performance x",
            ylabel="Density",title="Performance conditional on effort")
        plot!(p1,x_grid,f_shirk_true,lw=2,ls=:dash,label="Shirk")
        display(p1)
        p2 = plot(x_grid,g_true_grid,lw=2,label=false,xlabel="Performance x",
            ylabel="g(x)",title="Evidence of shirking relative to work")
        hline!(p2,[1.0],ls=:dash,label=false)
        display(p2)
    end

    # 2. Simulate performance and compensation -----------------------------
    # The likelihood ratio is g(x)=f_S(x)/f_W(x). The incentive multiplier eta
    # solves mean[(r-g)/(1+eta*(r-g))]=0 under the work distribution.
    x = draw_truncated_normal(N,mu_work_true,sigma_true,psi_true)
    true_contract = optimal_wage(x,x,rho_true,a_work_true,a_shirk_true,
        mu_shirk_true,mu_work_true,sigma_true,psi_true)
    wage_noise_sd = 500.0
    wage = true_contract.wage + wage_noise_sd*randn(N)

    g_true_sample = likelihood_ratio(x,mu_shirk_true,mu_work_true,
        sigma_true,psi_true)
    ic_moment_true = mean((r_true .- g_true_sample) ./
        (1 .+ true_contract.eta.*(r_true .- g_true_sample)))
    @assert true_contract.binding && abs(ic_moment_true) < 1e-8

    if make_plots
        order_x = sortperm(x)
        p = scatter(x,wage,ms=2,markeralpha=0.15,label="Observed compensation",
            xlabel="Performance x",ylabel="Compensation w",
            title="Observed compensation and the optimal contract")
        plot!(p,x[order_x],true_contract.wage[order_x],lw=2,label="Optimal wage")
        display(p)
    end

    # 3. First step: estimate performance under diligent work ---------------
    # We set psi_hat=min(x) and estimate (mu_W,log(sigma)) by maximum likelihood.
    psi_hat = minimum(x)
    theta_first_0 = [mean(x),log(std(x))]
    first_result = optimize(t -> truncated_normal_nll(t,x,psi_hat),
        theta_first_0,BFGS(),Optim.Options(iterations=2500,f_calls_limit=30000))
    Optim.converged(first_result) || @warn "First-step estimation did not converge."
    theta_first = Optim.minimizer(first_result)
    mu_work_hat = theta_first[1]
    sigma_hat = exp(theta_first[2])

    x_grid = collect(range(psi_hat,maximum(x),length=250))
    integration_grid = collect(range(psi_hat,mu_work_hat+8*sigma_hat,length=4000))
    fitted_density = truncated_normal_pdf(integration_grid,mu_work_hat,
        sigma_hat,psi_hat)
    @assert abs(trapezoid(integration_grid,fitted_density)-1) < 1e-3

    if make_plots
        p = histogram(x,bins=35,normalize=:pdf,alpha=0.5,label="Observed performance",
            xlabel="Performance x",ylabel="Density",title="First-step work distribution")
        plot!(p,x_grid,truncated_normal_pdf(x_grid,mu_work_hat,sigma_hat,psi_hat),
            lw=2,label="Fitted truncated normal")
        display(p)
    end

    # 4. Second step: estimate the compensation equation --------------------
    # theta=(rho,a_W,r,mu_S), with a_S=a_W/r. At every trial value we construct
    # g(x), solve the incentive condition for eta, and evaluate the wage curve.
    start_values = [
        1.0e-4  3.0  1.20  mu_work_hat-0.20
        2.0e-4  5.0  1.10  mu_work_hat-0.35
        5.0e-5  2.0  1.50  0.5*(psi_hat+mu_work_hat)
    ]

    wage_scale = std(wage)
    best_result = nothing
    best_objective = Inf
    for s in axes(start_values,1)
        q0 = pack_contract_parameters(vec(start_values[s,:]),psi_hat,mu_work_hat)
        objective = q -> contract_objective(q,x,wage,wage_scale,psi_hat,
            mu_work_hat,sigma_hat)
        result = optimize(objective,q0,BFGS(),
            Optim.Options(iterations=2500,f_calls_limit=30000))
        if isfinite(Optim.minimum(result)) && Optim.minimum(result) < best_objective
            best_result = result
            best_objective = Optim.minimum(result)
        end
    end
    best_result === nothing && error("Contract estimation failed.")
    Optim.converged(best_result) || @warn "Best contract optimization did not converge."

    estimates = unpack_contract_parameters(Optim.minimizer(best_result),
        psi_hat,mu_work_hat)
    fitted_contract = optimal_wage(x,x,estimates.rho,estimates.a_work,
        estimates.a_shirk,estimates.mu_shirk,mu_work_hat,sigma_hat,psi_hat)
    g_hat = likelihood_ratio(x,estimates.mu_shirk,mu_work_hat,sigma_hat,psi_hat)
    ic_moment_hat = mean((estimates.r .- g_hat) ./
        (1 .+ fitted_contract.eta.*(estimates.r .- g_hat)))
    @assert fitted_contract.binding && abs(ic_moment_hat) < 1e-8

    names = ("psi","mu_work","sigma","mu_shirk","rho","a_work",
        "a_shirk","r","eta")
    true_values = [psi_true,mu_work_true,sigma_true,mu_shirk_true,rho_true,
        a_work_true,a_shirk_true,r_true,true_contract.eta]
    estimated_values = [psi_hat,mu_work_hat,sigma_hat,estimates.mu_shirk,
        estimates.rho,estimates.a_work,estimates.a_shirk,estimates.r,
        fitted_contract.eta]
    println("\nStructural parameter estimates")
    println("               true     estimate")
    for (name,t,h) in zip(names,true_values,estimated_values)
        @printf("%-10s %11.6g %12.6g\n",name,t,h)
    end

    fitted_grid = optimal_wage(x_grid,x,estimates.rho,estimates.a_work,
        estimates.a_shirk,estimates.mu_shirk,mu_work_hat,sigma_hat,psi_hat).wage
    if make_plots
        p = scatter(x,wage,ms=2,markeralpha=0.15,label="Observed compensation",
            xlabel="Performance x",ylabel="Compensation w",
            title="Observed compensation and fitted contract")
        plot!(p,x_grid,fitted_grid,lw=2,label="Fitted wage schedule")
        display(p)
    end

    # 5. Measure the importance of moral hazard -----------------------------
    # Delta1 is the risk premium, Delta2=log(r)/rho is direct effort
    # compensation, and Delta3 is the loss of expected output under shirking.
    cost_base = moral_hazard_costs(x,estimates.rho,estimates.a_work,
        estimates.a_shirk,estimates.mu_shirk,mu_work_hat,sigma_hat,psi_hat,
        firm_value)
    println("\nCost of moral hazard")
    @printf("%-36s %12.6f\n","Risk premium, Delta1",cost_base.risk_premium)
    @printf("%-36s %12.6f\n","Effort compensation, Delta2",
        cost_base.effort_compensation)
    @printf("%-36s %12.6f\n","Output loss, return units",
        cost_base.output_loss_return)
    @printf("%-36s %12.6f\n","Output loss, compensation units",
        cost_base.output_loss_money)

    # 6. Counterfactual contracts -------------------------------------------
    # Raise the monetary cost of work by 50 percent, then make performance less
    # informative by moving mu_S halfway toward mu_W.
    r_costly = estimates.r^1.5
    a_work_costly = estimates.a_shirk*r_costly
    cost_costly = moral_hazard_costs(x,estimates.rho,a_work_costly,
        estimates.a_shirk,estimates.mu_shirk,mu_work_hat,sigma_hat,psi_hat,
        firm_value)

    mu_shirk_less_info = 0.5*(estimates.mu_shirk+mu_work_hat)
    cost_less_info = moral_hazard_costs(x,estimates.rho,estimates.a_work,
        estimates.a_shirk,mu_shirk_less_info,mu_work_hat,sigma_hat,psi_hat,
        firm_value)

    @assert cost_costly.effort_compensation > cost_base.effort_compensation
    @assert cost_less_info.risk_premium > cost_base.risk_premium
    @assert cost_less_info.output_loss_money < cost_base.output_loss_money

    scenarios = ("Baseline","Costlier effort","Less informative performance")
    scenario_costs = (cost_base,cost_costly,cost_less_info)
    println("\nCounterfactual contracts")
    println("                                  risk premium   effort comp.  output loss        eta")
    for (name,cost) in zip(scenarios,scenario_costs)
        @printf("%-32s %12.4f %14.4f %12.4f %10.5f\n",name,
            cost.risk_premium,cost.effort_compensation,
            cost.output_loss_money,cost.eta)
    end

    if make_plots
        wage_costly = optimal_wage(x_grid,x,estimates.rho,a_work_costly,
            estimates.a_shirk,estimates.mu_shirk,mu_work_hat,sigma_hat,psi_hat).wage
        wage_less_info = optimal_wage(x_grid,x,estimates.rho,estimates.a_work,
            estimates.a_shirk,mu_shirk_less_info,mu_work_hat,sigma_hat,psi_hat).wage
        p = plot(x_grid,fitted_grid,lw=2,label="Baseline",xlabel="Performance x",
            ylabel="Optimal compensation",
            title="Effort costs, informativeness, and incentive pay")
        plot!(p,x_grid,wage_costly,lw=2,ls=:dash,label="Costlier effort")
        plot!(p,x_grid,wage_less_info,lw=2,ls=:dot,label="Less informative")
        display(p)
    end

    return (parameters=estimated_values,costs=cost_base,
        counterfactuals=scenario_costs)
end

# Performance distributions -------------------------------------------------
function draw_truncated_normal(N,mu,sigma,psi)
    standard_normal = Normal()
    lower_probability = cdf(standard_normal,(psi-mu)/sigma)
    u = lower_probability .+ (1-lower_probability).*rand(N)
    return mu .+ sigma.*quantile.(standard_normal,u)
end

function truncated_normal_pdf(x,mu,sigma,psi)
    standard_normal = Normal()
    density = pdf.(standard_normal,(x .- mu)./sigma) ./
        (sigma*cdf(standard_normal,(mu-psi)/sigma))
    density[x .< psi] .= 0.0
    return density
end

function likelihood_ratio(x,mu_shirk,mu_work,sigma,psi)
    standard_normal = Normal()
    log_g = logcdf(standard_normal,(mu_work-psi)/sigma) -
        logcdf(standard_normal,(mu_shirk-psi)/sigma) +
        (mu_work^2-mu_shirk^2)/(2*sigma^2) .+
        (mu_shirk-mu_work).*x./sigma^2
    return exp.(clamp.(log_g,-50,50))
end

# Incentive contract ---------------------------------------------------------
function solve_eta(r,g)
    h = r .- g
    minimum(h) >= 0 && return (eta=0.0,binding=false)
    lo = 1e-12
    hi = (-1/minimum(h))*(1-1e-10)
    equation(eta) = mean(h ./ (1 .+ eta.*h))
    equation(lo)*equation(hi) >= 0 && return (eta=0.0,binding=false)
    return (eta=bisect_root(equation,lo,hi),binding=true)
end

function bisect_root(f,lo,hi; tolerance=1e-12,max_iterations=200)
    f_lo = f(lo)
    for _ in 1:max_iterations
        mid = (lo+hi)/2
        f_mid = f(mid)
        (abs(f_mid) < tolerance || hi-lo < tolerance*(1+abs(mid))) && return mid
        if signbit(f_mid) == signbit(f_lo)
            lo = mid
            f_lo = f_mid
        else
            hi = mid
        end
    end
    return (lo+hi)/2
end

function optimal_wage(x_eval,x_distribution,rho,a_work,a_shirk,
    mu_shirk,mu_work,sigma,psi)
    r = a_work/a_shirk
    g_distribution = likelihood_ratio(x_distribution,mu_shirk,mu_work,sigma,psi)
    eta_result = solve_eta(r,g_distribution)
    g_eval = likelihood_ratio(x_eval,mu_shirk,mu_work,sigma,psi)
    inner = 1 .+ eta_result.eta.*(r .- g_eval)
    if any(inner .<= 0) || rho <= 0 || a_work <= 0
        wage = fill(NaN,length(x_eval))
    else
        wage = (log(a_work) .+ log.(inner))./rho
    end
    return (wage=wage,eta=eta_result.eta,binding=eta_result.binding)
end

# Estimation -----------------------------------------------------------------
function truncated_normal_nll(theta,x,psi)
    mu = theta[1]
    sigma = exp(theta[2])
    (!isfinite(sigma) || sigma < 1e-8 || sigma > 100) && return 1e100
    z = (x .- mu)./sigma
    log_density = logpdf.(Normal(),z) .- log(sigma) .-
        logcdf(Normal(),(mu-psi)/sigma)
    value = -sum(log_density)
    return isfinite(value) ? value : 1e100
end

function contract_objective(q,x,wage,wage_scale,psi,mu_work,sigma)
    p = unpack_contract_parameters(q,psi,mu_work)
    fitted = optimal_wage(x,x,p.rho,p.a_work,p.a_shirk,p.mu_shirk,
        mu_work,sigma,psi).wage
    any(value -> !isfinite(value),fitted) && return 1e12
    return mean(((wage .- fitted)./wage_scale).^2)
end

# Parameter transformations --------------------------------------------------
function pack_contract_parameters(values,psi,mu_work)
    return [inverse_bounded(values[1],1e-6,1e-2),
        inverse_bounded(values[2],0.1,50),
        inverse_bounded(values[3],1.001,5),
        inverse_bounded(values[4],psi+1e-4,mu_work-1e-4)]
end

function unpack_contract_parameters(q,psi,mu_work)
    rho = bounded_value(q[1],1e-6,1e-2)
    a_work = bounded_value(q[2],0.1,50)
    r = bounded_value(q[3],1.001,5)
    mu_shirk = bounded_value(q[4],psi+1e-4,mu_work-1e-4)
    return (rho=rho,a_work=a_work,a_shirk=a_work/r,r=r,mu_shirk=mu_shirk)
end

bounded_value(q,lo,hi) = lo+(hi-lo)*0.5*(1+tanh(q/2))

function inverse_bounded(value,lo,hi)
    share = clamp((value-lo)/(hi-lo),1e-8,1-1e-8)
    return log(share/(1-share))
end

# Cost decomposition ---------------------------------------------------------
function moral_hazard_costs(x,rho,a_work,a_shirk,mu_shirk,mu_work,
    sigma,psi,firm_value)
    r = a_work/a_shirk
    g = likelihood_ratio(x,mu_shirk,mu_work,sigma,psi)
    eta_result = solve_eta(r,g)
    inner = 1 .+ eta_result.eta.*(r .- g)
    output_loss_return = truncated_normal_mean(mu_work,sigma,psi) -
        truncated_normal_mean(mu_shirk,sigma,psi)
    return (risk_premium=mean(log.(inner))/rho,
        effort_compensation=log(r)/rho,
        output_loss_return=output_loss_return,
        output_loss_money=firm_value*output_loss_return,
        eta=eta_result.eta,binding=eta_result.binding)
end

function truncated_normal_mean(mu,sigma,psi)
    a = (psi-mu)/sigma
    return mu+sigma*pdf(Normal(),a)/cdf(Normal(),-a)
end

trapezoid(x,y) = sum(diff(x).*(y[1:end-1] .+ y[2:end])./2)

main()
