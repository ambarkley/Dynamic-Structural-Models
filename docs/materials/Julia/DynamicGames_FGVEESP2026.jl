using LinearAlgebra, Optim, Printf, Random

# Dynamic entry and exit game: two-step CCP estimation.
# Teaching illustration, not a replication of a particular application.

function main()
    Random.seed!(19)

    # Model and state space
    Nm = 1000
    I = 5                     # possible firms in each market
    N = I-1                   # rivals faced by a focal firm
    T = 10
    burn_in = 10
    S = 5
    Xn = 10
    beta = 0.9

    theta_true = [0.0, -0.05, 0.25, -1.5, -0.2]
    # constant, permanent state, transitory state, entry cost, active rivals

    stay_prob = 0.7
    identity = Matrix{Float64}(LinearAlgebra.I,S,S)
    trans = stay_prob*identity .+
        (1-stay_prob)/(S-1).*(ones(S,S)-identity)
    cdf_trans = cumsum(trans,dims=2)

    state_grid = make_state_grid(N,Xn,S)
    state_index = Dict(Tuple(state_grid[j,:]) => j for j in axes(state_grid,1))

    binom_coef = zeros(N+1,N+1)
    for n in 0:N, k in 0:n
        binom_coef[n+1,k+1] = binomial(n,k)
    end

    utility_index = theta_true[1] .+ theta_true[2].*state_grid[:,2] .+
        theta_true[3].*state_grid[:,3] .+
        theta_true[4].*(1 .- state_grid[:,4]) .+
        theta_true[5].*state_grid[:,1]

    # Simulate choices and states
    p_active = solve_equilibrium(utility_index,trans,N,S,binom_coef,
        beta,state_grid,state_index)
    active,x_state,s_state,lag_active = simulate_game(p_active,cdf_trans,
        S,Xn,I,Nm,T,burn_in,state_index)

    s_obs = repeat(vec(s_state),I)
    x_obs = repeat(x_state,T*I)
    lag_total = dropdims(sum(lag_active,dims=3),dims=3)
    own_lag = vec(lag_active)
    lag_rivals = repeat(vec(lag_total),I) .- own_lag
    action = vec(active)

    Z = hcat(ones(I*Nm*T),x_obs,s_obs,1 .- own_lag,lag_rivals)

    # First stage: estimate active-choice probabilities
    W = hcat(x_obs,(x_obs./Xn).^2,own_lag,lag_rivals,
        (lag_rivals./N).^2,s_obs,s_obs.*x_obs./Xn,
        own_lag.*s_obs,lag_rivals.*s_obs./(N*S))
    Xccp = hcat(ones(length(action)),W)
    first_stage = optimize(b -> logit_nll(b,Xccp,action),zeros(size(Xccp,2)),BFGS())
    Optim.converged(first_stage) || error("First-stage logit did not converge")
    lambda_hat = Optim.minimizer(first_stage)

    Wgrid = hcat(state_grid[:,2],(state_grid[:,2]./Xn).^2,
        state_grid[:,4],state_grid[:,1],(state_grid[:,1]./N).^2,
        state_grid[:,3],state_grid[:,3].*state_grid[:,2]./Xn,
        state_grid[:,4].*state_grid[:,3],
        state_grid[:,1].*state_grid[:,3]./(N*S))
    p_active_hat = 1 ./ (1 .+ exp.(-hcat(ones(size(Wgrid,1)),Wgrid)*lambda_hat))

    # Rivals' choices and the continuation adjustment
    gamma = Float64(Base.MathConstants.eulergamma)
    rival_prob = zeros(size(state_grid,1),N+1)
    fv = zeros(size(state_grid,1))

    for j in axes(state_grid,1)
        n_incumbent = state_grid[j,1]
        own_lagged = state_grid[j,4]
        entry_state = state_index[(min(n_incumbent+own_lagged,N),
            state_grid[j,2],state_grid[j,3],0)]
        incumbent_state = state_index[(max(n_incumbent+own_lagged-1,0),
            state_grid[j,2],state_grid[j,3],1)]

        rival_prob[j,:] = rival_count_distribution(p_active_hat[entry_state],
            p_active_hat[incumbent_state],N-n_incumbent,n_incumbent,
            binom_coef,N)
    end
    @assert maximum(abs.(sum(rival_prob,dims=2) .- 1)) < 1e-10

    for j in axes(state_grid,1)
        expected_log_inactive = 0.0
        for s_next in 0:S-1
            next_states = [state_index[(n,state_grid[j,2],s_next,1)] for n in 0:N]
            expected_log_inactive += trans[state_grid[j,3]+1,s_next+1] *
                dot(rival_prob[j,:],log.(1 .- p_active_hat[next_states]))
        end
        fv[j] = beta*(gamma-expected_log_inactive)
    end

    obs_state = [state_index[(lag_rivals[i],x_obs[i],s_obs[i],own_lag[i])]
        for i in eachindex(action)]
    FV = fv[obs_state]
    Z[:,5] = rival_prob[obs_state,:]*collect(0:N)

    # Second stage: estimate payoff parameters
    objective(theta) = logit_nll(theta,Z,action,FV)
    second_stage = optimize(objective,0.1*ones(5),BFGS())
    Optim.converged(second_stage) || error("Second-stage estimation did not converge")
    theta_hat = Optim.minimizer(second_stage)

    println("\nDynamic entry and exit game")
    println("                         true   estimate")
    names = ("constant","permanent state x","transitory state s",
        "entry cost","active rivals")
    for (name,t,h) in zip(names,theta_true,theta_hat)
        @printf("%-20s %9.4f %10.4f\n",name,t,h)
    end
end

function make_state_grid(N,Xn,S)
    grid = Matrix{Int}(undef,(N+1)*Xn*S*2,4)
    row = 1
    for lag in 0:1, s in 0:S-1, x in 0:Xn-1, n in 0:N
        grid[row,:] = [n,x,s,lag]
        row += 1
    end
    return grid
end

function logit_nll(theta,X,y,offset=zeros(length(y)))
    index = X*theta .+ offset
    return sum(log.(1 .+ exp.(index)) .- y.*index)
end

function solve_equilibrium(utility_index,trans,N,S,binom_coef,beta,
    state_grid,state_index)
    gamma = Float64(Base.MathConstants.eulergamma)
    p = 1 ./ (1 .+ exp.(-utility_index))

    for _ in 1:10000
        p_old = copy(p)
        for j in axes(state_grid,1)
            n_incumbent = state_grid[j,1]
            own_lagged = state_grid[j,4]
            entry_state = state_index[(min(n_incumbent+own_lagged,N),
                state_grid[j,2],state_grid[j,3],0)]
            incumbent_state = state_index[(max(n_incumbent+own_lagged-1,0),
                state_grid[j,2],state_grid[j,3],1)]

            rival_prob = rival_count_distribution(p[entry_state],p[incumbent_state],
                N-n_incumbent,n_incumbent,binom_coef,N)
            same_state = [state_index[(n,state_grid[j,2],state_grid[j,3],
                state_grid[j,4])] for n in 0:N]
            expected_flow = dot(rival_prob,utility_index[same_state])

            expected_log_inactive = 0.0
            for s_next in 0:S-1
                next_states = [state_index[(n,state_grid[j,2],s_next,1)] for n in 0:N]
                expected_log_inactive += trans[state_grid[j,3]+1,s_next+1] *
                    dot(rival_prob,log.(1 .- p[next_states]))
            end
            index = expected_flow+beta*(gamma-expected_log_inactive)
            p[j] = 1/(1+exp(-index))
        end
        maximum(abs.(p-p_old)) < 1e-10 && return p
    end
    error("Equilibrium iteration did not converge")
end

function rival_count_distribution(p_entry,p_incumbent,n_entry,n_incumbent,
    binom_coef,N)
    entry_prob = binom_coef[n_entry+1,1:n_entry+1] .*
        p_entry.^(0:n_entry).*(1-p_entry).^(n_entry .- (0:n_entry))
    incumbent_prob = binom_coef[n_incumbent+1,1:n_incumbent+1] .*
        p_incumbent.^(0:n_incumbent).*(1-p_incumbent).^(n_incumbent .- (0:n_incumbent))

    prob = zeros(N+1)
    for i in 0:n_entry, k in 0:n_incumbent
        prob[i+k+1] += entry_prob[i+1]*incumbent_prob[k+1]
    end
    return prob
end

function simulate_game(p_active,cdf_trans,S,Xn,I,Nm,T,burn_in,state_index)
    active = zeros(Int,Nm,T+burn_in,I)
    lag_active = zeros(Int,Nm,T+burn_in+1,I)
    x = rand(0:Xn-1,Nm)
    state = zeros(Int,Nm,T+burn_in+1)
    state[:,1] = rand(1:S,Nm)
    action_draw = rand(Nm,T+burn_in,I)
    state_draw = rand(Nm,T+burn_in)

    for m in 1:Nm
        n_active = 0
        for t in 1:T+burn_in
            for i in 1:I
                state_row = state_index[(n_active-lag_active[m,t,i],x[m],
                    state[m,t]-1,lag_active[m,t,i])]
                active[m,t,i] = p_active[state_row] > action_draw[m,t,i]
            end
            n_active = sum(active[m,t,:])
            lag_active[m,t+1,:] = active[m,t,:]
            state[m,t+1] = 1+sum(state_draw[m,t] .>
                cdf_trans[state[m,t],1:S-1])
        end
    end

    active = active[:,burn_in+1:T+burn_in,:]
    state = state[:,burn_in+1:T+burn_in] .- 1
    lag_active = lag_active[:,burn_in+1:T+burn_in,:]
    return active,x,state,lag_active
end

main()
