# Dynamic entry and exit game: two-step CCP estimation.
# Teaching illustration, not a replication of a particular application.

main <- function() {
  set.seed(19)

  # Model and state space
  Nm <- 1000
  I <- 5                         # possible firms in each market
  N <- I-1                       # rivals faced by a focal firm
  T <- 10
  burn_in <- 10
  S <- 5
  Xn <- 10
  beta <- 0.9

  theta_true <- c(0,-0.05,0.25,-1.5,-0.2)
  # constant, permanent state, transitory state, entry cost, active rivals

  stay_prob <- 0.7
  trans <- stay_prob*diag(S)+(1-stay_prob)/(S-1)*(matrix(1,S,S)-diag(S))
  cdf_trans <- t(apply(trans,1,cumsum))

  state_grid <- as.matrix(expand.grid(n=0:N,x=0:(Xn-1),s=0:(S-1),lag=0:1))
  state_index <- setNames(seq_len(nrow(state_grid)),state_key(
    state_grid[,1],state_grid[,2],state_grid[,3],state_grid[,4]))

  binom_coef <- matrix(0,N+1,N+1)
  for (n in 0:N) {
    for (k in 0:n) binom_coef[n+1,k+1] <- choose(n,k)
  }

  utility_index <- theta_true[1]+theta_true[2]*state_grid[,2]+
    theta_true[3]*state_grid[,3]+theta_true[4]*(1-state_grid[,4])+
    theta_true[5]*state_grid[,1]

  # Simulate choices and states
  p_active <- solve_equilibrium(utility_index,trans,N,S,binom_coef,beta,
                                state_grid,state_index)
  sim <- simulate_game(p_active,cdf_trans,S,Xn,I,Nm,T,burn_in,state_index)
  active <- sim$active
  x_state <- sim$x
  s_state <- sim$state
  lag_active <- sim$lag_active

  s_obs <- rep(c(s_state),I)
  x_obs <- rep(x_state,T*I)
  lag_total <- apply(lag_active,c(1,2),sum)
  own_lag <- c(lag_active)
  lag_rivals <- rep(c(lag_total),I)-own_lag
  action <- c(active)

  Z <- cbind(1,x_obs,s_obs,1-own_lag,lag_rivals)

  # First stage: estimate active-choice probabilities
  W <- cbind(x_obs,(x_obs/Xn)^2,own_lag,lag_rivals,(lag_rivals/N)^2,
             s_obs,s_obs*x_obs/Xn,own_lag*s_obs,lag_rivals*s_obs/(N*S))
  Xccp <- cbind(1,W)
  first_stage <- optim(rep(0,ncol(Xccp)),logit_nll,X=Xccp,y=action,
                       method="BFGS")
  stopifnot(first_stage$convergence==0)
  lambda_hat <- first_stage$par

  Wgrid <- cbind(state_grid[,2],(state_grid[,2]/Xn)^2,state_grid[,4],
                  state_grid[,1],(state_grid[,1]/N)^2,state_grid[,3],
                  state_grid[,3]*state_grid[,2]/Xn,
                  state_grid[,4]*state_grid[,3],
                  state_grid[,1]*state_grid[,3]/(N*S))
  p_active_hat <- plogis(cbind(1,Wgrid)%*%lambda_hat)

  # Rivals' choices and the continuation adjustment
  gamma <- -digamma(1)
  rival_prob <- matrix(0,nrow(state_grid),N+1)
  fv <- numeric(nrow(state_grid))

  for (j in seq_len(nrow(state_grid))) {
    n_incumbent <- state_grid[j,1]
    own_lagged <- state_grid[j,4]
    entry_state <- state_index[[state_key(min(n_incumbent+own_lagged,N),
                                           state_grid[j,2],state_grid[j,3],0)]]
    incumbent_state <- state_index[[state_key(max(n_incumbent+own_lagged-1,0),
                                               state_grid[j,2],state_grid[j,3],1)]]

    rival_prob[j,] <- rival_count_distribution(p_active_hat[entry_state],
      p_active_hat[incumbent_state],N-n_incumbent,n_incumbent,binom_coef,N)
  }
  stopifnot(max(abs(rowSums(rival_prob)-1)) < 1e-10)

  for (j in seq_len(nrow(state_grid))) {
    expected_log_inactive <- 0
    for (s_next in 0:(S-1)) {
      next_states <- unname(state_index[state_key(0:N,state_grid[j,2],s_next,1)])
      expected_log_inactive <- expected_log_inactive+
        trans[state_grid[j,3]+1,s_next+1]*
        sum(rival_prob[j,]*log(1-p_active_hat[next_states]))
    }
    fv[j] <- beta*(gamma-expected_log_inactive)
  }

  obs_state <- unname(state_index[state_key(lag_rivals,x_obs,s_obs,own_lag)])
  stopifnot(!anyNA(obs_state))
  FV <- fv[obs_state]
  Z[,5] <- drop(rival_prob[obs_state,,drop=FALSE]%*%(0:N))

  # Second stage: estimate payoff parameters
  second_stage <- optim(rep(0.1,5),logit_nll,X=Z,y=action,offset=FV,
                        method="BFGS")
  stopifnot(second_stage$convergence==0)
  theta_hat <- second_stage$par

  results <- cbind(true=theta_true,estimate=theta_hat)
  rownames(results) <- c("constant","permanent state x","transitory state s",
                         "entry cost","active rivals")
  cat("\nDynamic entry and exit game\n")
  print(results,digits=4)
}

state_key <- function(n,x,s,lag) paste(n,x,s,lag,sep=",")

logit_nll <- function(theta,X,y,offset=rep(0,length(y))) {
  index <- drop(X%*%theta)+offset
  sum(log1p(exp(index))-y*index)
}

solve_equilibrium <- function(utility_index,trans,N,S,binom_coef,beta,
                              state_grid,state_index) {
  gamma <- -digamma(1)
  p <- plogis(utility_index)

  for (iter in 1:10000) {
    p_old <- p
    for (j in seq_len(nrow(state_grid))) {
      n_incumbent <- state_grid[j,1]
      own_lagged <- state_grid[j,4]
      entry_state <- state_index[[state_key(min(n_incumbent+own_lagged,N),
                                             state_grid[j,2],state_grid[j,3],0)]]
      incumbent_state <- state_index[[state_key(max(n_incumbent+own_lagged-1,0),
                                                 state_grid[j,2],state_grid[j,3],1)]]

      rival_prob <- rival_count_distribution(p[entry_state],p[incumbent_state],
        N-n_incumbent,n_incumbent,binom_coef,N)
      same_state <- unname(state_index[state_key(0:N,state_grid[j,2],
                                                  state_grid[j,3],state_grid[j,4])])
      expected_flow <- sum(rival_prob*utility_index[same_state])

      expected_log_inactive <- 0
      for (s_next in 0:(S-1)) {
        next_states <- unname(state_index[state_key(0:N,state_grid[j,2],s_next,1)])
        expected_log_inactive <- expected_log_inactive+
          trans[state_grid[j,3]+1,s_next+1]*
          sum(rival_prob*log(1-p[next_states]))
      }
      index <- expected_flow+beta*(gamma-expected_log_inactive)
      p[j] <- plogis(index)
    }
    if (max(abs(p-p_old)) < 1e-10) return(p)
  }
  stop("Equilibrium iteration did not converge")
}

rival_count_distribution <- function(p_entry,p_incumbent,n_entry,n_incumbent,
                                     binom_coef,N) {
  entry_prob <- binom_coef[n_entry+1,1:(n_entry+1)]*
    p_entry^(0:n_entry)*(1-p_entry)^(n_entry-(0:n_entry))
  incumbent_prob <- binom_coef[n_incumbent+1,1:(n_incumbent+1)]*
    p_incumbent^(0:n_incumbent)*(1-p_incumbent)^(n_incumbent-(0:n_incumbent))

  prob <- numeric(N+1)
  for (i in 0:n_entry) {
    for (k in 0:n_incumbent) {
      prob[i+k+1] <- prob[i+k+1]+entry_prob[i+1]*incumbent_prob[k+1]
    }
  }
  prob
}

simulate_game <- function(p_active,cdf_trans,S,Xn,I,Nm,T,burn_in,state_index) {
  active <- array(0,c(Nm,T+burn_in,I))
  lag_active <- array(0,c(Nm,T+burn_in+1,I))
  x <- sample(0:(Xn-1),Nm,replace=TRUE)
  state <- matrix(0,Nm,T+burn_in+1)
  state[,1] <- sample(1:S,Nm,replace=TRUE)
  action_draw <- array(runif(Nm*(T+burn_in)*I),c(Nm,T+burn_in,I))
  state_draw <- matrix(runif(Nm*(T+burn_in)),Nm,T+burn_in)

  for (m in 1:Nm) {
    n_active <- 0
    for (t in 1:(T+burn_in)) {
      for (i in 1:I) {
        state_row <- state_index[[state_key(n_active-lag_active[m,t,i],x[m],
                                             state[m,t]-1,lag_active[m,t,i])]]
        active[m,t,i] <- as.integer(p_active[state_row]>action_draw[m,t,i])
      }
      n_active <- sum(active[m,t,])
      lag_active[m,t+1,] <- active[m,t,]
      state[m,t+1] <- 1+sum(state_draw[m,t]>
                            cdf_trans[state[m,t],1:(S-1)])
    }
  }

  list(active=active[,(burn_in+1):(T+burn_in),,drop=FALSE],
       x=x,
       state=state[,(burn_in+1):(T+burn_in),drop=FALSE]-1,
       lag_active=lag_active[,(burn_in+1):(T+burn_in),,drop=FALSE])
}

main()
