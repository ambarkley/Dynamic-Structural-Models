# Moral hazard: performance signals and incentive pay
# Teaching illustration inspired by Margiotta and Miller (2000).

main <- function() {
  set.seed(2026)

  # 1. Parameters and performance distributions ---------------------------
  N <- 2500
  psi_true <- -1.45
  mu_work_true <- -0.05
  mu_shirk_true <- -0.26
  sigma_true <- 0.72
  rho_true <- 1.07e-4
  a_work_true <- 3.50
  a_shirk_true <- 2.99
  r_true <- a_work_true/a_shirk_true
  firm_value <- 100000       # teaching scale for converting returns to money

  x_grid <- seq(psi_true,mu_work_true+4*sigma_true,length.out=250)
  f_work_true <- truncated_normal_pdf(x_grid,mu_work_true,sigma_true,psi_true)
  f_shirk_true <- truncated_normal_pdf(x_grid,mu_shirk_true,sigma_true,psi_true)
  g_true_grid <- likelihood_ratio(x_grid,mu_shirk_true,mu_work_true,
                                  sigma_true,psi_true)

  if (interactive()) {
    plot(x_grid,f_work_true,type="l",lwd=2,xlab="Performance x",ylab="Density",
         main="Performance conditional on effort")
    lines(x_grid,f_shirk_true,lwd=2,lty=2)
    legend("topright",c("Work","Shirk"),lty=1:2,lwd=2,bty="n")

    plot(x_grid,g_true_grid,type="l",lwd=2,xlab="Performance x",ylab="g(x)",
         main="Evidence of shirking relative to work")
    abline(h=1,lty=2)
  }

  # 2. Simulate performance and compensation ------------------------------
  # The likelihood ratio is g(x)=f_S(x)/f_W(x). The incentive multiplier eta
  # solves mean[(r-g)/(1+eta*(r-g))]=0 under the work distribution.
  x <- draw_truncated_normal(N,mu_work_true,sigma_true,psi_true)
  true_contract <- optimal_wage(x,x,rho_true,a_work_true,a_shirk_true,
                                mu_shirk_true,mu_work_true,sigma_true,psi_true)
  wage_noise_sd <- 500
  wage <- true_contract$wage+wage_noise_sd*rnorm(N)

  g_true_sample <- likelihood_ratio(x,mu_shirk_true,mu_work_true,
                                    sigma_true,psi_true)
  ic_moment_true <- mean((r_true-g_true_sample)/
                         (1+true_contract$eta*(r_true-g_true_sample)))
  stopifnot(true_contract$binding,abs(ic_moment_true) < 1e-8)

  if (interactive()) {
    order_x <- order(x)
    plot(x,wage,pch=16,cex=0.35,col=rgb(0,0,0,0.15),
         xlab="Performance x",ylab="Compensation w",
         main="Observed compensation and the optimal contract")
    lines(x[order_x],true_contract$wage[order_x],lwd=2,col=2)
    legend("topleft",c("Observed compensation","Optimal wage"),
           pch=c(16,NA),lty=c(NA,1),col=c(1,2),bty="n")
  }

  # 3. First step: estimate performance under diligent work ----------------
  # We set psi_hat=min(x) and estimate (mu_W,log(sigma)) by maximum likelihood.
  psi_hat <- min(x)
  theta_first_0 <- c(mean(x),log(sd(x)))
  first_fit <- optim(theta_first_0,truncated_normal_nll,x=x,psi=psi_hat,
                     method="BFGS",control=list(maxit=2500,reltol=1e-11))
  if (first_fit$convergence != 0) warning("First-step estimation did not converge.")

  mu_work_hat <- first_fit$par[1]
  sigma_hat <- exp(first_fit$par[2])
  x_grid <- seq(psi_hat,max(x),length.out=250)
  integration_grid <- seq(psi_hat,mu_work_hat+8*sigma_hat,length.out=4000)
  fitted_density <- truncated_normal_pdf(integration_grid,mu_work_hat,
                                          sigma_hat,psi_hat)
  stopifnot(abs(trapezoid(integration_grid,fitted_density)-1) < 1e-3)

  if (interactive()) {
    hist(x,breaks=35,probability=TRUE,col="grey85",border="white",
         xlab="Performance x",main="First-step work distribution")
    lines(x_grid,truncated_normal_pdf(x_grid,mu_work_hat,sigma_hat,psi_hat),
          lwd=2,col=2)
    legend("topright",c("Observed performance","Fitted truncated normal"),
           lty=c(NA,1),pch=c(15,NA),col=c("grey70",2),bty="n")
  }

  # 4. Second step: estimate the compensation equation ---------------------
  # theta=(rho,a_W,r,mu_S), with a_S=a_W/r. At every trial value we construct
  # g(x), solve the incentive condition for eta, and evaluate the wage curve.
  start_values <- rbind(
    c(1.0e-4,3.0,1.20,mu_work_hat-0.20),
    c(2.0e-4,5.0,1.10,mu_work_hat-0.35),
    c(5.0e-5,2.0,1.50,0.5*(psi_hat+mu_work_hat))
  )

  wage_scale <- sd(wage)
  best_fit <- NULL
  for (s in seq_len(nrow(start_values))) {
    q0 <- pack_contract_parameters(start_values[s,],psi_hat,mu_work_hat)
    fit <- optim(q0,contract_objective,x=x,wage=wage,wage_scale=wage_scale,
                 psi=psi_hat,mu_work=mu_work_hat,sigma=sigma_hat,
                 method="BFGS",control=list(maxit=2500,reltol=1e-10))
    if (is.finite(fit$value) &&
        (is.null(best_fit) || fit$value < best_fit$value)) best_fit <- fit
  }
  if (is.null(best_fit)) stop("Contract estimation failed.")
  if (best_fit$convergence != 0) warning("Best contract optimization did not converge.")

  estimates <- unpack_contract_parameters(best_fit$par,psi_hat,mu_work_hat)
  fitted_contract <- optimal_wage(x,x,estimates$rho,estimates$a_work,
    estimates$a_shirk,estimates$mu_shirk,mu_work_hat,sigma_hat,psi_hat)

  g_hat <- likelihood_ratio(x,estimates$mu_shirk,mu_work_hat,sigma_hat,psi_hat)
  ic_moment_hat <- mean((estimates$r-g_hat)/
                        (1+fitted_contract$eta*(estimates$r-g_hat)))
  stopifnot(fitted_contract$binding,abs(ic_moment_hat) < 1e-8)

  parameter_table <- data.frame(
    true=c(psi_true,mu_work_true,sigma_true,mu_shirk_true,rho_true,
           a_work_true,a_shirk_true,r_true,true_contract$eta),
    estimate=c(psi_hat,mu_work_hat,sigma_hat,estimates$mu_shirk,
               estimates$rho,estimates$a_work,estimates$a_shirk,
               estimates$r,fitted_contract$eta),
    row.names=c("psi","mu_work","sigma","mu_shirk","rho","a_work",
                "a_shirk","r","eta")
  )
  cat("\nStructural parameter estimates\n")
  print(parameter_table,digits=6)

  fitted_grid <- optimal_wage(x_grid,x,estimates$rho,estimates$a_work,
    estimates$a_shirk,estimates$mu_shirk,mu_work_hat,sigma_hat,psi_hat)$wage

  if (interactive()) {
    plot(x,wage,pch=16,cex=0.35,col=rgb(0,0,0,0.15),
         xlab="Performance x",ylab="Compensation w",
         main="Observed compensation and fitted contract")
    lines(x_grid,fitted_grid,lwd=2,col=2)
  }

  # 5. Measure the importance of moral hazard ------------------------------
  # Delta1 is the risk premium, Delta2=log(r)/rho is direct effort
  # compensation, and Delta3 is the loss of expected output under shirking.
  cost_base <- moral_hazard_costs(x,estimates$rho,estimates$a_work,
    estimates$a_shirk,estimates$mu_shirk,mu_work_hat,sigma_hat,psi_hat,
    firm_value)

  cost_table <- data.frame(value=c(cost_base$risk_premium,
    cost_base$effort_compensation,cost_base$output_loss_return,
    cost_base$output_loss_money),row.names=c("Risk premium, Delta1",
    "Effort compensation, Delta2","Output loss, return units",
    "Output loss, compensation units"))
  cat("\nCost of moral hazard\n")
  print(cost_table,digits=6)

  # 6. Counterfactual contracts --------------------------------------------
  # Raise the monetary cost of work by 50 percent, then make performance less
  # informative by moving mu_S halfway toward mu_W.
  r_costly <- estimates$r^1.5
  a_work_costly <- estimates$a_shirk*r_costly
  cost_costly <- moral_hazard_costs(x,estimates$rho,a_work_costly,
    estimates$a_shirk,estimates$mu_shirk,mu_work_hat,sigma_hat,psi_hat,
    firm_value)

  mu_shirk_less_info <- 0.5*(estimates$mu_shirk+mu_work_hat)
  cost_less_info <- moral_hazard_costs(x,estimates$rho,estimates$a_work,
    estimates$a_shirk,mu_shirk_less_info,mu_work_hat,sigma_hat,psi_hat,
    firm_value)

  stopifnot(cost_costly$effort_compensation > cost_base$effort_compensation)
  stopifnot(cost_less_info$risk_premium > cost_base$risk_premium)
  stopifnot(cost_less_info$output_loss_money < cost_base$output_loss_money)

  scenario_table <- data.frame(
    risk_premium=c(cost_base$risk_premium,cost_costly$risk_premium,
                   cost_less_info$risk_premium),
    effort_compensation=c(cost_base$effort_compensation,
                          cost_costly$effort_compensation,
                          cost_less_info$effort_compensation),
    output_loss_money=c(cost_base$output_loss_money,
                        cost_costly$output_loss_money,
                        cost_less_info$output_loss_money),
    eta=c(cost_base$eta,cost_costly$eta,cost_less_info$eta),
    row.names=c("Baseline","Costlier effort","Less informative performance")
  )
  cat("\nCounterfactual contracts\n")
  print(scenario_table,digits=6)

  if (interactive()) {
    wage_costly <- optimal_wage(x_grid,x,estimates$rho,a_work_costly,
      estimates$a_shirk,estimates$mu_shirk,mu_work_hat,sigma_hat,psi_hat)$wage
    wage_less_info <- optimal_wage(x_grid,x,estimates$rho,estimates$a_work,
      estimates$a_shirk,mu_shirk_less_info,mu_work_hat,sigma_hat,psi_hat)$wage
    plot(x_grid,fitted_grid,type="l",lwd=2,xlab="Performance x",
         ylab="Optimal compensation",
         main="Effort costs, informativeness, and incentive pay")
    lines(x_grid,wage_costly,lwd=2,lty=2,col=2)
    lines(x_grid,wage_less_info,lwd=2,lty=3,col=4)
    legend("topleft",c("Baseline","Costlier effort","Less informative"),
           lty=1:3,lwd=2,col=c(1,2,4),bty="n")
  }

  invisible(list(parameters=parameter_table,costs=cost_table,
                 counterfactuals=scenario_table))
}

# Performance distributions -------------------------------------------------
draw_truncated_normal <- function(N,mu,sigma,psi) {
  lower_probability <- pnorm((psi-mu)/sigma)
  u <- lower_probability+(1-lower_probability)*runif(N)
  mu+sigma*qnorm(u)
}

truncated_normal_pdf <- function(x,mu,sigma,psi) {
  density <- dnorm((x-mu)/sigma)/(sigma*pnorm((mu-psi)/sigma))
  density[x < psi] <- 0
  density
}

likelihood_ratio <- function(x,mu_shirk,mu_work,sigma,psi) {
  log_g <- pnorm((mu_work-psi)/sigma,log.p=TRUE)-
    pnorm((mu_shirk-psi)/sigma,log.p=TRUE)+
    (mu_work^2-mu_shirk^2)/(2*sigma^2)+
    (mu_shirk-mu_work)*x/sigma^2
  exp(pmin(pmax(log_g,-50),50))
}

# Incentive contract ---------------------------------------------------------
solve_eta <- function(r,g) {
  h <- r-g
  if (min(h) >= 0) return(list(eta=0,binding=FALSE))

  lo <- 1e-12
  hi <- (-1/min(h))*(1-1e-10)
  equation <- function(eta) mean(h/(1+eta*h))
  if (equation(lo)*equation(hi) >= 0) return(list(eta=0,binding=FALSE))

  list(eta=uniroot(equation,c(lo,hi),tol=1e-12)$root,binding=TRUE)
}

optimal_wage <- function(x_eval,x_distribution,rho,a_work,a_shirk,
                         mu_shirk,mu_work,sigma,psi) {
  r <- a_work/a_shirk
  g_distribution <- likelihood_ratio(x_distribution,mu_shirk,mu_work,sigma,psi)
  eta_result <- solve_eta(r,g_distribution)
  g_eval <- likelihood_ratio(x_eval,mu_shirk,mu_work,sigma,psi)
  inner <- 1+eta_result$eta*(r-g_eval)
  if (any(inner <= 0) || rho <= 0 || a_work <= 0) {
    wage <- rep(NaN,length(x_eval))
  } else {
    wage <- (log(a_work)+log(inner))/rho
  }
  list(wage=wage,eta=eta_result$eta,binding=eta_result$binding)
}

# Estimation -----------------------------------------------------------------
truncated_normal_nll <- function(theta,x,psi) {
  mu <- theta[1]
  sigma <- exp(theta[2])
  if (!is.finite(sigma) || sigma < 1e-8 || sigma > 100) return(1e100)
  z <- (x-mu)/sigma
  log_density <- dnorm(z,log=TRUE)-log(sigma)-
    pnorm((mu-psi)/sigma,log.p=TRUE)
  value <- -sum(log_density)
  if (is.finite(value)) value else 1e100
}

contract_objective <- function(q,x,wage,wage_scale,psi,mu_work,sigma) {
  p <- unpack_contract_parameters(q,psi,mu_work)
  fitted <- optimal_wage(x,x,p$rho,p$a_work,p$a_shirk,p$mu_shirk,
                         mu_work,sigma,psi)$wage
  if (any(!is.finite(fitted))) return(1e12)
  mean(((wage-fitted)/wage_scale)^2)
}

# Parameter transformations --------------------------------------------------
pack_contract_parameters <- function(values,psi,mu_work) {
  c(inverse_bounded(values[1],1e-6,1e-2),
    inverse_bounded(values[2],0.1,50),
    inverse_bounded(values[3],1.001,5),
    inverse_bounded(values[4],psi+1e-4,mu_work-1e-4))
}

unpack_contract_parameters <- function(q,psi,mu_work) {
  rho <- bounded_value(q[1],1e-6,1e-2)
  a_work <- bounded_value(q[2],0.1,50)
  r <- bounded_value(q[3],1.001,5)
  mu_shirk <- bounded_value(q[4],psi+1e-4,mu_work-1e-4)
  list(rho=rho,a_work=a_work,a_shirk=a_work/r,r=r,mu_shirk=mu_shirk)
}

bounded_value <- function(q,lo,hi) lo+(hi-lo)*plogis(q)

inverse_bounded <- function(value,lo,hi) {
  share <- (value-lo)/(hi-lo)
  qlogis(pmin(pmax(share,1e-8),1-1e-8))
}

# Cost decomposition ---------------------------------------------------------
moral_hazard_costs <- function(x,rho,a_work,a_shirk,mu_shirk,mu_work,
                               sigma,psi,firm_value) {
  r <- a_work/a_shirk
  g <- likelihood_ratio(x,mu_shirk,mu_work,sigma,psi)
  eta_result <- solve_eta(r,g)
  inner <- 1+eta_result$eta*(r-g)
  list(risk_premium=mean(log(inner))/rho,
       effort_compensation=log(r)/rho,
       output_loss_return=truncated_normal_mean(mu_work,sigma,psi)-
                          truncated_normal_mean(mu_shirk,sigma,psi),
       output_loss_money=firm_value*(truncated_normal_mean(mu_work,sigma,psi)-
                                     truncated_normal_mean(mu_shirk,sigma,psi)),
       eta=eta_result$eta,binding=eta_result$binding)
}

truncated_normal_mean <- function(mu,sigma,psi) {
  a <- (psi-mu)/sigma
  mu+sigma*dnorm(a)/pnorm(-a)
}

trapezoid <- function(x,y) sum(diff(x)*(head(y,-1)+tail(y,-1))/2)

main()
