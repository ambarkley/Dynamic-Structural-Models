# Bus engine replacement teaching illustration, not a Rust (1987) replication.
simulate_static_logit <- function(N,theta,x_grid) {
  set.seed(2026)
  x <- x_grid[sample.int(length(x_grid),N,replace=TRUE)]
  index <- theta[1]+theta[2]*x
  decision <- 1+as.integer(runif(N) < plogis(index))
  list(x=x,decision=decision)
}

static_logit_nll <- function(theta,x,decision) {
  index <- theta[1]+theta[2]*x
  softplus <- pmax(index,0)+log1p(exp(-abs(index)))
  -sum((decision==2)*index-softplus)
}

Nstatic <- 1000
x_static_grid <- seq(0,18,by=0.9)
theta_static_true <- c(2,-0.15)
static_data <- simulate_static_logit(Nstatic,theta_static_true,x_static_grid)
static_fit <- optim(c(0,0),static_logit_nll,x=static_data$x,
                    decision=static_data$decision,method="BFGS")
stopifnot(static_fit$convergence==0)
static_results <- cbind(true=theta_static_true,estimate=static_fit$par)
rownames(static_results) <- c("intercept","mileage")
cat("\nStatic random utility model\n")
print(static_results,digits=4)

file_arg <- grep("^--file=",commandArgs(),value=TRUE)
source_file <- if (sys.nframe() > 0) sys.frame(1)$ofile else NULL
script_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=","",file_arg))) else
  if (!is.null(source_file)) dirname(normalizePath(source_file)) else getwd()
data_file <- c(file.path(script_dir,"..","Data","BusEngineCCP_data.csv"),
               file.path(getwd(),"Data","BusEngineCCP_data.csv"),
               file.path(getwd(),"Brazil_2026","Data","BusEngineCCP_data.csv"))
data_file <- data_file[file.exists(data_file)][1]
if (is.na(data_file)) stop("Cannot find Data/BusEngineCCP_data.csv")
data <- read.csv(data_file)

x <- seq(0,18,by=0.9)
nx <- length(x)
beta <- 0.9
theta_true <- c(2,-0.15,1)

if (interactive()) {
  bus <- data[data$id==1,]
  plot(bus$period,bus$mileage,type="o",xlab="Period",ylab="Mileage",
       main="Mileage and replacement decisions for bus 1")
  replace <- bus$decision==1
  points(bus$period[replace],bus$mileage[replace],pch=19)
  legend("topright",c("Mileage","Replace"),lty=c(1,NA),pch=c(1,19),bty="n")
}

F1 <- matrix(0,nx,nx)                 # replace: reset mileage
F1[,1] <- 1
F2 <- outer(x,x,function(xt,xp) (xp>=xt)*exp(-(xp-xt))*(1-exp(-0.9)))
F2[,nx] <- 1-rowSums(F2[,-nx])        # continue: mileage rises
stopifnot(max(abs(rowSums(F1)-1)) < 1e-12)
stopifnot(max(abs(rowSums(F2)-1)) < 1e-12)

cat("\nTop-left block of replacement transition matrix F1\n")
print(F1[1:6,1:6],digits=4)
cat("Top-left block of continuation transition matrix F2\n")
print(F2[1:6,1:6],digits=4)

solve_model <- function(theta,x,F1,F2,beta) {
  gamma <- 0.5772156649
  V <- matrix(0,length(x),2)
  flow_continue <- cbind(theta[1]+theta[2]*x,
                         theta[1]+theta[2]*x+theta[3])
  for (iter in 1:1000) {
    v1 <- beta*F1%*%V
    v2 <- flow_continue+beta*F2%*%V
    m <- pmax(v1,v2)
    Vnew <- m+log(exp(v1-m)+exp(v2-m))+gamma
    if (max(abs(Vnew-V)) < 1e-8) return(list(v1=v1,v2=v2))
    V <- Vnew
  }
  stop("Value iteration did not converge")
}

fiml <- function(theta,data,x,F1,F2,beta) {
  values <- solve_model(theta,x,F1,F2,beta)
  index <- data$state+(data$type-1)*length(x)
  value_diff <- c(values$v2-values$v1)[index]
  softplus <- pmax(value_diff,0)+log1p(exp(-abs(value_diff)))
  -sum((data$decision==2)*value_diff-softplus)
}

fit <- optim(c(1,-0.1,0.5),fiml,data=data,x=x,F1=F1,F2=F2,beta=beta,
             method="BFGS")
stopifnot(fit$convergence==0)
results <- cbind(true=theta_true,FIML=fit$par)
rownames(results) <- c("intercept","mileage","type 2")
cat("\nDynamic model\n")
print(results,digits=4)
