# Hansen-Singleton GMM teaching illustration, not a replication.
file_arg <- grep("^--file=",commandArgs(),value=TRUE)
source_file <- if (sys.nframe() > 0) sys.frame(1)$ofile else NULL
script_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=","",file_arg))) else
  if (!is.null(source_file)) dirname(normalizePath(source_file)) else getwd()

read_series <- function(file) {
  T <- read.csv(file,na.strings=c(".","NA"))[,1:2]
  names(T) <- c("Time","Value")
  T$Time <- as.Date(T$Time)
  T
}

fred_series <- function(id) {
  read_series(paste0("https://fred.stlouisfed.org/graph/fredgraph.csv?id=",id))
}

to_quarterly <- function(T) {
  T <- T[!is.na(T$Value),]
  T <- T[order(T$Time),]
  year <- as.integer(format(T$Time,"%Y"))
  quarter <- (as.integer(format(T$Time,"%m"))-1)%/%3+1
  key <- 4*year+quarter
  keep <- !duplicated(key,fromLast=TRUE)
  data.frame(key=key[keep],
             Time=as.Date(sprintf("%d-%02d-01",year[keep],3*(quarter[keep]-1)+1)),
             Value=T$Value[keep])
}

pricing_errors <- function(theta,gC,R) {
  sdf <- theta[1]*gC^(-theta[2])
  R*sdf-1
}

stacked_moments <- function(theta,gC,R,X) {
  errors <- pricing_errors(theta,gC,R)
  cbind(X*errors[,1],X*errors[,2])
}

gmm_objective <- function(theta,W,gC,R,X) {
  g <- colMeans(stacked_moments(theta,gC,R,X))
  drop(t(g)%*%W%*%g)
}

nw_cov <- function(U,L) {
  U <- sweep(U,2,colMeans(U))
  n <- nrow(U)
  S <- crossprod(U)/n
  for (ell in 1:L) {
    G <- crossprod(U[(ell+1):n,,drop=FALSE],U[1:(n-ell),,drop=FALSE])/n
    S <- S+(1-ell/(L+1))*(G+t(G))
  }
  S
}

numerical_jacobian <- function(fun,theta) {
  g0 <- fun(theta)
  D <- matrix(0,length(g0),length(theta))
  for (j in seq_along(theta)) {
    h <- 1e-6*max(1,abs(theta[j]))
    step <- numeric(length(theta)); step[j] <- h
    D[,j] <- (fun(theta+step)-fun(theta-step))/(2*h)
  }
  D
}

readLocal <- TRUE
series <- c("A794RX0Q048SBEA","DTB3","DGS10","CPIAUCSL")
data_paths <- c(file.path(script_dir,"..","Data"),file.path(getwd(),"Data"),
                file.path(getwd(),"Brazil_2026","Data"))
dataPath <- data_paths[file.exists(file.path(data_paths,paste0(series[1],".csv")))][1]
if (readLocal && is.na(dataPath)) stop("Cannot find the Data folder")
# Consumption per capita gives g; Treasury yields give returns; CPI gives inflation.

if (readLocal) {
  C <- read_series(file.path(dataPath,paste0(series[1],".csv")))
  bill <- read_series(file.path(dataPath,paste0(series[2],".csv")))
  bond <- read_series(file.path(dataPath,paste0(series[3],".csv")))
  cpi <- read_series(file.path(dataPath,paste0(series[4],".csv")))
} else {
  C <- fred_series(series[1]); bill <- fred_series(series[2])
  bond <- fred_series(series[3]); cpi <- fred_series(series[4])
}

C <- to_quarterly(C); names(C)[3] <- "consumption"
bill <- to_quarterly(bill); names(bill)[3] <- "billYield"
bond <- to_quarterly(bond); names(bond)[3] <- "bondYield"
cpi <- to_quarterly(cpi); names(cpi)[3] <- "cpi"
Data <- Reduce(function(x,y) merge(x,y,by=c("key","Time")),list(C,bill,bond,cpi))
Data <- Data[Data$Time>=as.Date("1962-01-01") & Data$Time<=as.Date("2019-12-31"),]

gAll <- Data$consumption[-1]/Data$consumption[-nrow(Data)]
inflation <- Data$cpi[-1]/Data$cpi[-nrow(Data)]

disc <- Data$billYield[-nrow(Data)]/100
RfAll <- (1/(1-disc*91/360))/inflation

y0 <- Data$bondYield[-nrow(Data)]/400
y1 <- Data$bondYield[-1]/400
RbAll <- ((1+y1)^(-39)/(1+y0)^(-40))/inflation

n <- length(gAll)-1
gC <- gAll[-1]
R <- cbind(RfAll[-1],RbAll[-1])
X <- cbind(1,RfAll[-length(RfAll)],RbAll[-length(RbAll)],gAll[-length(gAll)])

if (interactive()) {
  oldpar <- par(mfrow=c(1,2)); on.exit(par(oldpar),add=TRUE)
  plot(Data$Time[-1],gAll,type="l",main="Consumption growth",xlab="",ylab="")
  abline(h=1,col="grey")
  matplot(Data$Time[-c(1,2)],R,type="l",lty=1,main="Real gross returns",xlab="",ylab="")
  abline(h=1,col="grey")
  legend("topright",c("3-month bill","10-year bond"),col=1:2,lty=1,bty="n")
}

theta0 <- c(0.99,5)
L <- ncol(X)
W1 <- diag(2*L)
fit1 <- optim(theta0,gmm_objective,W=W1,gC=gC,R=R,X=X,method="BFGS",
              control=list(maxit=1000,reltol=1e-7))
theta1 <- fit1$par

U <- stacked_moments(theta1,gC,R,X)
S <- nw_cov(U,4)
W2 <- solve(S)
fit2 <- optim(theta1,gmm_objective,W=W2,gC=gC,R=R,X=X,method="BFGS",
              control=list(maxit=1000,reltol=1e-10))
theta <- fit2$par

g <- colMeans(stacked_moments(theta,gC,R,X))
D <- numerical_jacobian(function(t) colMeans(stacked_moments(t,gC,R,X)),theta)
V <- solve(t(D)%*%W2%*%D)/n
se <- sqrt(diag(V))
J <- n*drop(t(g)%*%W2%*%g)
df <- 2*L-length(theta)
pValue <- pchisq(J,df,lower.tail=FALSE)

cat("\nHansen-Singleton teaching illustration (quarterly)\n")
cat(sprintf("beta  = %.4f  (se %.4f)\n",theta[1],se[1]))
cat(sprintf("gamma = %.4f  (se %.4f)\n",theta[2],se[2]))
cat(sprintf("J     = %.2f  (df %d, p %.3f)\n",J,df,pValue))
if (fit1$convergence!=0 || fit2$convergence!=0)
  warning("At least one GMM optimization did not report convergence.")
if (theta[1]<=0 || theta[1]>=1 || theta[2]<=0)
  warning("The unrestricted estimate is outside beta in (0,1), gamma > 0.")
