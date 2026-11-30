using ADTypes: AutoForwardDiff
using CSV, DataFrames, Dates, Distributions, HTTP
using LinearAlgebra, Optim, Plots, Printf, Statistics
import ForwardDiff

# Hansen-Singleton GMM teaching illustration, not a replication.
function read_series(file)
    df = CSV.read(file,DataFrame)
    select!(df,1:2)
    rename!(df,[:observation_date,:value])
    df.observation_date = Date.(df.observation_date)
    return df
end

function fred_series(id)
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=$(id)"
    return read_series(IOBuffer(HTTP.get(url).body))
end

quarter_start(d) = Date(year(d),3*((month(d)-1)÷3)+1,1)
function to_quarterly(df)
    df = dropmissing(copy(df),:value)
    df.observation_date = quarter_start.(df.observation_date)
    return combine(groupby(df,:observation_date),:value => last => :value)
end

function pricing_errors(theta,gC,R)
    sdf = theta[1].*gC.^(-theta[2])
    return sdf.*R .- 1
end

function stacked_moments(theta,gC,R,X)
    errors = pricing_errors(theta,gC,R)
    return hcat(X.*errors[:,1],X.*errors[:,2])
end

function gmm_objective(theta,W,gC,R,X)
    g = vec(mean(stacked_moments(theta,gC,R,X),dims=1))
    return dot(g,W*g)
end

function nw_cov(U,L)
    U = U .- mean(U,dims=1)
    n = size(U,1)
    S = U'*U/n
    for ell in 1:L
        G = U[(ell+1):end,:]'*U[1:(end-ell),:]/n
        S += (1-ell/(L+1))*(G+G')
    end
    return S
end

function numerical_jacobian(fun,theta)
    g0 = fun(theta)
    D = zeros(length(g0),length(theta))
    for j in eachindex(theta)
        h = 1e-6*max(1,abs(theta[j]))
        step = zeros(length(theta)); step[j] = h
        D[:,j] = (fun(theta+step)-fun(theta-step))/(2h)
    end
    return D
end

readLocal = true
dataPath = normpath(joinpath(@__DIR__,"..","Data"))
series = ["A794RX0Q048SBEA","DTB3","DGS10","CPIAUCSL"]
# Consumption per capita gives g; Treasury yields give returns; CPI gives inflation.

if readLocal
    cons = read_series(joinpath(dataPath,series[1]*".csv"))
    bill = read_series(joinpath(dataPath,series[2]*".csv"))
    bond = read_series(joinpath(dataPath,series[3]*".csv"))
    cpi = read_series(joinpath(dataPath,series[4]*".csv"))
else
    cons,bill,bond,cpi = fred_series.(series)
end

cons = to_quarterly(cons); rename!(cons,:value => :consumption)
bill = to_quarterly(bill); rename!(bill,:value => :billYield)
bond = to_quarterly(bond); rename!(bond,:value => :bondYield)
cpi = to_quarterly(cpi); rename!(cpi,:value => :cpi)

df = innerjoin(cons,bill,on=:observation_date)
df = innerjoin(df,bond,on=:observation_date)
df = innerjoin(df,cpi,on=:observation_date)
filter!(r -> Date(1962,1,1) <= r.observation_date <= Date(2019,12,31),df)
sort!(df,:observation_date)

gAll = df.consumption[2:end]./df.consumption[1:end-1]
inflation = df.cpi[2:end]./df.cpi[1:end-1]

disc = df.billYield[1:end-1]./100
RfAll = (1 ./(1 .- disc.*91/360))./inflation

y0 = df.bondYield[1:end-1]./400
y1 = df.bondYield[2:end]./400
RbAll = ((1 .+ y1).^(-39)./(1 .+ y0).^(-40))./inflation

n = length(gAll)-1
gC = gAll[2:end]
R = hcat(RfAll[2:end],RbAll[2:end])
X = hcat(ones(n),RfAll[1:end-1],RbAll[1:end-1],gAll[1:end-1])

p1 = plot(df.observation_date[2:end],gAll,label=false,title="Consumption growth")
hline!(p1,[1],label=false)
p2 = plot(df.observation_date[3:end],R[:,1],label="3-month bill",title="Real gross returns")
plot!(p2,df.observation_date[3:end],R[:,2],label="10-year bond")
hline!(p2,[1],label=false)
display(plot(p1,p2,layout=(1,2)))

theta0 = [0.99,5.0]
L = size(X,2)
W1 = Matrix{Float64}(I,2L,2L)
res1 = optimize(t -> gmm_objective(t,W1,gC,R,X),theta0,BFGS(),
    Optim.Options(g_abstol=1e-4);autodiff=AutoForwardDiff())
theta1 = Optim.minimizer(res1)

U = stacked_moments(theta1,gC,R,X)
S = nw_cov(U,4)
W2 = S\Matrix{Float64}(I,size(S)...)
res2 = optimize(t -> gmm_objective(t,W2,gC,R,X),theta1,BFGS();autodiff=AutoForwardDiff())
theta = Optim.minimizer(res2)

g = vec(mean(stacked_moments(theta,gC,R,X),dims=1))
D = numerical_jacobian(t -> vec(mean(stacked_moments(t,gC,R,X),dims=1)),theta)
V = (D'*W2*D)\Matrix{Float64}(I,2,2)/n
se = sqrt.(diag(V))
J = n*dot(g,W2*g)
dfJ = 2L-length(theta)
pValue = ccdf(Chisq(dfJ),J)

println("\nHansen-Singleton teaching illustration (quarterly)")
@printf("beta  = %.4f  (se %.4f)\n",theta[1],se[1])
@printf("gamma = %.4f  (se %.4f)\n",theta[2],se[2])
@printf("J     = %.2f  (df %d, p %.3f)\n",J,dfJ,pValue)
if !(Optim.converged(res1) && Optim.converged(res2))
    @warn "At least one GMM optimization did not converge."
end
if !(0 < theta[1] < 1 && theta[2] > 0)
    @warn "The unrestricted estimate is outside beta in (0,1), gamma > 0."
end
