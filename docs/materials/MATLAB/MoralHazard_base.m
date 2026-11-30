%% Moral hazard and incentive pay: a static teaching illustration
% This is a simplified teaching model inspired by Margiotta and Miller
% (2000), not a replication of their dynamic empirical application.
%
% A risk-neutral principal cannot observe whether a risk-averse agent works
% or shirks. Performance is informative about effort, so the optimal wage
% depends on the likelihood ratio between the two performance distributions.

clear; clc; close all
rng(2026)

%% 1. Model and simulated teaching data
% Performance x follows a normal distribution truncated below at psi. Work
% raises the parent-normal mean, but effort itself is not observed.
%
% Agent utility under action j is -a_j*exp(-rho*w). Because utility is
% negative, aWork > aShirk means that working is more costly to the agent.

N = 2500;
trueParams.psi = -1.45;
trueParams.muWork = -0.05;
trueParams.muShirk = -0.26;
trueParams.sigma = 0.72;
trueParams.rho = 1.07e-4;
trueParams.aWork = 3.50;
trueParams.aShirk = 2.99;
wageNoiseSd = 500;
firmValue = 100000; % converts a return difference into the same units as pay

x = draw_truncated_normal(N,trueParams.muWork,trueParams.sigma,trueParams.psi);
[wageDeterministic,etaTrue,bindingTrue] = optimal_wage( ...
    x,x,trueParams.rho,trueParams.aWork,trueParams.aShirk, ...
    trueParams.muShirk,trueParams.muWork,trueParams.sigma,trueParams.psi);
wage = wageDeterministic + wageNoiseSd*randn(N,1);

assert(bindingTrue,'The simulated incentive constraint should bind.')
assert(all(isfinite(x)) && all(isfinite(wage)),'Simulation produced non-finite data.')

figure
scatter(x,wage,10,'filled','MarkerFaceAlpha',0.20); hold on
[xSort,order] = sort(x);
plot(xSort,wageDeterministic(order),'LineWidth',2)
xlabel('Performance x'); ylabel('Compensation w')
title('Simulated compensation and the optimal incentive contract')
legend('Observed compensation','Optimal wage without measurement error', ...
    'Location','best')

%% 2. First step: estimate the diligent-effort performance distribution
% The lower support point is estimated by the sample minimum. Conditional on
% that estimate, muWork and sigma maximize the truncated-normal likelihood.
% This is best described as first-step maximum likelihood, rather than as an
% exact replication of the paper's first-stage restrictions.

psiHat = min(x);
firstStart = [mean(x); log(std(x))];
firstOptions = optimoptions('fminunc','Algorithm','quasi-newton', ...
    'Display','off','MaxIterations',2000,'MaxFunctionEvaluations',10000);
[firstHat,firstNll,firstExit] = fminunc( ...
    @(theta) truncated_normal_nll(theta,x,psiHat),firstStart,firstOptions);
assert(firstExit > 0,'First-step truncated-normal estimation did not converge.')

muWorkHat = firstHat(1);
sigmaHat = exp(firstHat(2));

xGrid = linspace(psiHat,max(x),250)';
integrationGrid = linspace(psiHat,muWorkHat+8*sigmaHat,4000)';
fittedMass = trapz(integrationGrid,truncated_normal_pdf( ...
    integrationGrid,muWorkHat,sigmaHat,psiHat));
assert(abs(fittedMass-1) < 1e-3,'Fitted truncated-normal density does not integrate to one.')

figure
histogram(x,35,'Normalization','pdf'); hold on
plot(xGrid,truncated_normal_pdf(xGrid,muWorkHat,sigmaHat,psiHat), ...
    'LineWidth',2)
xlabel('Performance x'); ylabel('Density')
title('First step: diligent-effort performance distribution')
legend('Simulated observations','Fitted truncated normal','Location','best')

%% 3. The likelihood ratio is the sufficient performance signal
% Define
%
%   g(x) = f(x | shirk) / f(x | work).
%
% A high value of g(x) means that the observed performance is relatively
% more consistent with shirking. In this model, low performance is therefore
% penalized because it is evidence about the hidden action.

gTrueGrid = likelihood_ratio(xGrid,trueParams.muShirk, ...
    trueParams.muWork,trueParams.sigma,trueParams.psi);
gDirectGrid = truncated_normal_pdf(xGrid,trueParams.muShirk, ...
    trueParams.sigma,trueParams.psi)./truncated_normal_pdf( ...
    xGrid,trueParams.muWork,trueParams.sigma,trueParams.psi);
assert(max(abs(gTrueGrid-gDirectGrid)) < 1e-10, ...
    'Closed-form likelihood ratio does not match the direct density ratio.')

figure
plot(xGrid,gTrueGrid,'LineWidth',2)
yline(1,'--')
xlabel('Performance x'); ylabel('g(x)')
title('Likelihood ratio: evidence of shirking relative to working')

%% 4. Incentive compatibility and the optimal wage schedule
% Let r = aWork/aShirk. The multiplier eta solves
%
%   E_work[(r-g(x))/(1+eta*(r-g(x)))] = 0.
%
% Given eta, the optimal wage is
%
%   w*(x) = [log(aWork) + log(1+eta*(r-g(x)))]/rho.

rTrue = trueParams.aWork/trueParams.aShirk;
gTrueSample = likelihood_ratio(x,trueParams.muShirk, ...
    trueParams.muWork,trueParams.sigma,trueParams.psi);
icMoment = mean((rTrue-gTrueSample)./(1+etaTrue*(rTrue-gTrueSample)));
fprintf('True eta = %.4f; sample IC moment = %.3e\n',etaTrue,icMoment)

%% 5. Second step: estimate preferences and the shirking distribution
% Estimate rho, aWork, r=aWork/aShirk, and muShirk by nonlinear least
% squares. The helper uses transparent parameter transformations to enforce
% rho>0, aWork>0, r>1, and psi<muShirk<muWork. A small multistart search is
% provided numerical machinery rather than a student coding objective.

secondOptions = optimoptions('fminunc','Algorithm','quasi-newton', ...
    'Display','off','MaxIterations',2500,'MaxFunctionEvaluations',30000, ...
    'OptimalityTolerance',1e-8,'StepTolerance',1e-10);

startValues = [ ...
    1.0e-4, 3.0, 1.20, muWorkHat-0.20; ...
    2.0e-4, 5.0, 1.10, muWorkHat-0.35; ...
    5.0e-5, 2.0, 1.50, 0.5*(psiHat+muWorkHat)];

bestObjective = Inf;
bestQ = [];
bestExit = NaN;
wageScale = std(wage);
for s = 1:size(startValues,1)
    q0 = pack_contract_parameters(startValues(s,:),psiHat,muWorkHat);
    [qCandidate,objCandidate,exitCandidate] = fminunc( ...
        @(q) contract_objective(q,x,wage,wageScale, ...
        psiHat,muWorkHat,sigmaHat),q0,secondOptions);
    if isfinite(objCandidate) && objCandidate < bestObjective
        bestObjective = objCandidate;
        bestQ = qCandidate;
        bestExit = exitCandidate;
    end
end
assert(~isempty(bestQ) && bestExit > 0,'Contract estimation did not converge.')

[rhoHat,aWorkHat,aShirkHat,rHat,muShirkHat] = ...
    unpack_contract_parameters(bestQ,psiHat,muWorkHat);
[wageHat,etaHat,bindingHat] = optimal_wage(x,x,rhoHat,aWorkHat,aShirkHat, ...
    muShirkHat,muWorkHat,sigmaHat,psiHat);
assert(bindingHat,'The fitted incentive constraint is unexpectedly slack.')
gHatSample = likelihood_ratio(x,muShirkHat,muWorkHat,sigmaHat,psiHat);
icMomentHat = mean((rHat-gHatSample)./(1+etaHat*(rHat-gHatSample)));
assert(abs(icMomentHat) < 1e-8,'Fitted eta does not satisfy incentive compatibility.')
assert(all(isfinite(wageHat)),'Fitted wage schedule contains non-finite values.')

parameterNames = {'psi';'muWork';'sigma';'muShirk';'rho';'aWork';'aShirk';'r';'eta'};
trueValues = [trueParams.psi;trueParams.muWork;trueParams.sigma; ...
    trueParams.muShirk;trueParams.rho;trueParams.aWork;trueParams.aShirk; ...
    trueParams.aWork/trueParams.aShirk;etaTrue];
estimatedValues = [psiHat;muWorkHat;sigmaHat;muShirkHat;rhoHat; ...
    aWorkHat;aShirkHat;rHat;etaHat];
disp(table(trueValues,estimatedValues,'RowNames',parameterNames))

figure
scatter(x,wage,10,'filled','MarkerFaceAlpha',0.15); hold on
[wageGridHat,~,~] = optimal_wage(xGrid,x,rhoHat,aWorkHat,aShirkHat, ...
    muShirkHat,muWorkHat,sigmaHat,psiHat);
plot(xGrid,wageGridHat,'LineWidth',2)
xlabel('Performance x'); ylabel('Compensation w')
title('Observed compensation and fitted optimal contract')
legend('Observed compensation','Fitted wage schedule','Location','best')

%% 6. Three measures of the importance of moral hazard
% Delta1 is the risk premium created by hidden effort. Delta2 compensates the
% agent for the extra disutility of working. Delta3 is the expected output
% loss if the agent shirks. The raw Delta3 is in return units, so the table
% also multiplies it by firmValue before comparing it with compensation.

costBase = moral_hazard_costs(x,rhoHat,aWorkHat,aShirkHat,muShirkHat, ...
    muWorkHat,sigmaHat,psiHat,firmValue);

costNames = {'Risk premium, Delta1';'Effort compensation, Delta2'; ...
    'Output loss, return units';'Output loss, compensation units'};
costValues = [costBase.riskPremium;costBase.effortCompensation; ...
    costBase.outputLossReturn;costBase.outputLossMoney];
disp(table(costValues,'RowNames',costNames))

%% 7. Counterfactuals
% Counterfactual 1 raises the agent's monetary effort cost by 50% by changing
% r=aWork/aShirk. Counterfactual 2 moves the shirking distribution halfway
% toward the working distribution, making performance less informative about
% effort. Both experiments have a direct economic interpretation.
%
% Simply doubling rho while holding aWork and aShirk fixed, as in the source
% notebook, is not used as a core counterfactual: it also changes the effort
% cost measured in dollars, log(r)/rho, rather than isolating risk aversion.

rCostlyEffort = rHat^1.5;
aWorkCostlyEffort = aShirkHat*rCostlyEffort;
costCostlyEffort = moral_hazard_costs(x,rhoHat,aWorkCostlyEffort,aShirkHat, ...
    muShirkHat,muWorkHat,sigmaHat,psiHat,firmValue);
muShirkLessInformative = 0.5*(muShirkHat+muWorkHat);
costLessInformative = moral_hazard_costs(x,rhoHat,aWorkHat,aShirkHat, ...
    muShirkLessInformative,muWorkHat,sigmaHat,psiHat,firmValue);
assert(costCostlyEffort.effortCompensation > costBase.effortCompensation)
assert(costLessInformative.riskPremium > costBase.riskPremium)
assert(costLessInformative.outputLossMoney < costBase.outputLossMoney)

scenarioNames = {'Baseline';'Costlier effort';'Less informative performance'};
riskPremium = [costBase.riskPremium;costCostlyEffort.riskPremium; ...
    costLessInformative.riskPremium];
effortCompensation = [costBase.effortCompensation; ...
    costCostlyEffort.effortCompensation;costLessInformative.effortCompensation];
outputLossMoney = [costBase.outputLossMoney;costCostlyEffort.outputLossMoney; ...
    costLessInformative.outputLossMoney];
eta = [costBase.eta;costCostlyEffort.eta;costLessInformative.eta];
disp(table(riskPremium,effortCompensation,outputLossMoney,eta, ...
    'RowNames',scenarioNames))

[wageCostlyEffort,~,~] = optimal_wage(xGrid,x,rhoHat, ...
    aWorkCostlyEffort,aShirkHat, ...
    muShirkHat,muWorkHat,sigmaHat,psiHat);
[wageLessInformative,~,~] = optimal_wage(xGrid,x,rhoHat,aWorkHat,aShirkHat, ...
    muShirkLessInformative,muWorkHat,sigmaHat,psiHat);

figure
plot(xGrid,wageGridHat,'LineWidth',2); hold on
plot(xGrid,wageCostlyEffort,'--','LineWidth',2)
plot(xGrid,wageLessInformative,':','LineWidth',2)
xlabel('Performance x'); ylabel('Optimal compensation')
title('How effort costs and informativeness change incentive pay')
legend('Baseline','Costlier effort','Less informative performance', ...
    'Location','best')

%% Local functions
function x = draw_truncated_normal(N,mu,sigma,psi)
lowerProbability = normal_cdf((psi-mu)/sigma);
u = lowerProbability+(1-lowerProbability)*rand(N,1);
z = -sqrt(2)*erfcinv(2*u);
x = mu+sigma*z;
end

function value = truncated_normal_nll(theta,x,psi)
mu = theta(1);
sigma = exp(theta(2));
if ~isfinite(sigma) || sigma < 1e-8 || sigma > 100
    value = realmax('double')/1e100;
    return
end
z = (x-mu)/sigma;
logNormalizer = log_normal_cdf((mu-psi)/sigma);
logDensity = -0.5*z.^2-0.5*log(2*pi)-log(sigma)-logNormalizer;
value = -sum(logDensity);
if ~isfinite(value)
    value = realmax('double')/1e100;
end
end

function density = truncated_normal_pdf(x,mu,sigma,psi)
z = (x-mu)/sigma;
normalizer = normal_cdf((mu-psi)/sigma);
density = exp(-0.5*z.^2)./(sqrt(2*pi)*sigma*normalizer);
density(x < psi) = 0;
end

function g = likelihood_ratio(x,muShirk,muWork,sigma,psi)
logG = log_normal_cdf((muWork-psi)/sigma) ...
    -log_normal_cdf((muShirk-psi)/sigma) ...
    +(muWork^2-muShirk^2)/(2*sigma^2) ...
    +(muShirk-muWork)*x/sigma^2;
g = exp(min(max(logG,-50),50));
end

function [eta,binding] = solve_eta(r,g)
h = r-g;
if min(h) >= 0
    eta = 0;
    binding = false;
    return
end
lo = 1e-12;
hi = (-1/min(h))*(1-1e-10);
equation = @(candidate) mean(h./(1+candidate*h));
if equation(lo)*equation(hi) >= 0
    eta = 0;
    binding = false;
else
    eta = fzero(equation,[lo,hi]);
    binding = true;
end
end

function [wage,eta,binding] = optimal_wage(xEval,xDistribution,rho, ...
    aWork,aShirk,muShirk,muWork,sigma,psi)
r = aWork/aShirk;
gDistribution = likelihood_ratio(xDistribution,muShirk,muWork,sigma,psi);
[eta,binding] = solve_eta(r,gDistribution);
gEval = likelihood_ratio(xEval,muShirk,muWork,sigma,psi);
inner = 1+eta*(r-gEval);
if any(inner <= 0) || rho <= 0 || aWork <= 0
    wage = NaN(size(xEval));
    return
end
wage = (log(aWork)+log(inner))/rho;
end

function objective = contract_objective(q,x,wage,wageScale,psi,muWork,sigma)
[rho,aWork,aShirk,~,muShirk] = unpack_contract_parameters(q,psi,muWork);
[fittedWage,~,~] = optimal_wage(x,x,rho,aWork,aShirk, ...
    muShirk,muWork,sigma,psi);
if any(~isfinite(fittedWage))
    objective = 1e12;
else
    residual = (wage-fittedWage)/wageScale;
    objective = mean(residual.^2);
end
end

function q = pack_contract_parameters(values,psi,muWork)
rho = values(1);
aWork = values(2);
r = values(3);
muShirk = values(4);
q = [inverse_bounded(rho,1e-6,1e-2); ...
     inverse_bounded(aWork,0.1,50); ...
     inverse_bounded(r,1.001,5); ...
     inverse_bounded(muShirk,psi+1e-4,muWork-1e-4)];
end

function [rho,aWork,aShirk,r,muShirk] = ...
    unpack_contract_parameters(q,psi,muWork)
rho = bounded_value(q(1),1e-6,1e-2);
aWork = bounded_value(q(2),0.1,50);
r = bounded_value(q(3),1.001,5);
muShirk = bounded_value(q(4),psi+1e-4,muWork-1e-4);
aShirk = aWork/r;
end

function value = bounded_value(q,lo,hi)
share = 0.5*(1+tanh(q/2));
value = lo+(hi-lo)*share;
end

function q = inverse_bounded(value,lo,hi)
share = (value-lo)/(hi-lo);
share = min(max(share,1e-8),1-1e-8);
q = log(share/(1-share));
end

function costs = moral_hazard_costs(x,rho,aWork,aShirk,muShirk, ...
    muWork,sigma,psi,firmValue)
r = aWork/aShirk;
g = likelihood_ratio(x,muShirk,muWork,sigma,psi);
[eta,binding] = solve_eta(r,g);
inner = 1+eta*(r-g);
costs.riskPremium = mean(log(inner))/rho;
costs.effortCompensation = log(r)/rho;
costs.outputLossReturn = truncated_normal_mean(muWork,sigma,psi) ...
    -truncated_normal_mean(muShirk,sigma,psi);
costs.outputLossMoney = firmValue*costs.outputLossReturn;
costs.eta = eta;
costs.binding = binding;
end

function value = truncated_normal_mean(mu,sigma,psi)
a = (psi-mu)/sigma;
inverseMills = exp(-0.5*a^2)/(sqrt(2*pi)*normal_cdf(-a));
value = mu+sigma*inverseMills;
end

function probability = normal_cdf(z)
probability = 0.5*erfc(-z/sqrt(2));
end

function value = log_normal_cdf(z)
value = log(max(normal_cdf(z),realmin('double')));
end
