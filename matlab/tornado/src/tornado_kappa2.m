function c = tornado_kappa2(action,inverseAction,n,opts)
%TORNADO_KAPPA2 Estimate ||A||2 ||A^-1||2, with singular residuals/flags.
% Unlike condest, this is a TWO-norm singular-value estimate. Both iterations
% must converge. Inverse operations use direct pressure solves, not iterative
% approximate solves. No A'*A is formed.
stream=RandStream('mt19937ar','Seed',143);
right=randn(stream,n,1);
args={'Tolerance',opts.svdTolerance,'MaxIterations',opts.svdIterations,...
    'SubspaceDimension',opts.svdSubspace,...
    'RightStartVector',right/norm(right),'FailureTreatment','keep'};
[u,s,v,f1]=svds(action,[n n],1,'largest',args{:});
[ui,si,vi,f2]=svds(inverseAction,[n n],1,'largest',args{:});
c.sigmaMax=s(1); c.sigmaMin=1/si(1); c.value=s(1)*si(1);
c.flagMax=f1; c.flagInverse=f2;
c.residualMax=max(norm(action(v,'notransp')-s(1)*u),norm(action(u,'transp')-s(1)*v))/s(1);
c.residualInverse=max(norm(inverseAction(vi,'notransp')-si(1)*ui),norm(inverseAction(ui,'transp')-si(1)*vi))/si(1);
c.converged=f1==0 && f2==0 && all(isfinite([c.value,c.residualMax,c.residualInverse]));
if ~c.converged
    warning('tornado:SingularEstimate','A condition estimate did not converge; inspect flags and residuals.');
end
end
