function result=run_carleman_hhl(problemFile,hhlSolver)
% hhlSolver(Hscaled,rhsNormalized,metadata) returns a vector proportional to
% Hscaled\rhsNormalized, or struct('state',vector). No classical fallback.
assert(nargin==2 && isa(hhlSolver,'function_handle'),...
    'Supply an HHL solver handle. This entry point has no built-in solver or classical fallback.');
s=load(problemFile,'problem');p=s.problem;
metadata=rmfield(p,{'A','rhs','Hscaled','rhsNormalized','K','z0'});
out=hhlSolver(p.Hscaled,p.rhsNormalized,metadata);
if isstruct(out),assert(isfield(out,'state'));out=out.state;end
result=decode_carleman_hhl(p,out);
result.dt=p.dt;result.stateTime=p.stateTime;result.steps=p.steps;
result.n=p.n;
result.order=p.order;result.spatialApproximation=p.spatialApproximation;
% The callback is supplied externally; its implementation determines whether
% actual quantum circuits are executed. This wrapper makes no such claim.
end
