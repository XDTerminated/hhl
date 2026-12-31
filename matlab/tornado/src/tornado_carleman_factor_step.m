function [aNew,Snew,weightsNew]=tornado_carleman_factor_step(ctx,a,S,weights,order)
%TORNADO_CARLEMAN_FACTOR_STEP Exact degree-2 discrete lift in factored moments.
% M=S*diag(weights)*S'. No rank truncation or spatial mode selection is used.
m=ctx.m; dt=m.c.dt;
u=tornado_homogeneous_projection(m,a+dt*tornado_carleman_physical_action(ctx,a,'linear'));
q=zeros(size(a));
if order==2 && ~isempty(S)
    raw=tornado_carleman_physical_action(ctx,S,'quadratic')*weights;
    q=dt*tornado_homogeneous_projection(m,raw);
end
aNew=ctx.d+u+q; Snew=[]; weightsNew=[];
if order==1, return; end
if isempty(S), BS=S;
else
    BS=tornado_homogeneous_projection(m,S+dt*tornado_carleman_physical_action(ctx,S,'linear'));
end
% d*d' + d*(u+q)' + (u+q)*d' has a fixed rank-two signed factorization.
[E,L]=eig([1 1;1 0]);
Snew=[BS,[ctx.d,u+q]*E];
weightsNew=[weights;diag(L)];
end
