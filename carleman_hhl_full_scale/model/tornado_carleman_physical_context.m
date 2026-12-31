function ctx=tornado_carleman_physical_context(m,y0)
%TORNADO_CARLEMAN_PHYSICAL_CONTEXT Matrix-free branch Jacobian/quadratic actions.
ctx.m=m; ctx.y0=y0; ctx.base=tornado_transport_samples(m,y0);
ctx.zero=tornado_transport_samples(m,zeros(m.ny,1));
kinds={'U','V','W'}; values={y0(1:m.nuDof),y0(m.nuDof+1:m.nq),y0(m.nq+1:end)};
for k=1:3
    kind=kinds{k}; o=m.(['op' kind]); a=ctx.base.(kind);
    mask.u=a.u>=0; mask.v=a.v>=0; ctx.branch.(kind)=mask;
    n=numel(a.u);
    Z=spdiags(double(mask.u),0,n,n)*o.zm+spdiags(double(~mask.u),0,n,n)*o.zp;
    R=spdiags(double(mask.v),0,n,n)*o.rm+spdiags(double(~mask.v),0,n,n)*o.rp;
    az=mask.u.*o.bzm+(~mask.u).*o.bzp;
    ar=mask.v.*o.brm+(~mask.v).*o.brp;
    ctx.(kind).Z=Z; ctx.(kind).R=R;
    ctx.(kind).baseDz=Z*values{k}+az;
    ctx.(kind).baseDr=R*values{k}+ar;
end
ctx.w0=y0(m.nq+1:end); ctx.wFace0=m.wToV*ctx.w0;
% At the centre the selected branch equals the original upwind predictor.
% Direct stencil actions avoid assembling a full H at every restart.
ctx.f0=tornado_marching_rhs(m,y0);
ctx.d=tornado_project(m,y0+m.c.dt*ctx.f0)-y0;
end
