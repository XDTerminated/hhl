function build_full_grid_data
% Regenerate the numerical full-grid polynomial descriptors in licensed MATLAB.
folder=fileparts(mfilename('fullpath'));addpath(fullfile(folder,'model'));
s=load(fullfile(folder,'data','case_data.mat'),'caseData');C=s.caseData;
m=tornado_build(C.config);m.incrementSamples=tornado_increment_sampling(m);
ctx=tornado_carleman_physical_context(m,C.initialVelocity);
J=cell(3,1);kinds={'U','V','W'};offsets=[0 m.nuDof m.nq];
for k=1:3
    kind=kinds{k};o=m.(['op' kind]);sm=m.incrementSamples.(kind);n=size(o.lap,1);
    ids=offsets(k)+(1:n);E=sparse(1:n,ids,ones(1,n),n,m.ny);
    Z=ctx.(kind).Z*E;R=ctx.(kind).R*E;
    J{k}=-spdiags(ctx.base.(kind).u,0,n,n)*Z-spdiags(ctx.(kind).baseDz,0,n,n)*sm.u...
        -spdiags(ctx.base.(kind).v,0,n,n)*R-spdiags(ctx.(kind).baseDr,0,n,n)*sm.v+m.c.nu*o.lap*E;
    if k==2
        W=[sparse(n,m.nq),m.wToV];
        J{k}=J{k}+spdiags(2*ctx.wFace0./m.rV,0,n,n)*W;
    elseif k==3
        J{k}=J{k}-spdiags(ctx.w0./o.rad,0,n,n)*sm.v-spdiags(ctx.base.W.v./o.rad,0,n,n)*E;
    end
    ops.quadratic.(kind)=struct('Su',sm.u,'Sv',sm.v,'Z',Z,'R',R,'indices',ids(:));
end
ops.J=vertcat(J{:});ops.d=ctx.d/10;ops.L=m.L;ops.Cy=m.Cy;ops.Dy=m.Dy;ops.mass=m.mass;
ops.ny=m.ny;ops.dt=m.c.dt;ops.velocityScale=10;ops.center=C.initialVelocity;ops.stateTime=400;
ops.wFaceGlobal=[sparse(m.nq-m.nuDof,m.nq),m.wToV];ops.rV=m.rV;ops.rW=m.opW.rad;
ops.vIndices=(m.nuDof+1:m.nq)';ops.wIndices=(m.nq+1:m.ny)';ops.config=m.c;
ops.liftDimensionOrder2=1+m.ny+m.ny^2;ops.spatialApproximation=false;
ops.description='Full-grid local discrete polynomial; fixed upwind branch with dynamic quadratic products.';
save(fullfile(folder,'data','full_grid_polynomial.mat'),'ops','-v7');
end
