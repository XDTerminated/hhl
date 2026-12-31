function report=check_tornado_graded_mesh()
%CHECK_TORNADO_GRADED_MESH Geometry, manufactured fields and matrix equivalence.
c=tornado_config; c.Nz=22; c.Nr=16; c.inletProfile='udf'; c.groundBC='no-slip';
u=tornado_build(c); explicit=c; explicit.zFaces=linspace(0,c.H,c.Nz+1);
uu=tornado_build(explicit);
assert(isequal(u.Dy,uu.Dy) && isequal(u.Cy,uu.Cy) && isequal(u.opW.lap,uu.opW.lap));
report.quadraticErrors=zeros(2,1);
for k=1:2
    cc=tornado_ground_mesh(c,10*2^(k-1),12*2^(k-1)); m=tornado_build(cc);
    [Z,R]=ndgrid(m.z,m.r);
    linear=Z.*R; L=m.opW.lap*linear(:);
    mask=true(cc.Nz,cc.Nr); mask(end,:)=false; mask(:,end)=false;
    assert(max(abs(L(mask(:))))<1e-10);
    quadratic=Z.^2.*R; Q=m.opW.lap*quadratic(:);
    mask=(Z>.5 & Z<2.5) | (Z>4 & Z<10); mask(:,end)=false;
    error=Q-2*R(:);
    report.quadraticErrors(k)=sqrt(sum(m.vol(mask(:)).*error(mask(:)).^2)/sum(m.vol(mask(:))));
end
assert(report.quadraticErrors(2)<.4*report.quadraticErrors(1));
cc=tornado_ground_mesh(c,10,12); cc.dt=.005; cc.T=.2; cc.snapshotEvery=10; cc.progressEvery=0;
m=tornado_build(cc); y=tornado_project(m,zeros(m.ny,1));
report.initialDivergence=norm(m.Dy*y+m.d,inf);
assert(report.initialDivergence<1e-10);
% Cell-integrated divergence is exactly the prescribed boundary flux.
f=tornado_fields(m,y);
report.fluxError=abs(2*pi*sum(m.r(m.outlet).*f.uz(end,m.outlet))*m.dr-m.inletFlow)/m.inletFlow;
assert(report.fluxError<1e-10);
[Z,R]=ndgrid(m.z,m.r); y(m.nq+1:end)=reshape(.3*R/cc.R.*sin(pi*Z/cc.H),[],1);
[H,b,s]=tornado_operator(m,y); [rhs,ss]=tornado_marching_rhs(m,y);
report.directRhsError=norm(H*y+b-rhs)/norm(rhs); assert(report.directRhsError<1e-12);
assert(abs(s.rate-ss.rate)<1e-12);
ref=tornado_run(m,1); cc.marchingPredictor='matrix-free'; mm=tornado_build(cc);
direct=tornado_run(mm,1); report.marchingError=tornado_error(m,ref.final,direct.final);
assert(report.marchingError<1e-11);
red=tornado_reduction(m); report.weightedAdjointError=red.adjointError;
opts=struct('svdTolerance',1e-8,'svdIterations',300,'svdSubspace',30,...
    'explicitOrderLimit',8000,'fullSolveOrderLimit',30000);
p=tornado_condition_window(m,red,ref.final,4,opts);
report.transformedRecoveryError=p.finalVelocityError;
report.originalResidual=p.transformedOriginalResidual;
assert(p.allEstimatesConverged);
disp(report); fprintf('Graded-mesh geometry, stencil, projection and equivalence checks passed.\n');
end
