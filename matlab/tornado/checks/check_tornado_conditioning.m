function report = check_tornado_conditioning()
%CHECK_TORNADO_CONDITIONING Independent explicit-SVD/operator checks.
c=tornado_config; c.Nz=11; c.Nr=8; m=tornado_build(c); red=tornado_reduction(m);
y0=red.lift; [z,r]=ndgrid(m.z,m.r);
y0(m.nq+1:end)=reshape(0.3*(r/c.R).*exp(-z/c.H),[],1);
opts.svdTolerance=1e-9; opts.svdIterations=300; opts.svdSubspace=30;
opts.explicitOrderLimit=8000; opts.fullSolveOrderLimit=30000;
N=2; check=tornado_condition_window(m,red,y0,N,opts);
[H,~]=tornado_operator(m,y0); A=speye(m.ny)+c.dt*H;
B0=[speye(m.ny),-m.Cy;m.Dy,sparse(m.np,m.np)];
B1=[-A,sparse(m.ny,m.np);sparse(m.np,m.ny+m.np)];
S=spdiags(ones(N,1),-1,N,N); M=kron(speye(N),B0)+kron(S,B1);
Sy=spdiags(red.sy,0,m.ny,m.ny); iSy=spdiags(1./red.sy,0,m.ny,m.ny);
Ae=Sy*A*iSy;
Be0=[speye(m.ny),-red.C;red.D,sparse(m.np,m.np)];
Be1=[-Ae,sparse(m.ny,m.np);sparse(m.np,m.ny+m.np)];
Me=kron(speye(N),Be0)+kron(S,Be1);
K=red.Z'*(Ae*red.Z); Mr=speye(red.n*N)-kron(S,sparse(K));
report.nativeFullExact=cond(full(M),2);
report.energyFullExact=cond(full(Me),2);
report.reducedExact=cond(full(Mr),2);
report.nativeFullEstimate=check.nativeFull.value;
report.energyFullEstimate=check.energyFull.value;
report.reducedEstimate=check.reduced.value;
relative=abs([report.nativeFullExact,report.energyFullExact,report.reducedExact]-...
    [report.nativeFullEstimate,report.energyFullEstimate,report.reducedEstimate])./...
    [report.nativeFullExact,report.energyFullExact,report.reducedExact];
report.conditionEstimateRelativeErrors=relative;
assert(all(relative<1e-6) && check.allEstimatesConverged);
F.A=A; F.C=m.Cy; F.D=m.Dy;
F.solve=@(x) m.pressureSolve\(m.mass*x);
F.solveTranspose=@(x) m.mass*(m.pressureSolve\x);
stream=RandStream('mt19937ar','Seed',12); x=randn(stream,size(M,1),2);
report.fullActionError=norm(tornado_full_action(x,'notransp',F,N,false)-M*x,'fro')/norm(M*x,'fro');
report.fullTransposeError=norm(tornado_full_action(x,'transp',F,N,false)-M'*x,'fro')/norm(M'*x,'fro');
report.fullInverseError=norm(M*tornado_full_action(x,'notransp',F,N,true)-x,'fro')/norm(x,'fro');
report.fullInverseTransposeError=norm(M'*tornado_full_action(x,'transp',F,N,true)-x,'fro')/norm(x,'fro');
assert(max([report.fullActionError,report.fullTransposeError,report.fullInverseError,report.fullInverseTransposeError])<1e-10);
% A deliberately non-normal, amplifying block: do not assume ||K^p||<=1.
Kt=[1 .2;0 .95]; Nt=10; p=5; St=spdiags(ones(Nt,1),-1,Nt,Nt);
Mt=speye(2*Nt)-kron(St^p,sparse(Kt^p)); s=norm(Kt^p,2);
report.amplifyingBlockNorm=s;
report.transformedFormula=((sqrt(4+s^2)+s)/2)^2;
report.transformedExact=cond(full(Mt),2);
assert(abs(report.transformedFormula/report.transformedExact-1)<1e-12);
v=randn(stream,2*Nt,2);
assert(norm(tornado_time_action(v,'notransp',Kt^p,Nt,p,false)-Mt*v,'fro')<1e-12);
assert(norm(tornado_time_action(v,'transp',Kt^p,Nt,p,false)-Mt'*v,'fro')<1e-12);
assert(norm(Mt*tornado_time_action(v,'notransp',Kt^p,Nt,p,true)-v,'fro')<1e-12);
assert(norm(Mt'*tornado_time_action(v,'transp',Kt^p,Nt,p,true)-v,'fro')<1e-12);
report.velocityRecoveryError=check.finalVelocityError;
report.originalResidual=check.transformedOriginalResidual;
report.pressureRecoveryError=check.pressureRecoveryError;
disp(report);
fprintf('Conditioning/reconstruction checks passed, including independent full SVDs.\n');
end
