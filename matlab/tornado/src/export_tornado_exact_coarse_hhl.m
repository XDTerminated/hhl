function report=export_tornado_exact_coarse_hhl(inputFile,outputDir)
%EXPORT_TORNADO_EXACT_COARSE_HHL Exact divergence-free/time transforms.
% Use only a small source grid: the null-space basis is dense.
loaded=load(inputFile,'results'); source=loaded.results;
c=source.config; assert(c.Nz*c.Nr<=352,'Use a small grid for this dense diagnostic.');
m=tornado_build(c); red=tornado_reduction(m); N=4; p=N/2;
y0=source.reference.final; [H,b]=tornado_operator(m,y0);
Astep=speye(m.ny)+c.dt*H;
K=red.Z'*(red.sy.*(Astep*(red.Z./red.sy)));
g=red.Z'*(red.sy.*(c.dt*(H*red.lift+b)/red.Uref));
a0=red.Z'*(red.sy.*((y0-red.lift)/red.Uref));
n=red.n; S=spdiags(ones(N,1),-1,N,N); X=kron(S,sparse(K));
exact.Ared=speye(n*N)-X;
exact.Atrans=speye(n*N)-kron(S^p,sparse(K^p));
exact.rhs=repmat(g,N,1); exact.rhs(1:n)=exact.rhs(1:n)+K*a0;
P=speye(n*N); term=P;
for j=1:p-1, term=term*X; P=P+term; end
exact.rhsTrans=P*exact.rhs;
exact.reference=exact.Ared\exact.rhs;
exact.referenceTrans=exact.Atrans\exact.rhsTrans;
exact.Z=red.Z; exact.sy=red.sy; exact.lift=red.lift; exact.Uref=red.Uref;
exact.config=c; exact.N=N; exact.p=p; exact.n=n; exact.stateTime=c.T;
exact.sourceFile=inputFile;
Y=red.lift+red.Uref*(red.Z*reshape(exact.referenceTrans,n,N))./red.sy;
seq=zeros(m.ny,N); y=y0;
for j=1:N, y=tornado_project(m,Astep*y+c.dt*b); seq(:,j)=y; end
exact.velocityRecoveryError=norm(Y-seq,'fro')/norm(seq,'fro');
assert(exact.velocityRecoveryError<1e-10);
exact.kappa2Red=cond(full(exact.Ared),2);
exact.kappa2Trans=cond(full(exact.Atrans),2);
names={'red','trans'}; matrices={exact.Ared,exact.Atrans};
vectors={exact.rhs,exact.rhsTrans}; refs={exact.reference,exact.referenceTrans};
for j=1:2
    A=matrices{j}; b=vectors{j}; x=refs{j}; d=size(A,1);
    E.H=[sparse(d,d),A;A',sparse(d,d)];
    E.rhs=[b;zeros(d,1)]; E.reference=[zeros(d,1);x];
    q=2^nextpow2(2*d); E.H=blkdiag(E.H,speye(q-2*d));
    E.rhs=[E.rhs;zeros(q-2*d,1)]; E.reference=[E.reference;zeros(q-2*d,1)];
    % One-norm bound safely scales the Hermitian spectrum into [-1,1].
    E.spectralScale=norm(E.H,1); E.Hscaled=E.H/E.spectralScale;
    E.rhsNorm=norm(E.rhs); E.referenceNorm=norm(E.reference);
    E.rhsNormalized=E.rhs/E.rhsNorm; E.referenceNormalized=E.reference/E.referenceNorm;
    E.scaledSolution=E.spectralScale*E.reference/E.rhsNorm;
    assert(norm(E.Hscaled*E.scaledSolution-E.rhsNormalized)<1e-10);
    exact.(names{j})=E;
end
exact.description='Exact reduction of a separate coarse-grid frozen discretization; not an approximation exported as the 88x64 solution.';
if ~isfolder(outputDir), mkdir(outputDir); end
save(fullfile(outputDir,'exact_coarse_hhl.mat'),'exact','-v7');
report.grid=[c.Nz c.Nr]; report.reducedOrder=n*N;
report.paddedHermitianOrder=size(exact.red.H,1);
report.velocityRecoveryError=exact.velocityRecoveryError;
report.kappa2Red=exact.kappa2Red; report.kappa2Trans=exact.kappa2Trans;
save(fullfile(outputDir,'summary.mat'),'report'); disp(report);
end
