function handoff=export_tornado_hhl(inputFile,opts)
%EXPORT_TORNADO_HHL Full sparse system and explicitly labelled tiny surrogate.
% No dense full-grid null-space basis, full-grid SVD or quantum solve.
if nargin<2, opts=struct; end
if ~isfield(opts,'stateTime'), opts.stateTime=200; end
if ~isfield(opts,'N'), opts.N=10; end
if ~isfield(opts,'smallN'), opts.smallN=4; end
if ~isfield(opts,'fullOnly'), opts.fullOnly=false; end
if ~isfield(opts,'outputDir'), opts.outputDir=fullfile(fileparts(inputFile),'hhl_handoff'); end
assert(opts.N>=1 && opts.N==fix(opts.N));
assert(opts.fullOnly || (opts.smallN>=2 && mod(opts.smallN,2)==0));
loaded=load(inputFile,'results'); source=loaded.results; c=source.config;
m=tornado_build(c); c=m.c;
times=source.reference.snapshotSteps*c.dt;
[delta,index]=min(abs(times-opts.stateTime));
assert(delta<1e-8,'The requested starting time is not a saved snapshot.');
y0=source.reference.snapshots(:,index);
[H,b]=tornado_operator(m,y0); Astep=speye(m.ny)+c.dt*H;
N=opts.N; block=m.ny+m.np;
B0=[speye(m.ny),-m.Cy;m.Dy,sparse(m.np,m.np)];
B1=[-Astep,sparse(m.ny,m.np);sparse(m.np,m.ny+m.np)];
S=spdiags(ones(N,1),-1,N,N);
native=kron(speye(N),B0)+kron(S,B1);
rhs=repmat([c.dt*b;-m.d],N,1); rhs(1:m.ny)=rhs(1:m.ny)+Astep*y0;
states=zeros(m.ny,N); impulses=zeros(m.np,N); y=y0;
for j=1:N
    [y,impulses(:,j)]=tornado_project(m,Astep*y+c.dt*b); states(:,j)=y;
end
physicalReference=reshape([states;impulses],[],1);
% Same energy coordinates as tornado_reduction, without its dense null basis.
face=zeros(m.nq,1);
for j=1:c.Nr
    face(m.U(2:c.Nz,j))=m.r(j)*m.zDual(2:c.Nz)*m.dr;
    if m.outlet(j), face(m.U(end,j))=0.5*m.r(j)*m.dzCell(end)*m.dr; end
end
for j=2:c.Nr
    face(m.V(:,j))=m.rf(j)*m.dzCell*m.dr;
end
assert(all(face>0));
Lref=c.R; Uref=abs(c.urIn);
sy=sqrt([face;m.vol]/Lref^3); sp=sqrt(m.vol/Lref^3);
rowScale=repmat([sy/Uref;sp*Lref/Uref],N,1);
columnScale=repmat([Uref./sy;Uref*Lref./sp],N,1);
fullSystem.A=spdiags(rowScale,0,N*block,N*block)*native*...
    spdiags(columnScale,0,N*block,N*block);
fullSystem.rhs=rowScale.*rhs;
fullSystem.reference=physicalReference./columnScale;
fullSystem.rowScale=rowScale; fullSystem.columnScale=columnScale;
fullSystem.initialVelocity=y0; fullSystem.states=states;
fullSystem.pressureImpulses=impulses;
fullSystem.config=c; fullSystem.stateTime=opts.stateTime; fullSystem.N=N;
fullSystem.sourceFile=inputFile; fullSystem.ny=m.ny; fullSystem.np=m.np;
fullSystem.Lref=Lref; fullSystem.Uref=Uref;
fullSystem.relativeResidual=norm(fullSystem.A*fullSystem.reference-fullSystem.rhs)/norm(fullSystem.rhs);
assert(fullSystem.relativeResidual<1e-10);
fullSystem.description='Exact full frozen saddle system in weighted nondimensional coordinates; no spatial reduction.';

if opts.fullOnly
    if ~isfolder(opts.outputDir), mkdir(opts.outputDir); end
    save(fullfile(opts.outputDir,'full_frozen_system.mat'),'fullSystem','-v7');
    handoff.fullOrder=size(fullSystem.A,1);
    handoff.fullNonzeros=nnz(fullSystem.A);
    handoff.fullResidual=fullSystem.relativeResidual;
    handoff.outputDir=opts.outputDir;
    return
end

% A tiny Galerkin model derived from this same frozen operator. This is a
% two-mode spatial approximation, NOT an exact reduction of the full flow.
lift=tornado_project(m,zeros(m.ny,1));
seed=zeros(m.ny,1); o=m.opU;
seed(o.rows)=sin(pi*m.zf(o.iz)/c.H).*(1-(m.r(o.jr)'/c.R).^2);
homogeneous=tornado_project(m,seed)-lift;
[z,r]=ndgrid(m.z,m.r);
swirl=zeros(m.ny,1);
swirl(m.nq+1:end)=reshape((r/c.R).*(1-r/c.R).*sin(pi*z/c.H),[],1);
% Include the actual initial deviation first, then an independent mode.
% This preserves the initial state in the tiny subspace when nonzero;
% subsequent spatial truncation is still an approximation.
first=sy.*(y0-lift); candidates=[first,sy.*homogeneous,sy.*swirl];
Z=zeros(m.ny,0);
for j=1:3
    v=candidates(:,j); originalNorm=norm(v); v=v-Z*(Z'*v);
    if norm(v)>max(1e-12,1e-10*originalNorm), Z(:,end+1)=v/norm(v); end
    if size(Z,2)==2, break; end
end
assert(size(Z,2)==2,'Could not construct independent trial modes.');
tiny.basis=Z; tiny.sy=sy; tiny.lift=lift; tiny.Uref=Uref;
tiny.nullResidual=norm(m.Dy*(Z./sy),'fro')/max(norm(m.Dy,'fro'),eps);
assert(tiny.nullResidual<1e-10);
K=Z'*(sy.*(Astep*(Z./sy)));
g=Z'*(sy.*(c.dt*(H*lift+b)/Uref));
a0=Z'*(sy.*((y0-lift)/Uref));
Nt=opts.smallN; p=Nt/2; St=spdiags(ones(Nt,1),-1,Nt,Nt);
X=kron(St,sparse(K)); I=speye(2*Nt);
tiny.Ared=I-X; tiny.rhs=repmat(g,Nt,1);
tiny.rhs(1:2)=tiny.rhs(1:2)+K*a0;
P=I; term=I;
for j=1:p-1, term=term*X; P=P+term; end
tiny.Atrans=I-kron(St^p,sparse(K^p)); tiny.rhsTrans=P*tiny.rhs;
tiny.reference=tiny.Ared\tiny.rhs;
tiny.referenceTrans=tiny.Atrans\tiny.rhsTrans;
tiny.transformDifference=norm(tiny.reference-tiny.referenceTrans)/max(norm(tiny.reference),eps);
assert(tiny.transformDifference<1e-10);
tiny.initialSpatialProjectionError=norm(Z*a0-sy.*((y0-lift)/Uref))/...
    max(norm(sy.*((y0-lift)/Uref)),eps);
tiny.kappa2Red=cond(full(tiny.Ared),2); tiny.kappa2Trans=cond(full(tiny.Atrans),2);
tiny.K=K; tiny.g=g; tiny.a0=a0; tiny.N=Nt; tiny.p=p;
tiny.config=c; tiny.stateTime=opts.stateTime;
tiny.description='Two-mode Galerkin surrogate of source-grid operator; not the exact 88x64 flow solution.';
tiny.hermitianRed=embedding(tiny.Ared,tiny.rhs,tiny.reference);
tiny.hermitianTrans=embedding(tiny.Atrans,tiny.rhsTrans,tiny.referenceTrans);
if ~isfolder(opts.outputDir), mkdir(opts.outputDir); end
save(fullfile(opts.outputDir,'full_frozen_system.mat'),'fullSystem','-v7');
save(fullfile(opts.outputDir,'tiny_hhl_systems.mat'),'tiny','-v7');
% Additional plain CSV representations of the small matrices and vectors.
writematrix(full(tiny.Ared),fullfile(opts.outputDir,'tiny_Ared.csv'));
writematrix(full(tiny.Atrans),fullfile(opts.outputDir,'tiny_Atrans.csv'));
writematrix([tiny.rhs,tiny.reference,tiny.rhsTrans,tiny.referenceTrans],...
    fullfile(opts.outputDir,'tiny_vectors.csv'));
names={'Red','Trans'};
for j=1:2
    E=tiny.(['hermitian' names{j}]);
    writematrix(full(E.Hscaled),fullfile(opts.outputDir,['H_' lower(names{j}) '.csv']));
    writematrix([E.rhsNormalized,E.referenceNormalized],...
        fullfile(opts.outputDir,['H_' lower(names{j}) '_vectors.csv']));
end
handoff.fullOrder=size(fullSystem.A,1); handoff.fullNonzeros=nnz(fullSystem.A);
handoff.fullResidual=fullSystem.relativeResidual;
handoff.tinyOrder=size(tiny.Ared,1); handoff.hermitianOrder=size(tiny.hermitianRed.Hscaled,1);
handoff.kappa2Red=tiny.kappa2Red; handoff.kappa2Trans=tiny.kappa2Trans;
handoff.spatialProjectionError=tiny.initialSpatialProjectionError;
handoff.transformDifference=tiny.transformDifference; handoff.outputDir=opts.outputDir;
save(fullfile(opts.outputDir,'handoff_summary.mat'),'handoff'); disp(handoff);
end

function E=embedding(A,b,x)
n=size(A,1); E.H=[sparse(n,n),A;A',sparse(n,n)];
E.rhs=[b;zeros(n,1)]; E.reference=[zeros(n,1);x];
% Identity padding, rather than zero padding, preserves nonsingularity.
q=2^nextpow2(2*n); E.H=blkdiag(E.H,speye(q-2*n));
E.rhs=[E.rhs;zeros(q-2*n,1)]; E.reference=[E.reference;zeros(q-2*n,1)];
E.spectralScale=norm(full(E.H),2); E.Hscaled=E.H/E.spectralScale;
E.rhsNorm=norm(E.rhs); E.referenceNorm=norm(E.reference);
E.rhsNormalized=E.rhs/E.rhsNorm; E.referenceNormalized=E.reference/E.referenceNorm;
E.scaledSolution=E.spectralScale*E.reference/E.rhsNorm;
assert(norm(E.Hscaled*E.scaledSolution-E.rhsNormalized)<1e-10);
E.kappa2=cond(full(E.H),2);
end
