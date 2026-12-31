function report=check_tornado_implicit()
%CHECK_TORNADO_IMPLICIT Independent assembly, monolithic solve, and restart checks.
c=tornado_config; c=tornado_ground_mesh(c,10,12); c.Nr=16;
c.inletProfile='udf'; c.groundBC='no-slip'; c.dt=.005;
m=tornado_build(c); y=tornado_project(m,zeros(m.ny,1));
[z,r]=ndgrid(m.z,m.r); y(m.nq+1:end)=reshape(.3*r/c.R.*sin(pi*z/c.H),[],1);
blocks=tornado_predictor_blocks(m,y); [H,b]=tornado_operator(m,y);
C=spdiags(blocks.centrifugalCoefficient,0,m.nq-m.nuDof,m.nq-m.nuDof)*m.wToV;
Hb=[blkdiag(blocks.HU,blocks.HV),[sparse(m.nuDof,m.np);C];sparse(m.np,m.nq),blocks.HW];
bb=[blocks.bU;blocks.bV;blocks.bW];
report.operatorError=norm(H-Hb,'fro')/norm(H,'fro'); report.boundaryError=norm(b-bb)/norm(b);
ctx=tornado_implicit_context(m,y); [a,report.predictorResidual]=tornado_implicit_predictor(m,y,ctx,true);
expected=(speye(m.ny)-c.dt*H)\(y+c.dt*b);
report.monolithicPredictorError=norm(a-expected)/norm(expected);
% A prescribed frozen history must give identical sequential/full-time solves.
N=5; M=speye(m.ny)-c.dt*H;
B0=[M,-M*m.Cy;m.Dy,sparse(m.np,m.np)];
B1=[-speye(m.ny),sparse(m.ny,m.np);sparse(m.np,m.ny+m.np)];
shift=spdiags(ones(N,1),-1,N,N); A=kron(speye(N),B0)+kron(shift,B1);
rhs=repmat([c.dt*b;-m.d],N,1); rhs(1:m.ny)=rhs(1:m.ny)+y;
x=reshape(A\rhs,m.ny+m.np,N); seq=y;
for j=1:N, seq=tornado_project(m,tornado_implicit_predictor(m,seq,ctx)); end
report.spaceTimeVelocityError=tornado_error(m,x(1:m.ny,end),seq);
report.spaceTimeResidual=norm(A*x(:)-rhs)/norm(rhs);
opts=struct('snapshotSeconds',.05,'progressSeconds',10,'outputFile','');
full=run_tornado_implicit(m,y,0,.2,5,opts);
first=run_tornado_implicit(m,y,0,.1,5,opts);
second=run_tornado_implicit(m,first.final,.1,.2,5,opts);
report.restartError=tornado_error(m,second.final,full.final);
assert(max(cell2mat(struct2cell(report)))<1e-10); disp(report);
fprintf('Implicit assembly, monolithic, full-time and restart checks passed.\n');
end
