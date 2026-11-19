function report=check_tornado_continuation()
c=tornado_config; c=tornado_ground_mesh(c,10,12); c.Nr=16;
c.inletProfile='udf'; c.groundBC='no-slip'; c.dt=.005; c.T=.2;
c.snapshotEvery=10; c.progressEvery=0; m=tornado_build(c);
y0=tornado_project(m,zeros(m.ny,1));
[z,r]=ndgrid(m.z,m.r); frozen=y0; frozen(m.nq+1:end)=reshape(.3*r/c.R.*sin(pi*z/c.H),[],1);
ctx=tornado_frozen_marching_context(m,frozen); [H,b]=tornado_operator(m,frozen);
rhs=tornado_frozen_marching_rhs(m,frozen+.01*sin((1:m.ny)'),ctx);
expected=H*(frozen+.01*sin((1:m.ny)'))+b;
report.frozenActionError=norm(rhs-expected)/norm(expected); assert(report.frozenActionError<1e-12);
opts=struct('snapshotSeconds',.05,'progressSeconds',10);
report.restartErrors=zeros(3,1); report.legacyErrors=report.restartErrors;
for j=1:3
    N=[1 5 10]; N=N(j);
    full=run_tornado_continuation(m,y0,0,.2,N,opts);
    first=run_tornado_continuation(m,y0,0,.1,N,opts);
    second=run_tornado_continuation(m,first.final,.1,.2,N,opts);
    report.restartErrors(j)=tornado_error(m,second.final,full.final);
    legacy=tornado_run(m,N); report.legacyErrors(j)=tornado_error(m,legacy.final,full.final);
end
assert(max([report.restartErrors;report.legacyErrors])<1e-11);
[delta,info]=tornado_localized_perturbation(m,y0,1e-6);
report.perturbation=info; assert(norm(m.Dy*delta,inf)<1e-10);
disp(report); fprintf('Restart, frozen-action and perturbation checks passed.\n');
end
