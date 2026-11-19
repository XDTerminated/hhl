function report=check_tornado_marching_rhs()
%CHECK_TORNADO_MARCHING_RHS Independent assembled-vs-direct momentum action.
c=tornado_config; c.Nz=22; c.Nr=16; c.dt=.005; c.T=1;
c.snapshotEvery=20; c.progressEvery=0;
cases={'constant','free-slip';'constant','no-slip';'udf','free-slip';'udf','no-slip'};
report.actionErrors=zeros(4,1); report.rateErrors=zeros(4,1);
for k=1:4
    c.inletProfile=cases{k,1}; c.groundBC=cases{k,2}; m=tornado_build(c);
    y=tornado_project(m,zeros(m.ny,1));
    [z,r]=ndgrid(m.z,m.r); y(m.nq+1:end)=reshape(.3*(r/c.R).*sin(pi*z/c.H),[],1);
    [H,b,st]=tornado_operator(m,y); [rhs,s]=tornado_marching_rhs(m,y);
    report.actionErrors(k)=norm(rhs-H*y-b)/max(norm(H*y+b),eps);
    report.rateErrors(k)=abs(st.rate-s.rate);
end
assert(max(report.actionErrors)<1e-12 && max(report.rateErrors)<1e-12);
c.inletProfile='udf'; c.groundBC='no-slip'; m=tornado_build(c);
a=tornado_run(m,1); c.marchingPredictor='matrix-free'; mm=tornado_build(c);
b=tornado_run(mm,1);
report.fullRunDifference=tornado_error(m,a.final,b.final);
report.historyDifference=norm(a.maxSwirl-b.maxSwirl,inf);
assert(report.fullRunDifference<1e-11 && report.historyDifference<1e-11);
disp(report); fprintf('Direct marching RHS matches the assembled reference.\n');
end
