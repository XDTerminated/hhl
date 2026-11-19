function report=check_tornado_carleman_factors()
%CHECK_TORNADO_CARLEMAN_FACTORS Independent branch action and dense-lift tests.
c=tornado_config; c.Nz=11; c.Nr=8; c.inletProfile='udf'; c.groundBC='no-slip'; c.dt=.005;
m=tornado_build(c); red=tornado_reduction(m);
y0=red.lift; [z,r]=ndgrid(m.z,m.r); y0(m.nq+1:end)=reshape(.3*r/c.R.*sin(pi*z/c.H),[],1);
ctx=tornado_carleman_physical_context(m,y0);
stream=RandStream('mt19937ar','Seed',9); x=.01*randn(stream,m.ny,1);
Jx=tornado_carleman_physical_action(ctx,x,'linear');
Qx=tornado_carleman_physical_action(ctx,x,'quadratic');
[H,b]=tornado_operator(m,y0+x,ctx.branch);
report.polynomialActionError=norm(H*(y0+x)+b-ctx.f0-Jx-Qx)/norm(H*(y0+x)+b);
assert(report.polynomialActionError<1e-11);
% Build dense physical B,Q independently from polynomial operator evaluations.
n=m.ny; B=zeros(n); Q=zeros(n,n*n); [H0,b0]=tornado_operator(m,y0,ctx.branch);
for i=1:n
    e=zeros(n,1); e(i)=1; [Hi,bi]=tornado_operator(m,y0+e,ctx.branch);
    Hi=Hi-H0; bi=bi-b0;
    B(:,i)=tornado_homogeneous_projection(m,e+c.dt*(H0*e+Hi*y0+bi));
    Q(:,(i-1)*n+(1:n))=c.dt*tornado_homogeneous_projection(m,full(Hi));
end
a=zeros(n,1); M=zeros(n); af=a; S=zeros(n,0); weights=zeros(0,1);
for j=1:10
    [a,M]=tornado_carleman_map_step(ctx.d,B,Q,a,M,[],2);
    [af,S,weights]=tornado_carleman_factor_step(ctx,af,S,weights,2);
end
report.denseFirstMomentError=norm(a-af)/max(norm(a),eps);
report.denseSecondMomentError=norm(M-S*diag(weights)*S','fro')/max(norm(M,'fro'),eps);
report.factorColumns=size(S,2);
assert(report.denseFirstMomentError<1e-9 && report.denseSecondMomentError<1e-9);
disp(report); fprintf('Full-coordinate factored Carleman checks passed.\n');
end
