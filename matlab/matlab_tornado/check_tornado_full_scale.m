function report=check_tornado_full_scale()
%CHECK_TORNADO_FULL_SCALE Unit consistency under x*100, u*50, t*2.
a=tornado_config; a=tornado_ground_mesh(a,10,12); a.Nr=16;
a.inletProfile='udf'; a.groundBC='no-slip'; a.dt=.005;
% Equivalent small-coordinate viscosity for the physical full-scale case.
a.nu=1.5e-5/5000;
b=a; b.H=100*a.H; b.R=100*a.R; b.h=100*a.h; b.r0=100*a.r0;
b.zFaces=100*a.zFaces; b.udfLengthScale=1; b.udfVelocityScale=.5;
b.urIn=50*a.urIn; b.uthetaIn=50*a.uthetaIn; b.dt=2*a.dt; b.nu=1.5e-5;
m=tornado_build(a); M=tornado_build(b);
y=tornado_project(m,zeros(m.ny,1));
y(m.nq+1:end)=.3*sin((1:m.np)'/m.np*pi); Y=50*y;
[f,~]=tornado_marching_rhs(m,y); [F,~]=tornado_marching_rhs(M,Y);
report.rhsScalingError=norm(F/25-f)/norm(f);
next=tornado_project(m,y+a.dt*f); NEXT=tornado_project(M,Y+b.dt*F);
report.stepScalingError=norm(NEXT/50-next)/norm(next);
[d,info]=tornado_localized_perturbation(m,y,1e-6);
[D,INFO]=tornado_localized_perturbation(M,Y,1e-6,100);
report.seedScalingError=norm(D/50-d)/norm(d);
report.smallSeed=info; report.fullSeed=INFO;
assert(max([report.rhsScalingError report.stepScalingError report.seedScalingError])<1e-11);
disp(report); fprintf('Full-scale units, stepping and seed-scaling checks passed.\n');
end
