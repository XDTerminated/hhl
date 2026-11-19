function report=check_tornado_inlet_profile()
%CHECK_TORNADO_INLET_PROFILE Formula, boundary, legacy and matrix checks.
c=tornado_config;
old=rmfield(c,{'inletProfile','udfLengthScale','udfVelocityScale','udfReferenceHeight'});
legacy=tornado_build(old); constant=tornado_build(c);
assert(isequal(legacy.d,constant.d) && isequal(legacy.opW.brp,constant.opW.brp));
c.inletProfile='udf'; c.groundBC='no-slip';
z=[0;.1;.2;1;3]; [u,w,v]=tornado_inlet_profile(c,z);
expectedU=[0;-0.3211*.5^.1429;-.3211;...
    .01*(49.26*5^.1736-81.37);.01*(49.26*15^.1736-81.37)];
expectedW=.203*(z/.2).^0.1816;
report.radialFormulaError=norm(u-expectedU,inf);
report.swirlFormulaError=norm(w-expectedW,inf);
assert(max([report.radialFormulaError,report.swirlFormulaError])<1e-13 && all(v==0));
% Value is continuous at the UDF piecewise join; the slope can change.
[joinLeft,~,~]=tornado_inlet_profile(c,.2*(1-1e-10));
[joinRight,~,~]=tornado_inlet_profile(c,.2*(1+1e-10));
report.joinDifference=abs(joinRight-joinLeft); assert(report.joinDifference<1e-9);
c.Nz=22; c.Nr=16; c.dt=.005; c.T=.2;
c.progressEvery=0; c.snapshotEvery=10;
m=tornado_build(c);
[ur,wt]=tornado_inlet_profile(c,m.z(m.inlet));
assert(norm(m.vb(m.inlet,end)-ur,inf)==0);
for i=find(m.inlet)'
    row=m.W(i,end)-m.nq;
    assert(abs(m.opW.brp(row)-2*wt(i)/m.dr)<1e-12);
end
[y0,~]=tornado_project(m,zeros(m.ny,1));
report.initialDivergence=norm(m.Dy*y0+m.d,inf); assert(report.initialDivergence<1e-10);
ref=tornado_run(m,1); seq=tornado_run(m,5,ref);
c.solveMode='all-at-once'; mb=tornado_build(c); block=tornado_run(mb,5,ref);
report.fullRunAllAtOnceDifference=tornado_error(m,block.final,seq.final);
assert(report.fullRunAllAtOnceDifference<1e-10);
report.shortRunFreezingError=tornado_error(m,seq.final,ref.final);
report.maxFluxMismatch=max(ref.fluxRelativeError);
assert(report.maxFluxMismatch<1e-10);
% The profile changes affine forcing, not the divergence/gradient operators.
cc=m.c; cc.inletProfile='constant'; mc=tornado_build(cc);
assert(isequal(m.Dy,mc.Dy) && isequal(m.Cy,mc.Cy));
red=tornado_reduction(m);
opts=struct('svdTolerance',1e-8,'svdIterations',300,'svdSubspace',30,...
    'explicitOrderLimit',8000,'fullSolveOrderLimit',30000);
p=tornado_condition_window(m,red,ref.final,10,opts);
report.transformedVelocityError=p.finalVelocityError;
report.originalEquationResidual=p.transformedOriginalResidual;
report.transformedKappa2=p.transformedKappa2;
assert(p.allEstimatesConverged);
disp(report); fprintf('UDF inlet formula, affine boundary and matrix checks passed.\n');
end
