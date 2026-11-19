function report=check_tornado_no_slip()
%CHECK_TORNADO_NO_SLIP Boundary consistency and transformed-solution checks.
c=tornado_config; c.Nz=11; c.Nr=8;
slip=tornado_build(c); c.groundBC='no-slip'; wall=tornado_build(c);
legacy=rmfield(c,'groundBC'); old=tornado_build(legacy);
assert(norm(slip.opW.lap-old.opW.lap,'fro')==0);
assert(isequal(slip.Dy,wall.Dy) && isequal(slip.Cy,wall.Cy));
assert(isequal(slip.opU.lap,wall.opU.lap));
% v=z*r and w=z*r satisfy zero wall speed and have zero axial second
% derivative. At the first row, odd ghosts must reproduce that derivative.
checks=zeros(2,1); differences=checks;
kinds={'opV','opW'};
for k=1:2
    a=wall.(kinds{k}); b=slip.(kinds{k});
    z=wall.z(a.iz); r=a.rad; values=z.*r;
    bottom=a.rows(a.iz==1);
    axialSecond=(a.zp-a.zm)*values/wall.dz;
    checks(k)=max(abs(axialSecond(bottom)));
    expected=zeros(size(values)); expected(bottom)=-2*values(bottom)/wall.dz^2;
    differences(k)=norm((a.lap-b.lap)*values-expected,inf);
    wallValue=0.5*(values(bottom)-values(bottom));
    assert(all(wallValue==0));
end
assert(max([checks;differences])<1e-12);
report.axialLinearProfileResidual=checks;
report.wallStencilDifferenceResidual=differences;
% Nonzero interior swirl, compatible meridional flow; both boundary
% treatments start with identical flux lifting but evolve differently.
red=tornado_reduction(wall); y0=red.lift;
[z,r]=ndgrid(wall.z,wall.r);
y0(wall.nq+1:end)=reshape(0.3*(r/c.R).*sin(pi*z/(2*c.H)),[],1);
[Hw,bw]=tornado_operator(wall,y0); [Hs,bs]=tornado_operator(slip,y0);
report.predictorBoundaryEffect=norm((Hw-Hs)*y0+bw-bs);
assert(report.predictorBoundaryEffect>1e-8);
opts.svdTolerance=1e-8; opts.svdIterations=300; opts.svdSubspace=30;
opts.explicitOrderLimit=8000; opts.fullSolveOrderLimit=30000;
p=tornado_condition_window(wall,red,y0,10,opts);
report.velocityRecoveryError=p.finalVelocityError;
report.pressureRecoveryError=p.pressureRecoveryError;
report.originalResidual=p.transformedOriginalResidual;
report.fullAllAtOnceDifference=p.fullSolveError;
report.transformedKappa2=p.transformedKappa2;
assert(p.actualFullSolve && p.allEstimatesConverged);
disp(report); fprintf('No-slip boundary and transformed-system checks passed.\n');
end
