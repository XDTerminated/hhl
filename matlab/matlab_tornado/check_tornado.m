function report = check_tornado()
%CHECK_TORNADO Algebraic and physical-consistency checks on a small grid.
% These verify implementation, not grid convergence or tornado fidelity.
c=tornado_config; c.Nz=22; c.Nr=16; c.dt=0.01; c.T=1;
c.snapshotEvery=10; c.progressEvery=0; c.makePlots=false;
c.checkAllAtOnce=false;
m=tornado_build(c);
[y,~]=tornado_project(m,zeros(m.ny,1));
report.initialDivergence=norm(m.Dy*y+m.d,inf);
again=tornado_project(m,y);
report.projectionIdempotence=norm(again-y)/norm(y);
assert(report.initialDivergence<1e-10);
assert(report.projectionIdempotence<1e-10);

% Regular solid-body rotation has zero vector radial Laplacian: Delta w-w/r^2=0.
% Test all axial locations and radii excluding only the prescribed outer inlet.
w=repmat(m.r,c.Nz,1); lap=m.opW.lap*w(:);
mask=true(c.Nz,c.Nr); mask(:,end)=false;
report.solidBodyViscousResidual=norm(lap(mask(:)),inf);
assert(report.solidBodyViscousResidual<1e-10);

% Radial vector field v=r has zero vector Laplacian away from the outer
% prescribed face; this also exercises the exact axis value v(0)=0.
v=repmat(m.rf(2:end-1),c.Nz,1); lap=m.opV.lap*v(:);
mask=true(c.Nz,c.Nr-1); mask(:,end)=false;
report.radialLinearViscousResidual=norm(lap(mask(:)),inf);
assert(report.radialLinearViscousResidual<1e-10);

% Reference and frozen time-stepping: unchanged spatial discretization.
ref=tornado_run(m,1);
a=tornado_all_at_once(m,ref.final,5);
report.spaceTimeOrder=a.matrixOrder;
report.spaceTimeResidual=a.relativeResidual;
report.spaceTimeSequentialDifference=a.relativeStateDifference;
assert(a.relativeResidual<1e-10 && a.relativeStateDifference<1e-10);

seq=tornado_run(m,5,ref);
c.solveMode='all-at-once'; mm=tornado_build(c);
block=tornado_run(mm,5,ref);
report.fullRunSequentialDifference=tornado_error(m,block.final,seq.final);
assert(report.fullRunSequentialDifference<1e-10);
report.maxFluxMismatch=max(ref.fluxRelativeError);
report.maxDivergence=max(ref.divergenceInf);
assert(report.maxFluxMismatch<1e-10 && report.maxDivergence<1e-10);

% Holding convection for ten steps should approach the N=1 calculation when
% dt and physical frozen duration shrink. Compare against non-frozen runs
% separately at each dt so time discretization is not counted as freezing.
coarse=tornado_run(m,10,ref);
c.solveMode='sequential'; c.dt=c.dt/2; c.snapshotEvery=20;
fineModel=tornado_build(c); fineRef=tornado_run(fineModel,1);
fine=tornado_run(fineModel,10,fineRef);
report.coarseFreezingError=tornado_error(m,coarse.final,ref.final);
report.fineFreezingError=tornado_error(fineModel,fine.final,fineRef.final);
assert(report.fineFreezingError<report.coarseFreezingError);
disp(report);
fprintf('All implementation checks passed. Spatial/temporal convergence remains to be studied.\n');
end
