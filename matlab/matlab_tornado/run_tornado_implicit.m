function run=run_tornado_implicit(m,y0,startTime,endTime,N,options)
%RUN_TORNADO_IMPLICIT Frozen backward-Euler predictor, then the original projection.
% Explicit rate*dt is reported as a diagnostic, not imposed as an implicit limit.
dt=m.c.dt; steps=round((endTime-startTime)/dt);
assert(abs(startTime+steps*dt-endTime)<1e-8 && mod(round(startTime/dt),N)==0);
stride=round(options.snapshotSeconds/dt); saveSteps=unique([0:stride:steps,steps]);
run.config=m.c; run.config.T=endTime; run.startTime=startTime; run.endTime=endTime;
run.N=N; run.method='implicit'; run.t=startTime+saveSteps(:)*dt;
run.snapshotSteps=round(startTime/dt)+saveSteps;
run.snapshots=zeros(m.ny,numel(saveSteps)); run.pressureSnapshots=zeros(m.np,numel(saveSteps));
names={'maxSwirl','kineticEnergy','divergenceInf','fluxRelativeError','predictorResidual'};
for j=1:numel(names), run.(names{j})=zeros(numel(saveSteps),1); end
run.maximumRateDt=0; run.assemblySeconds=0; run.factorSeconds=0; run.refreshes=0;
run.initialVelocity=y0; run.status='running'; y=y0; count=1;
rhs=tornado_marching_rhs(m,y); [~,impulse]=tornado_project(m,y+dt*rhs); residual=NaN;
record(); timer=tic;
for k=1:steps
    if mod(k-1,N)==0
        ctx=tornado_implicit_context(m,y);
        run.assemblySeconds=run.assemblySeconds+ctx.assemblySeconds;
        run.factorSeconds=run.factorSeconds+ctx.factorSeconds; run.refreshes=run.refreshes+1;
    end
    sampled=count<numel(saveSteps) && k==saveSteps(count+1);
    [predictor,residual]=tornado_implicit_predictor(m,y,ctx,sampled);
    [y,impulse]=tornado_project(m,predictor); assert(all(isfinite(y)),'Nonfinite implicit velocity.');
    run.maximumRateDt=max(run.maximumRateDt,dt*ctx.rate);
    if sampled
        assert(residual<1e-10,'Implicit predictor residual exceeds tolerance.');
        count=count+1; record();
    end
    if mod(k,round(options.progressSeconds/dt))==0
        checkpoint.config=m.c; checkpoint.time=startTime+k*dt; checkpoint.N=N; checkpoint.y=y;
        if ~isempty(options.outputFile), save([options.outputFile '.checkpoint.mat'],'checkpoint','-v7'); end
        fprintf('Implicit dt=%g N=%d: t=%g / %g s, wall %.1f s, rate*dt %.4g\n',...
            dt,N,startTime+k*dt,endTime,toc(timer),dt*ctx.rate);
    end
end
run.final=y; run.finalFields=tornado_fields(m,y); run.pressure=m.c.rho*impulse/dt;
run.status='complete'; run.seconds=toc(timer);
if ~isempty(options.outputFile), save(options.outputFile,'run','-v7'); end
    function record()
        f=tornado_fields(m,y); run.snapshots(:,count)=y;
        run.pressureSnapshots(:,count)=m.c.rho*impulse/dt;
        run.maxSwirl(count)=max(abs(f.utheta(:))); run.predictorResidual(count)=residual;
        run.kineticEnergy(count)=pi*m.c.rho*sum(m.vol.*(f.uzCell(:).^2+f.urCell(:).^2+f.utheta(:).^2));
        run.divergenceInf(count)=norm(m.Dy*y+m.d,inf);
        q=2*pi*sum(m.r(m.outlet).*f.uz(end,m.outlet))*m.dr;
        run.fluxRelativeError(count)=abs(q-m.inletFlow)/m.inletFlow;
    end
end
