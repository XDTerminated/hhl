function run=run_tornado_continuation(m,y0,startTime,endTime,N,opts,reference)
%RUN_TORNADO_CONTINUATION Absolute-time restart of reference/frozen marching.
if nargin<7, reference=[]; end
if ~isfield(opts,'snapshotSeconds'), opts.snapshotSeconds=1; end
if ~isfield(opts,'progressSeconds'), opts.progressSeconds=20; end
if ~isfield(opts,'outputFile'), opts.outputFile=''; end
dt=m.c.dt; nt=round((endTime-startTime)/dt);
assert(nt>=1 && abs(startTime+nt*dt-endTime)<1e-8);
assert(mod(round(startTime/dt),N)==0,'Restart must align with the frozen-window boundary.');
stride=round(opts.snapshotSeconds/dt); assert(abs(stride*dt-opts.snapshotSeconds)<1e-10);
saveSteps=unique([0:stride:nt,nt]);
run.config=m.c; run.config.T=endTime; run.startTime=startTime; run.endTime=endTime; run.N=N;
run.snapshotSteps=round(startTime/dt)+saveSteps;
run.t=startTime+saveSteps(:)*dt;
run.snapshots=zeros(m.ny,numel(saveSteps)); run.pressureSnapshots=zeros(m.np,numel(saveSteps));
names={'maxSwirl','kineticEnergy','pressureMin','pressureMax','divergenceInf',...
    'fluxRelativeError','backflowFraction','snapshotError'};
for k=1:numel(names), run.(names{k})=zeros(numel(saveSteps),1); end
run.initialVelocity=y0; run.inletFlow=m.inletFlow; run.maximumRateDt=0;
run.status='running'; y=y0; count=1; step=0;
[rhs,~]=tornado_marching_rhs(m,y); [~,impulse]=tornado_project(m,y+dt*rhs);
record(); clock=tic;
progress=max(1,round(opts.progressSeconds/dt));
for step=1:nt
    if N==1
        [rhs,st,f]=tornado_marching_rhs(m,y); rate=st.rate;
    else
        if mod(step-1,N)==0, ctx=tornado_frozen_marching_context(m,y); end
        rhs=tornado_frozen_marching_rhs(m,y,ctx); rate=ctx.rate; f=tornado_fields(m,y);
    end
    a=abs(f.uzCell)./m.dzCell;
    current=max(a(:)+abs(f.urCell(:))/m.dr)+2*max(abs(f.utheta(:)./m.opW.rad));
    cfl=dt*max(rate,current); run.maximumRateDt=max(run.maximumRateDt,cfl);
    if ~isfinite(cfl) || cfl>m.c.cflLimit
        run.status='rate_limit'; run.stoppedAt=startTime+(step-1)*dt; run.final=y;
        run.snapshots=run.snapshots(:,1:count); run.pressureSnapshots=run.pressureSnapshots(:,1:count);
        run.t=run.t(1:count); run.snapshotSteps=run.snapshotSteps(1:count);
        for j=1:numel(names), run.(names{j})=run.(names{j})(1:count); end
        if ~isempty(opts.outputFile), save(opts.outputFile,'run','-v7'); end
        error('tornado:ContinuationRate','N=%d at t=%g: rate*dt=%g exceeds %g.',N,run.stoppedAt,cfl,m.c.cflLimit);
    end
    [y,impulse]=tornado_project(m,y+dt*rhs);
    assert(all(isfinite(y)),'Nonfinite velocity in continuation.');
    if count<numel(saveSteps) && step==saveSteps(count+1), count=count+1; record(); end
    if mod(step,progress)==0
        fprintf('Continuation N=%d: t=%g / %g s, max swirl %.6g, rate*dt %.4g\n',...
            N,startTime+step*dt,endTime,max(abs(y(m.nq+1:end))),cfl);
        if ~isempty(opts.outputFile)
            checkpoint.config=m.c; checkpoint.time=startTime+step*dt; checkpoint.N=N; checkpoint.y=y;
            save([opts.outputFile '.checkpoint.mat'],'checkpoint','-v7');
        end
    end
end
run.seconds=toc(clock); run.status='complete'; run.final=y;
run.pressure=m.c.rho*impulse/dt; run.finalFields=tornado_fields(m,y);
if ~isempty(opts.outputFile), save(opts.outputFile,'run','-v7'); end
    function record()
        f=tornado_fields(m,y); p=m.c.rho*impulse/dt;
        run.snapshots(:,count)=y; run.pressureSnapshots(:,count)=p;
        run.maxSwirl(count)=max(abs(f.utheta(:)));
        run.kineticEnergy(count)=pi*m.c.rho*sum(m.vol.*(f.uzCell(:).^2+f.urCell(:).^2+f.utheta(:).^2));
        run.pressureMin(count)=min(p); run.pressureMax(count)=max(p);
        run.divergenceInf(count)=norm(m.Dy*y+m.d,inf);
        qout=2*pi*sum(m.r(m.outlet).*f.uz(end,m.outlet))*m.dr;
        run.fluxRelativeError(count)=abs(qout-m.inletFlow)/m.inletFlow;
        run.backflowFraction(count)=mean(f.uz(end,m.outlet)<-1e-10);
        if ~isempty(reference)
            [gap,index]=min(abs(reference.t-run.t(count))); assert(gap<1e-8);
            run.snapshotError(count)=tornado_error(m,y,reference.snapshots(:,index));
        end
    end
end
