function run=run_tornado_carleman_continuation(m,y0,startTime,endTime,window,perturbed,options,reference)
%RUN_TORNADO_CARLEMAN_CONTINUATION Retain trajectory error across local resets.
dt=m.c.dt; nw=round(window/dt); steps=round((endTime-startTime)/dt);
assert(abs(nw*dt-window)<1e-10 && mod(steps,nw)==0);
assert(mod(round(startTime/dt),nw)==0,'Continuation must be on a completed window.');
if ~isfield(options,'snapshotSeconds'), options.snapshotSeconds=1; end
if ~isfield(options,'progressSeconds'), options.progressSeconds=10; end
stride=round(options.snapshotSeconds/dt); saved=0:stride:steps; assert(saved(end)==steps);
run.config=m.c; run.config.T=endTime; run.startTime=startTime; run.endTime=endTime;
run.windowSeconds=window; run.perturbed=perturbed; run.order=2;
run.t=startTime+saved(:)*dt; run.snapshotSteps=round(run.t/dt);
run.snapshots=zeros(m.ny,numel(saved)); run.snapshots(:,1)=y0;
run.spatialTruncation=false; run.momentRankTruncation=false; run.referenceUsedForRefresh=false;
run.snapshotError=nan(numel(saved),1); run.maximumRateDt=0;
run.referenceErrorEvaluated=~isempty(reference) && ~perturbed;
run.maxBranchViolationCount=0; run.maxBranchViolationSpeed=0;
run.initialVelocity=y0; run.status='running'; timer=tic; y=y0;
record(1);
for k=1:steps
    if mod(k-1,nw)==0
        center=y; ctx=tornado_carleman_physical_context(m,center);
        a=zeros(m.ny,1); S=zeros(m.ny,0); weights=zeros(0,1);
    end
    [a,S,weights]=tornado_carleman_factor_step(ctx,a,S,weights,2);
    y=center+a; assert(all(isfinite(y)),'Nonfinite restarted Carleman state.');
    if mod(k,nw)==0
        [~,rate]=tornado_marching_rhs(m,y); rateDt=dt*rate.rate;
        run.maximumRateDt=max(run.maximumRateDt,rateDt);
        assert(rateDt<m.c.cflLimit,'Carleman explicit-rate safeguard exceeded.');
        sample=tornado_transport_samples(m,y); count=0; speed=0;
        for name={'U','V','W'}
            kind=name{1};
            for comp={'u','v'}
                field=comp{1}; v=sample.(kind).(field); mask=ctx.branch.(kind).(field);
                bad=v.*(2*mask-1)<-1e-10; count=count+nnz(bad);
                if any(bad), speed=max(speed,max(abs(v(bad)))); end
            end
        end
        run.maxBranchViolationCount=max(run.maxBranchViolationCount,count);
        run.maxBranchViolationSpeed=max(run.maxBranchViolationSpeed,speed);
    end
    if mod(k,stride)==0, record(k/stride+1); end
    if mod(k,round(options.progressSeconds/dt))==0
        checkpoint.config=m.c; checkpoint.time=startTime+k*dt;
        checkpoint.windowSeconds=window; checkpoint.perturbed=perturbed; checkpoint.y=y;
        save([options.outputFile '.checkpoint.mat'],'checkpoint','-v7');
        fprintf('Extended Carleman window=%g perturbed=%d: t=%g / %g s, elapsed %.1f s.\n',...
            window,perturbed,startTime+k*dt,endTime,toc(timer));
    end
end
run.final=y; run.status='complete'; run.seconds=toc(timer); run.maxFactorColumns=2*nw;
save(options.outputFile,'run','-v7');
    function record(j)
        run.snapshots(:,j)=y;
        if ~perturbed && ~isempty(reference)
            idx=find(abs(reference.t-run.t(j))<1e-8,1); assert(~isempty(idx));
            run.snapshotError(j)=tornado_error(m,y,reference.snapshots(:,idx));
        end
    end
end
