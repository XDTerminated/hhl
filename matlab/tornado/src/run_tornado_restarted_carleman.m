function studies=run_tornado_restarted_carleman(m,setup,reference,outputDir)
%RUN_TORNADO_RESTARTED_CARLEMAN Own-state order-2 discrete lift, reset by windows.
% Each reset rebuilds the polynomial about the predicted state, never NS data.
% This is a sequence of local lifts with classical nonlinear refresh operations.
windows=[.05 .1 .05]; amplitudes=[0 0 1]; studies=cell(3,1);
for trial=1:3
    window=windows(trial); stepsPerWindow=round(window/m.c.dt);
    y=setup.initialVelocity+amplitudes(trial)*setup.initialPerturbation;
    steps=round(10/m.c.dt); stride=round(1/m.c.dt);
    run.config=m.c; run.N=NaN; run.startTime=200; run.endTime=210;
    run.t=(200:210)'; run.snapshotSteps=round(run.t/m.c.dt);
    run.snapshots=zeros(m.ny,11); run.snapshots(:,1)=y;
    run.windowSeconds=window; run.perturbed=logical(amplitudes(trial));
    run.order=2; run.spatialTruncation=false; run.momentRankTruncation=false;
    run.referenceUsedForRefresh=false; run.maxBranchViolationCount=0;
    run.maxBranchViolationSpeed=0; timer=tic;
    for k=1:steps
        if mod(k-1,stepsPerWindow)==0
            center=y; ctx=tornado_carleman_physical_context(m,center);
            a=zeros(m.ny,1); S=zeros(m.ny,0); weights=zeros(0,1);
        end
        [a,S,weights]=tornado_carleman_factor_step(ctx,a,S,weights,2);
        y=center+a; assert(all(isfinite(y)),'Nonfinite restarted Carleman state.');
        if mod(k,stepsPerWindow)==0
            [~,rate]=tornado_marching_rhs(m,y);
            assert(m.c.dt*rate.rate<m.c.cflLimit,'Carleman rate safeguard exceeded.');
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
        if mod(k,stride)==0
            run.snapshots(:,k/stride+1)=y;
            fprintf('Restarted Carleman window=%g, perturbed=%d: t=%g / 210 s.\n',window,amplitudes(trial),200+k*m.c.dt);
        end
    end
    run.seconds=toc(timer); run.final=y; run.status='complete';
    run.maxFactorColumns=2*stepsPerWindow;
    run.snapshotError=zeros(11,1);
    if ~run.perturbed
        for k=1:11
            index=find(abs(reference.t-run.t(k))<1e-8,1);
            run.snapshotError(k)=tornado_error(m,run.snapshots(:,k),reference.snapshots(:,index));
        end
    end
    filename=sprintf('restarted_carleman_window%03dms_perturbed%d.mat',round(1000*window),run.perturbed);
    save(fullfile(outputDir,filename),'run','-v7'); studies{trial}=run;
end
end
