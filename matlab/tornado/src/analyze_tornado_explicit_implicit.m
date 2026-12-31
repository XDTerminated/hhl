function summary=analyze_tornado_explicit_implicit(m,setup,outDir,oldDir)
%ANALYZE_TORNADO_EXPLICIT_IMPLICIT Compare time integration and freezing separately.
fineBase=loadrun('reference_dt000625us_pert0.mat'); finePert=loadrun('reference_dt000625us_pert1.mat');
coarseBase=loadrun('reference_dt001250us_pert0.mat'); coarsePert=loadrun('reference_dt001250us_pert1.mat');
times=(200:220)'; B0=velocity(setup.initialVelocity);
D0=norm(velocity(setup.initialVelocity+setup.initialPerturbation)-B0);
refHistory=history(coarseBase,coarsePert,fineBase,finePert);
refHistory.FreezingVelocityErrorOwnN1(:)=NaN;
refHistory.FreezingResponseErrorOwnN1(:)=NaN;
writetable(refHistory,fullfile(outDir,'reference_refinement.csv'));
summary.referenceMaxVelocityDifference=max(refHistory.VelocityErrorFine);
summary.referenceMaxResponseDifference=max(refHistory.ResponseErrorFineCurrent);
cases=[.005 1;.005 5;.005 10;.01 1;.02 1]; rows={}; checkpoints={};
for method={'explicit','implicit'}
    name=method{1};
    for k=1:size(cases,1)
        dt=cases(k,1); N=cases(k,2);
        base=getcase(name,dt,N,false); pert=getcase(name,dt,N,true);
        ownBase=getcase(name,dt,1,false); ownPert=getcase(name,dt,1,true);
        checkstart(base,setup.initialVelocity); checkstart(pert,setup.initialVelocity+setup.initialPerturbation);
        h=history(base,pert,ownBase,ownPert);
        file=sprintf('%s_dt%06dus_N%02d_history.csv',name,round(dt*1e6),N);
        writetable(h,fullfile(outDir,file));
        complete=strcmp(base.status,'complete') && strcmp(pert.status,'complete');
        [peak,ix]=max(h.EnergyGain);
        if isfield(base,'predictorResidual'), residual=max(base.predictorResidual,[],'omitnan'); else, residual=NaN; end
        elapsed=h.Time_s-h.Time_s(1);
        if elapsed(end)>0, rms=sqrt(trapz(h.Time_s,h.VelocityErrorFine.^2)/elapsed(end)); else, rms=NaN; end
        rows(end+1,:)={string(name),dt,N,dt*N,complete,h.Time_s(end),max(h.VelocityErrorFine),...
            h.VelocityErrorFine(end),rms,max(h.ResponseErrorFineCurrent),h.ResponseErrorFineCurrent(end),...
            max(h.ResponseErrorFineInitial),max(h.FreezingVelocityErrorOwnN1),...
            max(h.FreezingResponseErrorOwnN1),peak,h.Time_s(ix),max(h.PressureErrorFine),residual};
        selected=ismember(h.Time_s,[200 205 210 215 217 220]); cp=h(selected,:);
        cp.Method=repmat(string(name),height(cp),1); cp.dt=repmat(dt,height(cp),1); cp.N=repmat(N,height(cp),1);
        checkpoints{end+1}=cp;
    end
end
summary.summary=cell2table(rows,'VariableNames',{'Method','dt','N','FrozenSeconds','Complete','EndTime_s',...
    'MaximumVelocityErrorFine','FinalVelocityErrorFine','VelocityTimeRMSFine',...
    'MaximumResponseErrorFine','FinalResponseErrorFine','MaximumResponseErrorInitial',...
    'MaximumFreezingVelocityErrorOwnN1','MaximumFreezingResponseErrorOwnN1',...
    'PeakEnergyGain','PeakEnergyTime_s','MaximumPressureErrorFine','MaximumPredictorResidual'});
writetable(summary.summary,fullfile(outDir,'accuracy_summary.csv'));
writetable(vertcat(checkpoints{:}),fullfile(outDir,'accuracy_checkpoints.csv'));
summary.config=setup.config; summary.startTime=200; summary.endTime=220;
summary.referenceDt=.000625; summary.referenceCheckDt=.00125;
save(fullfile(outDir,'accuracy_analysis.mat'),'summary','-v7');
plot_tornado_explicit_implicit(outDir); disp(summary.summary);
fprintf('Fine-reference differences: bulk %.6g, disturbance %.6g.\n',...
    summary.referenceMaxVelocityDifference,summary.referenceMaxResponseDifference);
    function run=loadrun(file)
        s=load(fullfile(outDir,file),'run'); run=s.run;
    end
    function run=getcase(method,dt,N,disturbed)
        file=sprintf('%s_dt%06dus_N%02d_pert%d.mat',method,round(dt*1e6),N,disturbed);
        if isfile(fullfile(outDir,file)), run=loadrun(file); return; end
        assert(strcmp(method,'explicit') && dt==.005,'Missing new case: %s',file);
        if disturbed, old=sprintf('perturbed_N%d_eps1e6_200to300.mat',N);
        elseif N==1, old='reference_N1_200to600.mat';
        else, old=sprintf('unperturbed_N%d_200to300.mat',N); end
        s=load(fullfile(oldDir,old),'run'); run=s.run;
    end
    function checkstart(run,y)
        assert(norm(run.snapshots(:,1)-y)/norm(y)<1e-14,'Case did not use the same initial state.');
    end
    function h=history(base,pert,ownBase,ownPert)
        last=min([220,base.t(end),pert.t(end),ownBase.t(end),ownPert.t(end)]);
        t=times(times<=last+1e-8); n=numel(t);
        e=zeros(n,1); p=e; re=e; ri=e; freeze=e; freezeR=e; gain=e; refGain=e; ownGain=e;
        for j=1:n
            k=at(base,t(j)); kp=at(pert,t(j)); kr=at(fineBase,t(j)); kpr=at(finePert,t(j));
            ko=at(ownBase,t(j)); kop=at(ownPert,t(j));
            a=velocity(base.snapshots(:,k)); b=velocity(pert.snapshots(:,kp));
            r=velocity(fineBase.snapshots(:,kr)); rp=velocity(finePert.snapshots(:,kpr));
            o=velocity(ownBase.snapshots(:,ko)); op=velocity(ownPert.snapshots(:,kop));
            d=b-a; dr=rp-r; do=op-o;
            e(j)=norm(a-r)/norm(r); re(j)=norm(d-dr)/max(norm(dr),realmin);
            ri(j)=norm(d-dr)/D0; freeze(j)=norm(a-o)/norm(o);
            freezeR(j)=norm(d-do)/max(norm(do),realmin);
            gain(j)=(norm(d)/D0)^2; refGain(j)=(norm(dr)/D0)^2; ownGain(j)=(norm(do)/D0)^2;
            p(j)=norm(base.pressureSnapshots(:,k)-fineBase.pressureSnapshots(:,kr))/...
                norm(fineBase.pressureSnapshots(:,kr));
        end
        h=table(t,t-200,e,p,re,ri,freeze,freezeR,gain,refGain,ownGain,...
            'VariableNames',{'Time_s','Elapsed_s','VelocityErrorFine','PressureErrorFine',...
            'ResponseErrorFineCurrent','ResponseErrorFineInitial','FreezingVelocityErrorOwnN1',...
            'FreezingResponseErrorOwnN1','EnergyGain','ReferenceEnergyGain','OwnN1EnergyGain'});
    end
    function ix=at(run,t)
        [gap,ix]=min(abs(run.t-t)); assert(gap<1e-8,'Missing common sample.');
    end
    function v=velocity(y)
        f=tornado_fields(m,y); w=sqrt(m.vol);
        v=[w.*f.uzCell(:);w.*f.urCell(:);w.*f.utheta(:)];
    end
end
