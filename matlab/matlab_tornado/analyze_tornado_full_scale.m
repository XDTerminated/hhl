function summary=analyze_tornado_full_scale(m,outDir)
%ANALYZE_TORNADO_FULL_SCALE Full-scale dynamics and matched-reference errors.
s=load(fullfile(outDir,'experiment_setup.mat'),'study'); study=s.study;
reference=getrun('reference_N1_400to600.mat'); refPert=getrun('perturbed_N1_eps1e6_400to600.mat');
schemes={'N1','N5','N10','Carleman100ms'}; rows={}; checkpoints={};
for k=1:4
    if k==1, base=reference; pert=refPert;
    elseif k<4
        N=[1 5 10]; N=N(k);
        base=getrun(sprintf('unperturbed_N%d_400to600.mat',N));
        pert=getrun(sprintf('perturbed_N%d_eps1e6_400to600.mat',N));
    else
        base=getrun('carleman_window100ms_perturbed0_400to600.mat');
        pert=getrun('carleman_window100ms_perturbed1_400to600.mat');
    end
    h=tornado_compare_response(m,base,pert,reference,refPert);
    writetable(h,fullfile(outDir,[schemes{k} '_error_history.csv']));
    rows(end+1,:)={string(schemes{k}),max(h.BaseVelocityError),h.BaseVelocityError(end),...
        h.VelocityTimeRMS(end),max(h.BasePressureError),max(h.ResponseErrorCurrent),...
        h.ResponseErrorCurrent(end),max(h.ResponseErrorInitial),h.ResponseErrorInitial(end),...
        max(h.EnergyGain),h.EnergyGain(end)};
    cp=h(ismember(h.Time_s,[400 420 450 500 550 600]),:);
    cp.Scheme=repmat(string(schemes{k}),height(cp),1); checkpoints{end+1}=cp;
end
summary.errors=cell2table(rows,'VariableNames',{'Scheme','MaximumVelocityError','FinalVelocityError',...
    'VelocityTimeRMS','MaximumPressureError','MaximumResponseErrorCurrent','FinalResponseErrorCurrent',...
    'MaximumResponseErrorInitial','FinalResponseErrorInitial','PeakEnergyGain','FinalEnergyGain'});
writetable(summary.errors,fullfile(outDir,'error_summary.csv'));
writetable(vertcat(checkpoints{:}),fullfile(outDir,'error_checkpoints.csv'));
large=getrun('perturbed_N1_eps1e4_400to600.mat'); n=numel(reference.t); current=zeros(n,1); initial=current;
D0=norm(velocity(refPert.snapshots(:,1))-velocity(reference.snapshots(:,1)));
for k=1:n
    v=velocity(reference.snapshots(:,k)); d=velocity(refPert.snapshots(:,k))-v;
    big=velocity(large.snapshots(:,k))-v; error=norm(big/100-d);
    current(k)=error/max(norm(d),realmin); initial(k)=error/D0;
end
amplitude=table(reference.t,current,initial,'VariableNames',{'Time_s','ScaledResponseErrorCurrent','ScaledResponseErrorInitial'});
writetable(amplitude,fullfile(outDir,'amplitude_check.csv'));
summary.maximumAmplitudeDifference=max(current); summary.finalAmplitudeDifference=current(end);
spinup=getrun('reference_N1_0to400.mat'); full=spinup;
full.snapshots=[spinup.snapshots,reference.snapshots(:,2:end)];
full.t=[spinup.t;reference.t(2:end)]; full.snapshotSteps=round(full.t/m.c.dt);
names={'kineticEnergy','maxSwirl','pressureMin','pressureMax','divergenceInf','fluxRelativeError','backflowFraction'};
for k=1:numel(names), full.(names{k})=[spinup.(names{k});reference.(names{k})(2:end)]; end
wrapped.config=m.c; wrapped.reference=full;
circulation=tornado_circulation_history(wrapped,100);
lag=10; change=nan(numel(full.t),1);
for k=lag+1:numel(full.t)
    change(k)=tornado_error(m,full.snapshots(:,k),full.snapshots(:,k-lag));
end
history=table(full.t,full.kineticEnergy,full.maxSwirl,full.pressureMin,full.pressureMax,...
    full.divergenceInf,full.fluxRelativeError,circulation.InnerMinimumPsi,change,...
    'VariableNames',{'Time_s','KineticEnergy_J','MaximumSwirl_mps','MinimumPressure_Pa',...
    'MaximumPressure_Pa','DivergenceInfinity','RelativeFluxError','InnerMinimumPsi','VelocityChange20s'});
writetable(history,fullfile(outDir,'reference_history.csv'));
summary.metadata=study.metadata; summary.config=m.c; summary.seed=study.seed;
summary.finalSwirl=history.MaximumSwirl_mps(end); summary.maximumSwirl=max(history.MaximumSwirl_mps);
summary.maximumDivergence=max(history.DivergenceInfinity); summary.maximumFluxError=max(history.RelativeFluxError);
summary.maximumRateDt=max(spinup.maximumRateDt,reference.maximumRateDt);
summary.finalVelocityChange20s=change(end);
summary.velocityChange400to600=tornado_error(m,reference.final,study.initialVelocity);
metrics=table(summary.metadata.meanRadialInlet,summary.metadata.ReRadius,summary.metadata.ReInletHeight,...
    summary.maximumSwirl,summary.finalSwirl,summary.maximumDivergence,summary.maximumFluxError,...
    summary.maximumRateDt,summary.finalVelocityChange20s,summary.velocityChange400to600,...
    summary.maximumAmplitudeDifference,summary.finalAmplitudeDifference,...
    'VariableNames',{'MeanRadialInlet_mps','ReRadius','ReInletHeight','MaximumSwirl_mps',...
    'FinalSwirl_mps','MaximumDivergence','MaximumRelativeFluxError','MaximumRateDt',...
    'FinalVelocityChange20s','VelocityChange400to600','MaximumAmplitudeDifference','FinalAmplitudeDifference'});
writetable(metrics,fullfile(outDir,'case_metrics.csv'));
% Parameter-change comparison, kept separate from numerical scheme errors.
oldDir=fullfile(fileparts(outDir),'long_time_perturbation_test');
if isfile(fullfile(oldDir,'experiment_setup.mat'))
    old=load(fullfile(oldDir,'experiment_setup.mat'),'study');
    row1={400,200,tornado_error(m,spinup.final,50*old.study.initialVelocity)};
    old=load(fullfile(oldDir,'reference_N1_200to600.mat'),'run');
    idx=find(abs(old.run.t-300)<1e-8,1);
    row2={600,300,tornado_error(m,reference.final,50*old.run.snapshots(:,idx))};
    summary.changedReComparison=cell2table([row1;row2],'VariableNames',...
        {'FullScaleTime_s','SimulatorTime_s','DimensionlessVelocityDifference'});
    writetable(summary.changedReComparison,fullfile(outDir,'changed_Re_comparison.csv')); clear old;
end
save(fullfile(outDir,'analysis_summary.mat'),'summary','-v7');
plot_tornado_full_scale_tables(outDir);
plot_tornado_full_scale_fields(m,reference.final,reference.pressure,study,outDir);
disp(summary.errors); fprintf('Full-scale Re_R %.9g; maximum swirl %.8g; final %.8g.\n',...
    summary.metadata.ReRadius,summary.maximumSwirl,summary.finalSwirl);
fprintf('Maximum amplitude-check difference %.8g; max divergence %.8g; flux %.8g.\n',...
    summary.maximumAmplitudeDifference,summary.maximumDivergence,summary.maximumFluxError);
if isfield(summary,'changedReComparison'), disp(summary.changedReComparison); end
    function run=getrun(name)
        s=load(fullfile(outDir,name),'run'); run=s.run; assert(strcmp(run.status,'complete'));
    end
    function v=velocity(y)
        f=tornado_fields(m,y); w=sqrt(m.vol);
        v=[w.*f.uzCell(:);w.*f.urCell(:);w.*f.utheta(:)];
    end
end
