function summary=analyze_tornado_long_perturbation(m,outputDir)
%ANALYZE_TORNADO_LONG_PERTURBATION Paired responses and ongoing base-flow drift.
loaded=load(fullfile(outputDir,'reference_N1_200to600.mat'),'run'); reference=loaded.run;
loaded=load(fullfile(outputDir,'experiment_setup.mat'),'study'); setup=loaded.study;
times=(200:300)'; index=round(times-reference.startTime)+1;
ref=reference.snapshots(:,index); refPert=loadrun('perturbed_N1_eps1e6_200to300.mat');
refResponse=zeros(3*m.np,numel(times)); refNorm=zeros(numel(times),1);
for j=1:numel(times)
    refResponse(:,j)=velocity(refPert.snapshots(:,j))-velocity(ref(:,j));
    refNorm(j)=norm(velocity(ref(:,j)));
end
smallNorm=vecnorm(refResponse)'; smallEnergy=pi*m.c.rho*smallNorm.^2;
summary.config=m.c; summary.seed=setup.seed; summary.N=[1 5 10]; rows={};
for N=[1 5 10]
    if N==1, baseSnapshots=ref; pert=refPert;
    else
        base=loadrun(sprintf('unperturbed_N%d_200to300.mat',N)); baseSnapshots=base.snapshots;
        pert=loadrun(sprintf('perturbed_N%d_eps1e6_200to300.mat',N));
    end
    energy=zeros(numel(times),1); relativeAmplitude=energy; responseError=energy; baseError=energy;
    pressureError=energy;
    for j=1:numel(times)
        response=velocity(pert.snapshots(:,j))-velocity(baseSnapshots(:,j));
        energy(j)=pi*m.c.rho*(response'*response);
        relativeAmplitude(j)=norm(response)/norm(velocity(baseSnapshots(:,j)));
        responseError(j)=norm(response-refResponse(:,j))/max(norm(refResponse(:,j)),realmin);
        baseError(j)=tornado_error(m,baseSnapshots(:,j),ref(:,j));
        if N>1
            pressureError(j)=norm(base.pressureSnapshots(:,j)-reference.pressureSnapshots(:,index(j)))/...
                norm(reference.pressureSnapshots(:,index(j)));
        end
    end
    gain=energy/energy(1);
    history=table(times,energy,gain,relativeAmplitude,baseError,responseError,pressureError,...
        'VariableNames',{'Time_s','DisturbanceEnergy_J','EnergyGain','RelativeDisturbanceAmplitude',...
        'BaseVelocityError','DisturbanceResponseErrorNS','BasePressureError'});
    writetable(history,fullfile(outputDir,sprintf('paired_response_N%d.csv',N)));
    summary.paired(N).history=history;
    rows(end+1,:)={N,max(baseError),baseError(end),max(gain),gain(end),...
        max(responseError),responseError(end),max(pressureError)};
end
summary.pairedSummary=cell2table(rows,'VariableNames',{'N','MaximumBaseVelocityError',...
    'FinalBaseVelocityError','MaximumEnergyGain','FinalEnergyGain','MaximumResponseError',...
    'FinalResponseError','MaximumPressureError'});
writetable(summary.pairedSummary,fullfile(outputDir,'paired_summary.csv'));
large=loadrun('perturbed_N1_eps1e4_200to300.mat'); scaledError=zeros(numel(times),1); largeEnergy=scaledError;
for j=1:numel(times)
    response=velocity(large.snapshots(:,j))-velocity(ref(:,j));
    scaledError(j)=norm(response/100-refResponse(:,j))/max(smallNorm(j),realmin);
    largeEnergy(j)=pi*m.c.rho*(response'*response);
end
amplitude=table(times,smallEnergy/smallEnergy(1),largeEnergy/largeEnergy(1),scaledError,...
    'VariableNames',{'Time_s','EnergyGainEps1e6','EnergyGainEps1e4','ScaledResponseDifference'});
writetable(amplitude,fullfile(outputDir,'amplitude_check.csv'));
summary.amplitudeHistory=amplitude; summary.maximumScaledResponseDifference=max(scaledError);
fig=figure('Visible','off','Color','w','Position',[80 80 1100 430]); tiledlayout(1,2);
nexttile; semilogy(times-200,[smallEnergy/smallEnergy(1),largeEnergy/largeEnergy(1)]); grid on;
xlabel('Time since seed (s)'); ylabel('Energy gain'); title('Amplitude check, N=1'); legend('epsilon=10^{-6}','epsilon=10^{-4}');
nexttile; plot(times-200,100*scaledError); grid on; xlabel('Time since seed (s)'); ylabel('Scaled response difference (%)');
title('Large response / 100 compared with small response');
exportgraphics(fig,fullfile(outputDir,'perturbation_amplitude_check.png'),'Resolution',170); close(fig);
wrapped.config=m.c; wrapped.reference=reference;
[circulation,~,~,~]=tornado_circulation_history(wrapped);
lag=10; change=nan(numel(reference.t),1);
for j=lag+1:numel(reference.t)
    change(j)=tornado_error(m,reference.snapshots(:,j),reference.snapshots(:,j-lag));
end
history=table(reference.t,reference.kineticEnergy,reference.maxSwirl,reference.pressureMin,...
    reference.pressureMax,change,circulation.InnerMinimumPsi,reference.divergenceInf,...
    'VariableNames',{'Time_s','KineticEnergy_J','MaximumSwirl_mps','MinimumPressure_Pa',...
    'MaximumPressure_Pa','VelocityChange10s','InnerMinimumPsi','DivergenceInfinity'});
writetable(history,fullfile(outputDir,'reference_long_history.csv'));
rows={};
for range=[200 250;250 300;500 550;550 600]'
    chosen=reference.t>=range(1) & reference.t<=range(2);
    first=find(chosen,1); last=find(chosen,1,'last');
    rows(end+1,:)={range(1),range(2),mean(reference.kineticEnergy(chosen)),std(reference.kineticEnergy(chosen)),...
        (reference.kineticEnergy(last)-reference.kineticEnergy(first))/reference.kineticEnergy(first),...
        mean(reference.maxSwirl(chosen)),std(reference.maxSwirl(chosen)),...
        tornado_error(m,reference.snapshots(:,last),reference.snapshots(:,first)),mean(change(chosen),'omitnan')};
end
summary.windowStatistics=cell2table(rows,'VariableNames',{'Start_s','End_s','MeanEnergy_J',...
    'EnergyStd_J','EnergyEndToStartChange','MeanMaxSwirl_mps','MaxSwirlStd_mps',...
    'VelocityEndToStartChange','Mean10sVelocityChange'});
writetable(summary.windowStatistics,fullfile(outputDir,'reference_window_statistics.csv'));
summary.referenceFinalSwirl=reference.maxSwirl(end); summary.referenceMaximumRateDt=reference.maximumRateDt;
summary.referenceMaximumDivergence=max(reference.divergenceInf);
summary.referenceMaximumFluxError=max(reference.fluxRelativeError);
f=tornado_fields(m,reference.final);
fig=figure('Visible','off','Color','w','Position',[80 80 1100 800]); tiledlayout(2,2);
nexttile; contourf(m.r,m.z,f.utheta,30,'LineStyle','none'); colorbar; title('Swirl at 600 s (m/s)');
nexttile; contourf(m.r,m.z,reshape(reference.pressure,m.c.Nz,m.c.Nr),30,'LineStyle','none'); colorbar; title('Gauge pressure at 600 s (Pa)');
nexttile; contour(m.rf,m.zf,cumsum([zeros(m.c.Nz+1,1),f.uz.*m.r*m.dr],2),30); colorbar;
xlim([0 3]); ylim([0 4]); title('Inner meridional streamfunction at 600 s');
seedFields=tornado_fields(m,setup.initialPerturbation); zero=tornado_fields(m,zeros(m.ny,1));
seedMagnitude=sqrt((seedFields.uzCell-zero.uzCell).^2+(seedFields.urCell-zero.urCell).^2+seedFields.utheta.^2);
nexttile; contourf(m.r,m.z,seedMagnitude,20,'LineStyle','none'); colorbar;
xlim([0 2.2]); ylim([0 3.2]); title('Initial disturbance speed at 200 s (m/s)');
axesList=findall(fig,'Type','axes'); for ax=axesList', xlabel(ax,'r (m)'); ylabel(ax,'z (m)'); end
exportgraphics(fig,fullfile(outputDir,'final_fields_and_initial_disturbance.png'),'Resolution',170); close(fig);
fig=figure('Visible','off','Color','w','Position',[80 80 1100 800]); tiledlayout(2,2);
nexttile; plot(reference.t,reference.kineticEnergy); ylabel('Kinetic energy (J)');
nexttile; plot(reference.t,reference.maxSwirl); ylabel('Maximum |u_theta| (m/s)');
nexttile; semilogy(reference.t,change); ylabel('Relative velocity change over 10 s');
nexttile; plot(reference.t,circulation.InnerMinimumPsi); ylabel('Minimum inner psi (m^3/s)');
axesList=findall(fig,'Type','axes'); for ax=axesList', grid(ax,'on'); xlabel(ax,'Time (s)'); end
exportgraphics(fig,fullfile(outputDir,'long_reference_diagnostics.png'),'Resolution',170); close(fig);
if isfile(fullfile(outputDir,'restarted_carleman_window050ms_perturbed1.mat'))
    b=loadrun('restarted_carleman_window050ms_perturbed0.mat'); p=loadrun('restarted_carleman_window050ms_perturbed1.mat');
    e=zeros(11,1); gain=e;
    for j=1:11
        response=velocity(p.snapshots(:,j))-velocity(b.snapshots(:,j));
        e(j)=norm(response-refResponse(:,j))/norm(refResponse(:,j));
        gain(j)=pi*m.c.rho*(response'*response)/smallEnergy(1);
    end
    summary.carlemanResponse=table(b.t,e,gain,'VariableNames',{'Time_s','ResponseErrorNS','EnergyGain'});
    writetable(summary.carlemanResponse,fullfile(outputDir,'restarted_carleman_response.csv'));
    b2=loadrun('restarted_carleman_window100ms_perturbed0.mat');
    summary.carlemanSummary=table([.05;.1],[max(b.snapshotError);max(b2.snapshotError)],...
        [b.snapshotError(end);b2.snapshotError(end)],...
        [b.maxBranchViolationCount;b2.maxBranchViolationCount],...
        [b.maxBranchViolationSpeed;b2.maxBranchViolationSpeed],...
        'VariableNames',{'Window_s','MaximumVelocityErrorNS','FinalVelocityErrorNS',...
        'MaximumEndpointSignViolationCount','MaximumEndpointViolatingSpeed_mps'});
    writetable(summary.carlemanSummary,fullfile(outputDir,'restarted_carleman_summary.csv'));
end
plot_tornado_perturbation_tables(outputDir);
save(fullfile(outputDir,'analysis_summary.mat'),'summary','-v7');
disp(summary.pairedSummary); disp(summary.windowStatistics);
if isfield(summary,'carlemanSummary'), disp(summary.carlemanSummary); end
fprintf('Maximum scaled-amplitude response difference: %.8g\n',summary.maximumScaledResponseDifference);
fprintf('Maximum reference divergence: %.8g; flux error: %.8g; rate*dt: %.8g\n',...
    summary.referenceMaximumDivergence,summary.referenceMaximumFluxError,summary.referenceMaximumRateDt);
    function run=loadrun(name)
        s=load(fullfile(outputDir,name),'run'); run=s.run;
    end
    function v=velocity(y)
        f=tornado_fields(m,y); w=sqrt(m.vol);
        v=[w.*f.uzCell(:);w.*f.urCell(:);w.*f.utheta(:)];
    end
end
