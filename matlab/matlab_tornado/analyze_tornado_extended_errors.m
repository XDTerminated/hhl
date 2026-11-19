function summary=analyze_tornado_extended_errors(m,oldDir,outDir)
%ANALYZE_TORNADO_EXTENDED_ERRORS Instantaneous, running-maximum and RMS errors.
s=load(fullfile(oldDir,'reference_N1_200to600.mat'),'run'); reference=s.run;
refPert=joined('perturbed_N1_eps1e6',300,600);
times=reference.t; n=numel(times); B=zeros(n,1); D=B;
for j=1:n
    v=velocity(reference.snapshots(:,j));
    d=velocity(refPert.snapshots(:,j))-v; B(j)=norm(v); D(j)=norm(d);
end
D0=D(1); summary.initialDisturbanceNorm=D0;
summary.times=times; summary.referenceDisturbanceRelativeAmplitude=D./B;
frozenRows={}; checkpoints={};
for N=[1 5 10]
    if N==1, base=reference; pert=refPert;
    else
        base=joined(sprintf('unperturbed_N%d',N),300,600);
        pert=joined(sprintf('perturbed_N%d_eps1e6',N),300,600);
    end
    h=compare(base,pert,reference,refPert);
    writetable(h,fullfile(outDir,sprintf('frozen_N%d_error_history.csv',N)));
    frozenRows(end+1,:)={N,max(h.BaseVelocityError),h.BaseVelocityError(end),...
        h.VelocityTimeRMS(end),max(h.BasePressureError),max(h.ResponseErrorCurrent),...
        h.ResponseErrorCurrent(end),max(h.ResponseErrorInitial),h.ResponseErrorInitial(end),...
        max(h.EnergyGain),h.EnergyGain(end)};
    chosen=ismember(h.Time_s,[200 210 225 250 300 350 400 500 600]);
    cp=h(chosen,:); cp.Scheme=repmat(string(sprintf('Frozen N=%d',N)),height(cp),1);
    checkpoints{end+1}=cp;
end
summary.frozen=cell2table(frozenRows,'VariableNames',{'N','MaximumBaseVelocityError',...
    'FinalBaseVelocityError','VelocityTimeRMS','MaximumBasePressureError',...
    'MaximumResponseErrorCurrent','FinalResponseErrorCurrent','MaximumResponseErrorInitial',...
    'FinalResponseErrorInitial','PeakEnergyGain','FinalEnergyGain'});
writetable(summary.frozen,fullfile(outDir,'frozen_summary.csv'));
writetable(vertcat(checkpoints{:}),fullfile(outDir,'frozen_error_checkpoints.csv'));
% Larger-amplitude reference, carried forward from its own 300 s state.
large=joined('perturbed_N1_eps1e4',300,600); scaledError=zeros(n,1); scaledErrorInitial=scaledError;
for j=1:n
    v=velocity(reference.snapshots(:,j));
    small=velocity(refPert.snapshots(:,j))-v; big=velocity(large.snapshots(:,j))-v;
    diff=norm(big/100-small); scaledError(j)=diff/max(D(j),realmin); scaledErrorInitial(j)=diff/D0;
end
amplitude=table(times,D./B,(D/D0).^2,scaledError,scaledErrorInitial,...
    'VariableNames',{'Time_s','ReferenceRelativeAmplitude','ReferenceEnergyGain',...
    'ScaledResponseErrorCurrent','ScaledResponseErrorInitial'});
writetable(amplitude,fullfile(outDir,'extended_amplitude_check.csv'));
summary.maximumAmplitudeCheckCurrent=max(scaledError);
summary.finalAmplitudeCheckCurrent=scaledError(end);
summary.maximumAmplitudeCheckInitial=max(scaledErrorInitial);
% Carleman continues at completed local-window boundaries, with no NS reset.
carRows={}; checkpoints={};
for window=[.05 .1]
    name=sprintf('restarted_carleman_window%03dms_perturbed0',round(window*1000));
    base=carjoined(name); pert=[];
    if window==.05, pert=carjoined('restarted_carleman_window050ms_perturbed1'); end
    h=compare(base,pert,reference,refPert);
    writetable(h,fullfile(outDir,sprintf('carleman_window%03dms_error_history.csv',round(1000*window))));
    carRows(end+1,:)={window,max(h.BaseVelocityError),h.BaseVelocityError(end),h.VelocityTimeRMS(end),...
        max(h.ResponseErrorCurrent),h.ResponseErrorCurrent(end),...
        max(h.ResponseErrorInitial),h.ResponseErrorInitial(end)};
    chosen=ismember(h.Time_s,[200 210 225 250 275 300]);
    cp=h(chosen,:); cp.Scheme=repmat(string(sprintf('Carleman window=%.2f s',window)),height(cp),1);
    checkpoints{end+1}=cp;
end
summary.carleman=cell2table(carRows,'VariableNames',{'Window_s','MaximumBaseVelocityError',...
    'FinalBaseVelocityError','VelocityTimeRMS','MaximumResponseErrorCurrent',...
    'FinalResponseErrorCurrent','MaximumResponseErrorInitial','FinalResponseErrorInitial'});
writetable(summary.carleman,fullfile(outDir,'carleman_summary.csv'));
writetable(vertcat(checkpoints{:}),fullfile(outDir,'carleman_error_checkpoints.csv'));
save(fullfile(outDir,'extended_analysis_summary.mat'),'summary','-v7');
plot_tornado_extended_errors(outDir);
disp(summary.frozen); disp(summary.carleman);
fprintf('Amplitude check maximum/current end: %.8g %.8g; initial-normalized max %.8g\n',...
    summary.maximumAmplitudeCheckCurrent,summary.finalAmplitudeCheckCurrent,summary.maximumAmplitudeCheckInitial);
    function h=compare(base,pert,reference,refPert)
        t=base.t; count=numel(t); velocityError=zeros(count,1); pressureError=nan(count,1);
        componentError=zeros(count,3);
        responseCurrent=pressureError; responseInitial=pressureError; responseGlobal=pressureError;
        gain=pressureError; referenceGain=pressureError; relativeAmp=pressureError;
        for k=1:count
            ix=find(abs(reference.t-t(k))<1e-8,1); assert(~isempty(ix));
            v=velocity(reference.snapshots(:,ix)); u=velocity(base.snapshots(:,k));
            velocityError(k)=norm(u-v)/norm(v);
            for component=1:3
                cells=(component-1)*m.np+(1:m.np);
                componentError(k,component)=norm(u(cells)-v(cells))/max(norm(v(cells)),realmin);
            end
            if isfield(base,'pressureSnapshots')
                pressureError(k)=norm(base.pressureSnapshots(:,k)-reference.pressureSnapshots(:,ix))/...
                    norm(reference.pressureSnapshots(:,ix));
            end
            if ~isempty(pert)
                dr=velocity(refPert.snapshots(:,ix))-v;
                d=velocity(pert.snapshots(:,k))-u;
                error=norm(d-dr);
                responseCurrent(k)=error/max(norm(dr),realmin);
                responseInitial(k)=error/D0; responseGlobal(k)=error/norm(v);
                gain(k)=(norm(d)/D0)^2; referenceGain(k)=(norm(dr)/D0)^2;
                relativeAmp(k)=norm(dr)/norm(v);
            end
        end
        elapsed=t-t(1); rms=zeros(size(t)); valid=elapsed>0;
        area=cumtrapz(t,velocityError.^2); rms(valid)=sqrt(area(valid)./elapsed(valid));
        responseRMS=nan(size(t)); area=cumtrapz(t,responseInitial.^2);
        responseRMS(valid)=sqrt(area(valid)./elapsed(valid));
        if ~isempty(pert), responseRMS(1)=0; end
        h=table(t,elapsed,velocityError,cummax(velocityError),rms,pressureError,...
            responseCurrent,responseInitial,responseGlobal,responseRMS,gain,referenceGain,relativeAmp,...
            componentError(:,1),componentError(:,2),componentError(:,3),...
            'VariableNames',{'Time_s','Elapsed_s','BaseVelocityError','RunningMaxVelocityError',...
            'VelocityTimeRMS','BasePressureError','ResponseErrorCurrent','ResponseErrorInitial',...
            'ResponseErrorGlobal','ResponseTimeRMSInitial','EnergyGain','ReferenceEnergyGain',...
            'ReferenceRelativeAmplitude','AxialVelocityError','RadialVelocityError','TangentialVelocityError'});
    end
    function run=joined(name,t0,t1)
        a=load(fullfile(oldDir,[name '_200to300.mat']),'run');
        b=load(fullfile(outDir,sprintf('%s_%dto%d.mat',name,t0,t1)),'run');
        run=join(a.run,b.run);
    end
    function run=carjoined(name)
        a=load(fullfile(oldDir,[name '.mat']),'run');
        b=load(fullfile(outDir,[name '_210to300.mat']),'run'); run=join(a.run,b.run);
    end
    function a=join(a,b)
        assert(strcmp(b.status,'complete') && abs(a.t(end)-b.t(1))<1e-8);
        assert(norm(a.final-b.initialVelocity)/max(norm(a.final),eps)<1e-14,'Restart changed the state.');
        a.snapshots=[a.snapshots,b.snapshots(:,2:end)]; a.t=[a.t;b.t(2:end)];
        if isfield(a,'pressureSnapshots'), a.pressureSnapshots=[a.pressureSnapshots,b.pressureSnapshots(:,2:end)]; end
        a.final=b.final; a.endTime=b.endTime;
    end
    function v=velocity(y)
        f=tornado_fields(m,y); w=sqrt(m.vol);
        v=[w.*f.uzCell(:);w.*f.urCell(:);w.*f.utheta(:)];
    end
end
