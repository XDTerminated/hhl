function plot_tornado_extended_errors(outDir)
%PLOT_TORNADO_EXTENDED_ERRORS Plot stored numerical error histories.
Ns=[5 10]; h=cell(1,2);
for k=1:2, h{k}=readtable(fullfile(outDir,sprintf('frozen_N%d_error_history.csv',Ns(k)))); end
fig=figure('Visible','off','Color','w','Position',[80 80 1150 800]); tiledlayout(2,2,'TileSpacing','loose','Padding','loose');
nexttile; plot(h{1}.Elapsed_s,100*[h{1}.BaseVelocityError,h{2}.BaseVelocityError]);
ylabel('Velocity difference (%)'); title('Instantaneous bulk velocity error'); legend('N=5','N=10');
nexttile; plot(h{1}.Elapsed_s,100*[h{1}.RunningMaxVelocityError,h{2}.RunningMaxVelocityError]);
ylabel('Maximum velocity difference (%)'); title('Running maximum since 200 s'); legend('N=5','N=10');
nexttile; plot(h{1}.Elapsed_s,100*[h{1}.ResponseErrorCurrent,h{2}.ResponseErrorCurrent]);
ylabel('Disturbance-field difference (%)'); title('Error / current reference disturbance'); legend('N=5','N=10');
nexttile; plot(h{1}.Elapsed_s,100*[h{1}.ResponseErrorInitial,h{2}.ResponseErrorInitial]);
ylabel('Difference / initial disturbance (%)'); title('Error with a fixed initial denominator'); legend('N=5','N=10');
finish(fig,'frozen_error_accumulation.png');
a=readtable(fullfile(outDir,'carleman_window050ms_error_history.csv'));
b=readtable(fullfile(outDir,'carleman_window100ms_error_history.csv'));
fig=figure('Visible','off','Color','w','Position',[80 80 1150 800]); tiledlayout(2,2,'TileSpacing','loose','Padding','loose');
nexttile; semilogy(a.Elapsed_s,positive(100*[a.BaseVelocityError,b.BaseVelocityError]));
ylabel('Velocity difference (%)'); title('Restarted Carleman: instantaneous error'); legend('0.05 s','0.10 s');
nexttile; semilogy(a.Elapsed_s,positive(100*[a.VelocityTimeRMS,b.VelocityTimeRMS]));
ylabel('Time RMS velocity difference (%)'); title('Accumulated time RMS since 200 s'); legend('0.05 s','0.10 s');
nexttile; plot(a.Elapsed_s,100*a.ResponseErrorCurrent); ylabel('Disturbance difference (%)');
title('0.05 s windows: error / current disturbance');
nexttile; plot(a.Elapsed_s,100*a.ResponseErrorInitial); ylabel('Difference / initial disturbance (%)');
title('0.05 s windows: fixed initial denominator');
finish(fig,'carleman_error_accumulation.png');
r=readtable(fullfile(outDir,'extended_amplitude_check.csv'));
fig=figure('Visible','off','Color','w','Position',[80 80 1150 800]); tiledlayout(2,2,'TileSpacing','loose','Padding','loose');
nexttile; semilogy(r.Time_s-200,r.ReferenceEnergyGain); ylabel('Energy / initial disturbance energy'); title('N=1 disturbance energy');
nexttile; semilogy(r.Time_s-200,r.ReferenceRelativeAmplitude); ylabel('Disturbance / base velocity norm'); title('Magnitude of the reference disturbance');
nexttile; plot(r.Time_s-200,100*r.ScaledResponseErrorCurrent); ylabel('Scaled-response difference (%)'); title('Amplitude check / current disturbance');
nexttile; plot(r.Time_s-200,100*r.ScaledResponseErrorInitial); ylabel('Difference / initial disturbance (%)'); title('Amplitude check with fixed denominator');
finish(fig,'extended_disturbance_and_amplitude.png');
    function x=positive(x), x(x<=0)=NaN; end
    function finish(fig,name)
        for ax=findall(fig,'Type','axes')', grid(ax,'on'); xlabel(ax,'Elapsed time since 200 s (s)'); end
        drawnow;
        set(fig,'PaperPositionMode','auto');
        print(fig,fullfile(outDir,name),'-dpng','-r170'); close(fig);
    end
end
