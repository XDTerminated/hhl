function plot_tornado_full_scale_tables(outDir)
%PLOT_TORNADO_FULL_SCALE_TABLES Histories from saved CSV tables, no solver build.
names={'N5','N10','Carleman100ms'}; h=cell(1,3);
for k=1:3, h{k}=readtable(fullfile(outDir,[names{k} '_error_history.csv'])); end
t=h{1}.Elapsed_s; velocity=[]; rms=[]; current=[]; initial=[]; energy=[];
for k=1:3
    velocity(:,k)=h{k}.BaseVelocityError; rms(:,k)=h{k}.VelocityTimeRMS;
    current(:,k)=h{k}.ResponseErrorCurrent; initial(:,k)=h{k}.ResponseErrorInitial;
    energy(:,k)=h{k}.EnergyGain;
end
labels={'Frozen N=5','Frozen N=10','Carleman 0.10 s'};
fig=figure('Visible','off','Color','w','Position',[80 80 1150 800]); tiledlayout(2,2,'Padding','loose','TileSpacing','loose');
nexttile; semilogy(t,positive(100*velocity)); ylabel('Velocity difference (%)'); title('Instantaneous error against N=1'); legend(labels,'Location','best');
nexttile; semilogy(t,positive(100*rms)); ylabel('Time RMS velocity difference (%)'); title('Time RMS since 400 s'); legend(labels,'Location','best');
nexttile; plot(t,100*current); ylabel('Disturbance-field difference (%)'); title('Error / current reference disturbance'); legend(labels,'Location','best');
nexttile; plot(t,100*initial); ylabel('Difference / initial disturbance (%)'); title('Error with fixed initial denominator'); legend(labels,'Location','best');
for ax=findall(fig,'Type','axes')', grid(ax,'on'); xlabel(ax,'Elapsed time since 400 s (s)'); end
finish(fig,'scheme_errors.png');
r=readtable(fullfile(outDir,'reference_history.csv'));
fig=figure('Visible','off','Color','w','Position',[80 80 1150 800]); tiledlayout(2,2,'Padding','loose','TileSpacing','loose');
nexttile; plot(r.Time_s,r.MaximumSwirl_mps); ylabel('Maximum |u_theta| (m/s)'); title('Full-scale non-frozen reference');
nexttile; plot(r.Time_s,r.KineticEnergy_J); ylabel('Kinetic energy (J)'); title('Reference energy');
nexttile; semilogy(r.Time_s,r.VelocityChange20s); ylabel('Relative velocity change over 20 s'); title('Evolution of the reference state');
nexttile; plot(r.Time_s,r.InnerMinimumPsi); ylabel('Minimum inner psi (m^3/s)'); title('Inner meridional circulation');
for ax=findall(fig,'Type','axes')', grid(ax,'on'); xlabel(ax,'Physical time (s)'); end
finish(fig,'reference_evolution.png');
ref=readtable(fullfile(outDir,'N1_error_history.csv')); a=readtable(fullfile(outDir,'amplitude_check.csv'));
fig=figure('Visible','off','Color','w','Position',[80 80 1150 800]); tiledlayout(2,2,'Padding','loose','TileSpacing','loose');
nexttile; semilogy(t,[ref.EnergyGain,energy]); ylabel('Disturbance energy / initial energy'); title('Paired disturbance evolution'); legend([{'N=1'},labels],'Location','best');
nexttile; semilogy(t,ref.ReferenceRelativeAmplitude); ylabel('Disturbance / base velocity norm'); title('Reference disturbance magnitude');
nexttile; plot(t,100*a.ScaledResponseErrorCurrent); ylabel('Scaled-response difference (%)'); title('Two-amplitude check / current response');
nexttile; plot(t,100*a.ScaledResponseErrorInitial); ylabel('Difference / initial disturbance (%)'); title('Two-amplitude check, fixed denominator');
for ax=findall(fig,'Type','axes')', grid(ax,'on'); xlabel(ax,'Elapsed time since 400 s (s)'); end
finish(fig,'disturbance_evolution.png');
    function a=positive(a), a(a<=0)=NaN; end
    function finish(fig,name)
        drawnow; set(fig,'PaperPositionMode','auto');
        print(fig,fullfile(outDir,name),'-dpng','-r170'); close(fig);
    end
end
