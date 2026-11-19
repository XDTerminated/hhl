function plot_tornado_perturbation_tables(outputDir)
%PLOT_TORNADO_PERTURBATION_TABLES Replot diagnostics without building operators.
N=[1 5 10]; gain=[]; base=[]; response=[]; amplitude=[];
for j=1:3
    h=readtable(fullfile(outputDir,sprintf('paired_response_N%d.csv',N(j))));
    gain(:,j)=h.EnergyGain; base(:,j)=h.BaseVelocityError;
    response(:,j)=h.DisturbanceResponseErrorNS; amplitude(:,j)=h.RelativeDisturbanceAmplitude;
end
t=h.Time_s-200; base(base==0)=NaN;
fig=figure('Visible','off','Color','w','Position',[80 80 1150 800]); tiledlayout(2,2,'TileSpacing','compact');
nexttile; semilogy(t,gain); title('Paired disturbance energy / initial energy'); ylabel('Energy gain'); legend('N=1','N=5','N=10');
nexttile; semilogy(t,base(:,2:3)); title('Undisturbed frozen trajectory vs N=1'); ylabel('Relative velocity difference'); legend('N=5','N=10');
nexttile; plot(t,100*response); title('Disturbance response vs N=1'); ylabel('Relative response difference (%)'); legend('N=1','N=5','N=10');
nexttile; semilogy(t,amplitude); title('Disturbance / instantaneous base velocity norm'); ylabel('Relative amplitude'); legend('N=1','N=5','N=10');
for ax=findall(fig,'Type','axes')', grid(ax,'on'); xlabel(ax,'Time since seed (s)'); end
exportgraphics(fig,fullfile(outputDir,'paired_disturbance_growth.png'),'Resolution',170); close(fig);
if ~isfile(fullfile(outputDir,'restarted_carleman_response.csv')), return; end
p=readtable(fullfile(outputDir,'restarted_carleman_response.csv'));
historyFile=fullfile(outputDir,'restarted_carleman_velocity_history.csv');
if isfile(fullfile(outputDir,'restarted_carleman_window050ms_perturbed0.mat'))
    errors=[];
    for j=1:2
        ms=[50 100]; s=load(fullfile(outputDir,sprintf('restarted_carleman_window%03dms_perturbed0.mat',ms(j))),'run');
        errors(:,j)=s.run.snapshotError;
    end
    history=table(p.Time_s,errors(:,1),errors(:,2),'VariableNames',{'Time_s','Window050msErrorNS','Window100msErrorNS'});
    writetable(history,historyFile);
else
    history=readtable(historyFile); errors=[history.Window050msErrorNS,history.Window100msErrorNS];
end
errors(errors==0)=NaN;
fig=figure('Visible','off','Color','w','Position',[80 80 1100 430]); tiledlayout(1,2);
nexttile; semilogy(p.Time_s-200,errors); grid on; xlabel('Elapsed time (s)'); ylabel('Relative velocity difference');
legend('0.05 s windows','0.10 s windows'); title('Restarted order-2 Carleman vs N=1');
nexttile; plot(p.Time_s-200,100*p.ResponseErrorNS); grid on; xlabel('Time since seed (s)');
ylabel('Disturbance response difference (%)'); title('0.05 s windows: paired disturbance vs N=1');
exportgraphics(fig,fullfile(outputDir,'restarted_carleman_comparison.png'),'Resolution',170); close(fig);
end
