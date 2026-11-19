function plot_tornado_explicit_implicit(outDir)
%PLOT_TORNADO_EXPLICIT_IMPLICIT Redraw comparison figures from numerical tables.
colors=[0 .35 .7;.85 .32 .08;.45 .2 .65]; fig=figure('Visible','off','Color','w','Position',[80 80 1200 850]);
tiledlayout(2,2,'TileSpacing','loose','Padding','loose'); ax1=nexttile; ax2=nexttile; ax3=nexttile; ax4=nexttile;
for ax=[ax1 ax2 ax3 ax4], hold(ax,'on'); end
for k=1:3
    Ns=[1 5 10]; N=Ns(k);
    for method={'explicit','implicit'}
        name=method{1}; h=readtable(fullfile(outDir,sprintf('%s_dt005000us_N%02d_history.csv',name,N)));
        if strcmp(name,'explicit'), style='-'; else, style='--'; end
        label=sprintf('%s N=%d',name,N);
        plot(ax1,h.Elapsed_s,100*h.VelocityErrorFine,style,'Color',colors(k,:),'DisplayName',label);
        plot(ax2,h.Elapsed_s,100*h.ResponseErrorFineCurrent,style,'Color',colors(k,:),'DisplayName',label);
        plot(ax3,h.Elapsed_s,h.EnergyGain,style,'Color',colors(k,:),'DisplayName',label);
        if N>1, plot(ax4,h.Elapsed_s,100*h.FreezingResponseErrorOwnN1,style,'Color',colors(k,:),'DisplayName',label); end
    end
end
plot(ax3,h.Elapsed_s,h.ReferenceEnergyGain,'k:','LineWidth',1.4,'DisplayName','Finer reference');
title(ax1,'Bulk velocity vs finer-time reference'); ylabel(ax1,'Relative difference (%)');
title(ax2,'Paired disturbance vs finer-time reference'); ylabel(ax2,'Relative disturbance difference (%)');
title(ax3,'Disturbance energy amplification'); ylabel(ax3,'Energy / initial disturbance energy');
title(ax4,'Additional freezing effect within each method'); ylabel(ax4,'Disturbance difference from own N=1 (%)');
for ax=[ax1 ax2 ax3 ax4], grid(ax,'on'); xlabel(ax,'Elapsed time since 200 s (s)'); legend(ax,'Location','best','FontSize',8); end
legend(ax3,'Location','northwest','FontSize',7.5);
finish(fig,'same_step_explicit_implicit.png');
fig=figure('Visible','off','Color','w','Position',[80 80 1200 850]); tiledlayout(2,2,'TileSpacing','loose','Padding','loose');
ax1=nexttile; ax2=nexttile; ax3=nexttile; ax4=nexttile;
for ax=[ax1 ax2 ax3 ax4], hold(ax,'on'); end
for k=1:3
    dts=[.005 .01 .02]; dt=dts(k);
    for method={'explicit','implicit'}
        name=method{1}; h=readtable(fullfile(outDir,sprintf('%s_dt%06dus_N01_history.csv',name,round(dt*1e6))));
        if strcmp(name,'explicit'), style='-'; else, style='--'; end
        label=sprintf('%s dt=%.3g',name,dt);
        plot(ax1,h.Elapsed_s,100*h.VelocityErrorFine,style,'Color',colors(k,:),'DisplayName',label);
        plot(ax2,h.Elapsed_s,100*h.ResponseErrorFineCurrent,style,'Color',colors(k,:),'DisplayName',label);
        plot(ax3,h.Elapsed_s,h.EnergyGain,style,'Color',colors(k,:),'DisplayName',label);
    end
end
plot(ax3,h.Elapsed_s,h.ReferenceEnergyGain,'k:','LineWidth',1.4,'DisplayName','Finer reference');
h=readtable(fullfile(outDir,'reference_refinement.csv'));
bulk=h.VelocityErrorFine; disturbance=h.ResponseErrorFineCurrent;
bulk(bulk==0)=NaN; disturbance(disturbance==0)=NaN;
plot(ax4,h.Elapsed_s,100*bulk,'DisplayName','Bulk velocity');
plot(ax4,h.Elapsed_s,100*disturbance,'DisplayName','Disturbance response'); set(ax4,'YScale','log');
title(ax1,'N=1: time-step sensitivity of bulk velocity'); ylabel(ax1,'Relative difference (%)');
title(ax2,'N=1: time-step sensitivity of disturbance'); ylabel(ax2,'Relative disturbance difference (%)');
title(ax3,'N=1: disturbance energy histories'); ylabel(ax3,'Energy / initial disturbance energy');
title(ax4,'Reference sensitivity: dt=0.00125 vs 0.000625'); ylabel(ax4,'Relative difference (%)');
for ax=[ax1 ax2 ax3 ax4], grid(ax,'on'); xlabel(ax,'Elapsed time since 200 s (s)'); legend(ax,'Location','best','FontSize',8); end
legend(ax3,'Location','northwest','FontSize',7.5);
finish(fig,'time_step_explicit_implicit.png');
    function finish(fig,name)
        for ax=findall(fig,'Type','axes')'
            set(ax,'Color','w','XColor','k','YColor','k','GridColor',[.65 .65 .65],'FontSize',10);
            ax.Title.Color='k'; ax.XLabel.Color='k'; ax.YLabel.Color='k';
        end
        for leg=findall(fig,'Type','legend')'
            set(leg,'Color','w','TextColor','k','EdgeColor',[.5 .5 .5]);
        end
        for line=findall(fig,'Type','line')', line.LineWidth=max(1.2,line.LineWidth); end
        drawnow; set(fig,'PaperPositionMode','auto','InvertHardcopy','off');
        print(fig,fullfile(outDir,name),'-dpng','-r170'); close(fig);
    end
end
