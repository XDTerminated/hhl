function plot_tornado_inlet_profile(c,outputDir)
%PLOT_TORNADO_INLET_PROFILE Continuous inlet laws and applied face samples.
if ~isfolder(outputDir), mkdir(outputDir); end
z=sort(unique([linspace(0,c.h,601),c.udfReferenceHeight*c.udfLengthScale]));
z=z(z<=c.h); [u,w]=tornado_inlet_profile(c,z);
[~,zc]=tornado_axial_grid(c); zs=zc(zc<c.h);
[us,ws]=tornado_inlet_profile(c,zs);
fig=figure('Visible','off','Color','w','Position',[80 80 1000 650]);
tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
fields={u,w}; samples={us,ws}; constants=[c.urIn,c.uthetaIn];
names={'Radial inlet velocity (m/s)','Tangential inlet velocity (m/s)'};
for j=1:2
    ax=nexttile; plot(ax,fields{j},z,'b-','LineWidth',1.4); hold(ax,'on');
    plot(ax,samples{j},zs,'bo','MarkerSize',4);
    plot(ax,[constants(j),constants(j)],[0,c.h],'--','Color',[.6 .2 .2],'LineWidth',1.1);
    xlabel(ax,names{j},'Color','k'); ylabel(ax,'Height, z (m)','Color','k');
    grid(ax,'on'); ylim(ax,[0,c.h]); set(ax,'Color','w','XColor','k','YColor','k');
    lg=legend(ax,'Profile','Applied face-centre samples','Previous constant value','Location','best');
    set(lg,'Color','w','TextColor','k');
end
sgtitle(fig,'Scaled UDF inlet: radial and tangential components; axial inlet velocity = 0','Color','k');
exportgraphics(fig,fullfile(outputDir,'inlet_profiles.png'),'Resolution',170,'BackgroundColor','white');
savefig(fig,fullfile(outputDir,'inlet_profiles.fig')); close(fig);
end
