function plot_tornado_ground_mesh(c,outputDir)
%PLOT_TORNADO_GROUND_MESH Axial spacing and the lower-region mesh.
[zf,z,dz]=tornado_axial_grid(c);
fig=figure('Visible','off','Color','w','Position',[80 80 1050 650]);
ax=axes(fig,'Position',[.08 .13 .36 .78]);
plot(ax,dz,z,'b-','LineWidth',1.3); hold(ax,'on');
plot(ax,[c.H/c.Nz,c.H/c.Nz],[0,c.H],'k--','LineWidth',1.1);
yline(ax,c.h,':','Color',[.3 .3 .3]); grid(ax,'on'); ylim(ax,[0 c.H]);
xlabel(ax,'Axial cell width, \Delta z (m)','Color','k'); ylabel(ax,'Height, z (m)','Color','k');
title(ax,'Axial spacing','Color','k'); set(ax,'Color','w','XColor','k','YColor','k');
lg=legend(ax,'Ground refined','Uniform baseline','Location','best'); set(lg,'Color','w','TextColor','k');
ax=axes(fig,'Position',[.58 .13 .35 .78]); hold(ax,'on');
for h=zf(zf<=3)', plot(ax,[0 2],[h h],'Color',[.5 .6 .8]); end
for r=0:c.R/c.Nr:2, plot(ax,[r r],[0 3],'Color',[.5 .6 .8]); end
axis(ax,'equal'); xlim(ax,[0 2]); ylim(ax,[0 3]);
set(ax,'Color','w','XColor','k','YColor','k');
xlabel(ax,'r (m)','Color','k'); ylabel(ax,'z (m)','Color','k'); title(ax,'Lower inner mesh','Color','k');
exportgraphics(fig,fullfile(outputDir,'ground_refined_mesh.png'),'Resolution',170,'BackgroundColor','white'); close(fig);
end
