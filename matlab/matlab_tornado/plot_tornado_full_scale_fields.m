function plot_tornado_full_scale_fields(m,y,p,study,outDir)
%PLOT_TORNADO_FULL_SCALE_FIELDS Physical fields and the scaled localized seed.
f=tornado_fields(m,y); psi=[zeros(m.c.Nz+1,1),cumsum(f.uz.*m.r*m.dr,2)];
roi=m.zf<=400 & m.rf<=300; lo=min(psi(roi)); hi=max(psi(roi));
levels=unique([linspace(lo,hi,24),linspace(min(lo,0),0,9),0]);
fig=figure('Visible','off','Color','w','Position',[80 80 1150 850]); tiledlayout(2,2,'Padding','loose','TileSpacing','loose');
nexttile; contourf(m.r,m.z,f.utheta,30,'LineStyle','none'); colorbar; title('Tangential velocity at 600 s (m/s)');
nexttile; contourf(m.r,m.z,reshape(p,m.c.Nz,m.c.Nr),30,'LineStyle','none'); colorbar; title('Gauge pressure at 600 s (Pa)');
nexttile; contour(m.rf,m.zf,psi,levels); hold on; contour(m.rf,m.zf,psi,[0 0],'k','LineWidth',1.3);
colorbar; xlim([0 300]); ylim([0 400]); title('Inner streamfunction (m^3/s); black: psi=0');
seed=tornado_fields(m,study.initialPerturbation); zero=tornado_fields(m,zeros(m.ny,1));
mag=sqrt((seed.uzCell-zero.uzCell).^2+(seed.urCell-zero.urCell).^2+seed.utheta.^2);
nexttile; contourf(m.r,m.z,mag,20,'LineStyle','none'); colorbar;
xlim([0 220]); ylim([0 320]); title('Initial disturbance speed at 400 s (m/s)');
for ax=findall(fig,'Type','axes')', xlabel(ax,'r (m)'); ylabel(ax,'z (m)'); end
drawnow; set(fig,'PaperPositionMode','auto');
print(fig,fullfile(outDir,'final_fields_and_seed.png'),'-dpng','-r170'); close(fig);
end
