function tornado_plot(m,results)
%TORNADO_PLOT Physical orientation: radial horizontal, axial vertical.
c=m.c; f=results.reference.finalFields;
colors=[0 .447 .741; .85 .325 .098; .466 .674 .188];
fig=figure('Visible','off','Color','w','Position',[100 100 1200 750]);
tiledlayout(2,2,'TileSpacing','compact');
nexttile;
if m.isUniformZ, imagesc(m.r,m.z,f.utheta); else, contourf(m.r,m.z,f.utheta,40,'LineStyle','none'); end
axis xy equal tight; colorbar;
xlabel('r (m)'); ylabel('z (m)'); title('Non-frozen tangential velocity (m/s)');
nexttile;
if m.isUniformZ, imagesc(m.r,m.z,reshape(results.reference.pressure,c.Nz,c.Nr));
else, contourf(m.r,m.z,reshape(results.reference.pressure,c.Nz,c.Nr),40,'LineStyle','none'); end
axis xy equal tight; colorbar; xlabel('r (m)'); ylabel('z (m)'); title('Gauge pressure relative to outlet (Pa)');
nexttile; sz=max(1,round(c.Nz/20)); sr=max(1,round(c.Nr/16));
quiver(m.r(1:sr:end),m.z(1:sz:end),f.urCell(1:sz:end,1:sr:end),f.uzCell(1:sz:end,1:sr:end));
axis equal tight; xlabel('r (m)'); ylabel('z (m)'); title('Radial and axial velocity');
nexttile; hold on;
hasFrozen=false;
for k=1:numel(results.frozen)
    a=results.frozen{k};
    if a.N==1, continue; end
    hasFrozen=true;
    valid=a.snapshotError>0;
    semilogy(a.snapshotSteps(valid)*c.dt,a.snapshotError(valid),...
        'Color',colors(1+mod(k-1,3),:),'DisplayName',sprintf('N=%d',a.N));
end
if hasFrozen
    set(gca,'YScale','log');
    grid on; xlabel('Time (s)'); ylabel('Relative velocity L2 difference');
    title('Against matched-grid non-frozen reference'); legend('Location','best');
else
    plot(results.reference.t,results.reference.maxSwirl,'LineWidth',1.2);
    grid on; xlabel('Time (s)'); ylabel('Maximum |u_\theta| (m/s)');
    title('Non-frozen reference: swirl development');
end
sgtitle(sprintf('Axisymmetric simulator, T=%g s; %s ground; %s inlet; %d x %d grid',...
    c.T,c.groundBC,c.inletProfile,c.Nz,c.Nr),'Color','black');
lightFigure(fig);
exportgraphics(fig,fullfile(c.outputDir,'vortex_and_freezing.png'),'Resolution',150,'BackgroundColor','white');
savefig(fig,fullfile(c.outputDir,'vortex_and_freezing.fig')); close(fig);
fig=figure('Visible','off','Color','w','Position',[100 100 1100 400]);
tiledlayout(1,2); nexttile; hold on;
for k=1:numel(results.frozen)
    a=results.frozen{k}; plot(a.t,a.maxSwirl,'Color',colors(1+mod(k-1,3),:),'DisplayName',sprintf('N=%d',a.N));
end
grid on; xlabel('Time (s)'); ylabel('Maximum |u_theta| (m/s)'); legend('Location','best');
nexttile; semilogy(results.reference.t,max(results.reference.fluxRelativeError,1e-18));
grid on; xlabel('Time (s)'); ylabel('Relative mass-flux mismatch');
lightFigure(fig);
exportgraphics(fig,fullfile(c.outputDir,'diagnostics.png'),'Resolution',150,'BackgroundColor','white'); close(fig);
end
function lightFigure(fig)
set(findall(fig,'Type','axes'),'Color','white','XColor','black','YColor','black','GridColor',[.65 .65 .65]);
set(findall(fig,'Type','text'),'Color','black');
set(findall(fig,'Type','colorbar'),'Color','black');
set(findall(fig,'Type','legend'),'Color','white','TextColor','black','EdgeColor',[.5 .5 .5]);
end
