function summary=summarize_tornado_fine_carleman(folder)
%SUMMARIZE_TORNADO_FINE_CARLEMAN Full-grid errors, memory and fields.
names={'carleman_fine_88x64','carleman_fine_ground176x128'};
labels={'Uniform 88 x 64','Ground-refined 176 x 128'};
outputDir=fullfile(folder,'carleman_fine_comparison');
if ~isfolder(outputDir), mkdir(outputDir); end
studies=cell(2,1); rows={};
fig=figure('Visible','off','Color','w','Position',[80 80 1250 500]);
layout=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
for k=1:2
    loaded=load(fullfile(folder,names{k},'fine_carleman_study.mat'),'study'); s=loaded.study; studies{k}=s;
    h=s.history; last=h(end,:);
    rows(end+1,:)={labels{k},s.fullSpatialCoordinates,s.options.horizon,...
        100*last.Order1ErrorNS,100*last.Order2ErrorNS,100*last.Order2ErrorBranch,...
        100*last.BranchErrorNS,last.SignViolationCount,s.factorColumns,...
        s.factorStorageBytes/1024^2,s.equivalentDenseSecondMomentBytes/1024^3,...
        100*s.pressureErrors(2),s.polynomialMapError,s.seconds};
    ax=nexttile(layout); hold(ax,'on');
    semilogy(ax,h.ElapsedTime_s,max(h.Order1ErrorNS,1e-16),'LineWidth',1.2);
    semilogy(ax,h.ElapsedTime_s,max(h.Order2ErrorNS,1e-16),'LineWidth',1.2);
    semilogy(ax,h.ElapsedTime_s,max(h.Order2ErrorBranch,1e-16),'LineWidth',1.2);
    semilogy(ax,h.ElapsedTime_s,max(h.BranchErrorNS,1e-16),'--','LineWidth',1.1);
    set(ax,'YScale','log','Color','w','XColor','k','YColor','k'); grid(ax,'on');
    xlabel(ax,'Elapsed time from t=200 s (s)','Color','k'); ylabel(ax,'Relative velocity L2 difference','Color','k');
    title(ax,labels{k},'Color','k');
    lg=legend(ax,'Order 1 vs NS','Order 2 vs NS','Order 2 vs branch','Branch vs NS','Location','best');
    set(lg,'Color','w','TextColor','k');
end
exportgraphics(fig,fullfile(outputDir,'fine_carleman_errors.png'),'Resolution',170,'BackgroundColor','white'); close(fig);
summary=cell2table(rows,'VariableNames',{'Grid','SpatialCoordinates','Horizon_s',...
    'Order1VelocityErrorNS_percent','Order2VelocityErrorNS_percent',...
    'Order2VelocityErrorBranch_percent','BranchErrorNS_percent','SignViolationCount',...
    'MomentFactorColumns','FactorStorage_MiB','EquivalentDenseMoment_GiB',...
    'Order2PressureError_percent','PolynomialMapError','RunSeconds'});
writetable(summary,fullfile(outputDir,'fine_carleman_summary.csv'));
s=studies{2}; c=s.config; [~,z]=tornado_axial_grid(c); r=((1:c.Nr)-.5)*c.R/c.Nr; np=c.Nz*c.Nr;
u=reshape(s.finalReference(end-np+1:end),c.Nz,c.Nr);
v=reshape(s.finalCarleman(end-np+1:end,2),c.Nz,c.Nr);
p=reshape(s.referencePressure,c.Nz,c.Nr); q=reshape(s.carlemanPressures(:,2),c.Nz,c.Nr);
values={u,v,v-u,p,q,q-p};
titles={'NS tangential velocity','Carleman order 2','Carleman minus NS',...
    'NS gauge pressure','Recovered Carleman pressure','Carleman minus NS'};
fig=figure('Visible','off','Color','w','Position',[80 80 1550 1000]);
tiledlayout(fig,2,3,'TileSpacing','compact','Padding','compact');
for k=1:6
    ax=nexttile; contourf(ax,r,z,values{k},40,'LineStyle','none'); axis(ax,'equal'); axis(ax,'tight');
    set(ax,'Color','w','XColor','k','YColor','k'); title(ax,titles{k},'Color','k');
    xlabel(ax,'r (m)','Color','k'); ylabel(ax,'z (m)','Color','k'); cb=colorbar(ax); cb.Color='k';
    if k<=3, cb.Label.String='m/s'; else, cb.Label.String='Pa'; end
    if k<=2, clim(ax,[min([u(:);v(:)]),max([u(:);v(:)])]);
    elseif k==4 || k==5, clim(ax,[min([p(:);q(:)]),max([p(:);q(:)])]);
    else, t=max(abs(values{k}),[],'all'); clim(ax,[-max(t,eps),max(t,eps)]); end
end
sgtitle(fig,sprintf('Full ground-refined %d x %d grid at t=%g s',...
    c.Nz,c.Nr,s.options.centerTime+s.options.horizon),'Color','k','FontSize',12);
exportgraphics(fig,fullfile(outputDir,'fine_carleman_fields.png'),'Resolution',170,'BackgroundColor','white'); close(fig);
save(fullfile(outputDir,'summary.mat'),'summary'); disp(summary);
end
