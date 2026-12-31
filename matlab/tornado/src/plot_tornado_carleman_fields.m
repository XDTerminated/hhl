function plot_tornado_carleman_fields(folder)
%PLOT_TORNADO_CARLEMAN_FIELDS Compare original NS with highest tested order.
loaded=load(fullfile(folder,'carleman_study.mat'),'study'); study=loaded.study;
m=tornado_build(study.config);
if ~isfield(study,'velocityBasis')
    red=tornado_reduction(m); study.velocityBasis=red.Uref*(red.Z./red.sy);
end
study.finalCarleman=zeros(m.ny,numel(study.options.orders));
for j=1:numel(study.options.orders)
    study.finalCarleman(:,j)=study.initialVelocity+study.velocityBasis*study.lastStates{j};
    expected=study.history.ErrorAgainstUpwindNS(end-numel(study.options.orders)+j);
    actual=tornado_error(m,study.finalCarleman(:,j),study.finalReference);
    assert(abs(expected-actual)<1e-10,'Reconstructed coordinates differ from stored error.');
end
ref=tornado_fields(m,study.finalReference);
[order,index]=max(study.options.orders);
car=tornado_fields(m,study.finalCarleman(:,index));
P=reshape(study.referencePressure,m.c.Nz,m.c.Nr);
Pc=reshape(study.carlemanPressures(:,index),m.c.Nz,m.c.Nr);
fig=figure('Visible','off','Color','w','Position',[80 80 1100 850]);
tiledlayout(fig,2,2,'TileSpacing','compact','Padding','compact');
values={ref.utheta,car.utheta,P,Pc};
titles={'Original NS: tangential velocity',sprintf('Carleman order %d: tangential velocity',order),...
    'Original NS: gauge pressure',sprintf('Carleman order %d: recovered pressure',order)};
sw=[min([ref.utheta(:);car.utheta(:)]),max([ref.utheta(:);car.utheta(:)])];
pr=[min([P(:);Pc(:)]),max([P(:);Pc(:)])];
for k=1:4
    ax=nexttile; imagesc(ax,m.r,m.z,values{k}); axis(ax,'xy'); axis(ax,'equal'); axis(ax,'tight');
    set(ax,'Color','w','XColor','k','YColor','k');
    xlabel(ax,'r (m)','Color','k'); ylabel(ax,'z (m)','Color','k'); title(ax,titles{k},'Color','k');
    cb=colorbar(ax); cb.Color='k';
    if k<=2, clim(ax,sw); cb.Label.String='m/s'; else, clim(ax,pr); cb.Label.String='Pa'; end
end
sgtitle(fig,sprintf('Complete coarse spatial model: %d x %d cells, t=%g s',...
    m.c.Nz,m.c.Nr,study.centerTime+study.options.horizon),'Color','k','FontSize',12);
exportgraphics(fig,fullfile(folder,'carleman_fields.png'),'Resolution',170,'BackgroundColor','white');
close(fig); save(fullfile(folder,'carleman_study.mat'),'study','-v7');
end
