function comparison=compare_tornado_marching_grids(coarseFile,fineFile,outputDir)
%COMPARE_TORNADO_MARCHING_GRIDS Matched-physics reference fields/circulation.
a=load(coarseFile,'results'); b=load(fineFile,'results');
coarse=a.results; fine=b.results;
for cfg={coarse.config,fine.config}
    [~,~,~,uniform]=tornado_axial_grid(cfg{1});
    assert(uniform,'Use compare_tornado_ground_mesh for nonuniform axial grids.');
end
fields={'H','R','h','r0','nu','rho','dt','T','groundBC','inletProfile',...
    'udfLengthScale','udfVelocityScale','udfReferenceHeight','uzIn'};
for k=1:numel(fields)
    name=fields{k};
    assert(isequal(coarse.config.(name),fine.config.(name)),...
        'Comparison requires matching %s.',name);
end
assert(coarse.reference.N==1 && fine.reference.N==1);
if ~isfolder(outputDir), mkdir(outputDir); end
comparison=compare_tornado_grids(...
    fullfile(fileparts(coarseFile),'reference_final_fields.csv'),...
    fullfile(fileparts(fineFile),'reference_final_fields.csv'),outputDir);
[hc,pc,rc,zc]=circulation(coarse); [hf,pf,rf,zf]=circulation(fine);
common=intersect(hc.Time_s,hf.Time_s);
assert(~isempty(common));
hc=hc(ismember(hc.Time_s,common),:); hf=hf(ismember(hf.Time_s,common),:);
comparison.circulationHistory=table(common,hc.InnerMinimumPsi,hf.InnerMinimumPsi,...
    hc.InnerMinimumRadius_m,hf.InnerMinimumRadius_m,hc.InnerMinimumHeight_m,hf.InnerMinimumHeight_m,...
    'VariableNames',{'Time_s','CoarseInnerMinimumPsi','FineInnerMinimumPsi',...
    'CoarseMinimumRadius_m','FineMinimumRadius_m','CoarseMinimumHeight_m','FineMinimumHeight_m'});
comparison.coarseInletFlow=coarse.inletFlow; comparison.fineInletFlow=fine.inletFlow;
comparison.coarseMaximumRateDt=max(coarse.reference.maxCFL);
comparison.fineMaximumRateDt=max(fine.reference.maxCFL);
comparison.coarseInnerPsiFinal=hc.InnerMinimumPsi(end);
comparison.fineInnerPsiFinal=hf.InnerMinimumPsi(end);
writetable(comparison.circulationHistory,fullfile(outputDir,'inner_circulation_history.csv'));
fig=figure('Visible','off','Color','w','Position',[80 80 1200 550]);
for k=1:2
    if k==1, psi=pc; r=rc; z=zc; c=coarse.config; else, psi=pf; r=rf; z=zf; c=fine.config; end
    ax=axes(fig,'Position',[.08+(k-1)*.48 .14 .38 .73]);
    extent=max(abs([comparison.coarseInnerPsiFinal,comparison.fineInnerPsiFinal]));
    if extent>1e-10
        levels=linspace(-extent,0,9);
        contour(ax,r,z,psi,levels,'b','LineWidth',1); hold(ax,'on');
        contour(ax,r,z,psi,[0 0],'k','LineWidth',1.4);
    else
        contour(ax,r,z,psi,15,'LineWidth',1);
    end
    axis(ax,'equal'); xlim(ax,[0 1.5]); ylim(ax,[0 3]); grid(ax,'on');
    set(ax,'Color','w','XColor','k','YColor','k');
    xlabel(ax,'r (m)','Color','k'); ylabel(ax,'z (m)','Color','k');
    title(ax,sprintf('%d x %d, t=%g s',c.Nz,c.Nr,c.T),'Color','k');
end
annotation(fig,'textbox',[.08 .94 .85 .04],'String',...
    'Inner streamfunction: common negative levels; black contour = 0',...
    'HorizontalAlignment','center','EdgeColor','none','Color','k');
exportgraphics(fig,fullfile(outputDir,'inner_circulation_comparison.png'),'Resolution',170,'BackgroundColor','white'); close(fig);
fig=figure('Visible','off','Color','w','Position',[80 80 1050 430]);
ax=axes(fig); plot(ax,common,hc.InnerMinimumPsi,'LineWidth',1.2); hold(ax,'on');
plot(ax,common,hf.InnerMinimumPsi,'LineWidth',1.2); grid(ax,'on');
set(ax,'Color','w','XColor','k','YColor','k');
xlabel(ax,'Time (s)','Color','k'); ylabel(ax,'Minimum inner \psi (m^3/s)','Color','k');
title(ax,'Inner region: r <= 1 m, z <= 3 m','Color','k');
lg=legend(ax,'Coarse grid','Fine grid','Location','best'); set(lg,'Color','w','TextColor','k');
exportgraphics(fig,fullfile(outputDir,'inner_circulation_history.png'),'Resolution',170,'BackgroundColor','white'); close(fig);
save(fullfile(outputDir,'marching_comparison.mat'),'comparison');
fprintf('Inner psi at final time: coarse %.8g, fine %.8g\n',...
    comparison.coarseInnerPsiFinal,comparison.fineInnerPsiFinal);
fprintf('Discrete inlet flux: coarse %.8g, fine %.8g m3/s\n',...
    comparison.coarseInletFlow,comparison.fineInletFlow);
end

function [history,psi,rf,zf]=circulation(result)
c=result.config; dz=c.H/c.Nz; dr=c.R/c.Nr;
rf=(0:c.Nr)*dr; zf=(0:c.Nz)'*dz; r=((1:c.Nr)-.5)*dr;
free=false(c.Nz+1,c.Nr); free(2:c.Nz,:)=true; free(end,r<c.r0)=true;
count=nnz(free); times=result.reference.snapshotSteps*c.dt;
values=zeros(numel(times),1); radii=values; heights=values;
roi=zf<=3 & rf<=1;
for j=1:numel(times)
    uz=zeros(size(free)); uz(free)=result.reference.snapshots(1:count,j);
    psi=[zeros(c.Nz+1,1),cumsum(uz.*r*dr,2)];
    candidate=psi; candidate(~roi)=inf;
    [values(j),index]=min(candidate(:));
    [iz,ir]=ind2sub(size(candidate),index); radii(j)=rf(ir); heights(j)=zf(iz);
end
history=table(times(:),values,radii,heights,'VariableNames',...
    {'Time_s','InnerMinimumPsi','InnerMinimumRadius_m','InnerMinimumHeight_m'});
end
