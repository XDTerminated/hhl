function comparison=compare_tornado_ground_mesh(uniformFile,gradedFile,outputDir)
%COMPARE_TORNADO_GROUND_MESH Conservative remap and common-time diagnostics.
a=load(uniformFile,'results'); b=load(gradedFile,'results');
u=a.results; g=b.results;
comparison.uniformFile=uniformFile; comparison.gradedFile=gradedFile;
match={'H','R','h','r0','Nr','nu','rho','dt','T','groundBC','inletProfile',...
    'udfLengthScale','udfVelocityScale','udfReferenceHeight'};
for k=1:numel(match)
    name=match{k}; assert(isequal(u.config.(name),g.config.(name)),'Different %s.',name);
end
assert(u.reference.N==1 && g.reference.N==1);
if ~isfolder(outputDir), mkdir(outputDir); end
[zu,zcu,du]=tornado_axial_grid(u.config); [zg,zcg,dg]=tornado_axial_grid(g.config);
dr=u.config.R/u.config.Nr; r=((1:u.config.Nr)-.5)*dr;
% Piecewise-constant FV remap: overlap lengths, normalized by target width.
overlap=max(0,min(zu(2:end),zg(2:end)')-max(zu(1:end-1),zg(1:end-1)'));
W=overlap./du;
assert(max(abs(sum(W,2)-1))<1e-10);
assert(norm(du'*W-dg',inf)<1e-10);
fields={'uzCell','urCell','utheta','pressure'};
U=cell(4,1); G=U; A=U; rows=cell(4,4); weights=du*r*dr;
for k=1:4
    if k<4
        U{k}=u.reference.finalFields.(fields{k}); G{k}=g.reference.finalFields.(fields{k});
    else
        U{k}=reshape(u.reference.pressure,u.config.Nz,u.config.Nr);
        G{k}=reshape(g.reference.pressure,g.config.Nz,g.config.Nr);
    end
    A{k}=W*G{k}; e=U{k}-A{k}; ref=A{k};
    rows(k,:)={fields{k},sqrt(sum(weights.*e.^2,'all')/sum(weights.*ref.^2,'all')),...
        sqrt(sum(weights.*e.^2,'all')/sum(weights,'all')),max(abs(e),[],'all')};
end
e2=zeros(size(weights)); ref2=e2;
for k=1:3, e2=e2+(U{k}-A{k}).^2; ref2=ref2+A{k}.^2; end
comparison.combinedVelocityDifference=sqrt(sum(weights.*e2,'all')/sum(weights.*ref2,'all'));
comparison.fieldMetrics=cell2table(rows,'VariableNames',...
    {'Field','RelativeWeightedL2Difference','WeightedRMSDifference','MaximumAbsoluteDifference'});
writetable(comparison.fieldMetrics,fullfile(outputDir,'field_differences.csv'));
comparison.uniformInletFlow=u.inletFlow; comparison.gradedInletFlow=g.inletFlow;
comparison.uniformMaxRateDt=max(u.reference.maxCFL);
comparison.gradedMaxRateDt=max(g.reference.maxCFL);
comparison.uniformMaximumSwirl=u.reference.maxSwirl(end);
comparison.gradedMaximumSwirl=g.reference.maxSwirl(end);
comparison.uniformPressureRange=[min(u.reference.pressure),max(u.reference.pressure)];
comparison.gradedPressureRange=[min(g.reference.pressure),max(g.reference.pressure)];
[hu,pu,rf,zfu]=tornado_circulation_history(u); [hg,pg,~,zfg]=tornado_circulation_history(g);
assert(isequal(hu.Time_s,hg.Time_s));
comparison.history=table(hu.Time_s,hu.InnerMinimumPsi,hg.InnerMinimumPsi,...
    hu.InnerMinimumRadius_m,hg.InnerMinimumRadius_m,hu.InnerMinimumHeight_m,hg.InnerMinimumHeight_m,...
    'VariableNames',{'Time_s','UniformMinimumPsi','GradedMinimumPsi',...
    'UniformMinRadius_m','GradedMinRadius_m','UniformMinHeight_m','GradedMinHeight_m'});
writetable(comparison.history,fullfile(outputDir,'inner_circulation_history.csv'));
fig=figure('Visible','off','Color','w','Position',[80 80 1100 450]);
ax=axes(fig); plot(ax,hu.Time_s,hu.InnerMinimumPsi,'LineWidth',1.2); hold(ax,'on');
plot(ax,hg.Time_s,hg.InnerMinimumPsi,'LineWidth',1.2); grid(ax,'on');
set(ax,'Color','w','XColor','k','YColor','k');
xlabel(ax,'Time (s)','Color','k'); ylabel(ax,'Minimum inner \psi (m^3/s)','Color','k');
title(ax,'Inner region: r <= 1 m, z <= 3 m','Color','k');
lg=legend(ax,'Uniform axial mesh','Ground-refined axial mesh','Location','best'); set(lg,'Color','w','TextColor','k');
exportgraphics(fig,fullfile(outputDir,'inner_circulation_history.png'),'Resolution',170,'BackgroundColor','white'); close(fig);
extent=max(abs([hu.InnerMinimumPsi(end),hg.InnerMinimumPsi(end)]));
fig=figure('Visible','off','Color','w','Position',[80 80 1100 600]);
for k=1:2
    if k==1, p=pu; z=zfu; label='Uniform axial mesh'; else, p=pg; z=zfg; label='Ground-refined axial mesh'; end
    ax=axes(fig,'Position',[.08+(k-1)*.48 .13 .38 .75]);
    if extent>1e-10, contour(ax,rf,z,p,linspace(-extent,0,9),'b','LineWidth',1); hold(ax,'on'); end
    contour(ax,rf,z,p,[0 0],'k','LineWidth',1.4);
    axis(ax,'equal'); xlim(ax,[0 1.5]); ylim(ax,[0 3]); grid(ax,'on');
    set(ax,'Color','w','XColor','k','YColor','k');
    title(ax,label,'Color','k'); xlabel(ax,'r (m)','Color','k'); ylabel(ax,'z (m)','Color','k');
end
annotation(fig,'textbox',[.08 .94 .85 .04],'String','Common negative streamfunction levels; black contour = 0',...
    'HorizontalAlignment','center','EdgeColor','none','Color','k');
exportgraphics(fig,fullfile(outputDir,'inner_circulation_comparison.png'),'Resolution',170,'BackgroundColor','white'); close(fig);
fig=figure('Visible','off','Color','w','Position',[50 50 1600 1150]);
layout=tiledlayout(fig,4,4,'TileSpacing','compact','Padding','compact');
heights=[.1 .5 1.5 3]; labels={'Axial velocity (m/s)','Radial velocity (m/s)','Tangential velocity (m/s)','Pressure (Pa)'};
profileRows={};
for z=heights
    for k=1:4
        x=interp1(zcu,U{k},z,'linear'); y=interp1(zcg,G{k},z,'linear');
        ax=nexttile(layout); plot(ax,r,x,'-','LineWidth',1.2); hold(ax,'on'); plot(ax,r,y,'-','LineWidth',1.2);
        set(ax,'Color','w','XColor','k','YColor','k'); grid(ax,'on');
        title(ax,sprintf('z=%g m: %s',z,labels{k}),'Color','k'); xlabel(ax,'r (m)','Color','k');
        if z==heights(1) && k==1
            lg=legend(ax,'Uniform','Ground refined','Location','best'); set(lg,'Color','w','TextColor','k');
        end
        for j=1:numel(r), profileRows(end+1,:)={z,r(j),fields{k},x(j),y(j)}; end
    end
end
exportgraphics(fig,fullfile(outputDir,'lower_region_profiles.png'),'Resolution',160,'BackgroundColor','white'); close(fig);
profiles=cell2table(profileRows,'VariableNames',{'Height_m','Radius_m','Field','Uniform','GroundRefined'});
writetable(profiles,fullfile(outputDir,'lower_region_profiles.csv'));
save(fullfile(outputDir,'ground_mesh_comparison.mat'),'comparison');
fprintf('Combined final velocity difference %.4f%%\n',100*comparison.combinedVelocityDifference);
fprintf('Final max swirl: uniform %.8g, graded %.8g m/s\n',comparison.uniformMaximumSwirl,comparison.gradedMaximumSwirl);
fprintf('Final inner psi: uniform %.8g, graded %.8g\n',hu.InnerMinimumPsi(end),hg.InnerMinimumPsi(end));
disp(comparison.fieldMetrics);
end
