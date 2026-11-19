function comparison = compare_tornado_grids(coarseFile,fineFile,outputDir)
%COMPARE_TORNADO_GRIDS Compare exported cell-centred fields at matched time.
% Caller must ensure physical parameters, final time and dt are matched.
if nargin<3, outputDir=fullfile(fileparts(mfilename('fullpath')),'grid_comparison'); end
if ~isfolder(outputDir), mkdir(outputDir); end
C=readtable(coarseFile); F=readtable(fineFile);
zc=unique(C.z_m); rc=unique(C.r_m); zf=unique(F.z_m); rf=unique(F.r_m);
assert(numel(zf)==2*numel(zc) && numel(rf)==2*numel(rc),...
    'This volume-restriction diagnostic requires refinement by two in both directions.');
assert(height(C)==numel(zc)*numel(rc) && height(F)==numel(zf)*numel(rf));
dzc=zc(2)-zc(1); drc=rc(2)-rc(1); dzf=zf(2)-zf(1); drf=rf(2)-rf(1);
assert(max(abs(zc-mean(reshape(zf,2,[]),1)'))<1e-9);
assert(max(abs(rc-mean(reshape(rf,2,[]),1)'))<1e-9);
assert(abs(dzc-2*dzf)<1e-9 && abs(drc-2*drf)<1e-9);
vars={'uz_mps','ur_mps','utheta_mps','pressure_Pa'};
labels={'Axial velocity (m/s)','Radial velocity (m/s)',...
    'Tangential velocity (m/s)','Gauge pressure (Pa)'};
cv=zeros(numel(zc),numel(rc),4); fv=zeros(numel(zf),numel(rf),4);
restricted=cv;
for k=1:4
    cv(:,:,k)=field(C,vars{k},zc,rc); fv(:,:,k)=field(F,vars{k},zf,rf);
    for j=1:numel(rc)
        jj=2*j-1:2*j;
        for i=1:numel(zc)
            ii=2*i-1:2*i;
            weights=repmat(rf(jj)',2,1);
            block=fv(ii,jj,k);
            restricted(i,j,k)=sum(block.*weights,'all')/sum(weights,'all');
        end
    end
end
weights=repmat(rc',numel(zc),1)*dzc*drc;
rows=cell(4,4);
for k=1:4
    difference=cv(:,:,k)-restricted(:,:,k); ref=restricted(:,:,k);
    rel=sqrt(sum(weights.*difference.^2,'all')/sum(weights.*ref.^2,'all'));
    rms=sqrt(sum(weights.*difference.^2,'all')/sum(weights,'all'));
    rows(k,:)={vars{k},rel,rms,max(abs(difference),[],'all')};
end
comparison.fieldMetrics=cell2table(rows,'VariableNames',...
    {'Field','RelativeWeightedL2Difference','WeightedRMSDifference','MaxAbsDifference'});
e=cv(:,:,1:3)-restricted(:,:,1:3); ref=restricted(:,:,1:3);
comparison.combinedVelocityDifference=sqrt(sum(weights.*sum(e.^2,3),'all')/...
    sum(weights.*sum(ref.^2,3),'all'));
comparison.coarseGrid=[numel(zc),numel(rc)]; comparison.fineGrid=[numel(zf),numel(rf)];
comparison.coarseFile=coarseFile; comparison.fineFile=fineFile;
heights=[0.5 3 6 10]; profileRows={}; coreRows={};
fig=figure('Visible','off','Color','w','Position',[50 50 1600 1150]);
layout=tiledlayout(fig,4,4,'TileSpacing','compact','Padding','compact');
for h=1:numel(heights)
    z=heights(h); cp=zeros(numel(rc),4); fp=zeros(numel(rf),4);
    for k=1:4
        cp(:,k)=interp1(zc,cv(:,:,k),z,'linear')';
        fp(:,k)=interp1(zf,fv(:,:,k),z,'linear')';
        ax=nexttile(layout); plot(ax,rc,cp(:,k),'o-','Color',[0.85 .25 .1],...
            'MarkerSize',3,'LineWidth',1); hold(ax,'on');
        plot(ax,rf,fp(:,k),'-','Color',[.05 .35 .8],'LineWidth',1.2);
        set(ax,'Color','w','XColor','k','YColor','k'); grid(ax,'on');
        title(ax,sprintf('z = %g m: %s',z,labels{k}),'Color','k');
        xlabel(ax,'r (m)','Color','k');
        if h==1 && k==1
            lg=legend(ax,sprintf('%d x %d',numel(zc),numel(rc)),...
                sprintf('%d x %d',numel(zf),numel(rf)),'Location','best');
            set(lg,'Color','w','TextColor','k');
        end
    end
    [cm,ci]=max(cp(:,3)); [fm,fi]=max(fp(:,3));
    coreRows(end+1,:)={z,cm,fm,rc(ci),rf(fi),cp(end,4)-cp(1,4),fp(end,4)-fp(1,4)};
    for j=1:numel(rc)
        ff=interp1(rf,fp,rc(j),'linear');
        profileRows(end+1,:)=[{z,rc(j)},num2cell(cp(j,:)),num2cell(ff)];
    end
end
title(layout,'Final-state grid comparison: radial profiles at matched physical heights','Color','k');
exportgraphics(fig,fullfile(outputDir,'radial_profiles.png'),'Resolution',160);
savefig(fig,fullfile(outputDir,'radial_profiles.fig')); close(fig);
comparison.coreMetrics=cell2table(coreRows,'VariableNames',{'Height_m',...
    'CoarsePeakSwirl_mps','FinePeakSwirl_mps','CoarsePeakRadius_m','FinePeakRadius_m',...
    'CoarseOuterMinusInnerPressure_Pa','FineOuterMinusInnerPressure_Pa'});
profiles=cell2table(profileRows,'VariableNames',{'Height_m','Radius_m',...
    'CoarseUz','CoarseUr','CoarseSwirl','CoarsePressure',...
    'InterpolatedFineUz','InterpolatedFineUr','InterpolatedFineSwirl','InterpolatedFinePressure'});
writetable(comparison.fieldMetrics,fullfile(outputDir,'field_differences.csv'));
writetable(comparison.coreMetrics,fullfile(outputDir,'core_metrics.csv'));
writetable(profiles,fullfile(outputDir,'profiles_common_radii.csv'));
save(fullfile(outputDir,'grid_comparison.mat'),'comparison');
fprintf('Grid %dx%d vs %dx%d; combined velocity difference = %.6g (%.3f%%)\n',...
    comparison.coarseGrid,comparison.fineGrid,comparison.combinedVelocityDifference,...
    100*comparison.combinedVelocityDifference);
disp(comparison.fieldMetrics); disp(comparison.coreMetrics);
end

function values=field(T,name,z,r)
% Map coordinates explicitly rather than assuming input CSV row order.
[~,i]=ismember(T.z_m,z); [~,j]=ismember(T.r_m,r);
index=sub2ind([numel(z),numel(r)],i,j);
assert(numel(unique(index))==height(T),'Duplicate CSV coordinates.');
values=zeros(numel(z),numel(r)); values(index)=T.(name);
end
