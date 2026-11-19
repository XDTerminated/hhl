function report=inspect_tornado_circulation(inputFile,outputDir)
%INSPECT_TORNADO_CIRCULATION Discrete meridional streamfunction and contours.
if nargin<2, outputDir=fileparts(inputFile); end
loaded=load(inputFile,'results'); result=loaded.results;
m=tornado_build(result.config); f=result.reference.finalFields;
% uz=(1/r)*dpsi/dr, ur=-(1/r)*dpsi/dz. This cumulative finite-volume
% integration agrees with the solver's cylindrical divergence discretization.
psi=[zeros(m.c.Nz+1,1),cumsum(f.uz.*m.r*m.dr,2)];
delta=diff(psi,1,1);
recovered=-delta(:,2:end)./(m.dzCell*m.rf(2:end));
% Drop the axis column before division: psi differences there are exactly zero.
report.minimum=min(psi,[],'all'); report.maximum=max(psi,[],'all');
report.topRange=[min(psi(end,:)),max(psi(end,:))];
report.outletBackflowFraction=result.reference.backflowFraction(end);
report.negativeAxialCells=nnz(f.uzCell<0);
report.radialReconstructionError=max(abs(recovered-f.ur(:,2:end)),[],'all');
levels=linspace(report.minimum,report.maximum,31); levels=unique([levels,0]);
if report.minimum<0, levels=unique([levels,linspace(report.minimum,0,7)]); end
C=contourc(m.rf,m.zf,psi,levels); idx=1; closed=[];
while idx<size(C,2)
    value=C(1,idx); n=C(2,idx); pts=C(:,idx+1:idx+n); idx=idx+n+1;
    if n>3 && norm(pts(:,1)-pts(:,end))<1e-8
        closed(end+1,:)=[value,min(pts(1,:)),max(pts(1,:)),min(pts(2,:)),max(pts(2,:))];
    end
end
report.closedContours=closed;
fig=figure('Visible','off','Color','w','Position',[80 80 1100 800]);
ax=axes(fig,'Position',[.08 .12 .34 .76]);
contour(ax,m.rf,m.zf,psi,levels,'LineWidth',.9); hold(ax,'on');
contour(ax,m.rf,m.zf,psi,[0,0],'k','LineWidth',1.5);
sz=4; sr=3;
quiver(ax,m.r(1:sr:end),m.z(1:sz:end),f.urCell(1:sz:end,1:sr:end),...
    f.uzCell(1:sz:end,1:sr:end),.8,'Color',[.5 .5 .5]);
title(ax,'Meridional streamfunction and velocity','Color','k');
cb=colorbar(ax); cb.Color='k'; cb.Label.String='\psi (m^3/s), Q=2\pi\psi';
ax2=axes(fig,'Position',[.61 .12 .34 .76]);
contour(ax2,m.rf,m.zf,psi,levels,'LineWidth',1); hold(ax2,'on');
contour(ax2,m.rf,m.zf,psi,[0,0],'k','LineWidth',1.5);
title(ax2,'Lower inner region (same contours)','Color','k');
xlim(ax2,[0,3]); ylim(ax2,[0,4]);
for a=[ax,ax2]
    axis(a,'equal'); xlabel(a,'r (m)','Color','k'); ylabel(a,'z (m)','Color','k');
    set(a,'Color','w','XColor','k','YColor','k'); grid(a,'on');
end
xlim(ax,[0,m.c.R]); ylim(ax,[0,m.c.H]);
xlim(ax2,[0,3]); ylim(ax2,[0,4]);
annotation(fig,'textbox',[.08 .94 .87 .04],'String',...
    sprintf('Non-frozen reference, t=%g s; black curve: psi=0',m.c.T),...
    'Color','k','FontSize',13,'EdgeColor','none','HorizontalAlignment','center');
exportgraphics(fig,fullfile(outputDir,'meridional_streamfunction.png'),'Resolution',170,'BackgroundColor','white');
close(fig); save(fullfile(outputDir,'circulation_check.mat'),'report','psi'); disp(report);
end
