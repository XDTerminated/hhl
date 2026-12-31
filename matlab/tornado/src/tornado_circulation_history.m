function [history,psi,rf,zf]=tornado_circulation_history(result,lengthScale)
%TORNADO_CIRCULATION_HISTORY Cylindrical flux streamfunction on axial faces.
if nargin<2, lengthScale=1; end
c=result.config; [zf,~,~,~]=tornado_axial_grid(c); dr=c.R/c.Nr;
rf=(0:c.Nr)*dr; r=((1:c.Nr)-.5)*dr;
free=false(c.Nz+1,c.Nr); free(2:c.Nz,:)=true; free(end,r<c.r0)=true;
count=nnz(free); times=result.reference.snapshotSteps*c.dt;
values=zeros(numel(times),1); radii=values; heights=values;
roi=zf<=3*lengthScale & rf<=lengthScale;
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
