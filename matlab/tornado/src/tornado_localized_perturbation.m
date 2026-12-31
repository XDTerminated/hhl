function [delta,info]=tornado_localized_perturbation(m,y0,epsilon,lengthScale)
%TORNADO_LOCALIZED_PERTURBATION Smooth axisymmetric divergence-free seed.
% Relative amplitude uses cylindrical cell-volume velocity norm, all components.
if nargin<4, lengthScale=1; end
assert(isscalar(lengthScale) && isfinite(lengthScale) && lengthScale>0);
[Z,R]=ndgrid(m.zf,m.rf);
Z=Z/lengthScale; R=R/lengthScale;
shape=max(0,1-(R/2).^2).^3.*max(0,1-Z/3).^3 ...
    .*exp(-((R.^2-.75^2)/.6^2).^2-((Z-1.0)/.8).^2);
psi=R.^2.*Z.^2.*shape;
du=diff(psi,1,2)./(m.r*m.dr);
dv=zeros(m.c.Nz,m.c.Nr+1);
dv(:,2:end)=-diff(psi(:,2:end),1,1)./(m.dzCell*m.rf(2:end));
[Z,R]=ndgrid(m.z,m.r);
Z=Z/lengthScale; R=R/lengthScale;
dw=R.*Z.^2.*max(0,1-(R/2).^2).^3.*max(0,1-Z/3).^3 ...
    .*exp(-((R.^2-.75^2)/.6^2).^2-((Z-1)/.8).^2);
q=zeros(m.nq,1); mask=m.U>0; q(m.U(mask))=du(mask);
mask=m.V>0; q(m.V(mask))=dv(mask);
dc=.5*(du(1:end-1,:)+du(2:end,:)); vc=.5*(dv(:,1:end-1)+dv(:,2:end));
meridional=sum(m.vol.*(dc(:).^2+vc(:).^2)); swirl=sum(m.vol.*dw(:).^2);
dw=dw*sqrt(meridional/swirl);
raw=[q;dw(:)]; homogeneous=tornado_homogeneous_projection(m,raw);
% Projection should change only floating-point residuals of discrete curl.
info.projectionCorrection=norm(homogeneous-raw)/norm(raw);
assert(info.projectionCorrection<1e-9);
zero=tornado_fields(m,zeros(m.ny,1)); f=tornado_fields(m,homogeneous); base=tornado_fields(m,y0);
normSeed=sqrt(sum(m.vol.*((f.uzCell(:)-zero.uzCell(:)).^2+...
    (f.urCell(:)-zero.urCell(:)).^2+f.utheta(:).^2)));
normBase=sqrt(sum(m.vol.*(base.uzCell(:).^2+base.urCell(:).^2+base.utheta(:).^2)));
delta=homogeneous*(epsilon*normBase/normSeed);
info.requestedRelativeAmplitude=epsilon;
info.actualRelativeAmplitude=tornado_error(m,y0+delta,y0);
info.divergence=norm(m.Dy*delta,inf);
info.maximumStateIncrement=max(abs(delta));
info.lengthScale=lengthScale;
info.support=sprintf('Initial discrete curl and swirl bump in r<%g m, z<%g m; no boundary forcing change.',2*lengthScale,3*lengthScale);
assert(abs(info.actualRelativeAmplitude/epsilon-1)<1e-8);
end
