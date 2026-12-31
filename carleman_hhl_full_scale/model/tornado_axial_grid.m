function [zf,z,dz,isUniform]=tornado_axial_grid(c)
%TORNADO_AXIAL_GRID Uniform mesh or explicit strictly increasing axial faces.
base=c.H/c.Nz;
if isfield(c,'zFaces') && ~isempty(c.zFaces)
    zf=c.zFaces(:);
    assert(numel(zf)==c.Nz+1 && all(isfinite(zf)) && all(diff(zf)>0));
    assert(abs(zf(1))<1e-12 && abs(zf(end)-c.H)<1e-10);
    isUniform=max(abs(diff(zf)-base))<1e-12;
else
    zf=(0:c.Nz)'*base; isUniform=true;
end
if isUniform
    zf=(0:c.Nz)'*base; z=((1:c.Nz)-.5)'*base;
    dz=repmat(base,c.Nz,1);
else
    dz=diff(zf); z=.5*(zf(1:end-1)+zf(2:end));
end
assert(min(abs(zf-c.h))<1e-10,'The inlet height must lie on an axial face.');
end
