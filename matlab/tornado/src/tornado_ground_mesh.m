function c=tornado_ground_mesh(c,nLower,nUpper)
%TORNADO_GROUND_MESH Smooth exponential stretching on each side of inlet h.
if nargin<2, nLower=80; end
if nargin<3, nUpper=96; end
assert(nLower>=4 && nUpper>=4);
s=(0:nLower)'/nLower; t=(0:nUpper)'/nUpper;
lower=c.h*expm1(s)/expm1(1);
upper=c.h+(c.H-c.h)*expm1(.6*t)/expm1(.6);
c.zFaces=[lower;upper(2:end)]; c.Nz=nLower+nUpper;
end
