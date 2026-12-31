function blocks=tornado_predictor_blocks(m,yFrozen)
%TORNADO_PREDICTOR_BLOCKS Same frozen H,b in scalar transport blocks.
% H=[HU,0,0;0,HV,C;0,0,HW]. No change to spatial/boundary operators.
sample=tornado_frozen_marching_context(m,yFrozen); blocks.rate=sample.rate;
blocks.samples=sample.samples; names={'U','V','W'};
for k=1:3
    name=names{k}; o=m.(['op' name]); s=sample.samples.(name); n=numel(s.u);
    up=max(s.u,0); un=min(s.u,0); vp=max(s.v,0); vn=min(s.v,0);
    H=-spdiags(up,0,n,n)*o.zm-spdiags(un,0,n,n)*o.zp...
        -spdiags(vp,0,n,n)*o.rm-spdiags(vn,0,n,n)*o.rp+m.c.nu*o.lap;
    b=-up.*o.bzm-un.*o.bzp-vp.*o.brm-vn.*o.brp+m.c.nu*o.blap;
    if strcmp(name,'W'), H=H-spdiags(s.v./o.rad,0,n,n); end
    blocks.(['H' name])=H; blocks.(['b' name])=b;
end
blocks.centrifugalCoefficient=sample.wFace./m.rV;
end
