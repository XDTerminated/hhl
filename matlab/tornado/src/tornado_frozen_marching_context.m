function ctx=tornado_frozen_marching_context(m,y)
%TORNADO_FROZEN_MARCHING_CONTEXT Coefficients for the original frozen predictor.
ctx.samples=tornado_transport_samples(m,y);
w=y(m.nq+1:end); ctx.wFace=m.wToV*w;
a=ctx.samples.U; b=ctx.samples.V; c=ctx.samples.W;
adv=max([abs(a.u).*m.opU.invDz+abs(a.v)/m.dr;...
    abs(b.u).*m.opV.invDz+abs(b.v)/m.dr;abs(c.u).*m.opW.invDz+abs(c.v)/m.dr]);
geom=max([abs(c.v./m.opW.rad);abs(w./m.opW.rad)]);
ctx.rate=adv+2*geom+2*m.c.nu*(1/m.dz^2+4/m.dr^2);
if strcmp(m.c.groundBC,'no-slip'), ctx.rate=ctx.rate+2*m.c.nu/m.dz^2; end
end
