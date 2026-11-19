function rhs=tornado_frozen_marching_rhs(m,y,ctx)
%TORNADO_FROZEN_MARCHING_RHS Exact H(yFrozen)*y+b(yFrozen), without assembly.
values={y(1:m.nuDof),y(m.nuDof+1:m.nq),y(m.nq+1:end)};
names={'U','V','W'}; out=cell(3,1);
for k=1:3
    kind=names{k}; o=m.(['op' kind]); s=ctx.samples.(kind); x=values{k};
    out{k}=-max(s.u,0).*(o.zm*x+o.bzm)-min(s.u,0).*(o.zp*x+o.bzp)...
        -max(s.v,0).*(o.rm*x+o.brm)-min(s.v,0).*(o.rp*x+o.brp)...
        +m.c.nu*(o.lap*x+o.blap);
end
out{2}=out{2}+ctx.wFace.*(m.wToV*values{3})./m.rV;
out{3}=out{3}-ctx.samples.W.v.*values{3}./m.opW.rad;
rhs=vertcat(out{:});
end
