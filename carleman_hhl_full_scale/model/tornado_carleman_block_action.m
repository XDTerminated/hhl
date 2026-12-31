function Y=tornado_carleman_block_action(ctx,X,mode)
%TORNADO_CARLEMAN_BLOCK_ACTION Same J and diagonal F2 actions for all columns.
m=ctx.m; values={X(1:m.nuDof,:),X(m.nuDof+1:m.nq,:),X(m.nq+1:end,:)};
out=cell(3,1);
for k=1:3
    kinds={'U','V','W'}; kind=kinds{k}; o=m.(['op' kind]);
    du=m.incrementSamples.(kind).u*X; dv=m.incrementSamples.(kind).v*X;
    dz=ctx.(kind).Z*values{k}; dr=ctx.(kind).R*values{k};
    if strcmp(mode,'linear')
        out{k}=-ctx.base.(kind).u.*dz-du.*ctx.(kind).baseDz...
            -ctx.base.(kind).v.*dr-dv.*ctx.(kind).baseDr+m.c.nu*(o.lap*values{k});
    else
        out{k}=-du.*dz-dv.*dr;
    end
end
wf=m.wToV*values{3}; vr=m.incrementSamples.W.v*X;
if strcmp(mode,'linear')
    out{2}=out{2}+2*ctx.wFace0.*wf./m.rV;
    out{3}=out{3}-(ctx.base.W.v.*values{3}+vr.*ctx.w0)./m.opW.rad;
else
    out{2}=out{2}+wf.^2./m.rV;
    out{3}=out{3}-vr.*values{3}./m.opW.rad;
end
Y=vertcat(out{:});
end
