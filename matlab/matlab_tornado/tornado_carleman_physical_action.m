function Y=tornado_carleman_physical_action(ctx,X,mode)
%TORNADO_CARLEMAN_PHYSICAL_ACTION J*X or diagonal quadratic F2(x,x).
% All spatial velocity coordinates are retained; inlet perturbations are zero.
if isfield(ctx.m,'incrementSamples')
    Y=tornado_carleman_block_action(ctx,X,mode); return;
end
m=ctx.m; Y=zeros(size(X)); kinds={'U','V','W'};
for j=1:size(X,2)
    x=X(:,j); sample=tornado_transport_samples(m,x);
    values={x(1:m.nuDof),x(m.nuDof+1:m.nq),x(m.nq+1:end)};
    out=cell(3,1);
    for k=1:3
        kind=kinds{k}; o=m.(['op' kind]);
        du=sample.(kind).u-ctx.zero.(kind).u;
        dv=sample.(kind).v-ctx.zero.(kind).v;
        dz=ctx.(kind).Z*values{k}; dr=ctx.(kind).R*values{k};
        if strcmp(mode,'linear')
            out{k}=-ctx.base.(kind).u.*dz-du.*ctx.(kind).baseDz...
                -ctx.base.(kind).v.*dr-dv.*ctx.(kind).baseDr+m.c.nu*(o.lap*values{k});
        else
            out{k}=-du.*dz-dv.*dr;
        end
    end
    wf=m.wToV*values{3}; vr=sample.W.v-ctx.zero.W.v;
    if strcmp(mode,'linear')
        out{2}=out{2}+2*ctx.wFace0.*wf./m.rV;
        out{3}=out{3}-(ctx.base.W.v.*values{3}+vr.*ctx.w0)./m.opW.rad;
    else
        out{2}=out{2}+wf.^2./m.rV;
        out{3}=out{3}-vr.*values{3}./m.opW.rad;
    end
    Y(:,j)=vertcat(out{:});
end
end
