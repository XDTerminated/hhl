function report=check_tornado_carleman_blocks()
% Independent affine-sampler and original column-action regression.
report.uniform=one(false); report.graded=one(true); disp(report);
    function errors=one(graded)
        c=tornado_config; c.Nz=11; c.Nr=8; c.inletProfile='udf'; c.groundBC='no-slip'; c.dt=.005;
        if graded, c=tornado_ground_mesh(c,10,12); end
        m=tornado_build(c); y=tornado_project(m,zeros(m.ny,1));
        y(m.nq+1:end)=.3*sin((1:m.np)'/m.np*pi);
        old=tornado_carleman_physical_context(m,y); m.incrementSamples=tornado_increment_sampling(m);
        ctx=old; ctx.m=m; rng(91); X=.01*randn(m.ny,7);
        errors=zeros(1,3);
        for k=1:2
            modes={'linear','quadratic'}; a=tornado_carleman_physical_action(old,X,modes{k});
            b=tornado_carleman_physical_action(ctx,X,modes{k}); errors(k)=norm(a-b,'fro')/norm(a,'fro');
        end
        a=zeros(m.ny,1); b=a; S=zeros(m.ny,0); T=S; w=zeros(0,1); v=w;
        for k=1:20
            [a,S,w]=tornado_carleman_factor_step(old,a,S,w,2);
            [b,T,v]=tornado_carleman_factor_step(ctx,b,T,v,2);
        end
        errors(3)=norm(a-b)/norm(a); assert(max(errors)<1e-11);
    end
end
