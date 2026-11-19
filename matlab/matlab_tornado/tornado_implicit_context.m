function ctx=tornado_implicit_context(m,yFrozen)
%TORNADO_IMPLICIT_CONTEXT Factor I-dt*H once per frozen interval.
timer=tic; ctx=tornado_predictor_blocks(m,yFrozen); dt=m.c.dt;
for name={'U','V','W'}
    kind=name{1}; H=ctx.(['H' kind]);
    ctx.(['M' kind])=speye(size(H,1))-dt*H;
end
ctx.assemblySeconds=toc(timer); timer=tic;
for name={'U','V','W'}
    kind=name{1}; ctx.(['solve' kind])=decomposition(ctx.(['M' kind]),'lu');
end
ctx.factorSeconds=toc(timer);
end
