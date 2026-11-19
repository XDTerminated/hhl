% Independent own-state Carleman run; reference errors are evaluated afterward.
folder=fileparts(mfilename('fullpath')); addpath(folder);
c=tornado_full_scale_config; outDir=c.outputDir; m=tornado_build(c);
m.incrementSamples=tornado_increment_sampling(m);
ready=false;
while ~ready
    try, s=load(fullfile(outDir,'experiment_setup.mat'),'study'); ready=true;
    catch, pause(5); end
end
study=s.study; clear s;
ctx=tornado_carleman_physical_context(m,study.initialVelocity);
old=ctx; old.m=rmfield(m,'incrementSamples'); rng(103); X=.001*randn(m.ny,3);
for j=1:2
    modes={'linear','quadratic'};
    a=tornado_carleman_physical_action(ctx,X,modes{j}); b=tornado_carleman_physical_action(old,X,modes{j});
    report.fullBlockActionErrors(j)=norm(a-b,'fro')/norm(b,'fro');
end
assert(max(report.fullBlockActionErrors)<1e-11);
save(fullfile(outDir,'carleman_block_checks.mat'),'report'); clear ctx old a b X;
for perturbed=[false true]
    y0=study.initialVelocity+double(perturbed)*study.initialPerturbation;
    options=struct('snapshotSeconds',2,'progressSeconds',20,'outputFile',...
        fullfile(outDir,sprintf('carleman_window100ms_perturbed%d_400to600.mat',perturbed)));
    run=run_tornado_carleman_continuation(m,y0,400,600,.1,perturbed,options,[]); clear run;
end
fprintf('Full-scale paired Carleman tests completed.\n');
