% Continue existing 210 s Carleman states to 300 s, retaining accumulated error.
folder=fileparts(mfilename('fullpath')); addpath(folder);
oldDir=fullfile(folder,'long_time_perturbation_test');
outDir=fullfile(folder,'extended_error_accumulation'); if ~isfolder(outDir), mkdir(outDir); end
report=check_tornado_carleman_blocks;
s=load(fullfile(oldDir,'experiment_setup.mat'),'study'); m=tornado_build(s.study.config);
m.incrementSamples=tornado_increment_sampling(m);
% Check full-grid block actions against the original columnwise implementation.
ctx=tornado_carleman_physical_context(m,s.study.initialVelocity);
oldctx=ctx; oldctx.m=rmfield(m,'incrementSamples'); rng(92); X=.001*randn(m.ny,3);
for j=1:2
    modes={'linear','quadratic'};
    a=tornado_carleman_physical_action(oldctx,X,modes{j}); b=tornado_carleman_physical_action(ctx,X,modes{j});
    report.fineActionErrors(j)=norm(a-b,'fro')/norm(a,'fro');
end
assert(max(report.fineActionErrors)<1e-11); disp(report);
save(fullfile(outDir,'block_action_checks.mat'),'report'); clear ctx oldctx X a b s;
s=load(fullfile(oldDir,'reference_N1_200to600.mat'),'run'); reference=s.run; clear s;
windows=[.05 .1 .05]; perturbed=[false false true];
for trial=1:3
    name=sprintf('restarted_carleman_window%03dms_perturbed%d',round(1000*windows(trial)),perturbed(trial));
    target=fullfile(outDir,[name '_210to300.mat']);
    if isfile(target)
        s=load(target,'run'); if strcmp(s.run.status,'complete'), clear s; continue; end
    end
    s=load(fullfile(oldDir,[name '.mat']),'run'); y0=s.run.final; clear s;
    options=struct('outputFile',target);
    run=run_tornado_carleman_continuation(m,y0,210,300,windows(trial),perturbed(trial),options,reference); clear run;
end
fprintf('Extended restarted Carleman trajectories complete.\n');
