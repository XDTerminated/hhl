% First paired explicit/implicit trial; no Carleman calculation is invoked.
folder=fileparts(mfilename('fullpath')); addpath(folder);
outDir=fullfile(folder,'explicit_implicit_trial'); if ~isfolder(outDir), mkdir(outDir); end
report=check_tornado_implicit; save(fullfile(outDir,'implicit_checks.mat'),'report');
s=load(fullfile(folder,'long_time_perturbation_test','experiment_setup.mat'),'study'); setup=s.study; clear s;
m=tornado_build(setup.config);
% Verify the full-grid scalar-block predictor before evolving any new case.
ctx=tornado_implicit_context(m,setup.initialVelocity); [H,b]=tornado_operator(m,setup.initialVelocity);
a=tornado_implicit_predictor(m,setup.initialVelocity,ctx,true);
v=(speye(m.ny)-m.c.dt*H)\(setup.initialVelocity+m.c.dt*b);
report.fullGridPredictorError=norm(a-v)/norm(v); assert(report.fullGridPredictorError<1e-11);
report.singleContextAssemblySeconds=ctx.assemblySeconds; report.singleContextFactorSeconds=ctx.factorSeconds;
save(fullfile(outDir,'implicit_checks.mat'),'report'); disp(report); clear ctx H b a v;
cases=[.005 1;.005 5;.005 10;.01 1;.02 1];
for row=1:size(cases,1)
    dt=cases(row,1); N=cases(row,2); m.c.dt=dt;
    for disturbed=[false true]
        y0=setup.initialVelocity+disturbed*setup.initialPerturbation;
        target=fullfile(outDir,sprintf('implicit_dt%06dus_N%02d_pert%d.mat',round(dt*1e6),N,disturbed));
        if ~isfile(target)
            options=struct('snapshotSeconds',.5,'progressSeconds',5,'outputFile',target);
            run=run_tornado_implicit(m,y0,200,220,N,options); clear run;
        end
    end
end
for row=1:size(cases,1)
    dt=cases(row,1); N=cases(row,2); m.c.dt=dt;
    for disturbed=[false true]
        % Reuse the identical existing .005 s trajectories where available.
        if dt==.005
            if disturbed, old=sprintf('perturbed_N%d_eps1e6_200to300.mat',N);
            elseif N==1, old='reference_N1_200to600.mat';
            else, old=sprintf('unperturbed_N%d_200to300.mat',N); end
            if isfile(fullfile(folder,'long_time_perturbation_test',old)), continue; end
        end
        target=fullfile(outDir,sprintf('explicit_dt%06dus_N%02d_pert%d.mat',round(dt*1e6),N,disturbed));
        if ~isfile(target)
            options=struct('snapshotSeconds',.5,'progressSeconds',5,'outputFile',target);
            try
                run=run_tornado_continuation(m,setup.initialVelocity+disturbed*setup.initialPerturbation,...
                    200,220,N,options); clear run;
            catch err
                if ~strcmp(err.identifier,'tornado:ContinuationRate'), rethrow(err); end
                fprintf('Explicit dt=%g hit its conservative rate safeguard; partial output retained.\n',dt);
            end
        end
    end
end
fprintf('Explicit/implicit paired trial complete.\n');
