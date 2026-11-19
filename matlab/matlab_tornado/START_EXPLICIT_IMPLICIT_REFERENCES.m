% Same full-grid initial state and disturbance; finer-time explicit references.
folder=fileparts(mfilename('fullpath')); addpath(folder);
outDir=fullfile(folder,'explicit_implicit_trial'); if ~isfolder(outDir), mkdir(outDir); end
s=load(fullfile(folder,'long_time_perturbation_test','experiment_setup.mat'),'study'); setup=s.study; clear s;
m=tornado_build(setup.config);
for dt=[.00125 .000625]
    m.c.dt=dt;
    for disturbed=[false true]
        target=fullfile(outDir,sprintf('reference_dt%06dus_pert%d.mat',round(dt*1e6),disturbed));
        if isfile(target)
            s=load(target,'run'); if strcmp(s.run.status,'complete'), clear s; continue; end
        end
        options=struct('snapshotSeconds',.5,'progressSeconds',5,'outputFile',target);
        run=run_tornado_continuation(m,setup.initialVelocity+disturbed*setup.initialPerturbation,...
            200,220,1,options); clear run;
    end
end
fprintf('Fine-time explicit reference pairs complete.\n');
