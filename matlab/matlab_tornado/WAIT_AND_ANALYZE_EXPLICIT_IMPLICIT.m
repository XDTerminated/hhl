folder=fileparts(mfilename('fullpath')); addpath(folder);
outDir=fullfile(folder,'explicit_implicit_trial'); oldDir=fullfile(folder,'long_time_perturbation_test');
s=load(fullfile(oldDir,'experiment_setup.mat'),'study'); setup=s.study; m=tornado_build(setup.config); clear s;
study=compare_tornado_implicit_conditioning(m,setup.initialVelocity,outDir); clear study;
last={'reference_dt000625us_pert1.mat','explicit_dt020000us_N01_pert1.mat'}; ready=false;
while ~ready
    ready=true;
    for k=1:numel(last)
        try
            s=load(fullfile(outDir,last{k}),'run'); ready=ready && ismember(s.run.status,{'complete','rate_limit'}); clear s;
        catch
            ready=false;
        end
    end
    if ~ready, pause(5); end
end
summary=analyze_tornado_explicit_implicit(m,setup,outDir,oldDir);
