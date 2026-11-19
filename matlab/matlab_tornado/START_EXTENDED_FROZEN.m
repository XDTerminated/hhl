% Continue each existing trajectory from its own 300 s state through 600 s.
folder=fileparts(mfilename('fullpath')); addpath(folder);
oldDir=fullfile(folder,'long_time_perturbation_test');
outDir=fullfile(folder,'extended_error_accumulation'); if ~isfolder(outDir), mkdir(outDir); end
s=load(fullfile(oldDir,'experiment_setup.mat'),'study'); m=tornado_build(s.study.config);
s=load(fullfile(oldDir,'reference_N1_200to600.mat'),'run'); reference=s.run; clear s;
names={'unperturbed_N5','unperturbed_N10','perturbed_N1_eps1e6',...
    'perturbed_N5_eps1e6','perturbed_N10_eps1e6','perturbed_N1_eps1e4'};
Ns=[5 10 1 5 10 1];
for k=1:numel(names)
    target=fullfile(outDir,[names{k} '_300to600.mat']);
    if isfile(target)
        s=load(target,'run'); if strcmp(s.run.status,'complete'), clear s; continue; end
    end
    s=load(fullfile(oldDir,[names{k} '_200to300.mat']),'run'); y0=s.run.final; clear s;
    options=struct('snapshotSeconds',1,'progressSeconds',25,'outputFile',target);
    if startsWith(names{k},'unperturbed'), ref=reference; else, ref=[]; end
    run=run_tornado_continuation(m,y0,300,600,Ns(k),options,ref); clear run ref;
end
fprintf('Extended frozen and disturbance trajectories complete.\n');
