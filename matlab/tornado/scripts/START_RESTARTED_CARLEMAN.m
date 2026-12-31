% Full-grid own-state windowed Carleman comparison from the saved 200 s state.
folder=tornado_setup;
report=check_tornado_carleman_factors;
if ~isfolder(fullfile(folder,'checks')), mkdir(fullfile(folder,'checks')); end
save(fullfile(folder,'checks','restarted_carleman_factor_checks.mat'),'report');
outputDir=fullfile(folder,'long_time_perturbation_test');
loaded=load(fullfile(outputDir,'experiment_setup.mat'),'study'); setup=loaded.study;
m=tornado_build(setup.config);
options=struct('snapshotSeconds',1,'progressSeconds',10,'outputFile','');
reference=run_tornado_continuation(m,setup.initialVelocity,200,210,1,options);
studies=run_tornado_restarted_carleman(m,setup,reference,outputDir);
