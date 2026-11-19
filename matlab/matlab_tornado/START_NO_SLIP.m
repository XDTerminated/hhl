% Run the no-slip ground case with matched non-frozen and frozen solutions.
tornadoFolder=fileparts(mfilename('fullpath'));
addpath(tornadoFolder);
cfg=tornado_config;
cfg.groundBC='no-slip';
cfg.Nz=44; cfg.Nr=32; % use 88 and 64 for the second grid
cfg.dt=0.005; cfg.T=200;
cfg.frozenSteps=[1 5 10];
cfg.snapshotEvery=200; cfg.progressEvery=2000;
cfg.solveMode='sequential';
cfg.outputDir=fullfile(tornadoFolder,...
    sprintf('results_noslip_%dx%d_200s_dt005',cfg.Nz,cfg.Nr));
results=run_tornado_trial(cfg);
fprintf('No-slip outputs: %s\n',cfg.outputDir);
