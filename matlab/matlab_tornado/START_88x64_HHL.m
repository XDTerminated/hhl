% Laminar no-slip flow followed by frozen-window matrix export.
% Run this file from a fresh extracted package. No quantum SDK is required.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
cfg=tornado_config;
cfg.groundBC='no-slip'; cfg.Nz=88; cfg.Nr=64;
cfg.dt=0.005; cfg.T=200; cfg.frozenSteps=[1 5 10];
cfg.snapshotEvery=200; cfg.progressEvery=2000;
cfg.solveMode='sequential';
cfg.outputDir=fullfile(tornadoFolder,'results_noslip_88x64_200s_dt005');
results=run_tornado_trial(cfg);
opts=struct('stateTime',200,'N',10,'smallN',4);
opts.outputDir=fullfile(cfg.outputDir,'hhl_handoff');
handoff=export_tornado_hhl(fullfile(cfg.outputDir,'tornado_results.mat'),opts);
fprintf('Matrix export: %s\n',opts.outputDir);
