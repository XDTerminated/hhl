% Open this file in MATLAB and press Run.
% The manuscript is not edited by this calculation.
tornadoFolder = fileparts(mfilename('fullpath'));
addpath(tornadoFolder);

cfg = tornado_config;
% Edit these settings for a short first run or a longer startup:
cfg.T = 20;                  % seconds; use 80 to extend the startup
cfg.Nz = 44; cfg.Nr = 32;    % 22x16, 44x32, 88x64 keep the boundary alignment
cfg.dt = 0.01;              % seconds
cfg.frozenSteps = [1 5 10];
cfg.solveMode = 'sequential'; % change to 'all-at-once' for frozen-window solves
% Sequential mode also includes a separate all-at-once equivalence check.

results = run_tornado_trial(cfg);
fprintf('Outputs are in %s\n',cfg.outputDir);
