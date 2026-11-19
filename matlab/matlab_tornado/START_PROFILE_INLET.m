% Scaled UDF radial/swirl profiles, no-slip ground, laminar NS equations.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
cfg=tornado_config;
cfg.inletProfile='udf';
cfg.udfLengthScale=0.01; cfg.udfVelocityScale=0.01;
cfg.udfReferenceHeight=20;
cfg.groundBC='no-slip';
cfg.Nz=88; cfg.Nr=64; cfg.dt=0.005; cfg.T=200;
cfg.frozenSteps=[1 5 10]; cfg.solveMode='sequential';
cfg.snapshotEvery=200; cfg.progressEvery=4000;
cfg.outputDir=fullfile(tornadoFolder,...
    sprintf('results_udf_noslip_%dx%d_200s_dt005',cfg.Nz,cfg.Nr));
plot_tornado_inlet_profile(cfg,cfg.outputDir);
results=run_tornado_trial(cfg);
fprintf('Profile-inlet outputs: %s\n',cfg.outputDir);
