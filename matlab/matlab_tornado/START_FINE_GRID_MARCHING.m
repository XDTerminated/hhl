% Fine-grid laminar reference with coefficient refresh at EVERY fine step.
% No space-time matrix, null-space basis or conditioning study is constructed.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
cfg=tornado_config;
cfg.inletProfile='udf'; cfg.groundBC='no-slip';
cfg.udfLengthScale=0.01; cfg.udfVelocityScale=0.01; cfg.udfReferenceHeight=20;
cfg.Nz=176; cfg.Nr=128; cfg.dt=0.005; cfg.T=200;
cfg.frozenSteps=1; cfg.solveMode='sequential'; cfg.checkAllAtOnce=false;
cfg.marchingPredictor='matrix-free'; % identical spatial stencils, direct RHS action
cfg.snapshotEvery=200; cfg.progressEvery=2000;
cfg.outputDir=fullfile(tornadoFolder,'results_udf_noslip_176x128_marching_200s_dt005');
plot_tornado_inlet_profile(cfg,cfg.outputDir);
results=run_tornado_trial(cfg);
fprintf('Fine-grid marching outputs: %s\n',cfg.outputDir);
