% Ground-refined axial mesh, fixed radial mesh, non-frozen laminar marching.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
cfg=tornado_config; cfg.inletProfile='udf'; cfg.groundBC='no-slip';
cfg=tornado_ground_mesh(cfg,80,96); cfg.Nr=128;
cfg.dt=.005; cfg.T=200; cfg.frozenSteps=1;
cfg.solveMode='sequential'; cfg.marchingPredictor='matrix-free'; cfg.checkAllAtOnce=false;
cfg.snapshotEvery=200; cfg.progressEvery=4000;
cfg.outputDir=fullfile(tornadoFolder,'results_udf_ground_refined_176x128_200s_dt005');
plot_tornado_inlet_profile(cfg,cfg.outputDir);
plot_tornado_ground_mesh(cfg,cfg.outputDir);
mesh=table((1:cfg.Nz)',cfg.zFaces(1:end-1),cfg.zFaces(2:end),diff(cfg.zFaces),...
    'VariableNames',{'Cell','Bottom_m','Top_m','Dz_m'});
writetable(mesh,fullfile(cfg.outputDir,'axial_mesh.csv'));
results=run_tornado_trial(cfg);
fprintf('Ground-refined outputs: %s\n',cfg.outputDir);
