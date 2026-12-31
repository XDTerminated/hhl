% Analyze the completed trajectories without changing the simulation.
folder=tornado_setup;
outputDir=fullfile(folder,'long_time_perturbation_test');
loaded=load(fullfile(outputDir,'experiment_setup.mat'),'study');
m=tornado_build(loaded.study.config);
summary=analyze_tornado_long_perturbation(m,outputDir);
