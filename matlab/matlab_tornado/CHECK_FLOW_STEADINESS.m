% Diagnose the saved non-frozen results; does not rerun the flow calculation.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
files={fullfile(tornadoFolder,'results_udf_noslip_88x64_200s_dt005','tornado_results.mat'),...
    fullfile(tornadoFolder,'results_udf_noslip_176x128_marching_200s_dt005','tornado_results.mat'),...
    fullfile(tornadoFolder,'results_udf_ground_refined_176x128_200s_dt005','tornado_results.mat')};
labels={'Uniform 88 x 64','Uniform 176 x 128','Ground refined 176 x 128'};
outputDir=fullfile(tornadoFolder,'unsteadiness_analysis');
analysis=analyze_tornado_unsteadiness(files,labels,outputDir);
