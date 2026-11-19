% Reference-grid comparison at the SAME physical parameters and time step.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
coarseFile=fullfile(tornadoFolder,'results_udf_noslip_88x64_200s_dt005','tornado_results.mat');
fineFile=fullfile(tornadoFolder,'results_udf_noslip_176x128_marching_200s_dt005','tornado_results.mat');
outputDir=fullfile(tornadoFolder,'comparison_udf_88x64_vs_176x128');
comparison=compare_tornado_marching_grids(coarseFile,fineFile,outputDir);
