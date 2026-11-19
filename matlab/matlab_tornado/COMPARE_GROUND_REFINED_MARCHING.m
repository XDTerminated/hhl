tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
uniformFile=fullfile(tornadoFolder,'results_udf_noslip_176x128_marching_200s_dt005','tornado_results.mat');
gradedFile=fullfile(tornadoFolder,'results_udf_ground_refined_176x128_200s_dt005','tornado_results.mat');
outputDir=fullfile(tornadoFolder,'comparison_uniform_vs_ground_refined');
comparison=compare_tornado_ground_mesh(uniformFile,gradedFile,outputDir);
