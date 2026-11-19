% Full spatial grids; orders 1,2 with exact signed factors, no spatial ROM.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
opts=struct('centerTime',200,'horizon',.5,...
    'outputDir',fullfile(tornadoFolder,'carleman_fine_88x64'));
study=run_tornado_fine_carleman(fullfile(tornadoFolder,...
    'results_udf_noslip_88x64_200s_dt005','tornado_results.mat'),opts);
opts.outputDir=fullfile(tornadoFolder,'carleman_fine_ground176x128');
study=run_tornado_fine_carleman(fullfile(tornadoFolder,...
    'results_udf_ground_refined_176x128_200s_dt005','tornado_results.mat'),opts);
summarize_tornado_fine_carleman(tornadoFolder);
