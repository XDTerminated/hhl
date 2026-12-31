% Export an existing 88x64 no-slip run without rerunning the flow.
tornadoFolder=tornado_setup;
inputFile=fullfile(tornado_data_dir,'results_noslip_88x64_200s_dt005','tornado_results.mat');
opts=struct('stateTime',200,'N',10,'smallN',4);
opts.outputDir=fullfile(tornadoFolder,'results_noslip_88x64_200s_dt005','hhl_handoff');
handoff=export_tornado_hhl(inputFile,opts);
