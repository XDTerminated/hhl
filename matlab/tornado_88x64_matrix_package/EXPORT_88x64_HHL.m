% Export an existing 88x64 no-slip run without rerunning the flow.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
inputFile=fullfile(tornadoFolder,'results_noslip_88x64_200s_dt005','tornado_results.mat');
opts=struct('stateTime',200,'N',10,'smallN',4);
opts.outputDir=fullfile(fileparts(inputFile),'hhl_handoff');
handoff=export_tornado_hhl(inputFile,opts);
