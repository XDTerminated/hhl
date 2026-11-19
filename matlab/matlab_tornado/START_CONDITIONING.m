% Run this after START_HERE or select an existing results MAT file below.
% This does not overwrite or rerun the existing flow simulation.
tornadoFolder=fileparts(mfilename('fullpath'));
addpath(tornadoFolder);
inputFile=fullfile(tornadoFolder,'results_200s','tornado_results.mat');
if ~isfile(inputFile)
    inputFile=fullfile(tornadoFolder,'results_startup80','tornado_results.mat');
end
opts.grid=[22 16];            % initial classical matrix diagnostic grid
opts.sampleTimes=[0 80 200];  % stored non-frozen states; unavailable times skipped
opts.N=[10 20];              % P5 for N=10; P10 for N=20
opts.outputDir=fullfile(tornadoFolder,'conditioning_results');
% For the actual flow grid, set opts.grid=[44 32]. Dense null-space basis
% construction and reduced propagators cost more memory and classical time.
study=run_tornado_conditioning(inputFile,opts);
