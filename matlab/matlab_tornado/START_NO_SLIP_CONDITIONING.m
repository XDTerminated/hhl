% Test saved no-slip snapshots on the same spatial grid as their source.
tornadoFolder=fileparts(mfilename('fullpath'));
addpath(tornadoFolder);
inputFile=fullfile(tornadoFolder,'results_noslip_44x32_200s_dt005','tornado_results.mat');
assert(isfile(inputFile),'Run START_NO_SLIP first or edit inputFile to your saved no-slip result.');
loaded=load(inputFile,'results');
assert(isfield(loaded.results.config,'groundBC') && ...
    strcmp(loaded.results.config.groundBC,'no-slip'),'Select a no-slip source file.');
opts=struct;
opts.grid=[loaded.results.config.Nz loaded.results.config.Nr];
opts.sampleTimes=[0 80 200]; opts.N=[10 20];
opts.explicitOrderLimit=0; opts.fullSolveOrderLimit=0;
opts.outputDir=fullfile(fileparts(inputFile),'conditioning');
clear loaded;
study=run_tornado_conditioning(inputFile,opts);
