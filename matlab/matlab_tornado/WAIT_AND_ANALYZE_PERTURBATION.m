% Wait for the two independent test batches, then analyze their saved outputs.
folder=fileparts(mfilename('fullpath')); addpath(folder);
outputDir=fullfile(folder,'long_time_perturbation_test');
loaded=load(fullfile(outputDir,'experiment_setup.mat'),'study');
m=tornado_build(loaded.study.config);
lastFiles={'perturbed_N1_eps1e4_200to300.mat','restarted_carleman_window050ms_perturbed1.mat'};
ready=false;
while ~ready
    ready=true;
    for k=1:numel(lastFiles)
        try
            tail=load(fullfile(outputDir,lastFiles{k}),'run');
            ready=ready && strcmp(tail.run.status,'complete'); clear tail;
        catch
            ready=false;
        end
    end
    if ~ready, pause(5); end
end
summary=analyze_tornado_long_perturbation(m,outputDir);
