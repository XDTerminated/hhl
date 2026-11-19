% Wait for completed extended batches; preserve the earlier results directory.
folder=fileparts(mfilename('fullpath')); addpath(folder);
oldDir=fullfile(folder,'long_time_perturbation_test'); outDir=fullfile(folder,'extended_error_accumulation');
s=load(fullfile(oldDir,'experiment_setup.mat'),'study'); m=tornado_build(s.study.config); clear s;
last={'perturbed_N1_eps1e4_300to600.mat','restarted_carleman_window050ms_perturbed1_210to300.mat'};
ready=false;
while ~ready
    ready=true;
    for k=1:numel(last)
        try
            s=load(fullfile(outDir,last{k}),'run'); ready=ready && strcmp(s.run.status,'complete'); clear s;
        catch
            ready=false;
        end
    end
    if ~ready, pause(5); end
end
summary=analyze_tornado_extended_errors(m,oldDir,outDir);
