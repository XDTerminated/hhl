% Wait for complete full-scale marching and Carleman outputs, then analyze.
folder=fileparts(mfilename('fullpath')); addpath(folder);
c=tornado_full_scale_config; outDir=c.outputDir; m=tornado_build(c);
last={'perturbed_N1_eps1e4_400to600.mat','carleman_window100ms_perturbed1_400to600.mat'};
ready=false;
while ~ready
    ready=true;
    for k=1:numel(last)
        try
            s=load(fullfile(outDir,last{k}),'run'); ready=ready && strcmp(s.run.status,'complete'); clear s;
        catch, ready=false;
        end
    end
    if ~ready, pause(5); end
end
summary=analyze_tornado_full_scale(m,outDir);
