function resultsDir=tornado_setup
%TORNADO_SETUP Add the tornado code to the path; return the results folder.
root=fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'src'),fullfile(root,'checks'));
resultsDir=tornado_results_dir;
end
