function folder=tornado_results_dir
%TORNADO_RESULTS_DIR Generated MATLAB results: <repo>/output/matlab/tornado.
repo=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
folder=fullfile(repo,'output','matlab','tornado');
end
