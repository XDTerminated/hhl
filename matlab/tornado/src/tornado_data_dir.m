function folder=tornado_data_dir
%TORNADO_DATA_DIR Reference data kept in git: <repo>/data/tornado.
repo=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
folder=fullfile(repo,'data','tornado');
end
