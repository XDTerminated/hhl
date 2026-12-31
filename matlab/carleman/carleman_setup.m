function dataDir=carleman_setup
%CARLEMAN_SETUP Add this folder and the tornado model to the path.
% Returns the package data folder, <repo>/data/carleman.
here=fileparts(mfilename('fullpath')); matlabDir=fileparts(here);
addpath(here,fullfile(matlabDir,'tornado','src'));
dataDir=fullfile(fileparts(matlabDir),'data','carleman');
end
