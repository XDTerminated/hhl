% Reproduce from the saved initial state of START_FINE_CARLEMAN.
% The preceding 200-second NS startup is not repeated.
tornadoFolder=tornado_setup;
inputFile=fullfile(tornadoFolder,'carleman_fine_ground176x128','fine_carleman_study.mat');
opts=struct('centerTime',200,'horizon',.5,...
    'outputDir',fullfile(tornadoFolder,'carleman_rerun_ground176x128'));
study=run_tornado_fine_carleman(inputFile,opts);
