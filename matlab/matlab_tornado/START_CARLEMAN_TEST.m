% Classical discrete-time Carleman pilot on the complete 11x8 spatial model.
% Same physical case; no retained-mode spatial approximation or quantum solve.
tornadoFolder=fileparts(mfilename('fullpath')); addpath(tornadoFolder);
opts=struct('centerTime',80,'horizon',10,'orders',[1 2 3],...
    'outputDir',fullfile(tornadoFolder,'carleman_spinup_10s'));
study=run_tornado_carleman_test(opts);
plot_tornado_carleman_fields(opts.outputDir);
