function report=test_solver_interface
% CLASSICAL INTERFACE TEST ONLY; the supplied mock is not an HHL algorithm.
addpath(fileparts(fileparts(mfilename('fullpath'))));folder=carleman_setup;
files=dir(fullfile(folder,'examples','*.mat'));worst=0;
for k=1:numel(files)
    file=fullfile(files(k).folder,files(k).name);
    result=run_carleman_hhl(file,@classical_test_callback);
    worst=max(worst,result.relativeResidual);
end
assert(worst<1e-9);
report.classicalInterfaceResidual=worst;report.exampleCount=numel(files);
report.quantumCircuitExecuted=false;
disp(report);
end
function out=classical_test_callback(H,b,metadata)
assert(metadata.signedSpectrum && isfield(metadata,'anchorIndex'));
state=H\b;out.state=exp(.23i)*state/norm(state);
end
