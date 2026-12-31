function report=test_restart_interface
% CLASSICAL integration fixture, not HHL or quantum simulation.
addpath(fileparts(fileparts(mfilename('fullpath'))));folder=carleman_setup;
o=struct('rank',2,'order',2,'windows',2,'stepsPerWindow',2);
run=run_restarted_carleman_hhl(@classical_test_callback,o);
assert(abs(run.endpointTimes(end)-400.04)<1e-10 && size(run.endpoints,2)==3);
report.maxResidual=max(cellfun(@(r)r.relativeResidual,run.windowDiagnostics));
report.maxImaginaryPart=max(cellfun(@(r)r.relativeImaginaryPart,run.windowDiagnostics));
% A second call uses the perturbed source and the cached original grid.
o.perturbed=true;o.rank=4;o.stepsPerWindow=10;o.windows=1;
other=run_restarted_carleman_hhl(@classical_test_callback,o);
report.maxResidual=max(report.maxResidual,other.windowDiagnostics{1}.relativeResidual);
assert(report.maxResidual<1e-9 && report.maxImaginaryPart<1e-9);
report.quantumCircuitExecuted=false;report.classicalOnly=true;disp(report);
end
function out=classical_test_callback(H,b,~)
out.state=exp(-.4i)*(H\b);
end
