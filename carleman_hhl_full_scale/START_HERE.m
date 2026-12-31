% Load a small, genuine Carleman linear system from the full-scale source.
% This script loads inputs only. It does not execute HHL or a classical solve.
packageFolder=fileparts(mfilename('fullpath'));addpath(packageFolder);
exampleFile=fullfile(packageFolder,'examples','carleman_r02_order2_steps2.mat');
loaded=load(exampleFile,'problem');problem=loaded.problem;
Hscaled=problem.Hscaled;rhsNormalized=problem.rhsNormalized;
fprintf('Full-scale source: H=1100 m, R=800 m, no-slip, half-UDF, 176x128 grid.\n');
fprintf('Loaded example: %d Galerkin modes, order %d, %d fine steps.\n',problem.n,problem.order,problem.steps);
fprintf('Native system %dx%d; padded Hermitian input %dx%d.\n',size(problem.A),size(Hscaled));
fprintf('This example is a spatial approximation, not the full-grid lifted system.\n');
fprintf('HHL callback interface: run_carleman_hhl(exampleFile,solverHandle).\n');
fprintf('No HHL circuit has been executed by this script.\n');
