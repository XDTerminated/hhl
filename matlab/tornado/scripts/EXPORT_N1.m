% Rebuild and validate the N=1 system from the saved 200 s velocity.
outputDir = fullfile(tornado_setup,'frozen_88x64_N1');
sourceFile = fullfile(tornado_data_dir,'frozen_88x64_N1','source_snapshot.mat');
opts = struct('stateTime',200,'N',1,'fullOnly',true,'outputDir',outputDir);
export_tornado_hhl(sourceFile,opts);

data = load(fullfile(outputDir,'full_frozen_system.mat'),'fullSystem');
system = data.fullSystem;
assert(system.N == 1 && issparse(system.A));
assert(isequal(size(system.A),[22400 22400]));
x = system.A\system.rhs;
relativeResidual = norm(system.A*x-system.rhs)/norm(system.rhs);
relativeDifference = norm(x-system.reference)/norm(system.reference);
assert(relativeResidual < 1e-10 && relativeDifference < 1e-10);
fprintf('Order %d, nonzeros %d\n',size(system.A,1),nnz(system.A));
fprintf('Projection residual %.3e, direct solve residual %.3e\n', ...
    system.relativeResidual,relativeResidual);
fprintf('Direct solve relative difference from projection %.3e\n',relativeDifference);
