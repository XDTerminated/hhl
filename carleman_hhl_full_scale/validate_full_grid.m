function checks=validate_full_grid
% Licensed MATLAB verification against the original existing NS/Carleman code.
folder=fileparts(mfilename('fullpath'));addpath(fullfile(folder,'model'));
s=load(fullfile(folder,'data','case_data.mat'),'caseData');C=s.caseData;
m=carleman_model(C.config);
ctx=tornado_carleman_physical_context(m,C.initialVelocity);
s=load(fullfile(folder,'data','full_grid_polynomial.mat'),'ops');ops=s.ops;
stream=RandStream('mt19937ar','Seed',704);X=.001*randn(stream,m.ny,3);
J=tornado_carleman_physical_action(ctx,X,'linear');
checks.Jerror=norm(ops.J*X-J,'fro')/norm(J,'fro');
Q=m.c.dt*10*tornado_homogeneous_projection(m,tornado_carleman_physical_action(ctx,X,'quadratic'));
checks.Qerror=norm(full_grid_polynomial_action(ops,X,'Qdiagonal')-Q,'fro')/norm(Q,'fro');
checks.dError=norm(ops.d-ctx.d/10)/norm(ctx.d/10);
y=C.initialVelocity;
for step=1:200,y=tornado_project(m,y+m.c.dt*tornado_marching_rhs(m,y));end
saved=load(fullfile(folder,'validation','saved_matlab_replay.mat'),'reference');
checks.originalMatlabReplayError=tornado_error(m,y,saved.reference.finalVelocity);
s=load(fullfile(folder,'data','increment_bases.mat'),'bases');
checks.maxReducedCoefficientError=0;
for r=[2 4 8]
    [actual,~]=make_local_polynomial(m,C.initialVelocity,s.bases.(sprintf('r%d',r)),10,400);
    old=load(fullfile(folder,'data',sprintf('polynomial_r%02d.mat',r)),'poly');
    for name={'d','B','Q'}
        field=name{1};a=actual.(field);b=old.poly.(field);
        checks.maxReducedCoefficientError=max(checks.maxReducedCoefficientError,norm(a-b,'fro')/max(norm(a,'fro'),eps));
    end
end
assert(max(cell2mat(struct2cell(checks)))<1e-9);disp(checks);
end
