function run=run_restarted_carleman_hhl(hhlSolver,options)
% Each window is a Carleman space-time linear solve through the HHL callback.
% Classical full-state readout, branch refresh, and lift resets occur BETWEEN
% windows, never between the fine steps inside a window.
if nargin<2,options=struct;end
if ~isfield(options,'rank'),options.rank=2;end
if ~isfield(options,'order'),options.order=2;end
if ~isfield(options,'windows'),options.windows=1;end
if ~isfield(options,'stepsPerWindow'),options.stepsPerWindow=10;end
if ~isfield(options,'perturbed'),options.perturbed=false;end
if ~isfield(options,'maxImaginaryRatio'),options.maxImaginaryRatio=1e-6;end
if ~isfield(options,'maxResidual'),options.maxResidual=1e-3;end
assert(isa(hhlSolver,'function_handle'),'An external HHL solver is required.');
assert(ismember(options.rank,[2 4 8]) && ismember(options.order,[1 2]));
assert(options.windows>=1 && options.windows==fix(options.windows));
folder=fileparts(mfilename('fullpath'));addpath(fullfile(folder,'model'));
s=load(fullfile(folder,'data','case_data.mat'),'caseData');C=s.caseData;
b=load(fullfile(folder,'data','increment_bases.mat'),'bases');V=b.bases.(sprintf('r%d',options.rank));
m=carleman_model(C.config);
y=C.initialVelocity+double(options.perturbed)*C.initialPerturbation;
run.initial=y;run.options=options;run.endpointTimes=400;run.endpoints=y;
run.spatialApproximation=true;run.windowDiagnostics=cell(options.windows,1);
for k=1:options.windows
    time=400+(k-1)*options.stepsPerWindow*m.c.dt;
    [poly,ctx]=make_local_polynomial(m,y,V,10,time);
    p=carleman_problem(poly,options.order,options.stepsPerWindow);
    metadata=rmfield(p,{'A','rhs','Hscaled','rhsNormalized','K','z0'});
    state=hhlSolver(p.Hscaled,p.rhsNormalized,metadata);
    if isstruct(state),state=state.state;end
    result=decode_carleman_hhl(p,state);
    assert(result.relativeResidual<=options.maxResidual,'HHL state residual exceeds the configured limit.');
    assert(result.relativeImaginaryPart<=options.maxImaginaryRatio,'Decoded real-system state has a large imaginary part.');
    Y=y+10*V*real(result.coordinates);
    % Audit all decoded fine states against the window's upwind branch.
    bad=0;speed=0;
    for j=1:size(Y,2)
        samples=tornado_transport_samples(m,Y(:,j));
        for name={'U','V','W'}
            kind=name{1};
            for comp={'u','v'}
                field=comp{1};v=samples.(kind).(field);
                wrong=(2*ctx.branch.(kind).(field)-1).*v < -1e-10;
                bad=bad+nnz(wrong);if any(wrong),speed=max(speed,max(abs(v(wrong))));end
            end
        end
    end
    result.branchViolationSamples=bad;result.maxBranchViolationSpeed=speed;
    y=Y(:,end);run.endpointTimes(end+1)=time+options.stepsPerWindow*m.c.dt;
    run.endpoints(:,end+1)=y;run.windowDiagnostics{k}=result;
end
run.final=y;run.dt=m.c.dt;run.description='Restarted Galerkin Carleman with externally supplied HHL solves';
end
