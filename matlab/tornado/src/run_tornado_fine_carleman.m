function study=run_tornado_fine_carleman(inputFile,opts)
%RUN_TORNADO_FINE_CARLEMAN Full-grid orders 1,2 using exact signed moment factors.
if nargin<2, opts=struct; end
if ~isfield(opts,'horizon'), opts.horizon=.5; end
if ~isfield(opts,'centerTime'), opts.centerTime=200; end
if ~isfield(opts,'outputDir'), opts.outputDir=fullfile(fileparts(inputFile),'carleman_fine'); end
if ~isfield(opts,'maxFactorBytes'), opts.maxFactorBytes=2*1024^3; end
assert(opts.horizon>0,'Use a positive test interval.');
if ~isfolder(opts.outputDir), mkdir(opts.outputDir); end
loaded=load(inputFile);
if isfield(loaded,'results')
    source=loaded.results; c=source.config;
    times=source.reference.snapshotSteps*c.dt;
    [delta,index]=min(abs(times-opts.centerTime)); assert(delta<1e-8);
    y0=source.reference.snapshots(:,index); originalSource=inputFile;
elseif isfield(loaded,'study') && isfield(loaded.study,'initialVelocity')
    seed=loaded.study; c=seed.config;
    assert(seed.options.centerTime==opts.centerTime,'Saved initial state is at a different time.');
    y0=seed.initialVelocity; originalSource=seed.sourceFile;
else
    error('Input must contain results or a saved fine Carleman study.');
end
clear loaded source seed;
fprintf('Building full-grid Carleman context: %d x %d cells.\n',c.Nz,c.Nr);
m=tornado_build(c); ctx=tornado_carleman_physical_context(m,y0);
steps=round(opts.horizon/c.dt); assert(abs(steps*c.dt-opts.horizon)<1e-10);
assert(8*double(m.ny)*(2*steps)<=opts.maxFactorBytes,...
    'Moment factors exceed maxFactorBytes. Reduce horizon or set an explicit larger budget.');
% Independent polynomial map check with a homogeneous random increment.
stream=RandStream('mt19937ar','Seed',5);
x=tornado_homogeneous_projection(m,randn(stream,m.ny,1));
x=x*(.001*norm(y0)/norm(x));
[H,b]=tornado_operator(m,y0+x,ctx.branch);
expected=tornado_project(m,y0+x+c.dt*(H*(y0+x)+b))-y0;
actual=ctx.d+tornado_homogeneous_projection(m,x+c.dt*tornado_carleman_physical_action(ctx,x,'linear'))...
    +c.dt*tornado_homogeneous_projection(m,tornado_carleman_physical_action(ctx,x,'quadratic'));
study.polynomialMapError=norm(actual-expected)/max(norm(expected),eps);
assert(study.polynomialMapError<1e-9);
ref=y0; branchIncrement=zeros(m.ny,1); a1=branchIncrement; a2=a1;
S=zeros(m.ny,0); weights=zeros(0,1); rows={}; clock=tic;
for step=1:steps
    previous1=y0+a1; previous2=y0+a2;
    [rhs,rate]=tornado_marching_rhs(m,ref);
    assert(c.dt*rate.rate<c.cflLimit,'Reference explicit-rate safeguard exceeded.');
    [ref,referenceImpulse]=tornado_project(m,ref+c.dt*rhs);
    branchIncrement=ctx.d+tornado_homogeneous_projection(m,branchIncrement+...
        c.dt*tornado_carleman_physical_action(ctx,branchIncrement,'linear'))...
        +c.dt*tornado_homogeneous_projection(m,tornado_carleman_physical_action(ctx,branchIncrement,'quadratic'));
    a1=tornado_carleman_factor_step(ctx,a1,[],[],1);
    [a2,S,weights]=tornado_carleman_factor_step(ctx,a2,S,weights,2);
    branchState=y0+branchIncrement;
    sample=tornado_transport_samples(m,ref); count=0; speed=0;
    for name={'U','V','W'}
        kind=name{1};
        for comp={'u','v'}
            component=comp{1}; v=sample.(kind).(component); mask=ctx.branch.(kind).(component);
            bad=v.*(2*mask-1)<-1e-10; count=count+nnz(bad);
            if any(bad), speed=max(speed,max(abs(v(bad)))); end
        end
    end
    rows(end+1,:)={step*c.dt,tornado_error(m,y0+a1,ref),tornado_error(m,y0+a2,ref),...
        tornado_error(m,y0+a1,branchState),tornado_error(m,y0+a2,branchState),...
        tornado_error(m,branchState,ref),count,speed,size(S,2)};
    if mod(step,max(1,round(steps/10)))==0
        fprintf('Fine Carleman %d x %d: %.3g / %.3g s; %d factors.\n',c.Nz,c.Nr,step*c.dt,opts.horizon,size(S,2));
    end
end
study.history=cell2table(rows,'VariableNames',{'ElapsedTime_s','Order1ErrorNS','Order2ErrorNS',...
    'Order1ErrorBranch','Order2ErrorBranch','BranchErrorNS','SignViolationCount',...
    'MaximumViolatingSpeed_mps','MomentFactorColumns'});
study.config=c; study.options=opts; study.sourceFile=inputFile; study.originalSourceFile=originalSource;
study.fullSpatialCoordinates=m.ny;
study.factorColumns=size(S,2); study.factorStorageBytes=8*numel(S);
study.equivalentDenseSecondMomentBytes=8*double(m.ny)^2;
study.additionalSpatialTruncation=false; study.momentRankTruncation=false;
study.seconds=toc(clock); study.initialVelocity=y0;
study.finalReference=ref; study.finalBranch=branchState;
study.finalCarleman=[y0+a1,y0+a2];
study.referencePressure=c.rho*referenceImpulse/c.dt;
study.carlemanPressures=zeros(m.np,2); previous={previous1,previous2};
for j=1:2
    rhs=tornado_marching_rhs(m,previous{j}); [~,p]=tornado_project(m,previous{j}+c.dt*rhs);
    study.carlemanPressures(:,j)=c.rho*p/c.dt;
end
study.pressureErrors=vecnorm(study.carlemanPressures-study.referencePressure)/norm(study.referencePressure);
writetable(study.history,fullfile(opts.outputDir,'fine_carleman_history.csv'));
save(fullfile(opts.outputDir,'fine_carleman_study.mat'),'study','-v7');
disp(study.history(end,:)); fprintf('Pressure errors: %.8g %.8g\n',study.pressureErrors);
end
