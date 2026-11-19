function study=run_tornado_carleman_test(opts)
%RUN_TORNADO_CARLEMAN_TEST Exact coarse spatial reduction, local discrete lift.
if nargin<1, opts=struct; end
if ~isfield(opts,'horizon'), opts.horizon=1; end
if ~isfield(opts,'orders'), opts.orders=[1 2 3]; end
if ~isfield(opts,'centerTime'), opts.centerTime=200; end
if ~isfield(opts,'outputDir'), opts.outputDir=fullfile(fileparts(mfilename('fullpath')),'carleman_test'); end
if ~isfolder(opts.outputDir), mkdir(opts.outputDir); end
c=tornado_config; c.Nz=11; c.Nr=8; c.inletProfile='udf'; c.groundBC='no-slip';
c.dt=.005; c.T=200; c.frozenSteps=1; c.checkAllAtOnce=false;
c.marchingPredictor='matrix-free'; c.snapshotEvery=2000; c.progressEvery=0; c.makePlots=false;
c.outputDir=fullfile(opts.outputDir,'coarse_reference');
source=run_tornado_trial(c); m=tornado_build(c); red=tornado_reduction(m);
times=source.reference.snapshotSteps*c.dt;
[delta,index]=min(abs(times-opts.centerTime)); assert(delta<1e-8,'Center time is not saved.');
y0=source.reference.snapshots(:,index); n=red.n;
V=red.Uref*(red.Z./red.sy); R=(red.Z'.*red.sy')/red.Uref;
samples=tornado_transport_samples(m,y0); kinds={'U','V','W'};
for k=1:3, name=kinds{k}; branch.(name).u=samples.(name).u>=0; branch.(name).v=samples.(name).v>=0; end
[H0,b0]=tornado_operator(m,y0,branch); g=R*(H0*y0+b0);
J=zeros(n); F2=zeros(n,n*n);
for i=1:n
    [Hi,bi]=tornado_operator(m,y0+V(:,i),branch); Hi=Hi-H0; bi=bi-b0;
    J(:,i)=R*(H0*V(:,i)+Hi*y0+bi);
    F2(:,(i-1)*n+(1:n))=R*(Hi*V);
end
% Polynomial identity is checked against independently evaluated branch RHS.
stream=RandStream('mt19937ar','Seed',4); errors=zeros(3,1);
for j=1:3
    a=randn(stream,n,1); a=a*(.01*norm(y0)/norm(V*a));
    y=y0+V*a; [H,b]=tornado_operator(m,y,branch);
    direct=R*(H*y+b); approx=g+J*a+F2*kron(a,a);
    errors(j)=norm(approx-direct)/max(norm(direct),eps);
end
assert(max(errors)<1e-10);
steps=round(opts.horizon/c.dt); assert(abs(steps*c.dt-opts.horizon)<1e-10);
d=c.dt*g; B=eye(n)+c.dt*J; Q=c.dt*F2;
orders=opts.orders; A=cell(size(orders)); M=A; T=A;
for j=1:numel(orders)
    A{j}=zeros(n,1);
    if orders(j)>=2, M{j}=zeros(n); end
    if orders(j)>=3, T{j}=zeros(n,n,n); end
end
ref=y0; aBranch=zeros(n,1); rows={};
fprintf('Carleman test: full coarse reduced dimension %d; %d steps.\n',n,steps);
for step=1:steps
    [rhs,~,~]=tornado_marching_rhs(m,ref); [ref,referenceImpulse]=tornado_project(m,ref+c.dt*rhs);
    aBranch=d+B*aBranch+Q*kron(aBranch,aBranch);
    samples=tornado_transport_samples(m,ref); violations=0; magnitude=0;
    for k=1:3
        name=kinds{k};
        for component={'u','v'}
            field=component{1}; a=samples.(name).(field); signs=2*branch.(name).(field)-1;
            bad=signs.*a<-1e-10; violations=violations+nnz(bad);
            if any(bad), magnitude=max(magnitude,max(abs(a(bad)))); end
        end
    end
    branchState=y0+V*aBranch;
    branchError=tornado_error(m,branchState,ref);
    for j=1:numel(orders)
        if step==steps, previousY{j}=y0+V*A{j}; end
        [A{j},M{j},T{j}]=tornado_carleman_map_step(d,B,Q,A{j},M{j},T{j},orders(j));
        y=y0+V*A{j};
        rows(end+1,:)={step*c.dt,orders(j),tornado_error(m,y,ref),...
            tornado_error(m,y,branchState),branchError,violations,magnitude};
    end
    if mod(step,max(20,round(steps/10)))==0, fprintf('Carleman window %.3g / %.3g s\n',step*c.dt,opts.horizon); end
end
study.history=cell2table(rows,'VariableNames',{'ElapsedTime_s','CarlemanOrder',...
    'ErrorAgainstUpwindNS','ErrorAgainstBranchModel','BranchModelError',...
    'SignViolationCount','MaximumViolatingSpeed_mps'});
study.config=c; study.options=opts; study.centerTime=opts.centerTime; study.spatialDimension=n;
study.polynomialIdentityErrors=errors; study.fullSpatialBasis=true;
study.liftDimensions=arrayfun(@(p)sum(n.^(0:p)),orders);
study.lastStates=A; study.initialVelocity=y0;
study.velocityBasis=V; study.branch=branch;
study.finalCarleman=zeros(m.ny,numel(orders));
for j=1:numel(orders), study.finalCarleman(:,j)=y0+V*A{j}; end
study.finalReference=ref; study.finalBranch=branchState;
study.referencePressure=c.rho*referenceImpulse/c.dt;
study.carlemanPressures=zeros(m.np,numel(orders));
study.pressureErrors=zeros(size(orders));
for j=1:numel(orders)
    rhs=tornado_marching_rhs(m,previousY{j});
    [~,impulse]=tornado_project(m,previousY{j}+c.dt*rhs);
    study.carlemanPressures(:,j)=c.rho*impulse/c.dt;
    study.pressureErrors(j)=norm(study.carlemanPressures(:,j)-study.referencePressure)/norm(study.referencePressure);
end
writetable(study.history,fullfile(opts.outputDir,'carleman_history.csv'));
save(fullfile(opts.outputDir,'carleman_study.mat'),'study','-v7');
fig=figure('Visible','off','Color','w','Position',[80 80 1100 450]);
layout=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
for panel=1:2
    ax=nexttile(layout); hold(ax,'on');
    for j=1:numel(orders)
        s=study.history(study.history.CarlemanOrder==orders(j),:);
        if panel==1, e=s.ErrorAgainstUpwindNS; else, e=s.ErrorAgainstBranchModel; end
        semilogy(ax,s.ElapsedTime_s,max(e,1e-16),'LineWidth',1.2,'DisplayName',sprintf('Order %d',orders(j)));
    end
    set(ax,'YScale','log','Color','w','XColor','k','YColor','k'); grid(ax,'on');
    xlabel(ax,sprintf('Elapsed time from t=%g s (s)',opts.centerTime),'Color','k'); ylabel(ax,'Relative velocity L2 difference','Color','k');
    if panel==1, title(ax,'Against original upwind NS reference','Color','k');
    else, title(ax,'Against nonlinear fixed-stencil branch','Color','k'); end
    lg=legend(ax,'Location','best'); set(lg,'Color','w','TextColor','k');
end
exportgraphics(fig,fullfile(opts.outputDir,'carleman_comparison.png'),'Resolution',170,'BackgroundColor','white'); close(fig);
disp(study.history(study.history.ElapsedTime_s==opts.horizon,:));
fprintf('Final pressure relative errors by order: '); fprintf('%.6g ',study.pressureErrors); fprintf('\n');
end
