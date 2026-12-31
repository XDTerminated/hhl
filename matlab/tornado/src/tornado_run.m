function run = tornado_run(m,N,reference)
%TORNADO_RUN Sequential Euler/projection steps with coefficient refresh N.
% reference is optional, for trajectory errors against the same-grid N=1 run.
if nargin<3, reference=[]; end
c=m.c; nt=round(c.T/c.dt);
assert(abs(nt*c.dt-c.T)<1e-10, 'T/dt must be an integer.');
assert(N>=1 && N==round(N));
assert(ismember(c.solveMode,{'sequential','all-at-once'}), 'Unknown solveMode.');
spaceTime=strcmp(c.solveMode,'all-at-once') && N>1;
matrixFree=N==1 && isfield(c,'marchingPredictor') && strcmp(c.marchingPredictor,'matrix-free');
[y,~]=tornado_project(m,zeros(m.ny,1));
saveSteps=unique([0:c.snapshotEvery:nt,nt]);
run.snapshots=zeros(m.ny,numel(saveSteps)); run.snapshots(:,1)=y;
run.snapshotSteps=saveSteps; run.t=(0:nt)'*c.dt; run.N=N;
names={'divergenceInf','fluxRelativeError','outletFlow','maxSwirl','kineticEnergy','maxCFL','pressureMin','pressureMax','backflowFraction'};
for k=1:numel(names), run.(names{k})=zeros(nt+1,1); end
run.snapshotError=nan(numel(saveSteps),1); run.snapshotError(1)=0;
record(1,zeros(m.np,1),0);
clock=tic; count=1;
for step=1:nt
    if matrixFree
        [rhs,st,f]=tornado_marching_rhs(m,y);
    elseif mod(step-1,N)==0
        [H,b,st]=tornado_operator(m,y);
        if spaceTime
            window=tornado_all_at_once(m,y,min(N,nt-step+1));
        end
    end
    % Also check the evolving state inside a frozen window, using the actual
    % velocities rather than only the older frozen coefficients.
    if ~matrixFree, f=tornado_fields(m,y); end
    axialRate=abs(f.uzCell)./m.dzCell;
    currentRate=max(axialRate(:)+abs(f.urCell(:))/m.dr) ...
        +2*max(abs(f.utheta(:)./m.opW.rad));
    cfl=c.dt*max(st.rate,currentRate);
    if ~isfinite(cfl) || cfl>c.cflLimit
        error('tornado:Stability','N=%d, t=%.4g: explicit rate*dt=%.3g exceeds %.3g. Reduce dt.',N,(step-1)*c.dt,cfl,c.cflLimit);
    end
    if spaceTime
        j=mod(step-1,N)+1; y=window.states(:,j); pi=window.pressureImpulses(:,j);
    elseif matrixFree
        [y,pi]=tornado_project(m,y+c.dt*rhs);
    else
        [y,pi]=tornado_project(m,y+c.dt*(H*y+b));
    end
    assert(all(isfinite(y)), 'Nonfinite velocity encountered.');
    record(step+1,pi,cfl);
    if count<numel(saveSteps) && step==saveSteps(count+1)
        count=count+1; run.snapshots(:,count)=y;
        if ~isempty(reference)
            run.snapshotError(count)=tornado_error(m,y,reference.snapshots(:,count));
        end
    end
    if c.progressEvery>0 && mod(step,c.progressEvery)==0
        fprintf('N=%d: t=%g s, max|swirl|=%g m/s, flux mismatch=%.2e\n',N,step*c.dt,run.maxSwirl(step+1),run.fluxRelativeError(step+1));
    end
end
run.seconds=toc(clock); run.final=y; run.pressure=c.rho*pi/c.dt;
run.finalFields=tornado_fields(m,y);
    function record(k,impulse,cfl)
        f=tornado_fields(m,y);
        run.divergenceInf(k)=norm(m.Dy*y+m.d,inf);
        qout=2*piConst()*sum(m.r(m.outlet).*f.uz(end,m.outlet))*m.dr;
        qin=-2*piConst()*c.R*sum(m.vb(:,end).*m.dzCell);
        run.outletFlow(k)=qout;
        run.fluxRelativeError(k)=abs(qout-qin)/qin;
        run.maxSwirl(k)=max(abs(f.utheta(:)));
        run.kineticEnergy(k)=piConst()*c.rho*sum(m.vol.*(f.uzCell(:).^2+f.urCell(:).^2+f.utheta(:).^2));
        run.maxCFL(k)=cfl;
        run.pressureMin(k)=min(c.rho*impulse/c.dt);
        run.pressureMax(k)=max(c.rho*impulse/c.dt);
        run.backflowFraction(k)=mean(f.uz(end,m.outlet)<-1e-10);
    end
end
function p=piConst()
% Avoid shadowing MATLAB's pi constant by the pressure-impulse variable.
p=acos(-1);
end
