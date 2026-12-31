function results = run_tornado_trial(c)
%RUN_TORNADO_TRIAL Reference, frozen comparisons, and one space-time check.
% Usage: results=run_tornado_trial;
%        c=tornado_config; c.T=2; results=run_tornado_trial(c);
if nargin==0, c=tornado_config(); end
if ~isfolder(c.outputDir), mkdir(c.outputDir); end
m=tornado_build(c);
c=m.c; % retain explicit ground setting, including legacy default
fprintf('Axisymmetric swirl: H=%g, R=%g, h=%g, r0=%g m\n',c.H,c.R,c.h,c.r0);
fprintf('Grid %d x %d; velocity/swirl DOFs %d; pressure DOFs %d\n',c.Nz,c.Nr,m.ny,m.np);
fprintf('Ground boundary: %s\n',c.groundBC);
fprintf('Inlet profile: %s; radial inflow Q=%.8g m3/s\n',c.inletProfile,m.inletFlow);
fprintf('Reference Re_R=%.4g (reference speed %.4g m/s)\n',abs(c.urIn)*c.R/c.nu,abs(c.urIn));
fprintf('Inlet face-centre ranges: ur=[%.5g,%.5g], utheta=[%.5g,%.5g] m/s; uz=0\n',...
    min(m.vb(m.inlet,end)),max(m.vb(m.inlet,end)),...
    min(m.inletSwirl(m.inlet)),max(m.inletSwirl(m.inlet)));
results.config=c;
results.inletProfile=table(m.z(m.inlet),m.vb(m.inlet,end),m.inletSwirl(m.inlet),...
    zeros(nnz(m.inlet),1),'VariableNames',{'z_m','ur_mps','utheta_mps','uz_mps'});
results.inletFlow=m.inletFlow;
writetable(results.inletProfile,fullfile(c.outputDir,'inlet_profiles.csv'));
fprintf('Running non-frozen reference (N=1)...\n');
results.reference=tornado_run(m,1);
Ns=unique(c.frozenSteps); results.frozen=cell(size(Ns));
for k=1:numel(Ns)
    if Ns(k)==1
        results.frozen{k}=results.reference;
        results.frozen{k}.snapshotError(:)=0;
    else
        fprintf('Running frozen interval N=%d...\n',Ns(k));
        results.frozen{k}=tornado_run(m,Ns(k),results.reference);
    end
end
if c.checkAllAtOnce
    % Test with developed swirl, not only the zero-swirl initial condition.
    results.allAtOnce=tornado_all_at_once(m,results.reference.final,c.allAtOnceSteps);
    fprintf('All-at-once order %d: residual %.3e; sequential difference %.3e\n',...
        results.allAtOnce.matrixOrder,results.allAtOnce.relativeResidual,results.allAtOnce.relativeStateDifference);
end
N=Ns(:); error=zeros(size(N)); divergence=error; flux=error; maxSwirl=error; cpuSeconds=error;
for k=1:numel(N)
    r=results.frozen{k}; error(k)=tornado_error(m,r.final,results.reference.final);
    divergence(k)=max(r.divergenceInf); flux(k)=max(r.fluxRelativeError);
    maxSwirl(k)=r.maxSwirl(end); cpuSeconds(k)=r.seconds;
end
results.summary=table(N,N*c.dt,error,divergence,flux,maxSwirl,cpuSeconds,...
    'VariableNames',{'N','FrozenSeconds','RelativeVelocityError','MaxDivergence','MaxRelativeFluxError','FinalMaxSwirl','WallSeconds'});
disp(results.summary);
writetable(results.summary,fullfile(c.outputDir,'summary.csv'));
[Z,R]=ndgrid(m.z,m.r); f=results.reference.finalFields;
fields=table(Z(:),R(:),f.uzCell(:),f.urCell(:),f.utheta(:),results.reference.pressure,...
    'VariableNames',{'z_m','r_m','uz_mps','ur_mps','utheta_mps','pressure_Pa'});
writetable(fields,fullfile(c.outputDir,'reference_final_fields.csv'));
save(fullfile(c.outputDir,'tornado_results.mat'),'results','-v7');
if c.makePlots, tornado_plot(m,results); end
end
