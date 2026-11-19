function report=check_tornado_perturbation_growth()
%CHECK_TORNADO_PERTURBATION_GROWTH Local linear gain, not a turbulence test.
folder=fileparts(mfilename('fullpath'));
loaded=load(fullfile(folder,'carleman_test','carleman_study.mat'),'study');
c=loaded.study.config; y0=loaded.study.initialVelocity;
m=tornado_build(c); red=tornado_reduction(m); n=red.n;
V=red.Uref*(red.Z./red.sy); R=(red.Z'.*red.sy')/red.Uref;
samples=tornado_transport_samples(m,y0); kinds={'U','V','W'};
for k=1:3, name=kinds{k}; branch.(name).u=samples.(name).u>=0; branch.(name).v=samples.(name).v>=0; end
[H,b]=tornado_operator(m,y0,branch); J=zeros(n);
for i=1:n
    [Hi,bi]=tornado_operator(m,y0+V(:,i),branch);
    J(:,i)=R*(H*V(:,i)+(Hi-H)*y0+bi-b);
end
horizon=1; steps=round(horizon/c.dt); B=eye(n)+c.dt*J;
[~,S,W]=svd(B^steps); direction=W(:,1);
report.spatialDimension=n; report.baseTime=loaded.study.centerTime;
report.horizon=horizon; report.maximumRealJacobianEigenvalue=max(real(eig(J)));
report.linearAmplitudeGain=S(1,1); report.linearEnergyGain=S(1,1)^2;
report.eulerSpectralRadius=max(abs(eig(B)));
report.continuousTimeAmplitudeGain=norm(expm(horizon*J),2);
report.normalityResidual=norm(J'*J-J*J','fro')/norm(J,'fro')^2;
baseNorm=norm(red.sy.*y0)/red.Uref;
amplitudes=[1e-6 1e-4 1e-2]; rows={};
for epsilon=amplitudes
    da=epsilon*baseNorm*direction;
    base=y0; perturbed=y0+V*da; delta=da;
    for j=1:steps
        rhs=tornado_marching_rhs(m,base); base=tornado_project(m,base+c.dt*rhs);
        rhs=tornado_marching_rhs(m,perturbed); perturbed=tornado_project(m,perturbed+c.dt*rhs);
        delta=B*delta;
    end
    actual=R*(perturbed-base);
    rows(end+1,:)={epsilon,norm(actual)/norm(da),norm(delta)/norm(da),...
        norm(actual-delta)/max(norm(actual),eps)};
end
report.experiments=cell2table(rows,'VariableNames',{'InitialRelativePerturbation',...
    'NonlinearAmplitudeGain','FixedJacobianAmplitudeGain','RelativeResponseDifference'});
outputDir=fullfile(folder,'perturbation_literature_check');
if ~isfolder(outputDir), mkdir(outputDir); end
writetable(report.experiments,fullfile(outputDir,'perturbation_gain.csv'));
save(fullfile(outputDir,'perturbation_gain.mat'),'report'); disp(report);
disp(report.experiments);
end
