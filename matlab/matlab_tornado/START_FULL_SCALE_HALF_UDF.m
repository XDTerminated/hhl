% Full-scale, half-UDF inlet: reference, frozen and paired disturbance runs.
folder=fileparts(mfilename('fullpath')); addpath(folder);
c=tornado_full_scale_config; outDir=c.outputDir; if ~isfolder(outDir), mkdir(outDir); end
report=check_tornado_full_scale; save(fullfile(outDir,'scale_checks.mat'),'report');
save(fullfile(outDir,'case_config.mat'),'c'); m=tornado_build(c);
[ur,ut,~]=tornado_inlet_profile(c,m.z(m.inlet));
meanUr=-sum(ur.*m.dzCell(m.inlet))/c.h;
metadata.meanRadialInlet=meanUr; metadata.ReRadius=meanUr*c.R/c.nu;
metadata.ReInletHeight=meanUr*c.h/c.nu;
metadata.minimumDz=min(m.dzCell); metadata.maximumDz=max(m.dzCell); metadata.dr=m.dr;
metadata.geometryFactor=100; metadata.velocityFactorVsSimulator=50; metadata.timeFactor=2;
metadata.ReFactorVsSimulator=5000; metadata.originalUDFVelocityFraction=.5;
inlet=table(m.z(m.inlet),ur,ut,'VariableNames',{'Height_m','RadialVelocity_mps','TangentialVelocity_mps'});
writetable(inlet,fullfile(outDir,'inlet_profile.csv')); save(fullfile(outDir,'case_metadata.mat'),'metadata');
fprintf('Full-scale half-UDF: Re_R=%.9g, mean inward inlet=%.9g m/s.\n',metadata.ReRadius,meanUr);
y0=tornado_project(m,zeros(m.ny,1));
options=struct('snapshotSeconds',2,'progressSeconds',40,...
    'outputFile',fullfile(outDir,'reference_N1_0to400.mat'));
spinup=run_tornado_continuation(m,y0,0,400,1,options); y0=spinup.final; clear spinup;
[delta,seed]=tornado_localized_perturbation(m,y0,1e-6,100);
study.config=c; study.startTime=400; study.endTime=600; study.snapshotSeconds=2;
study.initialVelocity=y0; study.initialPerturbation=delta; study.seed=seed;
study.metadata=metadata; study.referenceSource='reference_N1_0to400.mat';
save(fullfile(outDir,'experiment_setup.mat'),'study','-v7');
options.outputFile=fullfile(outDir,'reference_N1_400to600.mat');
reference=run_tornado_continuation(m,y0,400,600,1,options);
for N=[5 10]
    options.outputFile=fullfile(outDir,sprintf('unperturbed_N%d_400to600.mat',N));
    run=run_tornado_continuation(m,y0,400,600,N,options,reference); clear run;
end
for N=[1 5 10]
    options.outputFile=fullfile(outDir,sprintf('perturbed_N%d_eps1e6_400to600.mat',N));
    run=run_tornado_continuation(m,y0+delta,400,600,N,options); clear run;
end
options.outputFile=fullfile(outDir,'perturbed_N1_eps1e4_400to600.mat');
run=run_tornado_continuation(m,y0+100*delta,400,600,1,options); clear run;
fprintf('Full-scale marching and paired disturbance tests completed.\n');
