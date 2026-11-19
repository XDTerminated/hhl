function study=run_tornado_long_perturbation_test(setupFile)
folder=fileparts(mfilename('fullpath')); sourceFile=fullfile(folder,...
    'results_udf_ground_refined_176x128_200s_dt005','tornado_results.mat');
if nargin>0
    loaded=load(setupFile,'study'); c=loaded.study.config;
    y0=loaded.study.initialVelocity; sourceFile=loaded.study.sourceFile;
elseif isfile(sourceFile)
    loaded=load(sourceFile,'results'); c=loaded.results.config; y0=loaded.results.reference.final;
else
    loaded=load(fullfile(folder,'long_time_perturbation_test','experiment_setup.mat'),'study');
    c=loaded.study.config; y0=loaded.study.initialVelocity; sourceFile=loaded.study.sourceFile;
end
clear loaded;
m=tornado_build(c); outputDir=fullfile(folder,'long_time_perturbation_test');
if ~isfolder(outputDir), mkdir(outputDir); end
study.config=c; study.sourceFile=sourceFile; study.outputDir=outputDir;
study.startTime=200; study.comparisonEnd=300; study.referenceEnd=600;
study.perturbationAmplitude=1e-6; study.secondAmplitude=1e-4;
[delta,seed]=tornado_localized_perturbation(m,y0,study.perturbationAmplitude);
study.seed=seed; study.initialVelocity=y0; study.initialPerturbation=delta;
save(fullfile(outputDir,'experiment_setup.mat'),'study','-v7');
opts=struct('snapshotSeconds',1,'progressSeconds',20,...
    'outputFile',fullfile(outputDir,'reference_N1_200to600.mat'));
reference=run_tornado_continuation(m,y0,200,600,1,opts);
for N=[5 10]
    opts.outputFile=fullfile(outputDir,sprintf('unperturbed_N%d_200to300.mat',N));
    base=run_tornado_continuation(m,y0,200,300,N,opts,reference); clear base;
end
for N=[1 5 10]
    opts.outputFile=fullfile(outputDir,sprintf('perturbed_N%d_eps1e6_200to300.mat',N));
    perturbed=run_tornado_continuation(m,y0+delta,200,300,N,opts); clear perturbed;
end
opts.outputFile=fullfile(outputDir,'perturbed_N1_eps1e4_200to300.mat');
perturbed=run_tornado_continuation(m,y0+100*delta,200,300,1,opts); clear perturbed;
save(fullfile(outputDir,'experiment_setup.mat'),'study','-v7');
fprintf('Long reference and paired perturbation runs completed: %s\n',outputDir);
end
