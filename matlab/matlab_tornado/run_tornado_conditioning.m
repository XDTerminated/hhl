function study = run_tornado_conditioning(inputFile,opts)
%RUN_TORNADO_CONDITIONING Probe fixed windows; does NOT rerun the flow history.
% Example:
% study=run_tornado_conditioning('/path/to/results_200s/tornado_results.mat');
if nargin<1 || isempty(inputFile)
    inputFile=fullfile(fileparts(mfilename('fullpath')),'results_startup80','tornado_results.mat');
end
if nargin<2, opts=struct; end
defaults.grid=[22 16]; defaults.sampleTimes=[0 80 200]; defaults.N=[10 20];
defaults.svdTolerance=1e-7; defaults.svdIterations=300; defaults.svdSubspace=30;
defaults.explicitOrderLimit=8000; defaults.fullSolveOrderLimit=30000;
defaults.outputDir=fullfile(fileparts(mfilename('fullpath')),'conditioning_results');
fields=fieldnames(defaults);
for k=1:numel(fields)
    if ~isfield(opts,fields{k}), opts.(fields{k})=defaults.(fields{k}); end
end
loaded=load(inputFile,'results'); source=loaded.results;
assert(numel(opts.grid)==2 && all(mod(opts.N,2)==0));
sourceModel=tornado_build(source.config); c=source.config;
if isfield(c,'zFaces') && ~isempty(c.zFaces)
    assert(opts.grid(1)==c.Nz,'A graded source requires matching axial faces in this diagnostic.');
end
c.Nz=opts.grid(1); c.Nr=opts.grid(2); m=tornado_build(c);
fprintf('Constructing weighted divergence-free basis on %d x %d cells...\n',c.Nz,c.Nr);
red=tornado_reduction(m);
fprintf('Free velocity/swirl coordinates %d -> %d; weighted adjoint residual %.3e\n',m.ny,red.n,red.adjointError);
study.sourceFile=inputFile; study.options=opts; study.config=c;
study.reduction=rmfield(red,{'Z','C','D'}); study.probes={};
times=source.reference.snapshotSteps*source.config.dt;
requested=opts.sampleTimes(opts.sampleTimes<=max(times)+1e-10);
if numel(requested)<numel(opts.sampleTimes)
    fprintf('Source ends at %g s; later requested states will not be fabricated.\n',max(times));
end
rows={};
for requestedTime=requested
    [delta,index]=min(abs(times-requestedTime));
    assert(delta<1e-8,'Requested time %g is not a stored snapshot.',requestedTime);
    ySource=source.reference.snapshots(:,index);
    if c.Nz==source.config.Nz && c.Nr==source.config.Nr
        y0=ySource; transfer=0;
    else
        f=tornado_fields(sourceModel,ySource);
        a=griddedInterpolant({sourceModel.zf,sourceModel.r},f.uz,'linear','nearest');
        b=griddedInterpolant({sourceModel.z,sourceModel.rf},f.ur,'linear','nearest');
        w=griddedInterpolant({sourceModel.z,sourceModel.r},f.utheta,'linear','nearest');
        y0=zeros(m.ny,1);
        o=m.opU; y0(o.rows)=a(m.zf(o.iz),m.r(o.jr)');
        o=m.opV; y0(m.nuDof+o.rows)=b(m.z(o.iz),m.rf(o.jr)');
        [Z,R]=ndgrid(m.z,m.r); tmp=w(Z,R); y0(m.nq+1:end)=tmp(:);
        candidate=y0; y0=tornado_project(m,candidate);
        transfer=norm(red.sy.*(y0-candidate))/max(norm(red.sy.*candidate),eps);
    end
    for N=opts.N
        fprintf('Conditioning probe at t=%g s, N=%d ...\n',requestedTime,N);
        r=tornado_condition_window(m,red,y0,N,opts); r.stateTime=requestedTime;
        r.interpolationProjectionCorrection=transfer;
        study.probes{end+1}=r;
        rows(end+1,:)={c.Nz,c.Nr,requestedTime,c.dt,N,N*c.dt,r.fullOrder,r.reducedOrder,...
            r.nativeFull.value,r.energyFull.value,r.reduced.value,r.transformedKappa2,...
            r.normK,r.normKpower,r.finalVelocityError,r.transformedOriginalResidual,...
            r.allEstimatesConverged,transfer};
        fprintf('  kappa2: native full %.5g, energy full %.5g, reduced %.5g, transformed %.5g\n',...
            r.nativeFull.value,r.energyFull.value,r.reduced.value,r.transformedKappa2);
    end
end
study.summary=cell2table(rows,'VariableNames',{'Nz','Nr','StateTime','dt','N','FrozenSeconds',...
    'FullOrder','ReducedOrder','NativeFullKappa2Estimate','EnergyFullKappa2Estimate',...
    'ReducedKappa2Estimate','TransformedKappa2','NormK','NormKpower','VelocityRecoveryError',...
    'OriginalResidual','AllEstimatesConverged','TransferProjectionCorrection'});
if ~isfolder(opts.outputDir), mkdir(opts.outputDir); end
writetable(study.summary,fullfile(opts.outputDir,'conditioning_summary.csv'));
save(fullfile(opts.outputDir,'conditioning_study.mat'),'study','-v7');
disp(study.summary);
end
