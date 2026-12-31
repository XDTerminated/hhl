function checks=validate_package
% Classical verification only. This function does not execute HHL.
folder=fileparts(mfilename('fullpath'));files=dir(fullfile(folder,'examples','*.mat'));
checks=struct;checks.maxLiftResidual=0;checks.maxDecodeError=0;checks.maxHermitianError=0;
for j=1:numel(files)
    s=load(fullfile(files(j).folder,files(j).name),'problem');p=s.problem;
    x=p.A\p.rhs;z=p.z0;seq=zeros(p.rawDimension,1);
    for k=1:p.steps,z=p.K*z;seq((k-1)*p.liftDimension+(1:p.liftDimension))=z;end
    checks.maxLiftResidual=max(checks.maxLiftResidual,norm(seq-x)/max(norm(x),eps));
    checks.maxHermitianError=max(checks.maxHermitianError,norm(p.Hscaled-p.Hscaled','fro'));
    state=p.Hscaled\p.rhsNormalized;
    state=exp(.37i)*state/norm(state);r=decode_carleman_hhl(p,state);
    checks.maxDecodeError=max(checks.maxDecodeError,norm(r.moments(:)-x)/max(norm(x),eps));
end
assert(max(cell2mat(struct2cell(checks)))<1e-9);disp(checks);
fprintf('Classical package checks passed. No HHL circuit was executed.\n');
end
