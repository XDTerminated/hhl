function h=tornado_compare_response(m,base,pert,reference,refPert)
%TORNADO_COMPARE_RESPONSE Matched-time weighted velocity and paired-response errors.
t=base.t; n=numel(t); e=zeros(n,1); p=nan(n,1); rc=e; ri=e; rg=e; gain=e; refGain=e;
components=zeros(n,3); refAmplitude=e;
seed=velocity(refPert.snapshots(:,1))-velocity(reference.snapshots(:,1)); D0=norm(seed);
for k=1:n
    idx=find(abs(reference.t-t(k))<1e-8,1); assert(~isempty(idx));
    v=velocity(reference.snapshots(:,idx)); u=velocity(base.snapshots(:,k));
    d=velocity(pert.snapshots(:,k))-u; dr=velocity(refPert.snapshots(:,idx))-v;
    e(k)=norm(u-v)/norm(v); error=norm(d-dr);
    rc(k)=error/max(norm(dr),realmin); ri(k)=error/D0; rg(k)=error/norm(v);
    gain(k)=(norm(d)/D0)^2; refGain(k)=(norm(dr)/D0)^2; refAmplitude(k)=norm(dr)/norm(v);
    for j=1:3
        cells=(j-1)*m.np+(1:m.np);
        components(k,j)=norm(u(cells)-v(cells))/max(norm(v(cells)),realmin);
    end
    if isfield(base,'pressureSnapshots')
        p(k)=norm(base.pressureSnapshots(:,k)-reference.pressureSnapshots(:,idx))/norm(reference.pressureSnapshots(:,idx));
    end
end
elapsed=t-t(1); rms=zeros(n,1); valid=elapsed>0;
area=cumtrapz(t,e.^2); rms(valid)=sqrt(area(valid)./elapsed(valid));
h=table(t,elapsed,e,cummax(e),rms,p,rc,ri,rg,gain,refGain,refAmplitude,...
    components(:,1),components(:,2),components(:,3),'VariableNames',...
    {'Time_s','Elapsed_s','BaseVelocityError','RunningMaxVelocityError','VelocityTimeRMS',...
    'BasePressureError','ResponseErrorCurrent','ResponseErrorInitial','ResponseErrorGlobal',...
    'EnergyGain','ReferenceEnergyGain','ReferenceRelativeAmplitude',...
    'AxialVelocityError','RadialVelocityError','TangentialVelocityError'});
    function v=velocity(y)
        f=tornado_fields(m,y); w=sqrt(m.vol);
        v=[w.*f.uzCell(:);w.*f.urCell(:);w.*f.utheta(:)];
    end
end
