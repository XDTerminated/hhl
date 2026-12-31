function study=compare_tornado_implicit_conditioning(sourceModel,sourceState,outDir)
%COMPARE_TORNADO_IMPLICIT_CONDITIONING Small transferred-grid matrix diagnostic.
% This is not a condition-number estimate for the full 176x128 trajectory.
c=sourceModel.c; if isfield(c,'zFaces'), c=rmfield(c,'zFaces'); end
c.Nz=11; c.Nr=8; m=tornado_build(c); red=tornado_reduction(m);
f=tornado_fields(sourceModel,sourceState);
u=griddedInterpolant({sourceModel.zf,sourceModel.r},f.uz,'linear','nearest');
v=griddedInterpolant({sourceModel.z,sourceModel.rf},f.ur,'linear','nearest');
w=griddedInterpolant({sourceModel.z,sourceModel.r},f.utheta,'linear','nearest');
y=zeros(m.ny,1); o=m.opU; y(o.rows)=u(m.zf(o.iz),m.r(o.jr)');
o=m.opV; y(m.nuDof+o.rows)=v(m.z(o.iz),m.rf(o.jr)');
[Z,R]=ndgrid(m.z,m.r); temp=w(Z,R); y(m.nq+1:end)=temp(:);
candidate=y; y=tornado_project(m,y);
study.transferCorrection=norm(red.sy.*(y-candidate))/norm(red.sy.*candidate);
[H,b]=tornado_operator(m,y); I=speye(m.ny); N=10;
S=spdiags(ones(N,1),-1,N,N); T=red.Z./red.sy;
a0=red.Z'*(red.sy.*(y-red.lift)); n=red.n; rows={}; rng(17);
for dt=[.005 .01 .02]
    for method={'explicit','implicit'}
        name=method{1};
        if strcmp(name,'explicit')
            A=I+dt*H; next=T+dt*(H*T);
            liftNext=tornado_project(m,A*red.lift+dt*b);
            B0=[I,-m.Cy;m.Dy,sparse(m.np,m.np)];
            B1=[-A,sparse(m.ny,m.np);sparse(m.np,m.ny+m.np)];
            first=A*y; solveKappa=1; naive=NaN;
        else
            M=I-dt*H; next=M\T;
            liftNext=tornado_project(m,M\(red.lift+dt*b));
            B0=[M,-M*m.Cy;m.Dy,sparse(m.np,m.np)];
            B1=[-I,sparse(m.ny,m.np);sparse(m.np,m.ny+m.np)];
            first=y;
            solveKappa=cond(full((red.sy.*M)./red.sy'),2);
        end
        K=red.Z'*(red.sy.*tornado_homogeneous_projection(m,next));
        if strcmp(name,'implicit')
            projectedH=red.Z'*(red.sy.*(H*T));
            Knaive=(eye(n)-dt*projectedH)\eye(n);
            naive=norm(K-Knaive,'fro')/norm(K,'fro');
        end
        g=red.Z'*(red.sy.*(liftNext-red.lift));
        Ared=kron(speye(N),speye(n))-kron(S,sparse(K));
        rr=repmat(g,N,1); rr(1:n)=rr(1:n)+K*a0;
        P=speye(N*n); Sj=speye(N); Kj=eye(n);
        for j=1:4, Sj=Sj*S; Kj=Kj*K; P=P+kron(Sj,sparse(Kj)); end
        A5=P*Ared; rhs5=P*rr; solved=A5\rhs5;
        recovered=red.lift+T*solved(end-n+1:end);
        fullA=kron(speye(N),B0)+kron(S,B1);
        rhs=repmat([dt*b;-m.d],N,1); rhs(1:m.ny)=rhs(1:m.ny)+first;
        fullSolution=reshape(fullA\rhs,m.ny+m.np,N);
        recovery=tornado_error(m,recovered,fullSolution(1:m.ny,end));
        residual=norm(Ared*solved-rr)/norm(rr); assert(max(recovery,residual)<1e-10);
        power=norm(K^5,2); transformed=((sqrt(power^2+4)+power)/2)^2;
        rows(end+1,:)={string(name),dt,N,solveKappa,condest(fullA),cond(full(Ared),2),...
            transformed,norm(K,2),power,recovery,residual,naive};
        fprintf('Small-grid %s dt=%g: reduced kappa2 %.6g, transformed %.6g.\n',...
            name,dt,rows{end,6},transformed);
    end
end
study.grid=[11 8]; study.stateTime=200; study.fullOrder=N*(m.ny+m.np); study.reducedOrder=N*n;
study.summary=cell2table(rows,'VariableNames',{'Method','dt','N','PredictorSolveKappa2Weighted',...
    'NativeFullCondest1','ReducedKappa2','TransformedKappa2','NormK','NormKpower5',...
    'VelocityRecoveryError','ReducedOriginalResidual','NaiveImplicitReductionDifference'});
writetable(study.summary,fullfile(outDir,'small_grid_conditioning.csv'));
save(fullfile(outDir,'small_grid_conditioning.mat'),'study','-v7');
end
