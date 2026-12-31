function result = tornado_condition_window(m,red,y0,N,opts)
%TORNADO_CONDITION_WINDOW Reduced/time-transformed solve and conditioning.
assert(mod(N,2)==0,'Use even N so m=N/2 gives two-level temporal chains.');
dt=m.c.dt; p=N/2; n=red.n;
[H,b]=tornado_operator(m,y0); A=speye(m.ny)+dt*H;
Sy=spdiags(red.sy,0,m.ny,m.ny); iSy=spdiags(1./red.sy,0,m.ny,m.ny);
Aenergy=Sy*A*iSy;
K=red.Z'*(Aenergy*red.Z);
g=red.Z'*(red.sy.*(dt*(H*red.lift+b)/red.Uref));
a0=red.Z'*(red.sy.*((y0-red.lift)/red.Uref));
assert(norm(red.lift+red.Uref*(red.Z*a0)./red.sy-y0)/max(norm(y0),eps)<1e-9,...
    'Starting state does not satisfy the affine constraint to the required tolerance.');
rhs=repmat(g,N,1); rhs(1:n)=rhs(1:n)+K*a0;
Kp=K^p;
% P_p*rhs = rhs + X*rhs + ... + X^(p-1)*rhs, X=S (x) K.
transformedRhs=rhs; term=rhs;
for j=1:p-1
    term=term-tornado_time_action(term,'notransp',K,N,1,false);
    transformedRhs=transformedRhs+term;
end
if n*N<=opts.explicitOrderLimit
    S=spdiags(ones(N,1),-1,N,N);
    Ar=speye(n*N)-kron(S,sparse(K));
    At=speye(n*N)-kron(S^p,sparse(Kp));
    a=Ar\rhs; at=At\transformedRhs;
    result.explicitTimeMatrices=true;
else
    a=tornado_time_action(rhs,'notransp',K,N,1,true);
    at=tornado_time_action(transformedRhs,'notransp',Kp,N,p,true);
    result.explicitTimeMatrices=false;
end
states=red.lift+red.Uref*(red.Z*reshape(a,n,N))./red.sy;
transformedStates=red.lift+red.Uref*(red.Z*reshape(at,n,N))./red.sy;
sequential=zeros(m.ny,N); impulses=zeros(m.np,N); y=y0;
for j=1:N
    predictor=A*y+dt*b;
    [y,impulses(:,j)]=tornado_project(m,predictor); sequential(:,j)=y;
end
% Recover pressure from EACH reconstructed state history and check the original
% momentum and continuity equations, including its inhomogeneous boundary d.
[resR,pR,divR]=originalResidual(states);
[resT,pT,divT]=originalResidual(transformedStates);
result.N=N; result.polynomialDegree=p-1; result.timeStride=p;
result.fullOrder=N*(m.ny+m.np); result.reducedOrder=N*n;
result.balancedFullOrder=result.fullOrder; result.basisSeconds=red.basisSeconds;
result.reducedStateError=norm(states-sequential,'fro')/norm(sequential,'fro');
result.transformedStateError=norm(transformedStates-sequential,'fro')/norm(sequential,'fro');
result.transformationCoordinateError=norm(at-a)/max(norm(a),eps);
result.reducedOriginalResidual=resR; result.transformedOriginalResidual=resT;
result.reducedDivergence=divR; result.transformedDivergence=divT;
result.pressureRecoveryError=norm(pT-impulses,'fro')/max(norm(impulses,'fro'),eps);
result.reducedPressureRecoveryError=norm(pR-impulses,'fro')/max(norm(impulses,'fro'),eps);
result.finalVelocityError=tornado_error(m,transformedStates(:,end),sequential(:,end));
result.actualFullSolve=false;
if result.fullOrder<=opts.fullSolveOrderLimit
    full=tornado_all_at_once(m,y0,N);
    result.actualFullSolve=true;
    result.fullSolveError=norm(full.states-transformedStates,'fro')/norm(full.states,'fro');
else
    result.fullSolveError=NaN;
end
assert(max([result.reducedStateError,result.transformedStateError,resR,resT,result.pressureRecoveryError])<1e-8,...
    'Reduction or transformation does not preserve the original discrete equations.');

% Native-dimensional full system, followed by the explicitly documented
% nondimensional/cylindrical-energy full system. Keep these metrics separate.
F.A=A; F.C=m.Cy; F.D=m.Dy;
F.solve=@(x) m.pressureSolve\(m.mass*x);
F.solveTranspose=@(x) m.mass*(m.pressureSolve\x);
result.nativeFull=tornado_kappa2(@(x,t) tornado_full_action(x,t,F,N,false),...
    @(x,t) tornado_full_action(x,t,F,N,true),result.fullOrder,opts);
Fe.A=Aenergy; Fe.C=red.C; Fe.D=red.D;
Le=red.D*red.C; Le=0.5*(Le+Le'); fact=decomposition(Le,'chol');
Fe.solve=@(x) fact\x; Fe.solveTranspose=Fe.solve;
result.energyFull=tornado_kappa2(@(x,t) tornado_full_action(x,t,Fe,N,false),...
    @(x,t) tornado_full_action(x,t,Fe,N,true),result.fullOrder,opts);
result.reduced=tornado_kappa2(@(x,t) tornado_time_action(x,t,K,N,1,false),...
    @(x,t) tornado_time_action(x,t,K,N,1,true),result.reducedOrder,opts);

% When N=2p, time permutation gives p copies of [I,0;-K^p,I].
% Its kappa2 is exactly ((sqrt(4+s^2)+s)/2)^2, s=||K^p||2, even when s>1.
% An SVD of this much smaller dense block avoids a large time-matrix SVD.
s=svd(Kp); result.normKpower=s(1);
result.transformedKappa2=((sqrt(4+s(1)^2)+s(1))/2)^2;
result.normK=norm(K,2);
result.transformedSigmaMax=(sqrt(4+s(1)^2)+s(1))/2;
result.transformedSigmaMin=1/result.transformedSigmaMax;
result.nonzerosK=nnz(K); result.densityK=nnz(K)/numel(K);
result.allEstimatesConverged=result.nativeFull.converged && result.energyFull.converged && result.reduced.converged;
result.final=transformedStates(:,end);
    function [res,press,div]=originalResidual(Y)
        press=zeros(m.np,N); momentum=zeros(size(Y)); div=zeros(m.np,N); old=y0;
        for k=1:N
            predictor=A*old+dt*b;
            press(:,k)=m.pressureSolve\(-m.mass*(m.Dy*predictor+m.d));
            momentum(:,k)=Y(:,k)-m.Cy*press(:,k)-predictor;
            div(:,k)=m.Dy*Y(:,k)+m.d; old=Y(:,k);
        end
        res=norm([momentum;div],'fro')/max(norm([Y;repmat(m.d,1,N)],'fro'),eps);
        div=max(abs(div(:)));
    end
end
