function p=carleman_problem(poly,order,steps)
% Untransformed Carleman space-time system, with signed Hermitian dilation.
assert(steps>=1 && steps==fix(steps));
assert(poly.n<=32,'Explicit examples require n<=32. Full-grid operators are separate.');
K=sparse(carleman_lift(poly.d,poly.B,poly.Q,order)); ell=size(K,1);
assert(ell*steps<=100000,'Explicit export size guard exceeded.');
S=spdiags(ones(steps,1),-1,steps,steps);
A=speye(ell*steps)-kron(S,K);
z0=zeros(ell,1);z0(1)=1;
b=zeros(ell*steps,1);b(1:ell)=K*z0;
dim=size(A,1);H=[sparse(dim,dim) A;A' sparse(dim,dim)];
padded=2^nextpow2(2*dim);H=blkdiag(H,speye(padded-2*dim));
rhs=[b;zeros(padded-dim,1)];scale=norm(H,1);
p.A=A;p.rhs=b;p.Hscaled=H/scale;p.rhsNormalized=rhs/norm(rhs);
p.spectralScale=scale;p.rhsNorm=norm(rhs);p.rawDimension=dim;
p.hermitianDimension=padded;p.systemRegisterQubits=log2(padded);
p.solutionIndices=(dim+1:2*dim)';p.anchorIndex=dim+1;
p.anchorValue=1;p.n=poly.n;p.order=order;p.liftDimension=ell;
p.steps=steps;p.dt=poly.dt;p.stateTime=poly.stateTime;
p.K=K;p.z0=z0;p.spatialApproximation=true;
p.description='Galerkin increment model of full-grid source; no frozen-velocity operator.';
p.signedSpectrum=true;
end
