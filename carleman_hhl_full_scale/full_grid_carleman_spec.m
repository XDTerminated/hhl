function spec=full_grid_carleman_spec(steps)
% Full spatial model and numerical access to its local polynomial coefficients.
% No n^2 moment vector, space-time matrix, or quantum oracle is allocated here.
if nargin<1,steps=10;end
assert(steps>=1 && steps==fix(steps));
folder=fileparts(mfilename('fullpath'));
s=load(fullfile(folder,'data','full_grid_polynomial.mat'),'ops');ops=s.ops;
ops.pressureSolve=decomposition(ops.L,'lu');
spec.n=double(ops.ny);spec.liftDimension=1+spec.n+spec.n^2;
spec.steps=steps;spec.timeSystemOrder=steps*spec.liftDimension;
spec.paddedHermitianOrder=2^nextpow2(2*spec.timeSystemOrder);
spec.systemRegisterQubits=log2(spec.paddedHermitianOrder);
spec.realLiftVectorBytes=8*spec.liftDimension;
spec.dt=ops.dt;spec.stateTime=ops.stateTime;spec.d=ops.d;
spec.B=@(X)full_grid_polynomial_action(ops,X,'B');
spec.Qdiagonal=@(X)full_grid_polynomial_action(ops,X,'Qdiagonal');
spec.Qbilinear=@(X,Y).5*(full_grid_polynomial_action(ops,X+Y,'Qdiagonal')...
    -full_grid_polynomial_action(ops,X,'Qdiagonal')-full_grid_polynomial_action(ops,Y,'Qdiagonal'));
spec.spatialApproximation=false;
spec.momentUpdate='c_next=c; a_next=d*c+B*a+Q[M]; M_next=d*d''*c+d*v''+v*d''+B*M*B'', v=B*a+Q[M]';
spec.description='Full-grid classical polynomial access; not an efficient quantum block encoding.';
end
