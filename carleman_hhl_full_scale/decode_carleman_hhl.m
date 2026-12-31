function result=decode_carleman_hhl(p,state)
% Recover phase and magnitude from the known first-time constant moment=1.
state=state(:);assert(numel(state)==p.hermitianDimension && all(isfinite(state)));
assert(abs(state(p.anchorIndex))>1e-12*norm(state),'Constant anchor is unresolved.');
scaled=state*(double(p.anchorValue)/state(p.anchorIndex));
x=scaled(p.solutionIndices);
result.moments=reshape(x,p.liftDimension,p.steps);
result.coordinates=result.moments(2:1+p.n,:);
result.relativeResidual=norm(p.A*x-p.rhs)/norm(p.rhs);
result.maxConstantMomentError=max(abs(result.moments(1,:)-1));
result.relativeImaginaryPart=norm(imag(x))/max(norm(x),realmin);
other=true(p.hermitianDimension,1);other(p.solutionIndices)=false;
result.outsideSolutionBlockRatio=norm(scaled(other))/max(norm(x),realmin);
result.decodedExternalState=true;
end
