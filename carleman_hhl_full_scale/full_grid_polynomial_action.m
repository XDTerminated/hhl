function Y=full_grid_polynomial_action(ops,X,mode)
% Full 176x128 polynomial access without spatial mode truncation.
% A classical operator action, not a supplied quantum oracle/block encoding.
assert(size(X,1)==ops.ny);
if isfield(ops,'pressureSolve'),pSolve=ops.pressureSolve;
else,pSolve=decomposition(ops.L,'lu');end
P=@(Z)Z-ops.Cy*(pSolve\(ops.mass*(ops.Dy*Z)));
if strcmp(mode,'B')
    Y=P(X+ops.dt*ops.J*X);return
end
assert(strcmp(mode,'Qdiagonal'),'Mode must be B or Qdiagonal.');
raw=zeros(size(X));names={'U','V','W'};
for k=1:3
    o=ops.quadratic.(names{k});ids=o.indices(:);
    raw(ids,:)=-((o.Su*X).*(o.Z*X)+(o.Sv*X).*(o.R*X));
end
wf=ops.wFaceGlobal*X;
raw(ops.vIndices(:),:)=raw(ops.vIndices(:),:)+wf.^2./ops.rV(:);
raw(ops.wIndices(:),:)=raw(ops.wIndices(:),:)-(ops.quadratic.W.Sv*X).*X(ops.wIndices(:),:)./ops.rW(:);
Y=double(ops.dt)*double(ops.velocityScale)*P(raw);
end
