function red = tornado_reduction(m)
%TORNADO_REDUCTION Boundary-compatible cylindrical energy coordinates.
% D*q+d=0 is affine, so y=lift+Uref*diag(1./sqrt(weight))*Z*a.
% The outlet axial face has a HALF axial control volume. These face weights
% make diag(faceWeight)*C = D'*diag(cellWeight), including the open cap.
c=m.c; Lref=c.R; Uref=abs(c.urIn);
faceWeight=zeros(m.nq,1);
for j=1:c.Nr
    for i=2:c.Nz
        faceWeight(m.U(i,j))=m.r(j)*m.zDual(i)*m.dr;
    end
    if m.outlet(j)
        faceWeight(m.U(end,j))=0.5*m.r(j)*m.dzCell(end)*m.dr;
    end
end
for j=2:c.Nr
    for i=1:c.Nz
        faceWeight(m.V(i,j))=m.rf(j)*m.dzCell(i)*m.dr;
    end
end
assert(all(faceWeight>0));
red.weight=[faceWeight;m.vol]/Lref^3;
red.cellWeight=m.vol/Lref^3;
red.sy=sqrt(red.weight); red.sp=sqrt(red.cellWeight);
Sy=spdiags(red.sy,0,m.ny,m.ny); iSy=spdiags(1./red.sy,0,m.ny,m.ny);
Sp=spdiags(red.sp,0,m.np,m.np); iSp=spdiags(1./red.sp,0,m.np,m.np);
red.C=Sy*(Lref*m.Cy)*iSp;
red.D=Sp*(Lref*m.Dy)*iSy;
red.adjointError=norm(red.C-red.D','fro')/norm(red.C,'fro');
assert(red.adjointError<1e-12,'Face/cell weights do not give the required adjoint identity.');
% Dense basis is intentional for this classical diagnostic prototype.
% It is not claimed to be an efficient quantum encoding.
clock=tic;
Zq=null(full(red.D(:,1:m.nq)));
assert(size(Zq,2)==m.nq-m.np,'Unexpected divergence rank.');
red.Z=blkdiag(Zq,eye(m.np));
red.basisSeconds=toc(clock);
red.n=size(red.Z,2); red.Lref=Lref; red.Uref=Uref;
red.nullError=norm(red.D*red.Z,'fro')/max(norm(red.D,'fro'),eps);
red.orthogonalityError=norm(red.Z'*red.Z-eye(red.n),'fro');
assert(red.nullError<1e-11 && red.orthogonalityError<1e-9);
red.lift=tornado_project(m,zeros(m.ny,1));
red.liftDivergence=norm(m.Dy*red.lift+m.d,inf);
end
