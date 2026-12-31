function w=carleman_weights(m)
% Same cylindrical face/cell energy weights as the complete spatial reduction.
c=m.c;face=zeros(m.nq,1);
for j=1:c.Nr
    face(m.U(2:c.Nz,j))=m.r(j)*m.zDual(2:c.Nz)*m.dr;
    if m.outlet(j),face(m.U(end,j))=.5*m.r(j)*m.dzCell(end)*m.dr;end
end
for j=2:c.Nr,face(m.V(:,j))=m.rf(j)*m.dzCell*m.dr;end
w=[face;m.vol]/c.R^3;assert(all(w>0));
end
