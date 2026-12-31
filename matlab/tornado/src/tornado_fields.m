function f = tornado_fields(m,y)
%TORNADO_FIELDS Recover staggered arrays and collocated plotting fields.
f.uz=m.ub; mask=m.U>0; f.uz(mask)=y(m.U(mask));
f.ur=m.vb; mask=m.V>0; f.ur(mask)=y(m.V(mask));
f.utheta=reshape(y(m.nq+1:end),m.c.Nz,m.c.Nr);
f.uzCell=0.5*(f.uz(1:end-1,:)+f.uz(2:end,:));
f.urCell=0.5*(f.ur(:,1:end-1)+f.ur(:,2:end));
end
