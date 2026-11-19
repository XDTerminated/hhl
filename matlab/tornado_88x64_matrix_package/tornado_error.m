function e = tornado_error(m,y,ref)
%TORNADO_ERROR Cylindrical volume-weighted relative velocity L2 error.
a=tornado_fields(m,y); b=tornado_fields(m,ref);
err=(a.uzCell-b.uzCell).^2+(a.urCell-b.urCell).^2+(a.utheta-b.utheta).^2;
base=b.uzCell.^2+b.urCell.^2+b.utheta.^2;
e=sqrt(sum(m.vol.*err(:))/max(sum(m.vol.*base(:)),eps));
end
