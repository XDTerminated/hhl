function samples=tornado_transport_samples(m,y)
%TORNADO_TRANSPORT_SAMPLES Advecting velocities on each component grid.
f=tornado_fields(m,y); kinds={'U','V','W'};
for k=1:3
    kind=kinds{k}; o=m.(['op' kind]); i=o.iz; j=o.jr;
    switch kind
        case 'U'
            u=f.uz(sub2ind(size(f.uz),i,j)); im=max(1,i-1); ip=min(m.c.Nz,i);
            lo=f.ur(sub2ind(size(f.ur),im,j))+f.ur(sub2ind(size(f.ur),im,j+1));
            hi=f.ur(sub2ind(size(f.ur),ip,j))+f.ur(sub2ind(size(f.ur),ip,j+1));
            if m.isUniformZ, v=(lo+hi)/4;
            else, v=.5*(o.zLowerWeight.*lo+(1-o.zLowerWeight).*hi); end
        case 'V'
            jm=max(1,j-1); jp=min(m.c.Nr,j);
            u=(f.uz(sub2ind(size(f.uz),i,jm))+f.uz(sub2ind(size(f.uz),i+1,jm))...
                +f.uz(sub2ind(size(f.uz),i,jp))+f.uz(sub2ind(size(f.uz),i+1,jp)))/4;
            v=f.ur(sub2ind(size(f.ur),i,j));
        case 'W'
            u=f.uzCell(sub2ind(size(f.uzCell),i,j));
            v=f.urCell(sub2ind(size(f.urCell),i,j));
    end
    samples.(kind).u=zeros(size(o.rows)); samples.(kind).v=zeros(size(o.rows));
    samples.(kind).u(o.rows)=u; samples.(kind).v(o.rows)=v;
end
end
