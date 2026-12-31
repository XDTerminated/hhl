function [rhs,stability,f]=tornado_marching_rhs(m,y)
%TORNADO_MARCHING_RHS N=1 momentum action without assembling the full H.
% Same upwind, viscous and cylindrical terms as tornado_operator(m,y)*y+b.
f=tornado_fields(m,y);
[au,av]=sample(m.opU); [bu,bv]=sample(m.opV); [wu,wv]=sample(m.opW);
u=y(1:m.nuDof); v=y(m.nuDof+1:m.nq); w=y(m.nq+1:end);
du=transport(m.opU,au,av,u);
dv=transport(m.opV,bu,bv,v);
dw=transport(m.opW,wu,wv,w);
wf=m.wToV*w;
dv=dv+wf.*wf./m.rV;
dw=dw-wv.*w./m.opW.rad;
rhs=[du;dv;dw];
adv=max([abs(au).*m.opU.invDz+abs(av)/m.dr;abs(bu).*m.opV.invDz+abs(bv)/m.dr;abs(wu).*m.opW.invDz+abs(wv)/m.dr]);
geom=max([abs(wv./m.opW.rad);abs(w./m.opW.rad)]);
stability.rate=adv+2*geom+2*m.c.nu*(1/m.dz^2+4/m.dr^2);
if strcmp(m.c.groundBC,'no-slip'), stability.rate=stability.rate+2*m.c.nu/m.dz^2; end
stability.advectiveRate=adv;
    function a=transport(o,uz,ur,x)
        a=-max(uz,0).*(o.zm*x+o.bzm)-min(uz,0).*(o.zp*x+o.bzp)...
          -max(ur,0).*(o.rm*x+o.brm)-min(ur,0).*(o.rp*x+o.brp)...
          +m.c.nu*(o.lap*x+o.blap);
    end
    function [uz,ur]=sample(o)
        i=o.iz; j=o.jr;
        switch o.kind
            case 'U'
                uz0=f.uz(sub2ind(size(f.uz),i,j));
                im=max(1,i-1); ip=min(m.c.Nz,i);
                ur0=(f.ur(sub2ind(size(f.ur),im,j))+f.ur(sub2ind(size(f.ur),im,j+1))...
                    +f.ur(sub2ind(size(f.ur),ip,j))+f.ur(sub2ind(size(f.ur),ip,j+1)))/4;
                if ~m.isUniformZ
                    t=o.zLowerWeight;
                    ur0=.5*(t.*(f.ur(sub2ind(size(f.ur),im,j))+f.ur(sub2ind(size(f.ur),im,j+1)))...
                        +(1-t).*(f.ur(sub2ind(size(f.ur),ip,j))+f.ur(sub2ind(size(f.ur),ip,j+1))));
                end
            case 'V'
                jm=max(1,j-1); jp=min(m.c.Nr,j);
                uz0=(f.uz(sub2ind(size(f.uz),i,jm))+f.uz(sub2ind(size(f.uz),i+1,jm))...
                    +f.uz(sub2ind(size(f.uz),i,jp))+f.uz(sub2ind(size(f.uz),i+1,jp)))/4;
                ur0=f.ur(sub2ind(size(f.ur),i,j));
            case 'W'
                uz0=f.uzCell(sub2ind(size(f.uzCell),i,j));
                ur0=f.urCell(sub2ind(size(f.urCell),i,j));
        end
        uz=zeros(size(o.rows)); ur=uz;
        uz(o.rows)=uz0; ur(o.rows)=ur0;
    end
end
