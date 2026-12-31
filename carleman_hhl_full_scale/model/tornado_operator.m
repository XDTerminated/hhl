function [H,b,stability] = tornado_operator(m,yFrozen,branch)
%TORNADO_OPERATOR Affine frozen momentum predictor y'=H*y+b.
% Freezes both meridional transport and the coefficients of the cylindrical
% swirl products. At N=1 every coefficient is refreshed each Euler step.
% Radial centrifugal term: +V_theta*u_theta/r.
% Swirl geometric term: -V_r*u_theta/r.
f=tornado_fields(m,yFrozen); nz=m.c.Nz; nr=m.c.Nr;
fixedBranch=nargin>=3 && ~isempty(branch);
[au,av]=sample(m.opU); [bu,bv]=sample(m.opV); [wu,wv]=sample(m.opW);
[Hu,fu]=transport(m.opU,au,av);
[Hv,fv]=transport(m.opV,bu,bv);
[Hw,fw]=transport(m.opW,wu,wv);
Hw=Hw-spdiags(wv./m.opW.rad,0,m.np,m.np);
centr=spdiags((m.wToV*f.utheta(:))./m.rV,0,numel(bv),numel(bv))*m.wToV;
H=[blkdiag(Hu,Hv),[sparse(m.nuDof,m.np);centr];sparse(m.np,m.nq),Hw];
b=[fu;fv;fw];
adv=max([abs(au).*m.opU.invDz+abs(av)/m.dr; abs(bu).*m.opV.invDz+abs(bv)/m.dr; abs(wu).*m.opW.invDz+abs(wv)/m.dr]);
geom=max([abs(wv./m.opW.rad);abs(f.utheta(:)./m.opW.rad)]);
% Conservative diagnostic, including explicit geometry/diffusion rates.
stability.rate=adv+2*geom+2*m.c.nu*(1/m.dz^2+4/m.dr^2);
if strcmp(m.c.groundBC,'no-slip')
    % Extra conservative margin for the odd tangential ground ghosts.
    stability.rate=stability.rate+2*m.c.nu/m.dz^2;
end
stability.advectiveRate=adv;
    function [A,g]=transport(o,u,v)
        n=numel(u); up=max(u,0); un=min(u,0); vp=max(v,0); vn=min(v,0);
        if fixedBranch
            mask=branch.(o.kind);
            up=u.*mask.u; un=u.*(~mask.u); vp=v.*mask.v; vn=v.*(~mask.v);
        end
        A=-spdiags(up,0,n,n)*o.zm-spdiags(un,0,n,n)*o.zp ...
          -spdiags(vp,0,n,n)*o.rm-spdiags(vn,0,n,n)*o.rp+m.c.nu*o.lap;
        g=-up.*o.bzm-un.*o.bzp-vp.*o.brm-vn.*o.brp+m.c.nu*o.blap;
    end
    function [u,v]=sample(o)
        n=numel(o.rows); u=zeros(n,1); v=u;
        for k=1:n
            i=o.iz(k); j=o.jr(k); row=o.rows(k);
            switch o.kind
                case 'U'
                    u(row)=f.uz(i,j);
                    im=max(1,i-1); ip=min(nz,i);
                    if m.isUniformZ
                        v(row)=mean([f.ur(im,j),f.ur(im,j+1),f.ur(ip,j),f.ur(ip,j+1)]);
                    else
                        t=m.zLowerWeight(i);
                        v(row)=.5*(t*(f.ur(im,j)+f.ur(im,j+1))+(1-t)*(f.ur(ip,j)+f.ur(ip,j+1)));
                    end
                case 'V'
                    jm=max(1,j-1); jp=min(nr,j);
                    u(row)=mean([f.uz(i,jm),f.uz(i+1,jm),f.uz(i,jp),f.uz(i+1,jp)]);
                    v(row)=f.ur(i,j);
                case 'W'
                    u(row)=f.uzCell(i,j); v(row)=f.urCell(i,j);
            end
        end
    end
end
