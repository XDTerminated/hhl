function m = tornado_build(c)
%TORNADO_BUILD Staggered axisymmetric grid and affine spatial operators.
% State y=[q;w]: q contains free axial/radial face velocities; w contains
% cell-centred swirl. Prescribed boundary velocities are eliminated.
% Pressure is kinematic pressure, p/rho, relative to the axial outlet.
arguments
    c struct
end
% Older saved free-slip runs do not contain this configuration field.
if ~isfield(c,'groundBC'), c.groundBC='free-slip'; end
if ~isfield(c,'inletProfile'), c.inletProfile='constant'; end
if ~isfield(c,'udfLengthScale'), c.udfLengthScale=0.01; end
if ~isfield(c,'udfVelocityScale'), c.udfVelocityScale=0.01; end
if ~isfield(c,'udfReferenceHeight'), c.udfReferenceHeight=20; end
assert(any(strcmp(c.groundBC,{'free-slip','no-slip'})),...
    'groundBC must be free-slip or no-slip.');
assert(c.urIn < 0 && c.uzIn == 0, 'This draft expects inward radial inflow and zero axial inlet speed.');
assert(c.h > 0 && c.h < c.H && c.r0 > 0 && c.r0 < c.R);
assert(c.Nz >= 4 && c.Nr >= 4 && c.nu >= 0 && c.rho > 0);
nz=c.Nz; nr=c.Nr; dr=c.R/nr;
[zf,z,dzCell,isUniform]=tornado_axial_grid(c); dz=min(dzCell);
assert(abs(c.r0/dr-round(c.r0/dr)) < 1e-10, 'Choose Nr so r0 lies on a radial cell face.');
m.c=c; m.dz=dz; m.dzCell=dzCell; m.isUniformZ=isUniform; m.dr=dr; m.z=z;
m.r=((1:nr)-0.5)*dr; m.zf=zf; m.rf=(0:nr)*dr;
if isUniform
    m.zDual=[.5*dz;repmat(dz,nz-1,1);.5*dz];
    m.zLowerWeight=.5*ones(nz+1,1);
else
    m.zDual=[.5*dzCell(1);diff(z);.5*dzCell(end)];
    m.zLowerWeight=[.5;dzCell(2:end)./(dzCell(1:end-1)+dzCell(2:end));.5];
end
m.inlet=m.z < c.h; m.outlet=m.r < c.r0;
m.U=zeros(nz+1,nr); free=false(size(m.U));
free(2:nz,:)=true; free(end,m.outlet)=true;
m.U(free)=1:nnz(free); m.nuDof=nnz(free);
m.V=zeros(nz,nr+1); free=false(size(m.V)); free(:,2:nr)=true;
m.V(free)=m.nuDof+(1:nnz(free)); m.nq=m.nuDof+nnz(free);
m.W=reshape(m.nq+(1:nz*nr),nz,nr); m.np=nz*nr; m.ny=m.nq+m.np;
m.cell=reshape(1:m.np,nz,nr);
m.ub=zeros(size(m.U)); m.vb=zeros(size(m.V));
[inletUr,inletSwirl,inletUz]=tornado_inlet_profile(c,m.z(m.inlet));
assert(all(inletUr<0) && all(inletUz==0),'This inlet requires inward radial flow and zero axial speed.');
m.vb(m.inlet,end)=inletUr;
m.inletSwirl=zeros(nz,1); m.inletSwirl(m.inlet)=inletSwirl;
m.inletFlow=-2*acos(-1)*c.R*sum(inletUr.*dzCell(m.inlet));

% D is the cylindrical finite-volume divergence, including prescribed flux d.
ii=[]; jj=[]; vv=[]; m.d=zeros(m.np,1);
for rc=1:nr
    for zc=1:nz
        divRow=m.cell(zc,rc); divRadius=m.r(rc);
        add(m.U(zc+1,rc), 1/dzCell(zc), m.ub(zc+1,rc));
        add(m.U(zc,rc), -1/dzCell(zc), m.ub(zc,rc));
        add(m.V(zc,rc+1), m.rf(rc+1)/(divRadius*dr), m.vb(zc,rc+1));
        add(m.V(zc,rc), -m.rf(rc)/(divRadius*dr), m.vb(zc,rc));
    end
end
m.D=sparse(ii,jj,vv,m.np,m.nq);

% C=-grad(p). Internal pressure differences are centred; outlet pressure=0
% is imposed at a half-cell distance. All fixed-normal-velocity faces have
% zero pressure-correction flux. No extra pressure gauge is needed.
ii=[]; jj=[]; vv=[];
for rc=1:nr
    for zc=2:nz
        faceRow=m.U(zc,rc); put(faceRow,m.cell(zc-1,rc),1/m.zDual(zc)); put(faceRow,m.cell(zc,rc),-1/m.zDual(zc));
    end
    if m.outlet(rc)
        put(m.U(end,rc),m.cell(end,rc),2/dzCell(end));
    end
end
for rc=2:nr
    for zc=1:nz
        faceRow=m.V(zc,rc); put(faceRow,m.cell(zc,rc-1),1/dr); put(faceRow,m.cell(zc,rc),-1/dr);
    end
end
m.C=sparse(ii,jj,vv,m.nq,m.np);
m.volume=(dzCell*m.r)*dr; % omit common 2*pi in pressure weighting
m.vol=m.volume(:); m.mass=spdiags(m.vol,0,m.np,m.np);
m.L=m.mass*(m.D*m.C);
assert(norm(m.L-m.L','fro')/norm(m.L,'fro') < 1e-12, 'Pressure operator must be symmetric in cylindrical weights.');
m.L=0.5*(m.L+m.L'); % remove only floating-point asymmetry before Cholesky
m.pressureSolve=decomposition(m.L,'chol');
m.Dy=[m.D sparse(m.np,m.np)];
m.Cy=[m.C;sparse(m.np,m.np)];

% Derivative/laplacian matrices include affine boundary contributions.
m.opU=spatial('U'); m.opV=spatial('V'); m.opW=spatial('W');

% Interpolate transported cell swirl to radial velocity faces. At reference
% N=1, (frozen w at face)*interpolated w / r is the centrifugal acceleration.
ii=[]; jj=[]; vv=[]; m.rV=zeros(m.nq-m.nuDof,1);
for rc=2:nr
    for zc=1:nz
        faceRow=m.V(zc,rc)-m.nuDof; m.rV(faceRow)=m.rf(rc);
        put(faceRow,m.cell(zc,rc-1),0.5); put(faceRow,m.cell(zc,rc),0.5);
    end
end
m.wToV=sparse(ii,jj,vv,m.nq-m.nuDof,m.np);
    function add(col,value,boundary)
        if col==0
            m.d(divRow)=m.d(divRow)+value*boundary;
        else
            ii(end+1)=divRow; jj(end+1)=col; vv(end+1)=value;
        end
    end
    function put(a,b,v)
        ii(end+1)=a; jj(end+1)=b; vv(end+1)=v;
    end
    function o=spatial(kind)
        map=m.(kind); ids=find(map>0); n=numel(ids);
        if kind=='U', offset=0; elseif kind=='V', offset=m.nuDof; else, offset=m.nq; end
        [iz,jr]=ind2sub(size(map),ids); rows=map(ids)-offset;
        o.rows=rows; o.iz=iz; o.jr=jr; o.kind=kind;
        zp=spalloc(n,n,2*n); zm=zp; rp=zp; rm=zp; lap=zp;
        bzP=zeros(n,1); bzM=bzP; brP=bzP; brM=bzP; bl=bzP;
        rad=zeros(n,1); invDz=zeros(n,1);
        for k=1:n
            i=iz(k); j=jr(k); row=rows(k); me=map(i,j)-offset;
            if kind=='V', rad(row)=m.rf(j); else, rad(row)=m.r(j); end
            [a,b]=neighbor(kind,i,j,1,0,offset,n);
            [aa,bb]=neighbor(kind,i,j,-1,0,offset,n);
            self=sparse(1,me,1,1,n);
            if isUniform
                dp=dz; dm=dz; axialVolume=dz;
            elseif kind=='U'
                dp=dzCell(min(i,nz)); dm=dzCell(max(1,i-1));
                axialVolume=.5*(dp+dm);
            else
                if i<nz, dp=z(i+1)-z(i); else, dp=dzCell(i); end
                if i>1, dm=z(i)-z(i-1); else, dm=dzCell(i); end
                axialVolume=dzCell(i);
            end
            invDz(row)=max(1/dp,1/dm);
            zp(row,:)=(a-self)/dp; bzP(row)=b/dp;
            zm(row,:)=(self-aa)/dm; bzM(row)=-bb/dm;
            if isUniform
                lap(row,:)=(a-2*self+aa)/dz^2; bl(row)=(b+bb)/dz^2;
            else
                lap(row,:)=((a-self)/dp-(self-aa)/dm)/axialVolume;
                bl(row)=(b/dp+bb/dm)/axialVolume;
            end
            [a,b]=neighbor(kind,i,j,0,1,offset,n);
            [aa,bb]=neighbor(kind,i,j,0,-1,offset,n);
            rp(row,:)=(a-self)/dr; brP(row)=b/dr;
            rm(row,:)=(self-aa)/dr; brM(row)=-bb/dr;
            cp=(rad(row)+dr/2)/(rad(row)*dr^2);
            cm=(rad(row)-dr/2)/(rad(row)*dr^2);
            lap(row,:)=lap(row,:)+cp*a+cm*aa-(cp+cm)*self;
            bl(row)=bl(row)+cp*b+cm*bb;
            if kind~='U', lap(row,:)=lap(row,:)-self/rad(row)^2; end
        end
        o.zp=zp; o.zm=zm; o.rp=rp; o.rm=rm;
        o.bzp=bzP; o.bzm=bzM; o.brp=brP; o.brm=brM;
        o.lap=lap; o.blap=bl; o.rad=rad; o.invDz=invDz;
        o.zLowerWeight=m.zLowerWeight(iz);
    end
    function [a,b]=neighbor(kind,i,j,di,dj,offset,n)
        map=m.(kind); ip=i+di; jp=j+dj; b=0;
        if ip>=1 && ip<=size(map,1) && jp>=1 && jp<=size(map,2)
            id=map(ip,jp);
            if id>0
                a=sparse(1,id-offset,1,1,n);
            else
                a=sparse(1,n);
                if kind=='V', b=m.vb(ip,jp); end
            end
            return
        end
        % Tangential free slip at closed axial cap, and zero axial
        % derivative at outlet. Axial normal velocity uses an extrapolated
        % predictor outside its open cap. Axis: u_z even, u_theta odd.
        self=sparse(1,map(i,j)-offset,1,1,n); a=self;
        % V and W lie half a cell above the ground. Odd ghost reflection
        % enforces zero tangential wall values there. U already has an
        % explicitly eliminated zero normal velocity on the ground face.
        if di==-1 && ip<1 && kind~='U' && strcmp(c.groundBC,'no-slip')
            a=-self;
        end
        if dj~=0 && kind~='V'
            if jp<1
                if kind=='W', a=-self; end
            elseif m.inlet(min(i,nz))
                a=-self;
                if kind=='W', b=2*m.inletSwirl(i); end
            end
        end
    end
end
