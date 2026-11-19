function out = tornado_full_action(x,flag,F,N,inverse)
%TORNADO_FULL_ACTION Full velocity/pressure-impulse space-time operator.
% Block: [I,-C;D,0]; previous-time block: [-A,0;0,0].
% Exact block triangular inverse uses the small pressure factorization.
ny=size(F.A,1); np=size(F.D,1); nb=ny+np; nrhs=size(x,2);
X=reshape(x,nb,N,nrhs); Y=zeros(size(X),'like',x);
if strcmp(flag,'notransp')
    for j=1:N
        f=reshape(X(1:ny,j,:),ny,nrhs); g=reshape(X(ny+1:end,j,:),np,nrhs);
        if inverse
            if j>1, f=f+F.A*reshape(Y(1:ny,j-1,:),ny,nrhs); end
            p=F.solve(g-F.D*f); v=f+F.C*p;
        else
            p=F.D*f;
            v=f-F.C*g;
            if j>1, v=v-F.A*reshape(X(1:ny,j-1,:),ny,nrhs); end
        end
        Y(:,j,:)=reshape([v;p],nb,1,nrhs);
    end
else
    for j=N:-1:1
        f=reshape(X(1:ny,j,:),ny,nrhs); g=reshape(X(ny+1:end,j,:),np,nrhs);
        if inverse
            if j<N, f=f+F.A'*reshape(Y(1:ny,j+1,:),ny,nrhs); end
            p=F.solveTranspose(g+F.C'*f); v=f-F.D'*p;
        else
            v=f+F.D'*g;
            if j<N, v=v-F.A'*reshape(X(1:ny,j+1,:),ny,nrhs); end
            p=-F.C'*f;
        end
        Y(:,j,:)=reshape([v;p],nb,1,nrhs);
    end
end
out=reshape(Y,nb*N,nrhs);
end
