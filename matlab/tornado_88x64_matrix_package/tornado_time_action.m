function out = tornado_time_action(x,flag,K,N,stride,inverse)
%TORNADO_TIME_ACTION Apply I-S^stride (x) K, its transpose, or inverse.
% K here is the block coupling (K^m for stride=m). No large dense time
% matrix, dense preconditioner, or normal-equation matrix is constructed.
n=size(K,1); nrhs=size(x,2); X=reshape(x,n,N,nrhs); Y=zeros(size(X),'like',x);
if strcmp(flag,'notransp')
    for j=1:N
        Y(:,j,:)=X(:,j,:);
        if j>stride
            if inverse, previous=Y(:,j-stride,:); else, previous=X(:,j-stride,:); end
            term=K*reshape(previous,n,nrhs);
            if inverse, sign=1; else, sign=-1; end
            Y(:,j,:)=Y(:,j,:)+sign*reshape(term,n,1,nrhs);
        end
    end
else
    for j=N:-1:1
        Y(:,j,:)=X(:,j,:);
        if j+stride<=N
            if inverse, next=Y(:,j+stride,:); else, next=X(:,j+stride,:); end
            term=K'*reshape(next,n,nrhs);
            if inverse, sign=1; else, sign=-1; end
            Y(:,j,:)=Y(:,j,:)+sign*reshape(term,n,1,nrhs);
        end
    end
end
out=reshape(Y,n*N,nrhs);
end
