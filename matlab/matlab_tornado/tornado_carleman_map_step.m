function [aNew,Mnew,Tnew]=tornado_carleman_map_step(d,B,Q,a,M,T,order)
%TORNADO_CARLEMAN_MAP_STEP Degree<=3 truncation of a'=d+B*a+Q*(a kron a).
% Constant, affine and quadratic terms of the DISCRETE Euler map are lifted.
% No continuous-lift Euler approximation is substituted for this map.
n=numel(a); u=B*a;
if order>=2, q=Q*M(:); else, q=zeros(n,1); end
aNew=d+u+q; Mnew=[]; Tnew=[];
if order==1, return; end
C=zeros(n);
if order>=3
    C=B*reshape(T,n,n*n)*Q';
end
pair=B*M*B'+C+C';
Mnew=d*d'+u*d'+d*u'+q*d'+d*q'+pair;
if order<3, return; end
% Terms of total input degree <=3 in the tensor cube of the quadratic map.
W=reshape(B*reshape(T,n,n*n),n,n,n);
W=permute(reshape(B*reshape(permute(W,[2 1 3]),n,n*n),n,n,n),[2 1 3]);
W=permute(reshape(B*reshape(permute(W,[3 1 2]),n,n*n),n,n,n),[2 3 1]);
c1=reshape(d,n,1,1); c2=reshape(d,1,n,1); c3=reshape(d,1,1,n);
v=u+q;
Tnew=W+c1.*c2.*c3+reshape(v,n,1,1).*c2.*c3...
    +c1.*reshape(v,1,n,1).*c3+c1.*c2.*reshape(v,1,1,n)...
    +reshape(pair,n,n,1).*c3+reshape(pair,n,1,n).*c2+reshape(pair,1,n,n).*c1;
end
