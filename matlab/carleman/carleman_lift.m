function K=carleman_lift(d,B,Q,order)
% Discrete map a_next=d+B*a+Q*kron(a,a), truncated by input degree.
% Ordered moments use MATLAB column-major vec(a*a.').
n=numel(d); assert(isequal(size(B),[n n]) && isequal(size(Q),[n n*n]));
assert(ismember(order,[1 2]));
if order==1, K=[1 zeros(1,n);d B];return;end
W=kron(d,eye(n))+kron(eye(n),d);
K=[1 zeros(1,n+n*n); d B Q;...
   reshape(d*d.',[],1) kron(d,B)+kron(B,d) kron(B,B)+W*Q];
end
