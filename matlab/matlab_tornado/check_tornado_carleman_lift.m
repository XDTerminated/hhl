function report=check_tornado_carleman_lift()
%CHECK_TORNADO_CARLEMAN_LIFT Independent polynomial-coefficient verification.
% Signed averages of evaluations at +/-1 extract precisely the coefficients
% of powers 0..3 of a scaled input for a generic two-dimensional quadratic map.
rng(7); n=2; d=.1*randn(n,1); B=.8*eye(n)+.1*randn(n); Q=.1*randn(n,n*n);
x=randn(n,1); M=x*x'; T=reshape(kron(x,kron(x,x)),n,n,n);
[a,m,t]=tornado_carleman_map_step(d,B,Q,x,M,T,3);
% Independent Vandermonde fit of exact cube polynomial (degree <=6).
s=(-3:3)'/3; Y=zeros(7,n^3); Y2=zeros(7,n^2);
for j=1:7
    z=s(j)*x; y=d+B*z+Q*kron(z,z);
    Y(j,:)=kron(y,kron(y,y))'; Y2(j,:)=kron(y,y)';
end
V=s.^(0:6); coeff=V\Y; coeff2=V\Y2;
report.cubeCoefficientError=norm(t(:)-sum(coeff(1:4,:),1)');
report.squareCoefficientError=norm(m(:)-sum(coeff2(1:4,:),1)');
report.firstLevelError=norm(a-(d+B*x+Q*kron(x,x)));
assert(max([report.cubeCoefficientError,report.squareCoefficientError,report.firstLevelError])<1e-11);
% For degree two retain only coefficients 0,1,2 in the square.
[~,m2]=tornado_carleman_map_step(d,B,Q,x,M,[],2);
report.order2CoefficientError=norm(m2(:)-sum(coeff2(1:3,:),1)');
assert(report.order2CoefficientError<1e-11);
disp(report); fprintf('Discrete Carleman lift coefficient checks passed.\n');
end
