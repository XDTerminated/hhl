function check = tornado_all_at_once(m,y0,N)
%TORNADO_ALL_AT_ONCE Actual sparse space-time solve for one frozen interval.
% Unknown at every fine step: [corrected velocities and swirl; pressure impulse].
% B0*x_j + B1*x_(j-1) = [dt*b;-d]. The pressure boundary matches the
% sequential projection exactly; there is no explicit dense projection matrix.
dt=m.c.dt; ny=m.ny; np=m.np; block=ny+np;
[H,b]=tornado_operator(m,y0); A=speye(ny)+dt*H;
B0=[speye(ny),-m.Cy;m.Dy,sparse(np,np)];
B1=[-A,sparse(ny,np);sparse(np,ny+np)];
shift=spdiags(ones(N,1),-1,N,N);
M=kron(speye(N),B0)+kron(shift,B1);
rhs=repmat([dt*b;-m.d],N,1); rhs(1:ny)=rhs(1:ny)+A*y0;
clock=tic; x=M\rhs; check.solveSeconds=toc(clock);
states=reshape(x,block,N); seq=zeros(ny,N); y=y0;
for j=1:N
    y=tornado_project(m,A*y+dt*b); seq(:,j)=y;
end
check.matrixOrder=size(M,1); check.nonzeros=nnz(M);
check.relativeResidual=norm(M*x-rhs)/max(norm(rhs),eps);
check.relativeStateDifference=norm(states(1:ny,:)-seq,'fro')/max(norm(seq,'fro'),eps);
check.finalVelocityError=tornado_error(m,states(1:ny,end),seq(:,end));
check.final=states(1:ny,end); check.N=N;
check.states=states(1:ny,:); check.pressureImpulses=states(ny+1:end,:);
% Do not report an uncomputed 2-norm condition number as established evidence.
end
