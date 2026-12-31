function [poly,ctx]=make_local_polynomial(m,center,V,velocityScale,stateTime)
% Full-grid stencils; Galerkin approximation applies only to increment modes V.
ctx=tornado_carleman_physical_context(m,center);
w=carleman_weights(m);G=V'*(w.*V);
project=@(X)G\(V'*(w.*X));
P=@(X)tornado_homogeneous_projection(m,X);
n=size(V,2);assert(n<=32);
poly.d=project(ctx.d)/velocityScale;
poly.B=project(P(V+m.c.dt*tornado_carleman_physical_action(ctx,V,'linear')));
diagonal=tornado_carleman_physical_action(ctx,V,'quadratic');
poly.Q=zeros(n,n*n);
for j=1:n
    for i=1:j
        if i==j,raw=diagonal(:,i);
        else,raw=.5*(tornado_carleman_physical_action(ctx,V(:,i)+V(:,j),'quadratic')-diagonal(:,i)-diagonal(:,j));end
        q=m.c.dt*velocityScale*project(P(raw));
        poly.Q(:,i+(j-1)*n)=q;poly.Q(:,j+(i-1)*n)=q;
    end
end
poly.n=n;poly.dt=m.c.dt;poly.stateTime=stateTime;
poly.velocityScale=velocityScale;poly.spatialApproximation=true;
end
