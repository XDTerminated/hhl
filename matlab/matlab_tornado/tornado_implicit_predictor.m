function [predictor,residual]=tornado_implicit_predictor(m,y,ctx,checkResidual)
%TORNADO_IMPLICIT_PREDICTOR Exact block triangular solution of (I-dt*H)y*=y+dt*b.
if nargin<4, checkResidual=false; end
dt=m.c.dt; u=y(1:m.nuDof); v=y(m.nuDof+1:m.nq); w=y(m.nq+1:end);
ru=u+dt*ctx.bU; rw=w+dt*ctx.bW; rv=v+dt*ctx.bV;
us=ctx.solveU\ru; ws=ctx.solveW\rw;
coupling=dt*ctx.centrifugalCoefficient.*(m.wToV*ws);
vs=ctx.solveV\(rv+coupling); predictor=[us;vs;ws]; residual=NaN;
if checkResidual
    defect=[ctx.MU*us-ru;ctx.MV*vs-rv-coupling;ctx.MW*ws-rw];
    residual=norm(defect)/max(norm([ru;rv;rw]),eps);
end
end
