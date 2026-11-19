function [y,pi] = tornado_project(m,predictor)
%TORNADO_PROJECT Enforce D*q+d=0 with a compatible cylindrical projection.
% pi is kinematic pressure impulse; p(Pa)=rho*pi/dt for a momentum step.
% At initialization pi only constructs a compatible velocity, not pressure.
rhs=-m.mass*(m.Dy*predictor+m.d);
pi=m.pressureSolve\rhs;
y=predictor+m.Cy*pi;
end
