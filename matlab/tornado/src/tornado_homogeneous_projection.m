function Y=tornado_homogeneous_projection(m,X)
%TORNADO_HOMOGENEOUS_PROJECTION Linear pressure projection of increments.
impulse=m.pressureSolve\(-m.mass*(m.Dy*X));
Y=X+m.Cy*impulse;
end
