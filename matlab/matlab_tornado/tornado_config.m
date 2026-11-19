function c = tornado_config()
%TORNADO_CONFIG Agreed dimensional simulator case, in SI units.
c.H = 11; c.R = 8; c.h = 3; c.r0 = 3;
c.urIn = -0.20; c.uthetaIn = 0.30; c.uzIn = 0;
c.inletProfile = 'constant'; % 'udf' uses height-dependent radial/swirl profiles
c.udfLengthScale = 0.01; c.udfVelocityScale = 0.01;
c.udfReferenceHeight = 20; % reference height (m) in the original UDF
% urIn/uthetaIn prescribe constant mode only; abs(urIn) also defines the
% reference speed in the existing nondimensional matrix coordinates.
c.nu = 1.5e-5; c.rho = 1.20;
c.groundBC = 'free-slip'; % 'no-slip' sets radial and swirl speed to zero at z=0
c.Nz = 44; c.Nr = 32; % h and r0 must coincide with grid faces.
c.dt = 0.01; c.T = 20;
c.frozenSteps = [1 5 10];
c.solveMode = 'sequential'; % or 'all-at-once' for complete frozen-window solves
c.marchingPredictor = 'assembled'; % N=1 alternative: 'matrix-free' stencil action
c.snapshotEvery = 100;
c.progressEvery = 500;
c.cflLimit = 0.8;
c.outputDir = fullfile(fileparts(mfilename('fullpath')), 'results');
c.makePlots = true;
% Check one frozen window by an actual sparse space-time saddle system.
% This check is separate from the production sequential frozen runs.
c.checkAllAtOnce = true;
c.allAtOnceSteps = 5;
end
