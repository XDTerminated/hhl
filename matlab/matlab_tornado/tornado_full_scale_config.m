function c=tornado_full_scale_config()
%TORNADO_FULL_SCALE_CONFIG Original geometry, half of original UDF velocities.
c=tornado_config;
c.H=1100; c.R=800; c.h=300; c.r0=300;
c.inletProfile='udf'; c.udfLengthScale=1; c.udfVelocityScale=.5;
c.udfReferenceHeight=20; c.uzIn=0;
% These constants set bookkeeping/reference speed; UDF mode sets the inlet.
c.urIn=-10; c.uthetaIn=15;
c.nu=1.5e-5; c.rho=1.2; c.groundBC='no-slip';
c=tornado_ground_mesh(c,80,96); c.Nr=128;
c.dt=.01; c.T=600; c.frozenSteps=[1 5 10];
c.solveMode='sequential'; c.marchingPredictor='matrix-free'; c.checkAllAtOnce=false;
c.snapshotEvery=200; c.progressEvery=4000;
c.outputDir=fullfile(fileparts(mfilename('fullpath')),'full_scale_half_udf');
end
