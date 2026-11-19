function [ur,utheta,uz]=tornado_inlet_profile(c,z)
%TORNADO_INLET_PROFILE Outer radial inlet, evaluated at physical height z.
% UDF mode reproduces velocity_2D.c radial/swirl laws after length and speed
% scaling. Axial inlet speed is zero. Interior axial flow remains unknown.
assert(all(isfinite(z(:))) && all(z(:)>=0),'Inlet heights must be nonnegative.');
if ~isfield(c,'inletProfile'), c.inletProfile='constant'; end
switch c.inletProfile
    case 'constant'
        ur=c.urIn*ones(size(z)); utheta=c.uthetaIn*ones(size(z));
    case 'udf'
        ht=c.udfReferenceHeight*c.udfLengthScale;
        s=c.udfVelocityScale;
        assert(isscalar(ht) && isfinite(ht) && ht>0 && ...
            isscalar(s) && isfinite(s) && s>0,'Invalid UDF scale.');
        a=z/ht; low=z<ht;
        ur=s*(49.26*a.^0.1736-81.37);
        ur(low)=-s*32.11*a(low).^0.1429;
        utheta=s*20.3*a.^0.1816;
    otherwise
        error('tornado:InletProfile','Unknown inletProfile: %s',c.inletProfile);
end
uz=zeros(size(z));
end
