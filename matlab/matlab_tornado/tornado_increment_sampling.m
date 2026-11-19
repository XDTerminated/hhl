function maps=tornado_increment_sampling(m)
%TORNADO_INCREMENT_SAMPLING Sparse homogeneous velocity interpolation maps.
% Fixed boundary increments are zero. Ordering matches tornado_transport_samples.
for name={'U','V','W'}
    kind=name{1}; o=m.(['op' kind]); i=o.iz; j=o.jr; n=numel(o.rows);
    switch kind
        case 'U'
            u=map(m.U(sub2ind(size(m.U),i,j)),ones(size(i)));
            im=max(1,i-1); ip=min(m.c.Nz,i);
            ids=[m.V(sub2ind(size(m.V),im,j)),m.V(sub2ind(size(m.V),im,j+1)),...
                m.V(sub2ind(size(m.V),ip,j)),m.V(sub2ind(size(m.V),ip,j+1))];
            if m.isUniformZ, weights=.25*ones(size(ids));
            else, t=o.zLowerWeight; weights=.5*[t,t,1-t,1-t]; end
            v=map(ids,weights);
        case 'V'
            jm=max(1,j-1); jp=min(m.c.Nr,j);
            ids=[m.U(sub2ind(size(m.U),i,jm)),m.U(sub2ind(size(m.U),i+1,jm)),...
                m.U(sub2ind(size(m.U),i,jp)),m.U(sub2ind(size(m.U),i+1,jp))];
            u=map(ids,.25*ones(size(ids)));
            v=map(m.V(sub2ind(size(m.V),i,j)),ones(size(i)));
        case 'W'
            ids=[m.U(sub2ind(size(m.U),i,j)),m.U(sub2ind(size(m.U),i+1,j))];
            u=map(ids,.5*ones(size(ids)));
            ids=[m.V(sub2ind(size(m.V),i,j)),m.V(sub2ind(size(m.V),i,j+1))];
            v=map(ids,.5*ones(size(ids)));
    end
    maps.(kind).u=u; maps.(kind).v=v;
end
    function A=map(ids,weights)
        rows=repmat(o.rows,1,size(ids,2)); active=ids>0;
        A=sparse(rows(active),ids(active),weights(active),n,m.ny);
    end
end
