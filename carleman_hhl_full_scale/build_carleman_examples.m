function build_carleman_examples
% Rebuild reduced coefficients from the original MATLAB full-grid stencils.
folder=fileparts(mfilename('fullpath'));addpath(fullfile(folder,'model'));
s=load(fullfile(folder,'data','case_data.mat'),'caseData');c=s.caseData.config;
m=carleman_model(c);
b=load(fullfile(folder,'data','increment_bases.mat'),'bases');
for r=[2 4 8]
    V=b.bases.(sprintf('r%d',r));
    poly=make_local_polynomial(m,s.caseData.initialVelocity,V,10,400);
    save(fullfile(folder,'data',sprintf('polynomial_r%02d.mat',r)),'poly','-v7');
    for order=[1 2]
        problem=carleman_problem(poly,order,10);
        save(fullfile(folder,'examples',sprintf('carleman_r%02d_order%d.mat',r,order)),'problem','-v7');
        if r==2 && order==2
            problem=carleman_problem(poly,order,2);
            save(fullfile(folder,'examples','carleman_r02_order2_steps2.mat'),'problem','-v7');
        end
    end
end
end
