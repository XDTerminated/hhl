function m=carleman_model(config)
% Reuse unchanged full-grid spatial operators within one MATLAB session.
persistent previousConfig previousModel
if isempty(previousModel) || ~isequaln(config,previousConfig)
    previousModel=tornado_build(config);
    previousModel.incrementSamples=tornado_increment_sampling(previousModel);
    previousConfig=config;
end
m=previousModel;
end
