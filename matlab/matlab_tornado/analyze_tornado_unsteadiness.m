function analysis=analyze_tornado_unsteadiness(files,labels,outputDir)
%ANALYZE_TORNADO_UNSTEADINESS Field-change, drift and probe diagnostics.
% Uses saved N=1 reference histories; no new flow simulation is performed.
if ~isfolder(outputDir), mkdir(outputDir); end
analysis.cases=cell(numel(files),1); rows={};
for k=1:numel(files)
    loaded=load(files{k},'results'); result=loaded.results;
    c=result.config; ref=result.reference;
    [~,z,dz]=tornado_axial_grid(c); dr=c.R/c.Nr; r=((1:c.Nr)-.5)*dr;
    volume=dz*r*dr; weights=repmat(volume(:),3,1);
    times=ref.snapshotSteps(:)*c.dt; n=numel(times);
    interval=median(diff(times)); lag=round(10/interval);
    assert(abs(lag*interval-10)<1e-8 && lag>=1);
    change1=nan(n,1); change10=change1;
    probeUz=zeros(n,1); probeW=probeUz;
    recent=zeros(numel(weights),lag); previous=[];
    for j=1:n
        [cellVector,uz,w]=cellFields(ref.snapshots(:,j),c,z,r);
        denominator=sqrt(sum(weights.*cellVector.^2));
        if j>1
            change1(j)=sqrt(sum(weights.*(cellVector-previous).^2))/max(denominator,eps);
        end
        slot=1+mod(j-1,lag);
        if j>lag
            change10(j)=sqrt(sum(weights.*(cellVector-recent(:,slot)).^2))/max(denominator,eps);
        end
        recent(:,slot)=cellVector; previous=cellVector;
        probeUz(j)=interp2(r,z,uz,.5,1.5,'linear');
        probeW(j)=interp2(r,z,w,1.5,.5,'linear');
    end
    history=table(times,change1,change10,probeUz,probeW,...
        'VariableNames',{'Time_s','RelativeVelocityChange1s','RelativeVelocityChange10s',...
        'Uz_r05_z15_mps','Swirl_r15_z05_mps'});
    reconstructedEnergy=pi*c.rho*sum(weights.*cellVector.^2);
    assert(abs(reconstructedEnergy-ref.kineticEnergy(end))/ref.kineticEnergy(end)<1e-12,...
        'Snapshot reconstruction must reproduce the stored final kinetic energy.');
    s.label=labels{k}; s.sourceFile=files{k}; s.config=c; s.history=history;
    s.t=ref.t; s.maxSwirl=ref.maxSwirl; s.energy=ref.kineticEnergy;
    s.pressureMin=ref.pressureMin; s.pressureMax=ref.pressureMax;
    tail=ref.t>=c.T-50; tailSnapshots=times>=c.T-50;
    first=find(tail,1); ten=find(ref.t>=c.T-10,1);
    s.swirl150=ref.maxSwirl(first); s.swirl200=ref.maxSwirl(end);
    s.swirlLast50Change=(s.swirl200-s.swirl150)/max(abs(s.swirl150),eps);
    s.swirlLast10Change=(ref.maxSwirl(end)-ref.maxSwirl(ten))/max(abs(ref.maxSwirl(ten)),eps);
    s.energyLast50Change=(ref.kineticEnergy(end)-ref.kineticEnergy(first))/ref.kineticEnergy(first);
    s.mean1sChange=mean(change1(tailSnapshots),'omitnan');
    s.mean10sChange=mean(change10(tailSnapshots),'omitnan');
    s.max1sChange=max(change1(tailSnapshots)); s.max10sChange=max(change10(tailSnapshots));
    s.probeUzRange=[min(probeUz(tailSnapshots)),max(probeUz(tailSnapshots))];
    s.probeWRange=[min(probeW(tailSnapshots)),max(probeW(tailSnapshots))];
    q=polyfit(ref.t(tail)-c.T,ref.maxSwirl(tail),1);
    s.swirlLinearDriftRate=q(1);
    s.swirlDetrendedRMS=sqrt(mean((ref.maxSwirl(tail)-polyval(q,ref.t(tail)-c.T)).^2));
    analysis.cases{k}=s;
    rows(end+1,:)={labels{k},s.swirl150,s.swirl200,100*s.swirlLast50Change,...
        100*s.swirlLast10Change,100*s.energyLast50Change,100*s.mean1sChange,...
        100*s.mean10sChange,100*s.max1sChange,100*s.max10sChange,...
        s.probeUzRange(1),s.probeUzRange(2),s.swirlLinearDriftRate,s.swirlDetrendedRMS};
    writetable(history,fullfile(outputDir,sprintf('case_%d_history.csv',k)));
end
analysis.summary=cell2table(rows,'VariableNames',{'Case','MaximumSwirlAt150s','MaximumSwirlAt200s',...
    'MaximumSwirlChangeLast50s_percent','MaximumSwirlChangeLast10s_percent',...
    'KineticEnergyChangeLast50s_percent','Mean1sFieldChangeLast50s_percent',...
    'Mean10sFieldChangeLast50s_percent','Max1sFieldChangeLast50s_percent',...
    'Max10sFieldChangeLast50s_percent','ProbeUzMinimumLast50s','ProbeUzMaximumLast50s',...
    'MaximumSwirlDrift_mps2','MaximumSwirlDetrendedRMS_mps'});
writetable(analysis.summary,fullfile(outputDir,'unsteadiness_summary.csv'));
fig=figure('Visible','off','Color','w','Position',[50 50 1450 1050]);
layout=tiledlayout(fig,3,2,'TileSpacing','compact','Padding','compact');
names={'Maximum tangential velocity','Total kinetic energy','Minimum gauge pressure',...
    'Velocity-field change over 1 s','Velocity-field change over 10 s','Axial velocity at r=0.5 m, z=1.5 m'};
units={'m/s','J','Pa','Relative difference (%)','Relative difference (%)','m/s'};
for panel=1:6
    ax=nexttile(layout); hold(ax,'on');
    for k=1:numel(files)
        s=analysis.cases{k};
        switch panel
            case 1, x=s.t; y=s.maxSwirl;
            case 2, x=s.t; y=s.energy;
            case 3, x=s.t; y=s.pressureMin;
            case 4, x=s.history.Time_s; y=100*s.history.RelativeVelocityChange1s;
            case 5, x=s.history.Time_s; y=100*s.history.RelativeVelocityChange10s;
            case 6, x=s.history.Time_s; y=s.history.Uz_r05_z15_mps;
        end
        plot(ax,x,y,'LineWidth',1.2);
    end
    grid(ax,'on'); set(ax,'Color','w','XColor','k','YColor','k');
    xlabel(ax,'Time (s)','Color','k'); ylabel(ax,units{panel},'Color','k');
    title(ax,names{panel},'Color','k');
    if panel==1
        lg=legend(ax,labels,'Location','best'); set(lg,'Color','w','TextColor','k');
    end
end
exportgraphics(fig,fullfile(outputDir,'unsteadiness_diagnostics.png'),'Resolution',160,'BackgroundColor','white');
close(fig); save(fullfile(outputDir,'unsteadiness_analysis.mat'),'analysis'); disp(analysis.summary);
end

function [v,uc,w]=cellFields(y,c,z,r)
free=false(c.Nz+1,c.Nr); free(2:c.Nz,:)=true; free(end,r<c.r0)=true;
nu=nnz(free); nv=c.Nz*(c.Nr-1);
u=zeros(size(free)); u(free)=y(1:nu);
radial=zeros(c.Nz,c.Nr+1); radial(:,2:c.Nr)=reshape(y(nu+1:nu+nv),c.Nz,c.Nr-1);
inlet=z<c.h; radial(inlet,end)=tornado_inlet_profile(c,z(inlet));
uc=.5*(u(1:end-1,:)+u(2:end,:));
vc=.5*(radial(:,1:end-1)+radial(:,2:end));
w=reshape(y(nu+nv+1:end),c.Nz,c.Nr);
v=[uc(:);vc(:);w(:)];
end
