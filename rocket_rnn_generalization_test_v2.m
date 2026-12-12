%% rocket_heldout_visualizer_v3.m — held-out evaluation and selected flight animation
% Base MATLAB R2016b+. Run in the folder containing rocket_controller_v10_GOAT.mat.
% No training; the saved RNN and all simulator settings remain unchanged.
clear; clc; close all;

%% USER SETTINGS
controllerFile='rocket_controller_v10.mat';
rng(2026);
nTests=100;
flightToDraw=1;           % choose 1 through nTests
animationInterval=0.25;  % seconds of simulated time between frames
exportMP4=true;         % export the selected-flight figure (Figure 2)
videoFrameRate=20;       % playback frames per second
videoFile=sprintf('heldout_flight_%02d.mp4',flightToDraw);
startXRange=[-200 200];
startYRange=[1200 1500];
padXRange=[-50 50];

if exist(controllerFile,'file')~=2
    error('Cannot find %s in the current folder or MATLAB path.',controllerFile);
end
loaded=load(controllerFile,'controller'); controller=loaded.controller;
if controller.formatVersion~=1, error('Unrecognized controller format.'); end
p=controller.p; rocket=controller.rocket; net=controller.net;
weights=controller.weights;
if numel(weights)~=net.nParams
    error('Saved weight count does not match the saved RNN architecture.');
end
if ~isscalar(flightToDraw) || flightToDraw~=floor(flightToDraw) || ...
        flightToDraw<1 || flightToDraw>nTests
    error('flightToDraw must be an integer between 1 and nTests.');
end
if animationInterval<=0 || videoFrameRate<=0
    error('animationInterval and videoFrameRate must be positive.');
end

startX=startXRange(1)+diff(startXRange)*rand(nTests,1);
padX=padXRange(1)+diff(padXRange)*rand(nTests,1);
startY=startYRange(1)+diff(startYRange)*rand(nTests,1);
landed=false(nTests,1); touched=false(nTests,1); onPad=false(nTests,1);
finalX=zeros(nTests,1); finalVx=zeros(nTests,1);
finalVy=zeros(nTests,1); fuelUsed=zeros(nTests,1);
finalTilt=zeros(nTests,1); finalOmega=zeros(nTests,1);
endTime=zeros(nTests,1);
figure('Color','w','Name','All held-out rocket flight paths');
ax=axes; hold(ax,'on'); grid(ax,'on');
for i=1:nTests
    p.padX=padX(i);
    p.start=[startX(i) 0 startY(i) -60 0 0 p.m0];
    run=simulateHeldOut(weights,net,p,rocket);
    s=run.state(end,:);
    landed(i)=run.safe; touched(i)=run.touched;
    onPad(i)=run.bothLegsOnPad;
    finalX(i)=s(1); finalVx(i)=s(2); finalVy(i)=s(4);
    finalTilt(i)=s(5)*180/pi; finalOmega(i)=s(6)*180/pi;
    fuelUsed(i)=p.m0-s(7); endTime(i)=run.time(end);
    if run.safe
        color=[0.1 0.55 0.2];
    elseif run.touched
        color=[0.85 0.25 0.15];
    else
        color=[0.4 0.4 0.4];
    end
    plot(ax,run.state(:,1),run.state(:,3),'Color',color);
    plot(ax,p.padX,0,'k+','MarkerSize',7);
    fprintf('%2d | start (%7.1f,%6.1f) | pad %+7.1f | %s | ', ...
        i,startX(i),startY(i),padX(i),run.outcome);
    fprintf('dx %+7.1f | vx %+6.2f | vy %+6.2f | fuel %6.1f kg\n', ...
        s(1)-p.padX,s(2),s(4),fuelUsed(i));
    if i==flightToDraw
        selectedRun=run; selectedP=p;
    end
end
xlabel(ax,'Horizontal x (m)'); ylabel(ax,'Base altitude (m)');
title(ax,'Held-out flights: green safe, red unsafe, gray timeout; + pad');
axis(ax,'tight');
results=table((1:nTests).',startX,startY,padX,landed,touched,onPad, ...
    endTime,finalX,finalVx,finalVy,finalTilt,finalOmega,fuelUsed, ...
    'VariableNames',{'Test','StartX','StartY','PadX','Safe','Touched', ...
    'BothLegsOnPad','Time_s','FinalX','Vx','Vy','Tilt_deg', ...
    'Omega_deg_s','FuelUsed_kg'});
fprintf('\nHeld-out safe landings: %d/%d (%.1f%%)\n', ...
    sum(landed),nTests,100*mean(landed));
fprintf('Unsafe touchdowns: %d | No touchdown by %.0f s: %d\n', ...
    sum(touched & ~landed),p.tEnd,sum(~touched));
fprintf('Both legs over pad within contact tolerance: %d/%d\n', ...
    sum(onPad),nTests);
fprintf('Selected test %d: start (%.1f, %.1f), pad x %.1f m\n', ...
    flightToDraw,startX(flightToDraw),startY(flightToDraw),padX(flightToDraw));
disp(results);
animateSelectedFlight(selectedRun,rocket,selectedP, ...
    flightToDraw,animationInterval,exportMP4,videoFile,videoFrameRate);

function run=simulateHeldOut(weights,net,p,rocket)
state=p.start; hidden=zeros(net.nHidden,1);
[Wx,Wh,bh,Wo,bo]=unpackRNN(weights,net);
steps=round(p.tEnd/p.dt);
states=zeros(steps+1,7); states(1,:)=state;
times=zeros(steps+1,1);
u=zeros(3,1); touched=false;
for k=1:steps
    if mod(k-1,p.controlSteps)==0
        height=max(state(3)-3,0);
        required=state(7)*(p.g+max(state(4)^2-1,0)/ ...
            (2*max(height,1)))/p.thrustMax;
        required=min(1,max(0,required));
        obs=[(state(1)-p.padX)/100;state(2)/30;height/1200; ...
            state(4)/100;state(5)/0.35;state(6)/0.15; ...
            (state(7)-p.dryMass)/(p.m0-p.dryMass);required];
        hidden=tanh(Wx*obs+Wh*hidden+bh);
        u=(1+tanh(Wo*hidden+bo))/2;
    end
    before=state;
    requested=[p.mdotMax*u(1);p.sideMdotMax*u(2); ...
        p.sideMdotMax*u(3)];
    needed=sum(requested)*p.dt;
    scale=1;
    if needed>0
        scale=min(1,max(0,state(7)-p.dryMass)/needed);
    end
    forces=requested*scale*p.Isp*p.g; fuel=needed*scale;
    T=sum(forces);
    tau=-(rocket.leftThrusterPosition(1)*forces(2)+ ...
        rocket.rightThrusterPosition(1)*forces(3));
    rho=p.rho0*exp(-max(state(3),0)/p.scaleHeight);
    speed=hypot(state(2),state(4));
    area=p.areaFront*abs(cos(state(5)))+p.areaSide*abs(sin(state(5)));
    dragX=-0.5*rho*p.Cd*area*speed*state(2);
    dragY=-0.5*rho*p.Cd*area*speed*state(4);
    ax=(T*sin(state(5))+dragX)/state(7);
    ay=(T*cos(state(5))+dragY)/state(7)-p.g;
    state(2)=state(2)+ax*p.dt; state(4)=state(4)+ay*p.dt;
    state(1)=state(1)+state(2)*p.dt;
    state(3)=state(3)+state(4)*p.dt;
    state(6)=state(6)+tau/p.Iyy*p.dt;
    state(5)=state(5)+state(6)*p.dt;
    state(7)=state(7)-fuel;
    [~,oldY]=legTips(before,rocket);
    [~,newY]=legTips(state,rocket);
    fraction=1;
    if min(newY)<=0
        fraction=min(oldY)/(min(oldY)-min(newY));
        fraction=max(0,min(1,fraction));
        state=before+fraction*(state-before); touched=true;
    end
    states(k+1,:)=state;
    times(k+1)=(k-1+fraction)*p.dt;
    if touched, break; end
end
[tipX,tipY]=legTips(state,rocket);
run.bothLegsOnPad=touched && ...
    all(abs(tipY)<=rocket.contactTolerance) && ...
    all(abs(tipX-p.padX)<=rocket.padHalfWidth);
run.safe=run.bothLegsOnPad && ...
    abs(state(4))<=p.maxTouchdownSpeed && ...
    abs(state(2))<=p.maxHorizontalSpeed && ...
    abs(state(5))<=p.maxTilt && abs(state(6))<=p.maxAngularRate;
run.touched=touched;
if run.safe
    run.outcome='safe landing';
elseif touched
    run.outcome='unsafe touchdown';
else
    run.outcome=sprintf('no touchdown by %.0f s',p.tEnd);
end
run.state=states(1:k+1,:);
run.time=times(1:k+1);
end

function [tipX,tipY]=legTips(state,rocket)
xb=rocket.legTipBody(:,1); yb=rocket.legTipBody(:,2);
tipX=state(1)+xb*cos(state(5))+yb*sin(state(5));
tipY=state(3)-xb*sin(state(5))+yb*cos(state(5));
end

function [Wx,Wh,bh,Wo,bo]=unpackRNN(w,net)
n=net.nHidden; ni=net.nInput; no=net.nOutput; a=0;
Wx=reshape(w(a+1:a+n*ni),n,ni); a=a+n*ni;
Wh=reshape(w(a+1:a+n*n),n,n); a=a+n*n;
bh=w(a+1:a+n).'; a=a+n;
Wo=reshape(w(a+1:a+no*n),no,n); a=a+no*n;
bo=w(a+1:a+no).';
end

function animateSelectedFlight(run,rocket,p,testNumber,frameInterval,exportMP4,videoFile,videoFrameRate)
s=run.state; t=run.time;
fig=figure('Color','w','Name',sprintf('Held-out test %d: rocket and path',testNumber), ...
    'Position',[100 100 1100 650]);
axPath=subplot(1,2,1); hold(axPath,'on'); grid(axPath,'on');
plot(axPath,s(:,1),s(:,3),'-','Color',[0.8 0.8 0.8]);
plot(axPath,p.padX+rocket.padHalfWidth*[-1 1],[0 0], ...
    'g-','LineWidth',5);
trail=plot(axPath,nan,nan,'b-','LineWidth',1.8);
current=plot(axPath,nan,nan,'ro','MarkerFaceColor','r');
xMargin=max(20,0.05*(max(s(:,1))-min(s(:,1))));
xlim(axPath,[min([s(:,1);p.padX])-xMargin, ...
    max([s(:,1);p.padX])+xMargin]);
ylim(axPath,[-10 max(s(:,3))+rocket.height+20]);
xlabel(axPath,'Horizontal x (m)'); ylabel(axPath,'Base altitude (m)');
title(axPath,'Full path and current base position');

axZoom=subplot(1,2,2); hold(axZoom,'on'); grid(axZoom,'on');
axis(axZoom,'equal');
plot(axZoom,p.padX+rocket.padHalfWidth*[-1 1],[0 0], ...
    'g-','LineWidth',5);
body=patch(axZoom,nan,nan,[0.82 0.86 0.92],'EdgeColor','k');
nose=patch(axZoom,nan,nan,[0.72 0.78 0.87],'EdgeColor','k');
legs(1)=plot(axZoom,nan,nan,'k-','LineWidth',3);
legs(2)=plot(axZoom,nan,nan,'k-','LineWidth',3);
tips=plot(axZoom,nan,nan,'ko','MarkerFaceColor',[0.2 0.6 0.2]);
motors=plot(axZoom,nan,nan,'rs','MarkerFaceColor',[0.95 0.65 0.25]);
xlabel(axZoom,'Horizontal x (m)'); ylabel(axZoom,'Height (m)');

frameTimes=unique([0:frameInterval:t(end),t(end)]);
if exportMP4
    video=VideoWriter(videoFile,'MPEG-4');
    video.FrameRate=videoFrameRate;
    open(video);
end
for f=1:numel(frameTimes)
    if ~ishandle(fig)
        if exportMP4, close(video); end
        return
    end
    target=frameTimes(f);
    j=find(t<=target,1,'last');
    if j==numel(t)
        pose=s(end,:);
    else
        fraction=(target-t(j))/(t(j+1)-t(j));
        pose=s(j,:)+fraction*(s(j+1,:)-s(j,:));
    end
    set(trail,'XData',[s(1:j,1);pose(1)], ...
        'YData',[s(1:j,3);pose(3)]);
    set(current,'XData',pose(1),'YData',pose(3));
    updateRocketShape(pose,rocket,body,nose,legs,tips,motors);
    % Equal-length axes in this close-up reveal actual rocket orientation.
    xlim(axZoom,pose(1)+[-55 55]);
    ylim(axZoom,[max(-12,pose(3)-20) max(85,pose(3)+70)]);
    title(axZoom,sprintf('t = %.1f s | pitch = %.1f deg', ...
        target,pose(5)*180/pi));
    drawnow;
    if exportMP4, writeVideo(video,getframe(fig)); end
end
title(axZoom,sprintf('Test %d: %s | final pitch %.2f deg', ...
    testNumber,run.outcome,s(end,5)*180/pi));
if exportMP4
    drawnow;
    writeVideo(video,getframe(fig));
    close(video);
    fprintf('Saved selected-flight animation to %s\n',videoFile);
end
end

function updateRocketShape(state,rocket,body,nose,legs,tips,motors)
half=rocket.width/2;
bodyXY=rocketToWorld([-half 0;half 0;half rocket.bodyHeight; ...
    -half rocket.bodyHeight],state);
noseXY=rocketToWorld([-half rocket.bodyHeight;half rocket.bodyHeight; ...
    0 rocket.height],state);
set(body,'XData',bodyXY(:,1),'YData',bodyXY(:,2));
set(nose,'XData',noseXY(:,1),'YData',noseXY(:,2));
for j=1:2
    root=[sign(rocket.legTipBody(j,1))*half 0];
    legXY=rocketToWorld([root;rocket.legTipBody(j,:)],state);
    set(legs(j),'XData',legXY(:,1),'YData',legXY(:,2));
end
tipXY=rocketToWorld(rocket.legTipBody,state);
set(tips,'XData',tipXY(:,1),'YData',tipXY(:,2));
motorXY=rocketToWorld([rocket.mainEnginePosition; ...
    rocket.leftThrusterPosition;rocket.rightThrusterPosition],state);
set(motors,'XData',motorXY(:,1),'YData',motorXY(:,2));
end

function xy=rocketToWorld(points,state)
% Positive theta leans toward +x, matching the simulator dynamics.
c=cos(state(5)); q=sin(state(5));
xy=[state(1)+points(:,1)*c+points(:,2)*q, ...
    state(3)-points(:,1)*q+points(:,2)*c];
end