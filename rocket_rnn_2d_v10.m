%% rocket_rnn_2d_v10.m — randomized-scenario RNN training (base MATLAB R2016b+)
% New file; preserves all prior scripts. Run rocket_rnn_generalization_test_v2.m
% afterward to measure performance on separately drawn starts.
clear; clc; close all;

%% 1. USER SETTINGS — training locations (meters)
rng(9);                       % repeatable training scenarios and GA
startXRange=[-100 100];       % rocket's initial horizontal position
startYRange=[1000 1200];     % rocket's initial base altitude
padXRange=[0 0];             % pad center: fixed at 0 for now
% To randomize the pad later, use for example padXRange=[-500 500].
nTrainingScenarios=1;        % same cases for EVERY candidate, every generation
initialVx=0; initialVy=-60; initialTheta=0; initialOmega=0;

%% 2. USER SETTINGS — genetic algorithm
populationSize=5;
generations=15;
eliteCount=2;
tournamentSize=3;
crossoverRate=0.90;
mutationRate=0.15;
mutationSigmaStart=0.18;
mutationSigmaEnd=0.025;
initialPopulationSigma=0.18;
weightLimit=5;

%% 3. USER SETTINGS — landing criteria / output
padHalfWidth=6; contactTolerance=0.05;
maxTouchdownSpeed=1; maxHorizontalSpeed=0.5;
maxTiltDeg=5; maxAngularRateDeg=5;
timeWeight=2;                 % cost per second for a safe landing
timeoutPenalty=2000;          % starting penalty for no touchdown
remainingHeightWeight=2;      % additional timeout cost per meter above ground
showAnimation=true;  % animate first training scenario only


%% 4. Fixed rocket geometry and dynamics (same as v9)
rocket.height=50; rocket.width=5; rocket.bodyHeight=42;
rocket.mainEnginePosition=[0 0];
rocket.leftThrusterPosition=[-2.5 37.5];
rocket.rightThrusterPosition=[2.5 37.5];
rocket.legTipBody=[-3.5 -3;3.5 -3]; % explicit leg assumptions
rocket.padHalfWidth=padHalfWidth; rocket.contactTolerance=contactTolerance;
p.g=9.81; p.m0=5000; p.dryMass=1500;
p.mdotMax=35; p.Isp=300; p.thrustMax=p.Isp*p.g*p.mdotMax;
p.Cd=0.3; p.areaFront=1.2; p.areaSide=rocket.height*rocket.width;
p.rho0=1.225; p.scaleHeight=8500;
p.Iyy=p.m0*rocket.height^2/12;
p.dt=0.01; p.tEnd=60; p.controlSteps=10;
p.maxTouchdownSpeed=maxTouchdownSpeed;
p.maxHorizontalSpeed=maxHorizontalSpeed;
p.maxTilt=maxTiltDeg*pi/180; p.maxAngularRate=maxAngularRateDeg*pi/180;
p.timeWeight=timeWeight;
p.timeoutPenalty=timeoutPenalty;
p.remainingHeightWeight=remainingHeightWeight;
% Explicit propulsion assumption, not inferred from geometry: all motors
% thrust along body axis; differential side thrust supplies pitch torque.
p.sideThrustMax=15000;
p.sideMdotMax=p.sideThrustMax/(p.Isp*p.g);
net.nInput=8; net.nHidden=8; net.nOutput=3;
net.nParams=net.nHidden*(net.nInput+net.nHidden+1)+ ...
    net.nOutput*(net.nHidden+1);

%% 5. Generate one common batch of scalar-state training scenarios
% v9's simulateRocket requires p.start=[x vx y vy theta omega mass]
% and scalar p.padX; a 24-by-7 p.start cannot be simulated as one flight.
if nTrainingScenarios<1 || nTrainingScenarios~=floor(nTrainingScenarios) || ...
        numel(startXRange)~=2 || numel(startYRange)~=2 || numel(padXRange)~=2 || ...
        startXRange(2)<startXRange(1) || startYRange(2)<startYRange(1) || ...
        padXRange(2)<padXRange(1)
    error('Use positive integer nTrainingScenarios and ascending two-element ranges.');
end
if populationSize<2 || eliteCount<1 || eliteCount>populationSize || ...
        tournamentSize<1 || tournamentSize>populationSize || generations<1
    error('Check genetic-algorithm population and selection settings.');
end
startXs=startXRange(1)+diff(startXRange)*rand(nTrainingScenarios,1);
startYs=startYRange(1)+diff(startYRange)*rand(nTrainingScenarios,1);
trainingPadXs=padXRange(1)+diff(padXRange)*rand(nTrainingScenarios,1);
trainingStarts=[startXs, initialVx*ones(nTrainingScenarios,1), ...
    startYs, initialVy*ones(nTrainingScenarios,1), ...
    initialTheta*ones(nTrainingScenarios,1), ...
    initialOmega*ones(nTrainingScenarios,1), ...
    p.m0*ones(nTrainingScenarios,1)];
fprintf('Fixed randomized training scenarios (shared by every candidate):\n');
disp(table((1:nTrainingScenarios)',startXs,startYs,trainingPadXs, ...
    'VariableNames',{'Case','StartX','StartY','PadX'}));

%% 6. Train ONE recurrent controller against the full scenario batch
seed=makeSeed(net);
population=zeros(populationSize,net.nParams); population(1,:)=seed;
for i=2:populationSize
    population(i,:)=max(-weightLimit,min(weightLimit, ...
        seed+initialPopulationSigma*randn(size(seed))));
end
best=seed; bestCost=inf; bestHistory=zeros(generations+1,1);
for gen=0:generations
    costs=zeros(populationSize,1);
    for i=1:populationSize
        total=0;
        for j=1:nTrainingScenarios
            p.start=trainingStarts(j,:); p.padX=trainingPadXs(j);
            total=total+simulateRocket(population(i,:),net,p,rocket,false);
        end
        costs(i)=total/nTrainingScenarios;
    end
    [ranked,order]=sort(costs);
    if ranked(1)<bestCost
        bestCost=ranked(1); best=population(order(1),:);
    end
    bestHistory(gen+1)=bestCost;
    fprintf('Generation %3d | best mean cost %9.2f | population mean %9.2f\n', ...
        gen,ranked(1),mean(costs));
    if gen==generations, break; end
    next=zeros(size(population));
    next(1:eliteCount,:)=population(order(1:eliteCount),:);
    sigma=mutationSigmaStart+(mutationSigmaEnd-mutationSigmaStart)*gen/generations;
    for i=eliteCount+1:populationSize
        a=population(tournament(costs,tournamentSize),:);
        b=population(tournament(costs,tournamentSize),:);
        if rand<crossoverRate
            swap=rand(1,net.nParams)<0.5; a(swap)=b(swap);
        end
        change=rand(1,net.nParams)<mutationRate;
        a(change)=a(change)+sigma*randn(1,sum(change));
        next(i,:)=max(-weightLimit,min(weightLimit,a));
    end
    population=next;
end

%% 7. Export the best controller (a scalar example start for test compatibility)
p.start=trainingStarts(1,:); p.padX=trainingPadXs(1);
controller.formatVersion=1;
controller.weights=best; controller.net=net;
controller.p=p; controller.rocket=rocket;
controller.trainingBestCost=bestCost;
controller.trainingStart=p.start; controller.trainingPadX=p.padX;
controller.trainingStarts=trainingStarts;
controller.trainingPadXs=trainingPadXs;
save('rocket_controller_v10.mat','controller');
fprintf('\nSaved trained controller to rocket_controller_v10.mat\n');

%% 8. Inspect ALL training cases; plot/animate the first one
safeCount=0;
for j=1:nTrainingScenarios
    p.start=trainingStarts(j,:); p.padX=trainingPadXs(j);
    [~,run]=simulateRocket(best,net,p,rocket,true);
    safeCount=safeCount+double(run.safe);
    s=run.state(end,:);
    fprintf('\nTraining case %d | start (%.1f, %.1f) | pad %.1f | %s\n', ...
        j,p.start(1),p.start(3),p.padX,run.outcome);
    fprintf('t %.2f s | x %.2f | vx %.2f | vy %.2f | tilt %.2f deg | fuel %.1f kg\n', ...
        run.time(end),s(1),s(2),s(4),s(5)*180/pi,p.m0-s(7));
    reportLandingReasons(run,p,rocket);
    if j==1, exampleRun=run; exampleP=p; end
end
fprintf('\nSafe training landings: %d/%d. Use held-out tests for generalization.\n', ...
    safeCount,nTrainingScenarios);
plotResults(exampleRun,rocket,exampleP,bestHistory);
if showAnimation, animateDescent(exampleRun,rocket,exampleP); end

function seed=makeSeed(net)
Wx=zeros(net.nHidden,net.nInput); Wh=zeros(net.nHidden);
bh=zeros(net.nHidden,1); Wo=zeros(net.nOutput,net.nHidden);
bo=[-0.05;-1.5;-1.5];
Wx(1,8)=1; bh(1)=-0.5; Wh(1,1)=0.04; Wo(1,1)=2;
Wx(2,1)=0.9; Wx(2,2)=0.55; Wx(2,5)=1.2;
Wx(2,6)=0.9; Wh(2,2)=0.03;
Wo(2,2)=-2.2; Wo(3,2)=2.2;
seed=[Wx(:);Wh(:);bh;Wo(:);bo].';
end

function index=tournament(costs,n)
choices=randperm(numel(costs),n);
[~,winner]=min(costs(choices)); index=choices(winner);
end

function [cost,run]=simulateRocket(weights,net,p,rocket,record)
state=p.start; hidden=zeros(net.nHidden,1);
[Wx,Wh,bh,Wo,bo]=unpack(weights,net);
steps=round(p.tEnd/p.dt);
if record
    states=zeros(steps+1,7); states(1,:)=state;
    times=zeros(steps+1,1); commands=zeros(steps+1,3);
end
u=zeros(3,1); previous=u;
sideEffort=0; turnRoughness=0; pathError=0;
upwardTravel=0; overshoot=0; nearPadSpeed=0;
angularMotion=0; approachSpeed=0;
startDistance=abs(p.start(1)-p.padX);
touched=false; k=0;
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
        u=(1+tanh(Wo*hidden+bo))/2; % main, left, right [0,1]
        turnRoughness=turnRoughness+ ...
            ((u(3)-u(2))-(previous(3)-previous(2)))^2;
        previous=u;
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
    % Positive theta leans right: right-side upward thrust pitches left.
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
    [~,oldY]=tipCoordinates(before,rocket);
    [~,newY]=tipCoordinates(state,rocket);
    fraction=1;
    if min(newY)<=0
        fraction=min(oldY)/(min(oldY)-min(newY));
        fraction=max(0,min(1,fraction));
        state=before+fraction*(state-before); touched=true;
    end
    % Integrate shaping only over the flown part of a contact step.
    elapsed=p.dt*fraction;
    height=max(min(newY),0);
    distance=abs(state(1)-p.padX);
    sideEffort=sideEffort+(u(2)^2+u(3)^2)*elapsed;
    pathError=pathError+min(distance,400)*elapsed/p.tEnd;
    upwardTravel=upwardTravel+max(state(4),0)*elapsed;
    overshoot=overshoot+max(distance-startDistance,0)*elapsed/p.tEnd;
    nearPadSpeed=nearPadSpeed+abs(state(2))* ...
        max(0,1-distance/25)*elapsed/p.tEnd;
    angularMotion=angularMotion+min((state(6)/0.15)^2,25)*elapsed/p.tEnd;
    % A permissive braking envelope aloft that tightens at contact.
    allowedSpeed=2+sqrt(2*6*height);
    approachSpeed=approachSpeed+max(0,-state(4)-allowedSpeed)^2*elapsed;
    if record
        states(k+1,:)=state;
        if touched
            times(k+1)=(k-1+fraction)*p.dt;
        else
            times(k+1)=k*p.dt;
        end
        commands(k+1,:)=u.';
    end
    if touched, break; end
end
[tipX,tipY]=tipCoordinates(state,rocket);
bothLegsOnPad=touched && all(abs(tipY)<=rocket.contactTolerance) && ...
    all(abs(tipX-p.padX)<=rocket.padHalfWidth);
safe=bothLegsOnPad && abs(state(4))<=p.maxTouchdownSpeed && ...
    abs(state(2))<=p.maxHorizontalSpeed && ...
    abs(state(5))<=p.maxTilt && abs(state(6))<=p.maxAngularRate;
landing=2*abs(state(1)-p.padX)+9*abs(state(2))+ ...
    14*abs(state(4))+90*abs(state(5))+80*abs(state(6));
verticalExcess=max(0,abs(state(4))-p.maxTouchdownSpeed);
cost=landing+150*verticalExcess^2+0.025*(p.m0-state(7))+ ...
    0.6*pathError+0.05*sideEffort+3*turnRoughness+ ...
    0.8*upwardTravel+0.4*overshoot+0.7*nearPadSpeed+ ...
    8*angularMotion+0.12*approachSpeed+ ...
    300*double(touched && ~bothLegsOnPad)+ ...
    500*double(touched && ~safe);
flightTime=(k-1+fraction)*p.dt;
if safe
    cost=cost+p.timeWeight*flightTime;
elseif ~touched
    cost=cost+p.timeoutPenalty+ ...
        p.remainingHeightWeight*max(0,min(tipY));
end
run.safe=safe; run.bothLegsOnPad=bothLegsOnPad;
run.touched=touched; run.tipX=tipX; run.tipY=tipY;
run.upwardTravel=upwardTravel;
if safe
    run.outcome='safe landing';
elseif touched
    run.outcome='unsafe touchdown';
else
    run.outcome=sprintf('no touchdown by %.0f s',p.tEnd);
end
if record
    run.state=states(1:k+1,:);
    run.time=times(1:k+1);
    run.commands=commands(1:k+1,:);
end
end

function reportLandingReasons(run,p,rocket)
s=run.state(end,:);
fprintf('\nLanding assessment:\n');
if ~run.touched
    fprintf('  No ground contact by %.2f s; no touchdown to assess.\n',p.tEnd);
    return
end
if run.safe
    fprintf('  Safe: both legs on pad within %.3f m contact tolerance; all speed and attitude limits passed.\n', ...
        rocket.contactTolerance);
    return
end
fprintf('  Unsafe touchdown because:\n');
for j=1:2
    if abs(run.tipX(j)-p.padX)>rocket.padHalfWidth
        fprintf('  - Leg %d outside pad: x %.3f m; pad spans [%.3f, %.3f] m.\n', ...
            j,run.tipX(j),p.padX-rocket.padHalfWidth,p.padX+rocket.padHalfWidth);
    end
    if abs(run.tipY(j))>rocket.contactTolerance
        fprintf('  - Leg %d above ground: height %.3f m; contact tolerance %.3f m.\n', ...
            j,run.tipY(j),rocket.contactTolerance);
    end
end
if abs(s(4))>p.maxTouchdownSpeed
    fprintf('  - Vertical speed %.3f m/s exceeds %.3f m/s by %.3f m/s.\n', ...
        abs(s(4)),p.maxTouchdownSpeed,abs(s(4))-p.maxTouchdownSpeed);
end
if abs(s(2))>p.maxHorizontalSpeed
    fprintf('  - Horizontal speed %.3f m/s exceeds %.3f m/s by %.3f m/s.\n', ...
        abs(s(2)),p.maxHorizontalSpeed,abs(s(2))-p.maxHorizontalSpeed);
end
if abs(s(5))>p.maxTilt
    fprintf('  - Tilt %.3f deg exceeds %.3f deg by %.3f deg.\n', ...
        abs(s(5))*180/pi,p.maxTilt*180/pi,(abs(s(5))-p.maxTilt)*180/pi);
end
if abs(s(6))>p.maxAngularRate
    fprintf('  - Angular rate %.3f deg/s exceeds %.3f deg/s by %.3f deg/s.\n', ...
        abs(s(6))*180/pi,p.maxAngularRate*180/pi, ...
        (abs(s(6))-p.maxAngularRate)*180/pi);
end
fprintf('  Contact is checked at first leg touch; post-contact tipping is not simulated.\n');
end

function [tipX,tipY]=tipCoordinates(state,rocket)
xb=rocket.legTipBody(:,1); yb=rocket.legTipBody(:,2);
tipX=state(1)+xb*cos(state(5))+yb*sin(state(5));
tipY=state(3)-xb*sin(state(5))+yb*cos(state(5));
end

function [Wx,Wh,bh,Wo,bo]=unpack(w,net)
n=net.nHidden; ni=net.nInput; no=net.nOutput; a=0;
Wx=reshape(w(a+1:a+n*ni),n,ni); a=a+n*ni;
Wh=reshape(w(a+1:a+n*n),n,n); a=a+n*n;
bh=w(a+1:a+n).'; a=a+n;
Wo=reshape(w(a+1:a+no*n),no,n); a=a+no*n;
bo=w(a+1:a+no).';
end

function xy=rocketToWorld(points,state)
c=cos(state(5)); q=sin(state(5));
xy=[state(1)+points(:,1)*c+points(:,2)*q, ...
    state(3)-points(:,1)*q+points(:,2)*c];
end

function drawRocket(ax,state,rocket)
half=rocket.width/2;
body=rocketToWorld([-half 0;half 0;half rocket.bodyHeight; ...
    -half rocket.bodyHeight],state);
nose=rocketToWorld([-half rocket.bodyHeight;half rocket.bodyHeight; ...
    0 rocket.height],state);
patch(ax,body(:,1),body(:,2),[0.82 0.86 0.92],'EdgeColor','k');
patch(ax,nose(:,1),nose(:,2),[0.72 0.78 0.87],'EdgeColor','k');
for j=1:2
    root=[sign(rocket.legTipBody(j,1))*half 0];
    leg=rocketToWorld([root;rocket.legTipBody(j,:)],state);
    plot(ax,leg(:,1),leg(:,2),'k-','LineWidth',3);
    plot(ax,leg(2,1),leg(2,2),'ko','MarkerFaceColor',[0.2 0.6 0.2]);
end
motors=rocketToWorld([rocket.mainEnginePosition; ...
    rocket.leftThrusterPosition;rocket.rightThrusterPosition],state);
plot(ax,motors(:,1),motors(:,2),'rs', ...
    'MarkerFaceColor',[0.95 0.65 0.25]);
end

function plotResults(run,rocket,p,bestHistory)
s=run.state; t=run.time; last=s(end,:);
figure('Color','w','Name','Rocket trajectory and final geometry');
ax1=subplot(1,3,1); plot(ax1,t,s(:,3),'b-','LineWidth',1.4);
hold(ax1,'on'); plot(ax1,t(end),last(3),'ro'); grid(ax1,'on');
xlabel(ax1,'Time (s)'); ylabel(ax1,'Base altitude (m)');
title(ax1,'Full descent');
ax2=subplot(1,3,2); hold(ax2,'on'); grid(ax2,'on');
plot(ax2,s(:,1),s(:,3),'b-','LineWidth',1.5);
plot(ax2,p.padX+rocket.padHalfWidth*[-1 1],[0 0],'g-','LineWidth',5);
plot(ax2,last(1),last(3),'ro','MarkerFaceColor','r');
xlabel(ax2,'Horizontal x (m)'); ylabel(ax2,'Base altitude (m)');
title(ax2,'Flight path and pad');
ax3=subplot(1,3,3); hold(ax3,'on'); grid(ax3,'on'); axis(ax3,'equal');
plot(ax3,p.padX+rocket.padHalfWidth*[-1 1],[0 0],'g-','LineWidth',5);
drawRocket(ax3,last,rocket);
xlim(ax3,[min(last(1)-18,p.padX-9) max(last(1)+18,p.padX+9)]);
ylim(ax3,[-10 max(65,last(3)+rocket.height+10)]);
xlabel(ax3,'Horizontal x (m)'); ylabel(ax3,'Height (m)');
title(ax3,['Final pose: ' run.outcome]);
figure('Color','w','Name','Motor commands and training');
subplot(2,1,1); plot(t,run.commands,'LineWidth',1.2); grid on;
legend('Main','Left','Right'); ylabel('Throttle [0,1]');
subplot(2,1,2); plot(0:numel(bestHistory)-1,bestHistory,'o-');
grid on; xlabel('Generation'); ylabel('Best cost so far');
end

function animateDescent(run,rocket,p)
s=run.state; t=run.time;
fig=figure('Color','w','Name','Animated rocket descent');
ax=axes('Parent',fig); hold(ax,'on'); grid(ax,'on'); axis(ax,'equal');
plot(ax,p.padX+rocket.padHalfWidth*[-1 1],[0 0],'g-','LineWidth',5);
trail=plot(ax,nan,nan,'b-','LineWidth',1.3);
xlabel(ax,'Horizontal x (m)'); ylabel(ax,'Altitude (m)');
frames=unique([0:0.2:t(end),t(end)]);
for f=1:numel(frames)
    if ~ishandle(fig), return; end
    target=frames(f); j=find(t<=target,1,'last');
    if j==numel(t)
        pose=s(end,:);
    else
        frac=(target-t(j))/(t(j+1)-t(j));
        pose=s(j,:)+frac*(s(j+1,:)-s(j,:));
    end
    if f>1, delete(shape); end
    before=allchild(ax);
    drawRocket(ax,pose,rocket);
    after=allchild(ax);
    shape=after(~ismember(after,before));
    set(trail,'XData',[s(1:j,1);pose(1)], ...
        'YData',[s(1:j,3);pose(3)]);
    xlim(ax,[min(p.padX,pose(1))-30 max(p.padX,pose(1))+30]);
    ylim(ax,[-10 max(70,pose(3)+rocket.height+15)]);
    title(ax,sprintf('t = %.1f s | x = %.1f m | tilt = %.1f deg', ...
        target,pose(1),pose(5)*180/pi));
    drawnow;
end
title(ax,['Final pose: ' run.outcome]);
end
