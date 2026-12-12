# RNN Rocket Landing in 2D

A base-MATLAB project investigating whether a recurrent neural network (RNN) can control a simulated descending rocket to land near a pad, upright and at low speed, while conserving propellant. A genetic algorithm trains one controller with three motor-throttle outputs. A separate script evaluates the saved controller on newly drawn starting conditions without retraining.

> This is a simplified class-project simulation, not flight-qualified rocket control or a Falcon 9 model.

## Files

- `rocket_rnn_1d_v10.m` — generates training scenarios, evolves the RNN, reports training outcomes, and saves `rocket_controller_v10.mat`. Despite the historical `1d` filename, this version simulates 2D position and pitch.
- `rocket_rnn_generalization_test_v2.m` — loads the saved controller and tests new scenarios without changing its weights. If publishing the animated tester instead, use `rocket_heldout_visualizer_v3.m` and update the instructions below to match.
- `rocket_controller_v10.mat` — produced by training; contains the selected weights, architecture, simulator parameters, geometry, and training scenarios. It is not required in the repository if users will run training first.

## Requirements and use

MATLAB R2016b or newer; no specialized toolboxes are intended. Put the scripts in the same folder and run:

1. `rocket_rnn_1d_v10.m` to train and export `rocket_controller_v10.mat`.
2. `rocket_rnn_generalization_test_v2.m` to evaluate newly drawn flights using that file.

**Check the test script's controller filename before running.** Some visualizer versions load `rocket_controller_v10_GOAT.mat` instead; set their `controllerFile` or `load` call to `rocket_controller_v10.mat`, or supply the specifically named trained file. Running the test without the corresponding exported controller will fail.

## Simulator and controller

Each flight tracks horizontal position and speed, base altitude and vertical speed, pitch and pitch rate, and mass: `[x, vx, y, vy, theta, omega, m]`. The simulated rocket has a central main engine and two side motors. As an explicit modeling assumption, all three thrust along the body axis; unequal side thrust produces pitch torque, and thrust while tilted changes horizontal motion. The motors share a finite propellant supply. Drag, gravity, and fuel consumption are included; simulation stops at first leg contact or the time limit. Post-contact tipping is not simulated.

The RNN takes eight scaled, state-derived observations: pad-relative horizontal position, horizontal speed, height, vertical speed, pitch, pitch rate, remaining propellant fraction, and an estimated braking-throttle requirement. Eight recurrent hidden units retain state between control updates; three outputs command main, left, and right throttles between 0 and 1. The network has 163 evolved weights and biases, and the trainer updates its commands every 0.1 s with the default 0.01 s physics step.

## Training and evaluation

The V10 training configuration shown in this project uses 10 fixed random scenarios shared by every candidate: initial `x` between -100 and 100 m, initial base altitude between 1000 and 1200 m, and a pad centered at `x = 0` m. Other default initial conditions are `vx = 0`, `vy = -60 m/s`, upright pitch, zero pitch rate, and full initial mass. The GA minimizes mean scenario cost using tournament selection, two elites, uniform crossover, and Gaussian mutation. The cited configuration uses 50 controllers and evaluates generations 0 through 150 (151 populations). Edit the user-settings section of the trainer to change these values.

The cost favors a close, low-speed, upright touchdown while accounting for fuel, climbing, horizontal excursion, steering changes, angular motion, and excessive approach speed. Unsafe contact and timeout add penalties; only a safe landing receives an additional cost proportional to landing time. These are *training preferences*, not guarantees of a smooth trajectory.

For the supplied landing rule, both leg tips must lie over the pad and within 0.05 m of ground height at first contact, with vertical speed at most 1 m/s, horizontal speed at most 0.5 m/s, absolute tilt at most 5 degrees, and absolute pitch rate at most 5 degrees/s. The V10 configuration has a 60 s maximum flight time. The two-leg contact condition may effectively restrict touchdown tilt more than the separate 5-degree threshold.

Use a different random seed or independently generated starts for the test script. Report safe touchdowns, unsafe touchdowns, timeouts, touchdown time and fuel, and inspect individual paths: **a safe touchdown does not by itself establish a safe approach**. Do not claim a held-out success rate until the tester has been run. If test results are used to tune settings, reserve another untouched set for final evaluation.

## Limitations

Motor directions and magnitudes, simplified aerodynamics/inertia, ideal state observations, and first-contact landing checks are simulator assumptions. The model omits wind, sensor noise, actuator delays, detailed contact dynamics, and post-touchdown stability. Validate the training and test scripts against the same saved simulator settings before comparing outcomes.

## Attribution

Course project by Steven Jiang. Document the supplied environment, geometry, and autonomous-vehicle GA starter code in the final submission according to course requirements; add any additional references and the required AI-use disclosure. No physical rocket-flight dataset is used.
