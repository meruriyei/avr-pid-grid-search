% Independent check of the ITSE values, written the way a MATLAB user would write it.
% Runs in MATLAB and in GNU Octave with no toolbox: the block diagram is integrated by ode45.
% Loop: PID (Kp + Ki/s + Kd s) -> amplifier 10/(0.1s+1) -> exciter 1/(0.4s+1) -> generator 1/(s+1),
% sensor 1/(0.01s+1) in the feedback path, unit step at t = 0, ITSE = int_0^T t (1 - Vt)^2 dt, T = 20 s.
% The ideal derivative of the error is handled exactly: the step gives an impulse Kd*delta(t) in u, which
% moves the amplifier state by 10*Kd/0.1 at t = 0+; afterwards d(e)/dt = -d(ys)/dt.
function verify_itse_ode45()
  sets = {'KA  (Ekinci 2019)',      [1.0685 1.0018 0.5103];
          'GOA (Hekimoglu 2018)',   [1.3825 1.4608 0.5462];
          'SSA (Ekinci 2018)',      [1.3381 1.1204 0.6361];
          'grid-search minimiser',  [1.4381 1.2204 0.7361]};
  T = 20; tt = (0:0.001:T)';
  opts = odeset('RelTol', 1e-10, 'AbsTol', 1e-12);
  fprintf('%-24s %8s %8s %8s   %-12s %-12s\n', 'set', 'Kp', 'Ki', 'Kd', 'ITSE(tight)', 'ITSE(default ode45)');
  for k = 1:size(sets, 1)
    g = sets{k, 2};
    J1 = itse(g, tt, opts);
    J2 = itse(g, tt, odeset());           % default tolerances, as in an untouched Simulink/ode45 run
    fprintf('%-24s %8.4f %8.4f %8.4f   %.6f     %.6f\n', sets{k, 1}, g(1), g(2), g(3), J1, J2);
  end
end
function J = itse(g, tt, opts)
  Kp = g(1); Ki = g(2); Kd = g(3);
  x0 = [0; 10 * Kd / 0.1; 0; 0; 0];        % [integral of e; amplifier; exciter; generator (Vt); sensor]
  f = @(t, x) rhs(x, Kp, Ki, Kd);
  [~, X] = ode45(f, tt, x0, opts);
  e = 1 - X(:, 4);
  J = trapz(tt, tt .* e .^ 2);
end
function dx = rhs(x, Kp, Ki, Kd)
  xi = x(1); va = x(2); ve = x(3); vt = x(4); ys = x(5);
  e = 1 - ys; dys = (vt - ys) / 0.01;
  u = Kp * e + Ki * xi - Kd * dys;         % for t > 0, d(e)/dt = -d(ys)/dt
  dx = [e; (10 * u - va) / 0.1; (va - ve) / 0.4; ve - vt; dys];
end
