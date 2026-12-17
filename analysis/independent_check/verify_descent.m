% From each published gain set, run fminsearch on ITSE (T = 20 s), keeping the gains inside [0.2, 2].
% No toolbox needed; runs in MATLAB and in GNU Octave. If a published set were a minimiser, fminsearch would stay there.
function verify_descent()
  sets = {'KA  (Ekinci 2019)',    [1.0685 1.0018 0.5103];
          'GOA (Hekimoglu 2018)', [1.3825 1.4608 0.5462];
          'SSA (Ekinci 2018)',    [1.3381 1.1204 0.6361]};
  o = optimset('TolX', 1e-6, 'TolFun', 1e-10, 'MaxFunEvals', 2000, 'MaxIter', 2000);
  for k = 1:size(sets, 1)
    g0 = sets{k, 2};
    [g, J] = fminsearch(@cost, g0, o);
    fprintf('%-22s start ITSE = %.6f  ->  ITSE = %.6f at (%.4f, %.4f, %.4f)\n', sets{k, 1}, cost(g0), J, g(1), g(2), g(3));
  end
end
function J = cost(g)
  if any(g < 0.2) || any(g > 2), J = 1e3; return; end
  Kp = g(1); Ki = g(2); Kd = g(3);
  tt = (0:0.002:20)';
  x0 = [0; 10 * Kd / 0.1; 0; 0; 0];      % the step gives an impulse Kd*delta(t) in u: amplifier state jumps by 10*Kd/0.1
  [~, X] = ode45(@(t, x) rhs(x, Kp, Ki, Kd), tt, x0, odeset('RelTol', 1e-8, 'AbsTol', 1e-10));
  e = 1 - X(:, 4);
  J = trapz(tt, tt .* e .^ 2);
end
function dx = rhs(x, Kp, Ki, Kd)
  e = 1 - x(5); dys = (x(4) - x(5)) / 0.01;
  u = Kp * e + Ki * x(1) - Kd * dys;     % for t > 0, d(e)/dt = -d(ys)/dt
  dx = [e; (10 * u - x(2)) / 0.1; (x(2) - x(3)) / 0.4; x(3) - x(4); dys];
end
