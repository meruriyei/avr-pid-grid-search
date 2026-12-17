% The same check with transfer functions (MATLAB Control System Toolbox, or Octave with "pkg load control").
s = tf('s');
G = 10/(0.1*s+1) * 1/(0.4*s+1) * 1/(s+1);  H = 1/(0.01*s+1);
sets = {'KA  (Ekinci 2019)', [1.0685 1.0018 0.5103]; 'GOA (Hekimoglu 2018)', [1.3825 1.4608 0.5462];
        'SSA (Ekinci 2018)', [1.3381 1.1204 0.6361]; 'grid-search minimiser', [1.4381 1.2204 0.7361]};
t = (0:0.001:20)';
for k = 1:size(sets,1)
  g = sets{k,2};  C = g(1) + g(2)/s + g(3)*s;
  Tcl = minreal(feedback(C*G, H));
  y = step(Tcl, t);
  fprintf('%-24s ITSE = %.6f   peak = %.4f\n', sets{k,1}, trapz(t, t.*(1-y).^2), max(y));
end
