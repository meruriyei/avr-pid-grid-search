# Full-text decisions made by hand

English version of `fulltext_screening_manual.json`. F2: the plant is the standard one. F3: a three-gain PID result
obtained by an optimisation run in the paper is printed.

| OpenAlex ID | Rule | Met | Reason |
|---|---|---|---|
| W4309289603 | F2 | no | Nominal plant constants are not printed; the simulated case is a reference step from 0.95 to 1.05 pu on a two-input model, not the unit step of the benchmark |
| W4286202979 | F2 | yes | The block diagram gives the standard time constants; the sensor gain is printed only as the symbol Ks and is taken as 1 |
| W4283731458 | F2 | no | The simulated model has an actuator with amplitude and rate limits after the PID, and the plant constants are not printed |
| W4389960993 | F2 | yes | Constants are not listed, but the printed closed-loop transfer function without controller is that of the standard AVR |
| W4406717599 | F2 | yes | Table 1 prints the amplifier as K=0.4, T=1.0, which contradicts the ranges in the same table and the transfer function in Eq. (1); Eq. (1), the standard plant, is used |
| W7214903749 | F3 | no | The gains come from an analytical design (overshoot and settling-time targets within the stability region); no optimisation method is run |
| W4353048390 | F3 | no | The controller is a PID with a low-pass filter and five design variables (Kp, Ki, Kd, N, T) |
