# 普查：fulltext_screening记录（由 fulltext_screening.py 生成；人工判定见 fulltext_screening_manual.json）

| 结论 | 年 | 题名 | DOI | 理由 / 人工判定 |
|---|---|---|---|---|
| 排除 | 2021 | Experimental Evaluation of Optimal Tuning for PID Parameters in an AVR System | 10.24200/sci.2021.56239.4617 | F2 对象不是标准 AVR；F3 无三增益 PID 结果  |
| 排除 | 2022 | Optimal PID Controllers for AVR Systems Using Hybrid Simulated Annealing and Gorilla Troops Optimization | 10.3390/fractalfract6110682 | F2 对象不是标准 AVR F2=False: 对象参数的标称值全文未印出；仿真情形是双输入模型上 0.95→1.05 pu 的参考阶跃，不是基准的单位阶跃 |
| 排除 | 2022 | Real-Time Optimization for an AVR System Using Enhanced Harris Hawk and IIoT | 10.24846/v31i2y202208 | F2 对象不是标准 AVR F2=False: 仿真模型在 PID 之后串有限幅和速率限制的执行器环节，且对象参数未印出 |
| 排除 | 2023 | A novel control scheme for automatic voltage regulator using novel modified artificial rabbits optimizer | 10.1016/j.prime.2023.100325 | F3 无三增益 PID 结果  |
| 排除 | 2023 | A self-competitive mutation strategy for Differential Evolution algorithms with applications to Proportional–Integral–Derivative controllers and Automatic Voltage Regulator systems | 10.1016/j.dajour.2023.100205 | F3 无三增益 PID 结果 F3=False: 控制器为带低通滤波的 PID，五个设计变量（Kp、Ki、Kd、N、T），不是三增益 PID |
| 排除 | 2023 | Chaotic-Moth-Flame-Algorithm Based Scheme to Design PID Controller for Benchmark AVR | 10.1007/978-3-031-42685-8_17 | F4 未印峰值和调节时间  |
| 排除 | 2023 | Tuning PID Controller Parameters of Automatic Voltage Regulator (AVR) Using Particle Swarm Optimization : A Comparative Study | 10.1109/isgtmiddleeast56437.2023.10078497 | F2 对象不是标准 AVR；F3 无三增益 PID 结果  |
| 排除 | 2024 | An Improved Red Kite Optimization Algorithm for Designing Automatic Voltage Regulator Systems | 10.1109/gec61857.2024.10881844 | F3 无三增益 PID 结果  |
| 排除 | 2024 | PID Tuning Of Automatic Voltage Regulator Using MFO And WOA Techniques | 10.53555/kuey.v30i1.6559 | F4 未印峰值和调节时间  |
| 排除 | 2024 | Refined sinh cosh optimizer tuned controller design for enhanced stability of automatic voltage regulation | 10.1007/s00202-024-02344-5 | F3 无三增益 PID 结果  |
| 排除 | 2025 | Cubature Kalman Optimizer with Fixed Neighborhood Radius for AVR System | 10.1109/icspc68261.2025.11326192 | F3 无三增益 PID 结果  |
| 排除 | 2026 | Comparative Performance Evaluation of PID Controllers Structures for AVR Systems in Time and Frequency Domains Using PIDTune | 10.33019/electron.v7i2.587 | F3 无三增益 PID 结果  |
| 排除 | 2026 | Design and Performance Analysis of an Automatic Voltage Regulator Using Atom Search Optimized PID Controller | 10.1109/resem70152.2026.11721946 | F3 无三增益 PID 结果  |
| 排除 | 2026 | Design of an Optimal Controller for an Automatic Voltage Regulator | 10.1109/naps73692.2026.11800322 | F2 对象不是标准 AVR；F3 无三增益 PID 结果  |
| 排除 | 2026 | Deterministic and Stability-Guaranteed Optimal PID Tuning for AVR Systems: A Move Beyond Meta-Heuristics | 10.1109/access.2026.3738982 | F3 无三增益 PID 结果 F3=False: 增益由解析设计得到（在稳定域内按超调和调节时间指标确定），文中没有运行优化方法 |
| 排除 | 2026 | Optimal PID Designing Towards Improved Load Regulation By Automatic Voltage Regulator | 10.1109/iccece69715.2026.11493123 | F2 对象不是标准 AVR；F4 未印峰值和调节时间  |
| 未取得全文 | 2021 | Performance evaluation of a novel improved slime mould algorithm for direct current motor and automatic voltage regulator systems | 10.1177/01423312211037967 |   |
| 未取得全文 | 2023 | PID controller tuning in an AVR system: A comparative study | 10.1063/5.0144167 |   |
| 纳入 | 2021 | Chaotic-based particle swarm optimization algorithm for optimal PID tuning in automatic voltage regulator systems | 10.20998/2074-272x.2021.1.08 |   |
| 纳入 | 2021 | Design of Optimal Controllers for Automatic Voltage Regulation Using Archimedes Optimizer | 10.32604/iasc.2022.019887 |   |
| 纳入 | 2021 | Investigations on Performance Indices Based Controller Design for AVR System Using HHO Algorithm | 10.1007/978-981-15-7533-4_16 |   |
| 纳入 | 2022 | Comparative Study of Optimization Techniques Based PID Tuning for Automatic Voltage Regulator System | 10.3390/engproc2022014021 |   |
| 纳入 | 2022 | Cooperation search algorithm for tuning automatic voltage regulator system | 10.11591/ijpeds.v13.i3.pp1761-1769 |  F2=True: 框图中放大器、励磁机、发电机、传感器时间常数均为标准值，传感器增益只印符号 Ks；按 Ks=1 处理 |
| 纳入 | 2022 | Improved Lévy flight distribution algorithm with FDB-based guiding mechanism for AVR system optimal design | 10.1016/j.cie.2022.108032 |   |
| 纳入 | 2023 | Controlling an automatic voltage regulator using a novel Harris hawks and simulated annealing optimization technique | 10.1002/adc2.121 |   |
| 纳入 | 2023 | Determination of AVR System PID Controller Parameters Using Improved Variants of Reptile Search Algorithm and a Novel Objective Function | 10.32604/ee.2023.029024 |   |
| 纳入 | 2023 | Performance analysis of voltage profile improvement in AVR system using zebra optimization algorithms based on PID controller | 10.1016/j.prime.2023.100380 |   |
| 纳入 | 2023 | Robustness and Stability Analysis of Automatic Voltage Regulator Using Disk-Based Stability Analysis | 10.1109/oajpe.2023.3344750 |  F2=True: 未逐项列参数，但印出的无控制器闭环传递函数 (0.1s+10)/(0.0004s^4+0.0454s^3+0.555s^2+1.51s+11) 即标准 AVR |
| 纳入 | 2024 | A novel hyper-heuristic algorithm: an application to automatic voltage regulator | 10.1007/s00521-024-10313-z |   |
| 纳入 | 2024 | AVR System Improvement: Fast and Optimal Tuning PID Control Using Safe Experimentation Dynamics Algorithm | 10.1109/icsse61472.2024.10608891 |   |
| 纳入 | 2024 | Artificial rabbits optimization algorithm based tuning of PID controller parameters for improving voltage profile in AVR system using IoT | 10.1016/j.prime.2024.100523 |   |
| 纳入 | 2024 | Beyond Traditional Tuning: Unveiling Metaheuristic Operator Trends in PID Control Tuning for Automatic Voltage Regulation | 10.1109/cec60901.2024.10611968 |   |
| 纳入 | 2024 | Development of AVR controller performance using exponential distribution and transit search optimization techniques | 10.3389/fenrg.2024.1356978 |   |
| 纳入 | 2024 | Enhancement of AVR system performance by using hybrid harmony search and dwarf mongoose optimization algorithms | 10.1038/s41598-024-77120-3 |   |
| 纳入 | 2024 | Fast PID Tuning of AVR System Using Memory-Based Smoothed Functional Algorithm | 10.1109/isiea61920.2024.10607268 |   |
| 纳入 | 2024 | On the assessment of meta-heuristic algorithms for automatic voltage regulator system controller design: a standardization process | 10.1007/s00202-024-02314-x |   |
| 纳入 | 2024 | Optimal control of automatic voltage regulator system using hybrid PSO-GWO algorithm-based PID controller | 10.11591/eei.v13i5.8186 |   |
| 纳入 | 2024 | Using Non-Monopolize Search for Fast and Optimal PID Tuning of AVR System | 10.1109/icsse61472.2024.10608935 |   |
| 纳入 | 2025 | Intelligent control method for automatic voltage regulator: An improved coati optimization algorithm-based strategy | 10.1016/j.measurement.2025.117263 |   |
| 纳入 | 2025 | Voltage profile enhancement of an AVR system using ant lion optimization algorithm | 10.1088/2631-8695/adad32 |  F2=True: 表 1 把放大器印成 K=0.4、T=1.0，与同表的取值范围和文中式 (1) 的标准传递函数矛盾；按式 (1) 即标准对象处理 |
| 纳入 | 2026 | A Novel Superb Fairy-Wren Optimization Algorithm Based PID Controller for an Automatic Voltage Regulator System | 10.3390/app16020856 |   |
| 纳入 | 2026 | Dynamic Particle Swarm Optimization for PID Controller Design of AVR Systems | 10.51483/ijaiml.6.9s.2026.2031-2037 |   |
| 纳入 | 2026 | Starfish Optimization Algorithm-Tuned PID Controller for Automatic Voltage Regulation: A Multi-Criteria Time- and Frequency-Domain Study | 10.17694/bajece.2002051 |   |
