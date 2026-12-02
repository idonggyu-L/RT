# Recurrence: does the slow cognitive path remember transitions?

Loss = reward of the unperturbed reference episode (Frozen, no change) minus achieved reward, same window.
Savings = loss on first exposure − loss on re-exposure (positive = the recurrence is handled better).
Transfer = loss on naive first exposure to B − loss on B after A (≈0 specific memory, <0 interference).

## Savings

| protocol | condition | net_0_50 | net_50_200 | net_200_1000 | se_0_50 | se_50_200 | se_200_1000 |
|---|---|---:|---:|---:|---:|---:|---:|
| A-wash-A | Frozen | 0.032 | 0.051 | 0.047 | 0.020 | 0.025 | 0.018 |
| A-wash-A | Fast (AdEx) | 0.006 | -0.016 | 0.004 | 0.007 | 0.006 | 0.014 |
| A-wash-A | Slow (Arbitration) | -0.025 | -0.011 | -0.032 | 0.041 | 0.049 | 0.030 |
| A-wash-A | Slow+Memory | 0.068 | 0.092 | 0.042 | 0.020 | 0.033 | 0.014 |
| A-wash-A | Slow+Memory w/o consolidation | 0.065 | 0.076 | 0.021 | 0.016 | 0.032 | 0.014 |
| A-wash-A | Fast+Slow | 0.014 | -0.013 | 0.010 | 0.008 | 0.009 | 0.012 |
| A-wash-A | Fast+Slow+Memory | 0.017 | -0.004 | 0.009 | 0.008 | 0.006 | 0.014 |
| A-B-A | Frozen | -0.121 | 0.027 | 0.031 | 0.049 | 0.019 | 0.012 |
| A-B-A | Fast (AdEx) | -0.095 | -0.080 | -0.018 | 0.028 | 0.017 | 0.017 |
| A-B-A | Slow (Arbitration) | -0.218 | -0.178 | -0.131 | 0.072 | 0.064 | 0.037 |
| A-B-A | Slow+Memory | -0.036 | 0.049 | 0.008 | 0.044 | 0.022 | 0.022 |
| A-B-A | Slow+Memory w/o consolidation | -0.066 | 0.038 | 0.003 | 0.042 | 0.027 | 0.016 |
| A-B-A | Fast+Slow | -0.083 | -0.061 | -0.007 | 0.030 | 0.016 | 0.017 |
| A-B-A | Fast+Slow+Memory | -0.087 | -0.045 | -0.006 | 0.025 | 0.014 | 0.019 |

### By task

| protocol | task | condition | net_0_50 | net_50_200 | net_200_1000 |
|---|---|---|---:|---:|---:|
| A-wash-A | point_mass_track | Frozen | 0.000 | 0.000 | 0.028 |
| A-wash-A | point_mass_track | Fast (AdEx) | 0.000 | -0.000 | 0.046 |
| A-wash-A | point_mass_track | Slow (Arbitration) | -0.056 | -0.081 | -0.011 |
| A-wash-A | point_mass_track | Slow+Memory | 0.036 | 0.094 | 0.082 |
| A-wash-A | point_mass_track | Slow+Memory w/o consolidation | 0.027 | 0.069 | 0.051 |
| A-wash-A | point_mass_track | Fast+Slow | 0.000 | 0.001 | 0.047 |
| A-wash-A | point_mass_track | Fast+Slow+Memory | 0.001 | 0.004 | 0.049 |
| A-B-A | point_mass_track | Frozen | -0.240 | -0.011 | 0.028 |
| A-B-A | point_mass_track | Fast (AdEx) | -0.112 | -0.009 | 0.048 |
| A-B-A | point_mass_track | Slow (Arbitration) | -0.392 | -0.314 | -0.145 |
| A-B-A | point_mass_track | Slow+Memory | -0.113 | 0.044 | 0.080 |
| A-B-A | point_mass_track | Slow+Memory w/o consolidation | -0.152 | 0.043 | 0.053 |
| A-B-A | point_mass_track | Fast+Slow | -0.113 | -0.009 | 0.050 |
| A-B-A | point_mass_track | Fast+Slow+Memory | -0.094 | -0.001 | 0.053 |
| A-wash-A | reacher_track | Frozen | 0.063 | 0.101 | 0.066 |
| A-wash-A | reacher_track | Fast (AdEx) | 0.012 | -0.032 | -0.039 |
| A-wash-A | reacher_track | Slow (Arbitration) | 0.006 | 0.058 | -0.054 |
| A-wash-A | reacher_track | Slow+Memory | 0.100 | 0.090 | 0.003 |
| A-wash-A | reacher_track | Slow+Memory w/o consolidation | 0.103 | 0.082 | -0.009 |
| A-wash-A | reacher_track | Fast+Slow | 0.028 | -0.027 | -0.027 |
| A-wash-A | reacher_track | Fast+Slow+Memory | 0.032 | -0.011 | -0.031 |
| A-B-A | reacher_track | Frozen | -0.002 | 0.065 | 0.033 |
| A-B-A | reacher_track | Fast (AdEx) | -0.078 | -0.151 | -0.085 |
| A-B-A | reacher_track | Slow (Arbitration) | -0.043 | -0.041 | -0.118 |
| A-B-A | reacher_track | Slow+Memory | 0.041 | 0.054 | -0.064 |
| A-B-A | reacher_track | Slow+Memory w/o consolidation | 0.020 | 0.033 | -0.047 |
| A-B-A | reacher_track | Fast+Slow | -0.054 | -0.114 | -0.065 |
| A-B-A | reacher_track | Fast+Slow+Memory | -0.079 | -0.090 | -0.065 |

### Raw loss (first vs second phase)

| protocol | condition | loss_first_0_50 | loss_first_50_200 | loss_first_200_1000 | loss_second_0_50 | loss_second_50_200 | loss_second_200_1000 |
|---|---|---:|---:|---:|---:|---:|---:|
| A-wash-A | Frozen | 0.204 | 0.361 | 0.388 | 0.173 | 0.311 | 0.341 |
| A-wash-A | Fast (AdEx) | 0.041 | 0.062 | 0.159 | 0.035 | 0.078 | 0.155 |
| A-wash-A | Slow (Arbitration) | 0.181 | 0.232 | 0.200 | 0.206 | 0.244 | 0.233 |
| A-wash-A | Slow+Memory | 0.184 | 0.249 | 0.208 | 0.116 | 0.158 | 0.166 |
| A-wash-A | Slow+Memory w/o consolidation | 0.184 | 0.251 | 0.213 | 0.119 | 0.176 | 0.192 |
| A-wash-A | Fast+Slow | 0.038 | 0.044 | 0.125 | 0.024 | 0.057 | 0.115 |
| A-wash-A | Fast+Slow+Memory | 0.038 | 0.046 | 0.129 | 0.022 | 0.050 | 0.120 |
| A-wash-B | Frozen | 0.204 | 0.361 | 0.388 | 0.173 | 0.311 | 0.341 |
| A-wash-B | Fast (AdEx) | 0.041 | 0.062 | 0.159 | 0.035 | 0.078 | 0.155 |
| A-wash-B | Slow (Arbitration) | 0.181 | 0.232 | 0.200 | 0.234 | 0.290 | 0.268 |
| A-wash-B | Slow+Memory | 0.184 | 0.249 | 0.208 | 0.128 | 0.183 | 0.177 |
| A-wash-B | Slow+Memory w/o consolidation | 0.184 | 0.251 | 0.213 | 0.133 | 0.182 | 0.189 |
| A-wash-B | Fast+Slow | 0.038 | 0.044 | 0.125 | 0.041 | 0.064 | 0.114 |
| A-wash-B | Fast+Slow+Memory | 0.038 | 0.046 | 0.129 | 0.029 | 0.060 | 0.124 |
| A-B-A | Frozen | 0.204 | 0.361 | 0.388 | 0.325 | 0.335 | 0.357 |
| A-B-A | Fast (AdEx) | 0.041 | 0.062 | 0.159 | 0.136 | 0.142 | 0.177 |
| A-B-A | Slow (Arbitration) | 0.181 | 0.232 | 0.200 | 0.398 | 0.410 | 0.332 |
| A-B-A | Slow+Memory | 0.184 | 0.249 | 0.208 | 0.219 | 0.201 | 0.200 |
| A-B-A | Slow+Memory w/o consolidation | 0.184 | 0.251 | 0.213 | 0.250 | 0.213 | 0.210 |
| A-B-A | Fast+Slow | 0.038 | 0.044 | 0.125 | 0.121 | 0.105 | 0.133 |
| A-B-A | Fast+Slow+Memory | 0.038 | 0.046 | 0.129 | 0.125 | 0.092 | 0.135 |

## Specificity (A-wash-B)

| condition | net_0_50 | net_50_200 | net_200_1000 | se_0_50 | se_50_200 | se_200_1000 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0.032 | 0.051 | 0.047 | 0.020 | 0.025 | 0.018 |
| Fast (AdEx) | 0.006 | -0.016 | 0.004 | 0.007 | 0.006 | 0.014 |
| Slow (Arbitration) | -0.053 | -0.057 | -0.067 | 0.045 | 0.052 | 0.041 |
| Slow+Memory | 0.055 | 0.067 | 0.031 | 0.019 | 0.021 | 0.014 |
| Slow+Memory w/o consolidation | 0.050 | 0.070 | 0.024 | 0.017 | 0.020 | 0.014 |
| Fast+Slow | -0.003 | -0.020 | 0.011 | 0.010 | 0.009 | 0.012 |
| Fast+Slow+Memory | 0.009 | -0.013 | 0.005 | 0.007 | 0.007 | 0.014 |

## Probe performance vs Frozen (and washout after-effect)

| protocol | condition | d_second_0_50 | d_second_50_200 | d_second_200_1000 | d_washout_0_200 |
|---|---|---:|---:|---:|---:|
| A-wash-A | Frozen | 0.000 | 0.000 | 0.000 | 0.000 |
| A-wash-A | Fast (AdEx) | 0.138 | 0.233 | 0.186 | 0.010 |
| A-wash-A | Slow (Arbitration) | -0.033 | 0.067 | 0.108 | -0.154 |
| A-wash-A | Slow+Memory | 0.057 | 0.153 | 0.175 | 0.015 |
| A-wash-A | Slow+Memory w/o consolidation | 0.054 | 0.135 | 0.149 | 0.013 |
| A-wash-A | Fast+Slow | 0.149 | 0.253 | 0.226 | -0.018 |
| A-wash-A | Fast+Slow+Memory | 0.151 | 0.261 | 0.221 | -0.001 |
| A-wash-B | Frozen | 0.000 | 0.000 | 0.000 | 0.000 |
| A-wash-B | Fast (AdEx) | 0.138 | 0.233 | 0.186 | 0.010 |
| A-wash-B | Slow (Arbitration) | -0.061 | 0.021 | 0.073 | -0.154 |
| A-wash-B | Slow+Memory | 0.044 | 0.128 | 0.164 | 0.015 |
| A-wash-B | Slow+Memory w/o consolidation | 0.039 | 0.129 | 0.152 | 0.013 |
| A-wash-B | Fast+Slow | 0.132 | 0.247 | 0.227 | -0.018 |
| A-wash-B | Fast+Slow+Memory | 0.143 | 0.251 | 0.217 | -0.001 |
| A-B-A | Frozen | 0.000 | 0.000 | 0.000 | nan |
| A-B-A | Fast (AdEx) | 0.189 | 0.192 | 0.180 | nan |
| A-B-A | Slow (Arbitration) | -0.073 | -0.076 | 0.026 | nan |
| A-B-A | Slow+Memory | 0.106 | 0.134 | 0.157 | nan |
| A-B-A | Slow+Memory w/o consolidation | 0.075 | 0.121 | 0.147 | nan |
| A-B-A | Fast+Slow | 0.204 | 0.229 | 0.225 | nan |
| A-B-A | Fast+Slow+Memory | 0.200 | 0.243 | 0.222 | nan |

## Context memory diagnostics

recall_rate: the slot that ended the first A is active 150 steps into the re-exposure. recall_latency: median steps to reactivate it. b_separated: B was not absorbed into A's slot.

| task | protocol | condition | slots | a_learned | recall_rate | recall_latency | b_separated |
|---|---|---|---:|---:|---:|---:|---:|
| point_mass_track | A-wash-A | Slow+Memory | 2.000 | 1.000 | 1.000 | 3.000 | nan |
| point_mass_track | A-wash-A | Slow+Memory w/o consolidation | 2.000 | 1.000 | 1.000 | 3.000 | nan |
| point_mass_track | A-wash-A | Fast+Slow+Memory | 2.000 | 1.000 | 1.000 | 2.000 | nan |
| point_mass_track | A-wash-B | Slow+Memory | 2.750 | 1.000 | 0.250 | 7.000 | 0.500 |
| point_mass_track | A-wash-B | Slow+Memory w/o consolidation | 2.688 | 1.000 | 0.312 | 7.000 | 0.500 |
| point_mass_track | A-wash-B | Fast+Slow+Memory | 2.562 | 1.000 | 0.438 | 3.000 | 0.500 |
| point_mass_track | A-B-A | Slow+Memory | 2.750 | 1.000 | 1.000 | 1.500 | 0.500 |
| point_mass_track | A-B-A | Slow+Memory w/o consolidation | 2.750 | 1.000 | 1.000 | 3.000 | 0.562 |
| point_mass_track | A-B-A | Fast+Slow+Memory | 2.812 | 1.000 | 1.000 | 1.500 | 0.500 |
| reacher_track | A-wash-A | Slow+Memory | 3.438 | 1.000 | 0.438 | 2.000 | nan |
| reacher_track | A-wash-A | Slow+Memory w/o consolidation | 3.438 | 1.000 | 0.375 | 3.000 | nan |
| reacher_track | A-wash-A | Fast+Slow+Memory | 3.438 | 1.000 | 0.375 | 3.000 | nan |
| reacher_track | A-wash-B | Slow+Memory | 3.500 | 1.000 | 0.250 | 1.000 | 0.750 |
| reacher_track | A-wash-B | Slow+Memory w/o consolidation | 3.562 | 1.000 | 0.250 | 0.500 | 0.750 |
| reacher_track | A-wash-B | Fast+Slow+Memory | 3.625 | 1.000 | 0.250 | 3.000 | 0.750 |
| reacher_track | A-B-A | Slow+Memory | 4.688 | 1.000 | 0.125 | 1.000 | 0.750 |
| reacher_track | A-B-A | Slow+Memory w/o consolidation | 4.688 | 1.000 | 0.188 | 0.000 | 0.750 |
| reacher_track | A-B-A | Fast+Slow+Memory | 4.812 | 1.000 | 0.125 | 23.000 | 0.812 |

Figures: `figures/savings.png`, `figures/aba_*.png`.

