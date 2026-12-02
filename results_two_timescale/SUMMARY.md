# Two-timescale transition adaptation (ablation study)

Δ = tracking reward minus Frozen, paired on task/family/seed. Seeds [14100, 14101, 14102, 14103], families wind/friction/mass/gain.

## 1. Gain by time since the change (8000-step exposure)

### All tasks and families

| condition | 0-50 | 50-300 | 300-1000 | 1000-3000 | 3000-8000 |
|---|---:|---:|---:|---:|---:|
| Fast (AdEx) | 0.163 | 0.302 | 0.218 | 0.215 | 0.200 |
| Fast w/o SFA | 0.184 | 0.351 | 0.280 | 0.295 | 0.283 |
| Slow (Arbitration) | 0.023 | 0.161 | 0.185 | 0.190 | 0.105 |
| Slow w/o consolidation | 0.023 | 0.159 | 0.176 | 0.176 | 0.089 |
| Fast+Slow | 0.166 | 0.322 | 0.253 | 0.263 | 0.246 |

### point_mass_track

| condition | 0-50 | 50-300 | 300-1000 | 1000-3000 | 3000-8000 |
|---|---:|---:|---:|---:|---:|
| Fast (AdEx) | 0.060 | 0.237 | 0.157 | 0.198 | 0.194 |
| Fast w/o SFA | 0.062 | 0.244 | 0.156 | 0.203 | 0.198 |
| Slow (Arbitration) | 0.016 | 0.106 | 0.076 | 0.108 | 0.029 |
| Slow w/o consolidation | 0.015 | 0.102 | 0.067 | 0.081 | 0.007 |
| Fast+Slow | 0.061 | 0.240 | 0.160 | 0.208 | 0.203 |

### reacher_track

| condition | 0-50 | 50-300 | 300-1000 | 1000-3000 | 3000-8000 |
|---|---:|---:|---:|---:|---:|
| Fast (AdEx) | 0.266 | 0.367 | 0.280 | 0.232 | 0.206 |
| Fast w/o SFA | 0.305 | 0.458 | 0.403 | 0.387 | 0.368 |
| Slow (Arbitration) | 0.031 | 0.216 | 0.293 | 0.272 | 0.180 |
| Slow w/o consolidation | 0.031 | 0.215 | 0.285 | 0.270 | 0.171 |
| Fast+Slow | 0.271 | 0.405 | 0.347 | 0.317 | 0.290 |

### By family (both tasks)

| family | condition | 0-50 | 50-300 | 300-1000 | 1000-3000 | 3000-8000 |
|---|---|---:|---:|---:|---:|---:|
| wind | Fast (AdEx) | 0.196 | 0.475 | 0.346 | 0.336 | 0.294 |
| wind | Fast w/o SFA | 0.199 | 0.497 | 0.368 | 0.367 | 0.325 |
| wind | Slow (Arbitration) | 0.043 | 0.233 | 0.248 | 0.278 | 0.249 |
| wind | Slow w/o consolidation | 0.042 | 0.223 | 0.214 | 0.211 | 0.140 |
| wind | Fast+Slow | 0.196 | 0.486 | 0.364 | 0.358 | 0.302 |
| friction | Fast (AdEx) | 0.144 | 0.216 | 0.165 | 0.158 | 0.151 |
| friction | Fast w/o SFA | 0.181 | 0.292 | 0.253 | 0.272 | 0.270 |
| friction | Slow (Arbitration) | 0.018 | 0.117 | 0.152 | 0.113 | -0.038 |
| friction | Slow w/o consolidation | 0.017 | 0.119 | 0.156 | 0.110 | -0.010 |
| friction | Fast+Slow | 0.148 | 0.241 | 0.208 | 0.220 | 0.216 |
| mass | Fast (AdEx) | 0.189 | 0.287 | 0.197 | 0.205 | 0.201 |
| mass | Fast w/o SFA | 0.195 | 0.310 | 0.237 | 0.265 | 0.263 |
| mass | Slow (Arbitration) | 0.020 | 0.162 | 0.175 | 0.200 | 0.214 |
| mass | Slow w/o consolidation | 0.020 | 0.162 | 0.170 | 0.196 | 0.202 |
| mass | Fast+Slow | 0.192 | 0.300 | 0.225 | 0.251 | 0.245 |
| gain | Fast (AdEx) | 0.125 | 0.230 | 0.165 | 0.161 | 0.154 |
| gain | Fast w/o SFA | 0.159 | 0.306 | 0.259 | 0.276 | 0.273 |
| gain | Slow (Arbitration) | 0.013 | 0.133 | 0.162 | 0.170 | -0.006 |
| gain | Slow w/o consolidation | 0.013 | 0.131 | 0.164 | 0.185 | 0.023 |
| gain | Fast+Slow | 0.128 | 0.262 | 0.216 | 0.221 | 0.222 |

## 2. Duration sweep (mean Δ during the perturbation)

| task | condition | 30 | 100 | 300 | 1000 | 3000 | 8000 |
|---|---|---:|---:|---:|---:|---:|---:|
| point_mass_track | Fast (AdEx) | 0.024 | 0.133 | 0.207 | 0.172 | 0.189 | 0.192 |
| point_mass_track | Fast w/o SFA | 0.025 | 0.136 | 0.214 | 0.174 | 0.193 | 0.196 |
| point_mass_track | Fast+Slow | 0.024 | 0.134 | 0.210 | 0.175 | 0.197 | 0.201 |
| point_mass_track | Slow (Arbitration) | 0.005 | 0.047 | 0.091 | 0.081 | 0.099 | 0.056 |
| point_mass_track | Slow w/o consolidation | 0.005 | 0.046 | 0.088 | 0.073 | 0.079 | 0.034 |
| reacher_track | Fast (AdEx) | 0.159 | 0.314 | 0.350 | 0.301 | 0.255 | 0.225 |
| reacher_track | Fast w/o SFA | 0.175 | 0.374 | 0.433 | 0.412 | 0.395 | 0.378 |
| reacher_track | Fast+Slow | 0.161 | 0.329 | 0.382 | 0.357 | 0.331 | 0.305 |
| reacher_track | Slow (Arbitration) | 0.017 | 0.060 | 0.185 | 0.261 | 0.268 | 0.213 |
| reacher_track | Slow w/o consolidation | 0.017 | 0.059 | 0.184 | 0.255 | 0.265 | 0.206 |

## 3. Re-exposure: savings and after-effects

| condition | d_first_exposure | d_late_exposure | d_aftereffect | d_second_exposure | savings | savings_se | spikes_first | spikes_late | spikes_second |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 0.000 | 0.000 | 0.000 | 0.000 | 0.024 | 0.017 | 0.000 | 0.000 | 0.000 |
| Fast (AdEx) | 0.265 | 0.203 | 0.003 | 0.209 | -0.032 | 0.011 | 0.465 | 0.716 | 0.464 |
| Fast w/o SFA | 0.305 | 0.278 | 0.021 | 0.272 | -0.009 | 0.006 | 0.646 | 1.167 | 0.641 |
| Slow (Arbitration) | 0.103 | 0.116 | -0.134 | -0.011 | -0.089 | 0.044 | 0.000 | 0.000 | 0.000 |
| Slow w/o consolidation | 0.101 | 0.120 | -0.119 | 0.009 | -0.068 | 0.033 | 0.000 | 0.000 | 0.000 |
| Fast+Slow | 0.280 | 0.252 | -0.009 | 0.227 | -0.029 | 0.013 | 0.376 | 0.556 | 0.352 |

Figures: `figures/timescale_bands.png`, `figures/duration_sweep.png`, `figures/reexposure.png`, `figures/traces_*.png`.

