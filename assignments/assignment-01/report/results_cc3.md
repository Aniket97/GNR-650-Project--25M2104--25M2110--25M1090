# CC3 -- data-scaling sweep (reg96 architecture fixed)

| run | fraction | sampling | n_train | epochs | best val | final train | train time (s) |
|---|---|---|---|---|---|---|---|
| cc3_f10_non | 0.1 | nonuniform | 4,500 | 30 | 0.1596 | 0.2978 | 1477 |
| cc3_f10_uni | 0.1 | uniform | 4,500 | 30 | 0.1574 | 0.3013 | 1483 |
| cc3_f25_non | 0.25 | nonuniform | 11,250 | 30 | 0.2434 | 0.3588 | 3077 |
| cc3_f25_uni | 0.25 | uniform | 11,200 | 30 | 0.2420 | 0.3514 | 3083 |
| cc3_f50_non | 0.5 | nonuniform | 22,500 | 30 | 0.3314 | 0.4223 | 5805 |
| cc3_f50_uni | 0.5 | uniform | 22,500 | 30 | 0.3320 | 0.4177 | 5797 |
| reg96 (100%) | 1.0 | uniform | - | 48 | 0.4624 | 0.6667 | 17728 |
