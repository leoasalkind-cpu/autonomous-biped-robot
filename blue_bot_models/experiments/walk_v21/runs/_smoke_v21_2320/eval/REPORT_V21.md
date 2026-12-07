# V21 human-like gait (SIMULATION ONLY)

Run `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v21/runs/smoke_v21`; parent `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k.zip`; final level 0.05; best {'steps': 40005, 'stem': '/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v21/runs/smoke_v21/checkpoints/v21_40k', 'level': 0.0, 'recent': {'n': 47, 'completed': 0.9574468085106383, 'apex_med_mm': 25.14524101458434, 'apex_target_mm': 25.0, 'step_len_med_mm': 24.534250782960836, 'pitch_max_med_deg': 10.114310716656918, 'stops': {'tilt': 2}}, 'at': '23:17:48'}

| policy @ level | completed | toe apex med (mm above rest) | step length med (mm) | max |pitch| med (deg) | travel med (m) | stops |
|---|---|---|---|---|---|---|
| parent V13 CL clr 3500k @L0.00 | 2/2 | 26.3 | 25.7 | 6.0 | 1.12 | {} |
| parent V13 CL clr 3500k @L0.05 | 2/2 | 26.5 | 25.4 | 11.4 | 1.10 | {} |
| parent V13 CL clr 3500k @L1.00 | 0/2 | 36.9 | 23.8 | 35.9 | 0.06 | {'tilt': 2} |
| V21 best 40k (L 0.00) @L0.00 | 2/2 | 25.7 | 25.3 | 5.7 | 1.11 | {} |
| V21 best 40k (L 0.00) @L0.05 | 2/2 | 26.4 | 25.2 | 15.7 | 1.10 | {} |
| V21 best 40k (L 0.00) @L1.00 | 0/2 | 31.7 | 28.5 | 35.1 | 0.07 | {'tilt': 2} |
| V21 final 223k (L 0.05) @L0.00 | 2/2 | 26.7 | 25.0 | 5.6 | 1.10 | {} |
| V21 final 223k (L 0.05) @L0.05 | 2/2 | 27.6 | 25.4 | 15.8 | 1.11 | {} |
| V21 final 223k (L 0.05) @L1.00 | 0/2 | 36.6 | 23.3 | 35.3 | 0.04 | {'tilt': 2} |

Videos:
- `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v21/runs/smoke_v21/eval/side_L0.05_seed21900000.mp4`
- `/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/walk_v21/runs/smoke_v21/eval/side_L1.00_seed21900000.mp4`
