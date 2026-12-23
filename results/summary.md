# ImiTac Group Experiment Summary

> **Note:** Compare `dec_time_mean_fr` / `dec_time_median_fr` **only within a model family** (`act_T` vs. `act_N`, `dp_T` vs. `dp_N`), because ACT (`chunk_size=100`, `n_obs_steps=1`) and Diffusion Policy (`horizon=64`, `n_action_steps=32`, `n_obs_steps=2`) differ in horizon and history.

| Run | Owner | Family | Tactile | Fold | H | DivOnset | **Acc@DivOnset** | Acc@Branch | Dec. t (fr, mean / med) | Swap@Div | Swap@Br | Zero@Br | Mean@Br | L1 lift→br | L1 post |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `act_N_foldA` | Andreas | `act` | False | `foldA` | 100 | +16 | **0.568** | 0.486 | 2.8 / 12.0 | n/a | n/a | n/a | n/a | 0.0223 | 0.0357 |
| `act_N_foldB` | Andreas | `act` | False | `foldB` | 100 | +29 | **0.488** | 0.512 | -19.9 / -25.0 | n/a | n/a | n/a | n/a | 0.0225 | 0.0255 |
| `act_T_foldA` | Joesaku | `act` | True | `foldA` | 100 | +16 | **0.811** | 0.811 | -19.5 / -24.5 | 0.054 | 0.027 | 0.054 | 0.027 | 0.0293 | 0.0421 |
| `act_T_foldB` | Joesaku | `act` | True | `foldB` | 100 | +29 | **0.512** | 0.512 | -22.0 / -25.0 | 0.024 | 0.049 | 0.024 | 0.049 | 0.0258 | 0.0271 |
