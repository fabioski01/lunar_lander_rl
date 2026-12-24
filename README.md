# Deep Q-learning for Lunar Lander, and how it copes with wind

An agent learns to land a spacecraft in the Gymnasium `LunarLander-v3` simulation. The question is what happens when it meets wind that it never saw during training.

The project started as the final assignment for the TU Delft course AE4350, Bio-inspired Intelligence and Learning for Aerospace Applications (2024). In December 2026 it was improved and extended with a study of robustness to wind (see [What is new](#what-is-new)).

![Mean test reward against wind power](figures/wind_robustness.png)

*Lines are means over 5 training seeds, dots are single seeds. The dashed line is 200, the score usually taken as solved.*

## Main results

- **Wind the agent has never seen hurts it a lot.** DQN agents trained in calm average 240 in calm, 129 at wind power 15 and 41 at 20. All 15 agents trained in calm, of every type, scored lower at wind 15 than in calm.
- **Training in wind gives a flatter curve, but training is less reliable.** Only some seeds learned to land well within 400,000 steps, so the average is lower in calm.
- **The three algorithms cannot be ranked from these runs.** The spread between seeds is larger than most differences between them.

| Agent | Trained in | Wind 0 | Wind 5 | Wind 10 | Wind 15 | Wind 20 |
|---|---|---|---|---|---|---|
| DQN, no target network | calm | 143 ± 188 | 137 ± 191 | 122 ± 186 | 68 ± 171 | −2 ± 148 |
| DQN | calm | 240 ± 24 | 235 ± 22 | 209 ± 32 | 129 ± 79 | 41 ± 88 |
| Double DQN | calm | 210 ± 63 | 201 ± 59 | 174 ± 68 | 96 ± 61 | 6 ± 56 |
| DQN, no target network | wind | 58 ± 136 | 52 ± 139 | 37 ± 150 | 19 ± 153 | −1 ± 124 |
| DQN | wind | 108 ± 108 | 124 ± 100 | 119 ± 94 | 121 ± 90 | 89 ± 83 |
| Double DQN | wind | 114 ± 162 | 105 ± 162 | 91 ± 159 | 82 ± 148 | 71 ± 107 |

*Mean reward over 100 test episodes per agent, then mean ± standard deviation over 5 seeds.*

<details>
<summary>Share of test episodes scoring 200 or more (%)</summary>

| Agent | Trained in | Wind 0 | Wind 5 | Wind 10 | Wind 15 | Wind 20 |
|---|---|---|---|---|---|---|
| DQN, no target network | calm | 66 ± 38 | 65 ± 38 | 60 ± 35 | 49 ± 32 | 35 ± 25 |
| DQN | calm | 88 ± 11 | 87 ± 10 | 76 ± 18 | 55 ± 23 | 36 ± 15 |
| Double DQN | calm | 78 ± 16 | 76 ± 16 | 69 ± 17 | 50 ± 10 | 32 ± 7 |
| DQN, no target network | wind | 35 ± 36 | 35 ± 37 | 35 ± 36 | 32 ± 35 | 25 ± 26 |
| DQN | wind | 41 ± 26 | 43 ± 27 | 44 ± 27 | 47 ± 26 | 40 ± 21 |
| Double DQN | wind | 51 ± 39 | 48 ± 39 | 48 ± 37 | 46 ± 32 | 42 ± 23 |

</details>

## Method

The state has 8 values (position, velocity, angle, angular velocity, leg contacts) and there are 4 actions (nothing, left engine, main engine, right engine). The Q-network has two hidden layers of 128 units.

The agents differ only in how they estimate the value of the next state:

| Agent | Next-state value |
|---|---|
| DQN, no target network | max over actions of the online network |
| DQN | max over actions of a target network, copied from the online network every 250 learning steps |
| Double DQN | the online network picks the action, the target network scores it |

**Training:** 400,000 environment steps, one learning step every 4, Adam with learning rate 0.001, batch size 128, discount 0.99, replay buffer of 200,000. Exploration falls linearly from 100% to 1% over the first 100,000 steps. Each agent is trained in calm and at wind power 15, with 5 seeds.

**Testing:** 100 new episodes at each of 5 wind strengths, the same episodes for every agent, without exploration. The network tested is the last one of training, not the best one. Turbulence power is wind power / 15.

![Training curves](figures/training.png)

*Lines are means over 5 seeds, bands run from the worst seed to the best.*

## Limitations

- Five seeds show the spread but are too few to compare the algorithms.
- Hyperparameters were not tuned for each agent, and training in wind probably needs more steps.
- Agents are tested on one kind of disturbance. Sensor noise and changes in gravity or engine power are not covered.

## Run it

```bash
pip install -r requirements.txt

python watch.py results/runs/dqn_wind0_seed1.pt --wind 10   # watch a trained agent
python train.py --variant double_dqn --wind 0 --seed 0      # train one agent, about 4 minutes on one CPU core
python evaluate.py && python plot_results.py                # recreate the tables and figures
./run_all.sh                                                # everything: 30 runs, about an hour on 2 cores
```

If Box2D fails to build, install `swig` first.

## Files

| File | Content |
|---|---|
| `agents.py` | Q-network, replay buffer and the three agents |
| `lander_env.py` | Lunar Lander with a wind setting |
| `train.py`, `evaluate.py`, `plot_results.py` | Training, testing and figures |
| `watch.py` | Shows a trained agent landing |
| `results/` | Trained networks, training scores and test scores |
| `ppo_baseline/` | PPO agent from Stable-Baselines3, trained in 2024 on `LunarLander-v2` |

## What is new

The 2026 version adds a Double DQN agent that picks and scores actions with separate networks, target network updates on a fixed schedule, 5 seeds per setting, and tests on separate episodes at five wind strengths. It runs on `LunarLander-v3`. The 2024 results in the git history come from a different setup, so they are not directly comparable.

## References

- Mnih et al. (2015), *Human-level control through deep reinforcement learning*, Nature 518.
- van Hasselt, Guez and Silver (2016), *Deep Reinforcement Learning with Double Q-learning*, AAAI.
