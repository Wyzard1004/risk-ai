# Atlas Arena

Atlas Arena is a reinforcement-learning lab for a 3–5-player world-conquest game. Play on an Earth board with 40 original territories, edit positions on the map, and train and evaluate policies against each other.

## Install

Use Python 3.11 or newer. From the repository folder, create and activate a virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.

For an NVIDIA GPU, install the driver-compatible PyTorch wheel before installing this project. Choose your platform and CUDA build using the official selector. You only need the `torch` package from that command. [PyTorch install selector](https://pytorch.org/get-started/locally/)

```sh
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Play and edit

```sh
python -m risk_ai dashboard
```

Open `http://127.0.0.1:8765`. In **Play**, choose a seat and an opponent policy, then pick territories on the map or with the keyboard-accessible selectors. AI players act between your turns, including when you need to roll defense dice. Your current game can be recovered on browser refresh while the dashboard server is running.

In **State editor**, click a territory to open its menu on the map. Change its owner or adjust its troop count with the mouse wheel over the troop field. The territory picker opens the same controls by keyboard. Use the position controls to set the phase, active player, turn, and cards, then select a policy to advance the edited position.

## Train and watch

```sh
python -m risk_ai train --device auto --players 3 4 5 --updates 30
```

The default `runs/world-42` directory stores metrics and checkpoints for the 42-territory Earth board. The dashboard reads those files while training continues. Checkpoints are tied to their training board. Previous Earth and Meridian runs are in `runs/world` and `runs/default`.

Set `--heuristic-weight 0` to train a policy without heuristic assistance. The default schedule starts with a heuristic prior and decays it to zero over 100 updates. Use `--device cuda` to require CUDA or `--device cpu` for a CPU run.

The **Arena** tab places two selected policies in alternating seats and records the game for playback.

## Evaluate and continue training

Play a four-seat tournament with two checkpoints and two heuristic seats. The tournament rotates the seat assignments and can export a separate replay.

```sh
python -m risk_ai arena --agents runs/world-42/checkpoints/update-000010.pt runs/world-42/checkpoints/update-000030.pt --players 4 --games 12 --replay runs/world-42/sample-replay.json
```

Use `--opponent` to put a saved policy in the training arena. The other opponent seats come from the rotating league of frozen self-play snapshots. Resume restores the model, optimizer, and counters, and starts new matches.

```sh
python -m risk_ai train --resume runs/world-42/checkpoints/update-000030.pt --opponent runs/world-42/checkpoints/update-000010.pt --updates 20
```

Run `python -m risk_ai train --help` for the full list of training controls. Pass `--rewards weights.json` to override the default reward weights. [Reward definitions](risk_ai/rewards.py)

## Performance

CUDA batches the learner's decisions and PPO updates. Training uses pinned staging buffers, keeps rollout tensors on the GPU, and enables bfloat16 and fused Adam when supported. Frozen opponents use CPU by default to avoid small CUDA launches. Try `--opponent-device same` for larger opponent batches.

The metrics file records rollout and PPO update time separately. Increase `--envs` to batch more games or `--batch-size` to batch more optimizer samples. The dashboard uses CPU for low-latency inference on a single board.

The table shows median throughput over the final four updates of an eight-update benchmark on the earlier Meridian board. The benchmark ran on an RTX 500 Ada laptop GPU with 96 simultaneous games, 48 learner steps per rollout, and one league snapshot per update.

| Learner | Frozen opponents | Game actions/s | PPO seconds/update |
| --- | --- | ---: | ---: |
| CUDA BF16 | CPU | 6,561 | 0.224 |
| CUDA BF16 | CUDA | 1,615 | 0.188 |
| CPU FP32 | CPU | 3,161 | 1.535 |

## Game rules

The Earth board has 42 original territories across six continents. Land borders and sea lanes are bidirectional. The coastlines use public-domain geographic data. [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/)

| Phase | Rules |
| --- | --- |
| Claim and setup | Seats claim territories in order until the map is full, then place reserves to reach the same starting troop total. |
| Trade and reinforce | Each turn grants at least three troops, or one per four territories if higher, plus bonuses for complete regions. Three identical or three distinct symbols form a set. Sets award four troops initially and increase by one per trade up to nine. Trading is mandatory at a hand size of five or more. |
| Attack and defend | The attacker commits up to three dice and the defender rolls up to two. Compare the highest rolls first, with ties going to the defender. Each losing roll costs one troop. |
| Occupy and fortify | Capture requires moving at least the number of committed dice. At the end of a turn, a player may make one troop transfer between connected friendly territories. |
| Cards and victory | Capturing at least one territory grants a card at the end of the turn. Eliminating a player transfers their cards. Owning the entire board wins. At the default 200-turn limit, territory count is the primary tiebreaker, followed by troop count. |

The game shares one fixed action vocabulary across training, evaluation, and the dashboard. Reward weights live in [`risk_ai/rewards.py`](risk_ai/rewards.py). Heuristic preferences live in [`risk_ai/heuristic.py`](risk_ai/heuristic.py).

## Tests

```sh
python -m unittest discover -s tests -v
```
