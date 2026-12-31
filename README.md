# JaxLand: Open-Source XLand 2.0 in JAX

**Webpage & Interactive Demos:** [bartekcupial.github.io/jaxland](https://bartekcupial.github.io/jaxland/)

A GPU 3D JAX + CUDA FFI re-implementation of DeepMind's **XLand 2.0** ([AdA, arXiv:2301.07608](https://arxiv.org/abs/2301.07608)).

- **Fast 3D simulation:** Raytraced rendering and rigid-body physics implemented in CUDA FFI, reaching **1.72M environment simulation steps per second** on a single NVIDIA GH200.
- **Task difficulty ladder + 30 OOD evaluation tasks:** Procedural 3D worlds with compositional hidden production rules (`XLand-Easy` through `XLand-Extreme`) and all 30 single-agent Table F.1 diagnostic probes from AdA.
- **Interactive Browser UI:** Play any procedural world or probe in your browser with `xland-play`.
- **Modern Meta-PPO Baselines:** Transformer Meta-PPO (`agents/ppo_meta.py`) trained online from scratch without GTrXL gating, kickstarting, or curriculum learning.

See the [project webpage](https://bartekcupial.github.io/jaxland/) for world and probe videos, task distribution details, throughput benchmarks, and Meta-PPO scaling results.

---

## Quick Start

```bash
git clone https://github.com/BartekCupial/jaxland.git
cd jaxland && uv sync
```

```python
import jax
import jax.numpy as jnp
from xland_jax import EnvConfig, XLandEnv, generate_preset_task, get_probe_task
from xland_jax.config import RenderConfig

cfg = EnvConfig(render=RenderConfig(shadows=False))
env = XLandEnv(cfg, backend="jax")

# Sample a batch of 256 procedural XLand-Hard (d3_hard) worlds
tasks = jax.jit(jax.vmap(lambda k: generate_preset_task(k, tier="d3_hard", split="train", cfg=cfg)))(
    jax.random.split(jax.random.PRNGKey(0), 256)
)
states, obs = jax.jit(jax.vmap(env.reset_episode))(jax.random.split(jax.random.PRNGKey(1), 256), tasks)
next_states, next_obs, rewards, trial_dones, info = jax.jit(jax.vmap(env.step))(
    states, jnp.zeros((256, 6), dtype=jnp.int32)
)

# Zero-shot OOD evaluation probe (AdA Table F.1)
probe = get_probe_task("wrong_pair_disappears", cfg)
```

---

## Play JaxLand Yourself (`xland-play`)

Play any procedural world or AdA Table F.1 probe directly in your browser using the built-in interactive raytraced server:

```bash
# Play a random procedural 3D world (opens at http://127.0.0.1:8080)
uv run xland-play --seed 7 --split eval --human

# Play a specific AdA Table F.1 probe (e.g., wrong_pair_disappears, push_dont_lift, pyramid_in_a_haystack, two_doors)
uv run xland-play --probe wrong_pair_disappears --human

# Play protect_the_egg with all 24 object slots allocated to spheres (sky-drop swarm mode)
uv run xland-play --probe protect_the_egg --sphere-swarm --human

# RL-rate 7.5 Hz mode with discrete look actions (matches agent stepping)
uv run xland-play --probe pyramid_in_a_haystack
```

- **Controls:** `WASD` to move, mouse / arrow keys to look, `Space` to jump, and `E` / click to grab or release objects.
- Use `--host 0.0.0.0 --port 8080` on a remote GPU server and forward via SSH (`ssh -L 8080:localhost:8080 <server>`).

---

## Meta-PPO Baseline

```bash
# Single run (5.7M Transformer on XLand-Hard)
uv run python agents/ppo_meta.py --tier XLand-Hard --size 5m --num-envs 1024 --grad-accum-steps 4 --total-timesteps 2000000000

# Model-size sweep across all 6 scales (2.7M to 186M)
for spec in "2.5m 2 3e-4" "5m 4 3e-4" "11m 4 3e-4" "25m 8 3e-4" "50m 16 1.5e-4" "100m 32 1.5e-4"; do
  set -- $spec
  uv run python agents/ppo_meta.py --tier XLand-Hard --size "$1" --num-envs 1024 --grad-accum-steps "$2" --base-lr "$3" --total-timesteps 2000000000
done
```

---

## Citation

If you use **JaxLand**, please cite both this repository and the original XLand 2.0 / AdA paper:

```bibtex
@misc{cupial2026jaxland,
  title  = {JaxLand: Open-Source XLand 2.0 in JAX},
  author = {Bart{\l}omiej Cupia{\l}},
  year   = {2026},
  url    = {https://github.com/BartekCupial/jaxland}
}

@article{adaptiveagentteam2023humantimescale,
  title   = {Human-Timescale Adaptation in an Open-Ended Task Space},
  author  = {Adaptive Agent Team and Jakob Bauer and Kate Baumli and Satinder Baveja and Feryal Behbahani and Avishkar Bhoopchand and Nathalie Bradley-Schmieg and Michael Chang and Natalie Clay and Adrian Collister and Vibhavari Dasagi and Lucy Gonzalez and Karol Gregor and Edward Hughes and Sheleem Kashem and Maria Loks-Thompson and Hannah Openshaw and Jack Parker-Holder and Shreya Pathak and Nicolas Perez-Nieves and Nemanja Rakicevic and Tim Rockt{\"a}schel and Yannick Schroecker and Jakub Sygnowski and Karl Tuyls and Sarah York and Alexander Zacherl and Lei Zhang},
  journal = {arXiv preprint arXiv:2301.07608},
  year    = {2023}
}
```
