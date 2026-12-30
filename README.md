# AssemblyGuard

**A robot arm that finds a socket with its camera, plugs in a connector by feel, and knows when it is done.**

![A Franka FR3 looks at a socket three times with its wrist camera, searches for the opening by touch, pushes until the latch clicks, lets go, and the plug holds a 10 N pull.](docs/figures/hero.webp)

<sub>A recorded test run from the simulation (MuJoCo), redrawn in Blender, at 1.5x speed.
[Video](docs/figures/hero.mp4)</sub>

Plugging in a connector is easy for people and hard for a robot. The gap around this plug is only 0.15 to 0.30 mm, and
at the start the robot knows where the socket is only to within about 6 mm. A camera helps, but it is often not exact
enough. So the robot looks first and then feels its way in.

Everything here is simulated. It has not been tested on a real robot.

| **99.85%** | **61% → 98.6%** | **7 ms** |
|:---:|:---:|:---:|
| of parts plugged in, with light and patterns the camera network never trained on | by touch alone with the socket typically 2 mm off, from the first policy to the final one | to read one picture, on a single CPU core |

## Why touch matters

![The same part twice. Pushing straight reports done, but the plug comes out in the pull test. Searching by touch plugs it in, and it holds.](docs/figures/comparison.webp)

Same part, same pictures. The left robot pushes straight down, feels resistance and says it is done, but the plug is
still about 3.5 mm out. The right one moves around a little until the plug drops in.

This is the first test part that shows the difference, not a typical one. Pushing straight usually works. With new
light and patterns it fails on about 1 part in 40, mostly by running out of time. With touch it is about 1 in 700.

![Two charts of parts completed against position error. With the camera, pushing straight collapses beyond 1.5 mm while touch stays above 85%. By touch alone, the final policy and the tuned script stay together and far above the first policy.](docs/figures/results.svg)

<sub>Left: three ways of reading the picture together, one of them without learning. Right: 1,000 development
parts.</sub>

When the robot is 2.5 to 3 mm off after looking, touch still gets 98% of the parts in. Pushing straight gets none.

## Main findings

- The learned policy does not beat a well-tuned script. By touch alone they are level, 98.6% and 98.5%. In the first
  round the script won by 3.2 points.
- Three times as many demonstrations gave only 0.3 points. Letting the robot turn the plug and search wider gave 28.
- Copying the tuned script and limiting how hard the robot pushes gave about 8 more. Reinforcement learning gave the
  last 2.3 (2.7 with finer physics steps).
- With very large position errors, two new rules in the script helped a lot (85.3% to 89.9%). New policies that learned
  from this script did not beat it.

## How it works

![System diagram. See: three wrist pictures, a vision network, a combined socket position. Plug in: a flow-matching policy with learned corrections, a push limit and torque control. Check: let go, pull with 10 N, count only if it holds.](docs/figures/system.svg)

A small neural network ([`eyes.py`](src/assemblyguard/eyes.py)) looks at three pictures and estimates where the socket
is, and how sure it is. Then a flow-matching policy ([`flow_policy.py`](src/assemblyguard/flow_policy.py)) plans short
movements from force and position.

The policy first learned from a script. Then it practised with PPO ([`plug_practice.py`](scripts/plug_practice.py)),
which adds small corrections on top, an idea from [ResiP](https://arxiv.org/abs/2407.16677). The simulated robot,
connector and latch are in [`plug_cell.py`](src/assemblyguard/plug_cell.py).

## Results

The rules were written down before each final test, and the parts were new to the robot. A run only counts if the robot
says "done" and the plug then holds a 10 N pull.

| | Pictures like in training | New light and patterns |
|---|---:|---:|
| No camera, learned touch | 63.9% | 63.9% |
| Learned camera, push straight | 99.7% | 97.3% |
| Learned camera, tuned script | 100.0% | 99.6% |
| **Learned camera, learned touch** | **99.95%** | **99.85%** |

Each column is 2,000 parts, with the socket up to 6 mm off in each sideways direction. The camera rows are averages of
three trained networks. The 98.6% above is a separate test without a camera, on 10,000 parts and averaged over three
trained policies.

The raw results are in [`docs/data`](docs/data), and `scripts/check_results.py` recalculates the tables from them.

More details are in [the results](docs/results.md).

## Run it

You need Linux (x86-64), Git and [uv](https://docs.astral.sh/uv/). A GPU is not needed, but the camera pictures need
EGL.

```sh
uv venv --python 3.12.13
uv pip sync --require-hashes requirements-linux.lock
uv pip install --no-deps -e .
uv pip install torch==2.16.0+cpu --index pytorch-cpu=https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python scripts/fetch_fr3.py
```

Try the trained robot on 20 new parts:

```sh
MUJOCO_GL=egl .venv/bin/python scripts/plug_see.py runs/try --sight pair --touch policy --look strange --start 140000000 --count 20 --workers 4
```

Run the tests with `.venv/bin/python -m pytest`. To train it yourself, see [training](docs/training.md).

## Limits

- It is only a simulation: no real robot, camera or connector.
- There is one connector shape. The friction, the clearance and the size of the errors are chosen, not measured.
- The simulated arm has a force sensor at the wrist. A normal FR3 does not.
- Joint and finger readings have no noise.
- The 10 N pull only shows that the latch caught. It is not a strength test.

## Licence

[MIT](LICENSE). The robot model and MuJoCo have [their own licences](THIRD_PARTY_NOTICES.md).
