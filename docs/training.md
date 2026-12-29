# Training

All steps run on a CPU. Install the project first, as in the [README](../README.md#run-it). Set `OMP_NUM_THREADS=1` when
many workers run at the same time.

## Touch policy

```sh
# demonstrations of the tuned script, with doubled error
.venv/bin/python scripts/plug_policy.py demos runs/demos.npz --fix both --motion models/connector/script.json --error-scale 2 --start 17000000 --count 6400 --workers 16

# train the policy (about 50 minutes)
.venv/bin/python scripts/plug_policy.py train runs/base.pt --demos runs/demos.npz --count 6000 --start 1 --steps 30000

# practice with PPO (about 2 hours on 16 cores)
.venv/bin/python scripts/plug_practice.py runs/practised --weights runs/base.pt --iterations 100 --attempts 512 --push-limit 8 --seed 5
```

The published policy used demonstrations with doubled and tripled error from an earlier version of the script, so the
numbers will not be exactly the same.

## Camera network

```sh
# 240,000 pictures (12 GB)
MUJOCO_GL=egl .venv/bin/python scripts/plug_look.py pictures runs/pictures-a.npz --start 120000000 --cells 16000
MUJOCO_GL=egl .venv/bin/python scripts/plug_look.py pictures runs/pictures-b.npz --start 121000000 --cells 24000

# train the network (3 hours on 8 cores)
.venv/bin/python scripts/plug_look.py train runs/eyes.pt --augment --seed 1 --pictures runs/pictures-a.npz runs/pictures-b.npz --minutes 180
```

## Tuning the script

```sh
.venv/bin/python scripts/plug_teacher_search.py runs/script --start models/connector/script.json --parts 256 --seed 5
```

## Testing

```sh
# published policy and tuned script on the same 2,000 parts
.venv/bin/python scripts/plug_policy.py rollout runs/policy --weights models/connector/base.pt --correction models/connector/practice.pt --push-limit 8 --error-scale 2 --start 100000000 --count 2000
.venv/bin/python scripts/plug_policy.py rollout runs/script-test --fix both --motion models/connector/script.json --error-scale 2 --start 100000000 --count 2000
.venv/bin/python scripts/plug_compare.py runs/script-test runs/policy
```
