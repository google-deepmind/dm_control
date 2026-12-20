# Composer environment hooks

A Composer task can change the model, initialize an episode, or react to
individual physics steps. Choose the hook based on when the change should
take effect. For a complete task built from scratch, see the
[Composer tutorial](../../tutorial.ipynb).

## Reset

- Use `initialize_episode_mjcf(random_state)` to edit the model before
  compilation. Use `after_compile(physics, random_state)` to bind elements
  again once the new physics instance exists. Composer also compiles the
  model when constructing the environment.
- Use `initialize_episode(physics, random_state)` to set the initial state
  on every reset. When `recompile_mjcf_every_episode=False`, resets after
  the first skip the compilation hooks but still run this hook.

## Stepping

One action can span several physics steps. For a normal control step the
order is:

```text
before_step
  repeat for each physics step:
    before_substep
    physics.step()
    after_substep
after_step
final observation update, reward and discount
```

For each hook, Composer calls the task first, then its entities, then
callbacks registered with `env.add_extra_hook`. The task and extra callbacks
for `before_step` and `before_substep` receive `(physics, action, random_state)`.
Entity methods for these hooks omit `action`. Both after-hooks receive
`(physics, random_state)`.

For example, record simulation time after each physics step without
modifying the task:

```python
from dm_control.locomotion.examples import basic_cmu_2019
import numpy as np

env = basic_cmu_2019.cmu_humanoid_go_to_target()
times = []

def record_time(physics, random_state):
    times.append(physics.time())

env.add_extra_hook("after_substep", record_time)
env.reset()
env.step(np.zeros(env.action_spec().shape))
print(len(times))  # 6 physics steps of 5 ms per 30 ms action
env.close()
```

After a terminal time step, the next `env.step(action)` resets the
environment and ignores that action. It does not run the stepping hooks.
