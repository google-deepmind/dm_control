# Interactive environment viewer

# ![policy_in_viewer](policy.gif)

The `dm_control.viewer` library can be used to visualize and interact with a
control environment. The following example shows how to launch the viewer with
an environment from the Control Suite:

```python
from dm_control import suite
from dm_control import viewer

# Load an environment from the Control Suite.
env = suite.load(domain_name="humanoid", task_name="stand")

# Launch the viewer application.
viewer.launch(env)
```

For convenience we also provide a viewer launch script for the Control Suite in
`dm_control/suite/explore.py`.

## Viewing the environment with a policy in the loop

The viewer is also capable of running the environment with a policy in the loop
to provide actions. This is done by passing the optional `policy` argument to
`viewer.launch`. The `policy` should be a callable that accepts a `TimeStep` and
returns a numpy array of actions conforming to `environment.action_spec()`. The
example below shows how to execute a random uniform policy using the viewer:

```python
from dm_control import suite
from dm_control import viewer
import numpy as np

env = suite.load(domain_name="humanoid", task_name="stand")
action_spec = env.action_spec()

# Define a uniform random policy.
def random_policy(time_step):
  del time_step  # Unused.
  return np.random.uniform(low=action_spec.minimum,
                           high=action_spec.maximum,
                           size=action_spec.shape)

# Launch the viewer application.
viewer.launch(env, policy=random_policy)
```

## Rendering during a variable-duration action

If your task owns the physics loop, keep the physics timestep fixed and vary
the number of steps for which you hold each action. Render from the main
thread inside that loop. For example, the two actions below last 20 ms and
100 ms of simulation time. Each produces one reward, regardless of the
number of frames displayed.

```python
from dm_control import suite
from dm_control.rl import control
from dm_control.viewer import application

env = suite.load("cartpole", "balance", task_kwargs={"random": 0})
env.reset()
physics = env.physics
with application.Application() as app:
    for action, duration in [([0.2], 0.02), ([-0.2], 0.10)]:
        steps = control.compute_n_steps(duration, physics.timestep())
        env.task.before_step(action, physics)
        for _ in range(steps):
            physics.step()
            if not app.render(env):
                break
        else:
            env.task.after_step(physics)
            print(env.task.get_reward(physics))
            continue
        break
```

This standalone loop illustrates where to render in a custom task. It
bypasses `env.step`, so your loop is responsible for episode limits and
resets. To draw fewer frames, call `render` every few physics steps.
Rendering does not set the wall-clock speed.

For a Composer environment that already handles stepping, keep calling
`env.step(action)` and register an `after_substep` hook instead. Call
`app.render(env)` from the hook and check the return value in your outer
loop after the current control step finishes. Do not call `step` or
`viewer.launch` from the hook.

## Keyboard and mouse controls

The viewer contains a built in help screen that can be brought up by pressing
`F1`. You will find a comprehensive description of keyboard and mouse controls
there.

## Status view

Displays status of the simulation:

-   State - Current status of the Runtime state machine.
-   Time - Simulation clock accompanied by the current setting of time
    multiplier.
-   CPU - How much time per frame does physics simulation consume.
-   FPS - How many frames per second is the application rendering.
-   Camera - Name of the active camera.
-   Paused - Is the simulation paused?
-   Error - Recently caught error message.
