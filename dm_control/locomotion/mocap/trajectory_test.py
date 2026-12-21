"""Tests for motion-capture trajectory endpoints."""

from absl.testing import absltest
from absl.testing import parameterized
from dm_control.locomotion.mocap import mocap_pb2
from dm_control.locomotion.mocap import trajectory
import numpy as np


class TrajectoryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.proto = mocap_pb2.FittedTrajectory(dt=0.02)
    for step_index in range(5):
      timestep = self.proto.timesteps.add()
      timestep.walkers.add(
          position=[step_index, 1, 2], quaternion=[1, 0, 0, 0],
          velocity=[step_index + 1, 2, 3], angular_velocity=[4, 5, 6],
          joints=[step_index], joints_velocity=[7])
      timestep.props.add(
          position=[step_index, 3, 4], quaternion=[1, 0, 0, 0],
          velocity=[step_index + 1, 8, 9], angular_velocity=[10, 11, 12])

  @parameterized.product(
      endpoint=((1, 1), (3, 3), (5, 5), (100, 5), (0, 1), (-1, 1)),
      zero_out_velocities=(False, True))
  def test_end_step_updates_terminal_timestep(self, endpoint,
                                            zero_out_velocities):
    requested_end, expected_end = endpoint
    clip = trajectory.Trajectory(
        self.proto, zero_out_velocities=zero_out_velocities)
    clip.end_step = requested_end

    self.assertEqual(clip.end_step, expected_end)
    self.assertEqual(clip.num_steps, expected_end)
    self.assertAlmostEqual(clip.end_time, (expected_end - 1) * self.proto.dt)
    terminal = clip.get_timestep_data(clip.duration)
    self.assertEqual(terminal, clip.get_timestep_data(float('inf')))
    expected = self.proto.timesteps[expected_end - 1]
    arrays = clip.as_dict()
    for prefix, actual_pose, expected_pose in (
        ('walker', terminal.walkers[0], expected.walkers[0]),
        ('prop', terminal.props[0], expected.props[0])):
      self.assertSequenceEqual(actual_pose.position, expected_pose.position)
      self.assertEqual(len(arrays[prefix + '/position']), expected_end)
      np.testing.assert_array_equal(
          arrays[prefix + '/position'][-1], actual_pose.position)
      for field in ('velocity', 'angular_velocity'):
        expected_velocity = ([0, 0, 0] if zero_out_velocities
                             else getattr(expected_pose, field))
        self.assertSequenceEqual(getattr(actual_pose, field), expected_velocity)
    self.assertSequenceEqual(
        terminal.walkers[0].joints_velocity,
        [0] if zero_out_velocities else expected.walkers[0].joints_velocity)
    self.assertSequenceEqual(expected.walkers[0].joints_velocity, [7])
    self.assertSequenceEqual(expected.props[0].angular_velocity, [10, 11, 12])

  @parameterized.parameters(False, True)
  def test_end_step_round_trip_preserves_full_clip(self, zero_out_velocities):
    clip = trajectory.Trajectory(
        self.proto, zero_out_velocities=zero_out_velocities)
    terminal = clip.get_timestep_data(float('inf'))

    clip.end_step = clip.end_step

    self.assertEqual(clip.num_steps, len(self.proto.timesteps))
    self.assertEqual(clip.get_timestep_data(float('inf')), terminal)

  @parameterized.parameters(False, True)
  def test_end_step_extends_trimmed_clip(self, zero_out_velocities):
    clip = trajectory.Trajectory(
        self.proto, start_step=1, end_time=0.04,
        zero_out_velocities=zero_out_velocities)

    clip.end_step = len(self.proto.timesteps)

    self.assertEqual(clip.start_step, 1)
    self.assertEqual(clip.num_steps, 4)
    self.assertAlmostEqual(clip.duration, 0.06)
    self.assertSequenceEqual(
        clip.get_timestep_data(clip.duration).walkers[0].position, [4, 1, 2])
    self.assertSequenceEqual(clip.get_timestep_data(0).walkers[0].position,
                             [1, 1, 2])


if __name__ == '__main__':
  absltest.main()
