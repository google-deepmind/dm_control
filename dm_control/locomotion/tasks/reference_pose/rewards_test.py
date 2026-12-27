# Copyright 2021 The dm_control Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Tests for dm_control.locomotion.tasks.reference_pose.rewards."""

from absl.testing import absltest
from dm_control.locomotion.tasks.reference_pose import rewards
import numpy as np

WALKER_FEATURES = {
    'scalar': 0.,
    'vector': np.ones(3),
    'match': 0.1,
}

REFERENCE_FEATURES = {
    'scalar': 1.5,
    'vector': np.full(3, 2),
    'match': 0.1,
}

QUATERNION_FEATURES = {
    'unmatched_quaternion': (1., 0., 0., 0.),
    'matched_quaternions': [(1., 0., 1., 0.), (0.707, 0.707, 0., 0.)],
}

REFERENCE_QUATERNION_FEATURES = {
    'unmatched_quaternion': (0., 0., 0., 1.),
    'matched_quaternions': [(1., 0., 1., 0.), (0.707, 0.707, 0., 0.)],
}


EXPECTED_DIFFERENCES = {
    'scalar': 2.25,
    'vector': 3.,
    'match': 0.,
    'unmatched_quaternion': np.sum(rewards.bounded_quat_dist(
        QUATERNION_FEATURES['unmatched_quaternion'],
        REFERENCE_QUATERNION_FEATURES['unmatched_quaternion']))**2,
    'matched_quaternions': 0.,
}

EXCLUDE_KEYS = ('scalar', 'match')


class RewardsTest(absltest.TestCase):

  def test_bounded_quat_dist_small_rotation(self):
    # The cosine rounds to one in float32, but the sine retains the angle.
    q = np.array([1., 0., 0., 0.], dtype=np.float32)
    target = np.array([1., 0., 0., 1e-4], dtype=np.float32)
    np.testing.assert_allclose(
        rewards.bounded_quat_dist(q, target), [np.arctan(1e-4)], rtol=1e-6)

  def test_bounded_quat_dist_equivalent_signs_and_half_turn(self):
    q = np.array([[[2., 0., 0., 0.]]])
    targets = np.array([[-1., 0., 0., 0.], [1., 1., 0., 0.], [0., 0., 1., 0.]])
    q.setflags(write=False)
    targets.setflags(write=False)
    np.testing.assert_allclose(
        rewards.bounded_quat_dist(q, targets),
        [[[0.], [np.pi / 4], [np.pi / 2]]])

  def test_pose_reward_prefers_exact_match(self):
    def pose(degrees):
      half_angle = np.deg2rad(degrees) / 2
      quat = np.array([[np.cos(half_angle), 0., 0., np.sin(half_angle)]],
                      dtype=np.float16)
      return dict(center_of_mass=np.zeros(3), joints_velocity=np.zeros(1),
                  appendages=np.zeros(3), body_quaternions=quat)

    for angle in (5, 27):
      exact = rewards.multi_term_pose_reward_fn(pose(angle), pose(angle))
      offset = rewards.multi_term_pose_reward_fn(pose(angle + 2), pose(angle))
      self.assertGreater(exact.reward, offset.reward)

  def test_compute_squared_differences(self):
    """Basic usage."""
    differences = rewards.compute_squared_differences(
        WALKER_FEATURES, REFERENCE_FEATURES)
    for key, difference in differences.items():
      self.assertEqual(difference, EXPECTED_DIFFERENCES[key])

  def test_compute_squared_differences_exclude_keys(self):
    """Test excluding some keys from squared difference computation."""
    differences = rewards.compute_squared_differences(
        WALKER_FEATURES, REFERENCE_FEATURES, exclude_keys=EXCLUDE_KEYS)
    for key in EXCLUDE_KEYS:
      self.assertNotIn(key, differences)

  def test_compute_squared_differences_quaternion(self):
    """Test that quaternions use a different distance computation."""

    differences = rewards.compute_squared_differences(
        QUATERNION_FEATURES, REFERENCE_QUATERNION_FEATURES)

    for key, difference in differences.items():
      self.assertAlmostEqual(difference, EXPECTED_DIFFERENCES[key])


if __name__ == '__main__':
  absltest.main()
