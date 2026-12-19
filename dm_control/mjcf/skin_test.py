# Copyright 2020 The dm_control Authors.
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

"""Tests for dm_control.mjcf.skin."""

import os

from absl.testing import absltest
from absl.testing import parameterized
from dm_control import mjcf
from dm_control.mjcf import skin

from dm_control.utils import io as resources
import numpy as np

ASSETS_DIR = os.path.join(os.path.dirname(__file__), 'test_assets')
SKIN_FILE_PATH = os.path.join(ASSETS_DIR, 'skins/test_skin.skn')


class FakeMJCFBody:

  def __init__(self, full_identifier):
    self.full_identifier = full_identifier


class SkinTest(parameterized.TestCase):

  def test_can_parse_and_write_back(self):
    contents = resources.GetResource(SKIN_FILE_PATH, mode='rb')
    parsed = skin.parse(contents, body_getter=FakeMJCFBody)
    reconstructed = skin.serialize(parsed)
    self.assertEqual(reconstructed, contents)

  @parameterized.parameters(('cloth_0', 'child/cloth_0'), ('world', 'child/'))
  def test_skin_references_implicit_body(self, name, attached_name):
    bone = skin.Bone(
        body=lambda: FakeMJCFBody(name),
        bindpos=np.zeros(3), bindquat=np.array([1, 0, 0, 0]),
        vertex_ids=np.arange(3), vertex_weights=np.ones(3))
    contents = skin.serialize(skin.Skin(
        vertices=np.eye(3), texcoords=np.empty((0, 2)),
        faces=np.array([[0, 1, 2]]), bones=[bone]))
    model = mjcf.from_xml_string("""
        <mujoco model="child">
          <asset><skin file="cloth.skn"/></asset>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" dim="2"
                      spacing=".1 .1 .1" radius=".01" mass="1">
              <edge equality="true"/>
            </flexcomp>
          </worldbody>
        </mujoco>""", assets={'cloth.skn': contents})

    physics = mjcf.Physics.from_mjcf_model(model)
    self.assertEqual(physics.model.skin_bonebodyid[0],
                     physics.model.name2id(name, 'body'))

    parent = mjcf.RootElement()
    parent.attach(model)
    physics = mjcf.Physics.from_mjcf_model(parent)
    self.assertEqual(physics.model.skin_bonebodyid[0],
                     physics.model.name2id(attached_name, 'body'))


if __name__ == '__main__':
  absltest.main()
