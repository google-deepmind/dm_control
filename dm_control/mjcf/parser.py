# Copyright 2018 The dm_control Authors.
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

"""Functions for parsing XML into an MJCF object model."""

import io
import os
import sys
import zipfile

from dm_control.mjcf import constants
from dm_control.mjcf import debugging
from dm_control.mjcf import element
from lxml import etree
# Copybara placeholder for internal file handling dependency.
from dm_control.utils import io as resources


def from_xml_string(xml_string, escape_separators=False,
                    model_dir='', resolve_references=True, assets=None):
  """Parses an XML string into an MJCF object model.

  Args:
    xml_string: An XML string representing an MJCF model.
    escape_separators: (optional) A boolean, whether to replace '/' characters
      in element identifiers. If `False`, any '/' present in the XML causes
      a ValueError to be raised.
    model_dir: (optional) Path to the directory containing the model XML file.
      This is used to prefix the paths of all asset files.
    resolve_references: (optional) A boolean indicating whether the parser
      should attempt to resolve reference attributes to a corresponding element.
    assets: (optional) A dictionary of pre-loaded assets, of the form
      `{filename: bytestring}`. If present, PyMJCF will search for assets in
      this dictionary before attempting to load them from the filesystem.

  Returns:
    An `mjcf.RootElement`.
  """
  xml_root = etree.fromstring(xml_string)
  return _parse(xml_root, escape_separators,
                model_dir=model_dir,
                resolve_references=resolve_references,
                assets=assets)


def from_file(file_handle, escape_separators=False,
              model_dir='', resolve_references=True, assets=None):
  """Parses an XML file into an MJCF object model.

  Args:
    file_handle: A Python file-like handle.
    escape_separators: (optional) A boolean, whether to replace '/' characters
      in element identifiers. If `False`, any '/' present in the XML causes
      a ValueError to be raised.
    model_dir: (optional) Path to the directory containing the model XML file.
      This is used to prefix the paths of all asset files.
    resolve_references: (optional) A boolean indicating whether the parser
      should attempt to resolve reference attributes to a corresponding element.
    assets: (optional) A dictionary of pre-loaded assets, of the form
      `{filename: bytestring}`. If present, PyMJCF will search for assets in
      this dictionary before attempting to load them from the filesystem.

  Returns:
    An `mjcf.RootElement`.
  """
  xml_root = etree.parse(file_handle).getroot()
  return _parse(xml_root, escape_separators,
                model_dir=model_dir,
                resolve_references=resolve_references,
                assets=assets)


def from_path(path, escape_separators=False, resolve_references=True,
              assets=None):
  """Parses an XML file into an MJCF object model.

  Args:
    path: A path to an XML file. This path should be loadable using
      `resources.GetResource`.
    escape_separators: (optional) A boolean, whether to replace '/' characters
      in element identifiers. If `False`, any '/' present in the XML causes
      a ValueError to be raised.
    resolve_references: (optional) A boolean indicating whether the parser
      should attempt to resolve reference attributes to a corresponding element.
    assets: (optional) A dictionary of pre-loaded assets, of the form
      `{filename: bytestring}`. If present, PyMJCF will search for assets in
      this dictionary before attempting to load them from the filesystem.

  Returns:
    An `mjcf.RootElement`.
  """
  model_dir, _ = os.path.split(path)
  contents = resources.GetResource(path)
  xml_root = etree.fromstring(contents)
  return _parse(xml_root, escape_separators,
                model_dir=model_dir, resolve_references=resolve_references,
                assets=assets)


def from_zip(path, model_file='model.xml', escape_separators=False,
             resolve_references=True):
  """Parses a zipped XML file into an MJCF object model.

  Args:
    path: A path to a zip file containing an MJCF model and its assets.
    model_file: If the zip contains multiple XML files, specify the name of the
      main model file. Ignored if the zip only contains one XML file.
    escape_separators: (optional) A boolean, whether to replace '/' characters
      in element identifiers. If `False`, any '/' present in the XML causes a
      ValueError to be raised.
    resolve_references: (optional) A boolean indicating whether the parser
      should attempt to resolve reference attributes to a corresponding element.

  Returns:
    An `mjcf.RootElement`.

  Raises:
    ValueError: If:
      - the path does not point to a zip file
      - the zip file contains no XML files
      - the zip file contains more than one XML file and none of them have the
        name specified in `model_file`.
  """
  contents = resources.GetResource(path)
  if not zipfile.is_zipfile(io.BytesIO(contents)):
    raise ValueError(f'File {path} is not a zip file.')
  with zipfile.ZipFile(io.BytesIO(contents), 'r') as zf:
    xml_files = [f for f in zf.namelist() if f.endswith('.xml')]
    if not xml_files:
      raise ValueError(f'No XML file found in {path}.')
    elif len(xml_files) > 1:
      model_files = [f for f in xml_files if f == model_file]
      if not model_files:
        raise ValueError(
            f'Multiple XML files found in {path}, but none named {model_file}.'
        )
      xml_path = model_files[0]
    else:
      xml_path = xml_files[0]
    xml_string = zf.read(xml_path)

    model_dir = os.path.dirname(xml_path)
    assets = {
        os.path.relpath(name, model_dir): zf.read(name)
        for name in zf.namelist()
        if not (name.endswith(os.path.sep) or name == xml_path)
    }

  xml_root = etree.fromstring(xml_string)
  return _parse(xml_root, escape_separators,
                resolve_references=resolve_references, assets=assets)


def _parse(xml_root, escape_separators=False,
           model_dir='', resolve_references=True, assets=None):
  """Parses a complete MJCF model from an XML.

  Args:
    xml_root: An `etree.Element` object.
    escape_separators: (optional) A boolean, whether to replace '/' characters
      in element identifiers. If `False`, any '/' present in the XML causes
      a ValueError to be raised.
    model_dir: (optional) Path to the directory containing the model XML file.
      This is used to prefix the paths of all asset files.
    resolve_references: (optional) A boolean indicating whether the parser
      should attempt to resolve reference attributes to a corresponding element.
    assets: (optional) A dictionary of pre-loaded assets, of the form
      `{filename: bytestring}`. If present, PyMJCF will search for assets in
      this dictionary before attempting to load them from the filesystem.

  Returns:
    An `mjcf.RootElement`.

  Raises:
    ValueError: If `xml_root`'s tag is not 'mujoco.*'.
  """

  assets = assets or {}

  if not xml_root.tag.startswith('mujoco'):
    raise ValueError('Root element of the XML should be <mujoco.*>: got <{}>'
                     .format(xml_root.tag))

  with debugging.freeze_current_stack_trace():
    # Splice the contents of any included XML files into the DOM before
    # parsing it, as MuJoCo does.
    _expand_includes(xml_root, model_dir, assets, included_files=set())

    # Parse the main XML file.
    try:
      model = xml_root.attrib.pop('model')
    except KeyError:
      model = None
    mjcf_root = element.RootElement(
        model=model, model_dir=model_dir, assets=assets)
    _parse_children(xml_root, mjcf_root, escape_separators)

    if resolve_references:
      mjcf_root.resolve_references()
    return mjcf_root


def _expand_includes(xml_element, model_dir, assets, included_files):
  """Replaces each `<include/>` tag with the contents of the file it names.

  This follows MuJoCo's semantics: the included elements are inserted in place
  of the `<include/>` tag, and file paths in included files (including the
  paths of nested includes) are interpreted relative to the directory of the
  main model file, using the main model's `<compiler>` directories.

  Args:
    xml_element: An `etree.Element` whose subtree may contain `<include/>`
      tags. Modified in place.
    model_dir: Path to the directory containing the main model XML file.
    assets: A dictionary of pre-loaded assets, of the form
      `{filename: bytestring}`. Included files are looked up here before
      being loaded from the filesystem.
    included_files: A set of the files that have already been included.

  Raises:
    ValueError: If the same file is included more than once.
  """
  for include_tag in list(xml_element.iter('include')):
    filename = include_tag.attrib['file']
    if filename in assets:
      # First look for the included XML file in the assets dict.
      contents = assets[filename]
      key = filename
    else:
      # If it's not present in the assets dict then attempt to load the XML
      # from the filesystem.
      path = os.path.join(model_dir, filename)
      contents = resources.GetResource(path)
      key = os.path.normpath(path)
    if key in included_files:
      raise ValueError(
          f'Line {include_tag.sourceline}: file {filename!r} is included more '
          'than once.')
    included_files.add(key)
    included_root = etree.fromstring(contents)
    _expand_includes(included_root, model_dir, assets, included_files)
    parent = include_tag.getparent()
    index = parent.index(include_tag)
    parent[index:index + 1] = list(included_root)


def _parse_children(xml_element, mjcf_element, escape_separators=False):
  """Parses all children of a given XML element into an MJCF element.

  Args:
    xml_element: The source `etree.Element` object.
    mjcf_element: The target `mjcf.Element` object.
    escape_separators: (optional) A boolean, whether to replace '/' characters
      in element identifiers. If `False`, any '/' present in the XML causes
      a ValueError to be raised.
  """
  for xml_child in xml_element:
    if xml_child.tag is etree.Comment or xml_child.tag is etree.PI:
      continue
    try:
      child_spec = mjcf_element.spec.children[xml_child.tag]
      if escape_separators:
        attributes = {}
        for name, value in xml_child.attrib.items():
          # skip flipping the slash for fields that may contain paths, like
          # custom text and asset file.
          if name in ['data', 'file', 'meshdir', 'assetdir', 'texturedir',
                      'content_type', 'fileleft', 'fileright', 'fileback',
                      'filefront', 'plugin', 'key', 'value']:
            attributes[name] = value
          else:
            new_value = value.replace(
                constants.PREFIX_SEPARATOR_ESCAPE,
                constants.PREFIX_SEPARATOR_ESCAPE * 2)
            new_value = new_value.replace(
                constants.PREFIX_SEPARATOR, constants.PREFIX_SEPARATOR_ESCAPE)
            attributes[name] = new_value
      else:
        attributes = dict(xml_child.attrib)
      if child_spec.repeated or child_spec.on_demand:
        mjcf_child = mjcf_element.add(xml_child.tag, **attributes)
      else:
        mjcf_child = getattr(mjcf_element, xml_child.tag)
        mjcf_child.set_attributes(**attributes)
    except:  # pylint: disable=bare-except
      err_type, err, traceback = sys.exc_info()
      raise err_type(  # pylint: disable=raise-missing-from
          f'Line {xml_child.sourceline}: error while parsing element '
          f'<{xml_child.tag}>: {err}').with_traceback(traceback)
    _parse_children(xml_child, mjcf_child, escape_separators)
