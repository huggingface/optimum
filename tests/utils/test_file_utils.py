# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from pathlib import Path

import pytest
from huggingface_hub import HfApi

from optimum.utils.file_utils import find_files_matching_pattern


@pytest.mark.parametrize(("subfolder", "sibling"), [("onnx", "onnx-other"), ("v1.2", "v1x2")])
def test_find_files_matching_pattern_local_subfolder(tmp_path, subfolder, sibling):
    model_path = tmp_path / f"{subfolder}-parent"
    expected = [f"{subfolder}/model.onnx", f"{subfolder}/nested/other.onnx"]
    filenames = [*expected, "model.onnx", f"{sibling}/model.onnx"]
    for filename in filenames:
        model_file = model_path / filename
        model_file.parent.mkdir(parents=True, exist_ok=True)
        model_file.touch()

    files = find_files_matching_pattern(model_path, r".*\.onnx$", glob_pattern="**/*.onnx", subfolder=subfolder)

    assert set(files) == {model_path / filename for filename in expected}


@pytest.mark.parametrize(("subfolder", "sibling"), [("onnx", "onnx-other"), ("v1.2", "v1x2")])
def test_find_files_matching_pattern_hub_subfolder(monkeypatch, subfolder, sibling):
    expected = [f"{subfolder}/model.onnx", f"{subfolder}/nested/other.onnx"]
    filenames = [*expected, "model.onnx", f"{sibling}/model.onnx"]
    monkeypatch.setattr(HfApi, "list_repo_files", lambda *args, **kwargs: filenames)

    files = find_files_matching_pattern("org/model", r".*\.onnx$", subfolder=subfolder)

    assert set(files) == {Path(filename) for filename in expected}


def test_find_files_matching_pattern_local_absolute_pattern(tmp_path):
    model_file = tmp_path / "model.onnx"
    model_file.touch()
    (tmp_path / "other.onnx").touch()

    files = find_files_matching_pattern(tmp_path, f"^{re.escape(str(model_file))}$")

    assert files == [model_file]
