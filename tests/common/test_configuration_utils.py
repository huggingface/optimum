# coding=utf-8
# Copyright 2021 HuggingFace Inc.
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
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from huggingface_hub import login
from transformers.testing_utils import TOKEN, TemporaryHubRepo, is_staging_test

from optimum.configuration_utils import BaseConfig


class FakeConfig(BaseConfig):
    CONFIG_NAME = "fake_config.json"
    FULL_CONFIGURATION_FILE = "fake_config.json"

    def __init__(self, attribute=1, **kwargs):
        self.attribute = attribute
        super().__init__(**kwargs)


class ConfigTester(unittest.TestCase):
    def test_load_latest_compatible_configuration_file(self):
        with tempfile.TemporaryDirectory() as tmpdirname:
            root = Path(tmpdirname)
            attributes = {"fake_config.1.10.json": 10, "fake_config.2.0.json": 20, "fake_config.1.9.json": 9}
            (root / FakeConfig.CONFIG_NAME).write_text(
                json.dumps({"configuration_files": [*attributes, "fake_config_backup.json"]})
            )
            for filename, attribute in attributes.items():
                (root / filename).write_text(json.dumps({"attribute": attribute}))

            with patch("optimum.configuration_utils.__version__", "1.11"):
                self.assertEqual(FakeConfig.from_pretrained(root).attribute, 10)

    def test_configuration_file_fallback(self):
        files = ["other_fake_config.1.0.json", "fake_config.json", "fake_config.2.0.json", "fake_config_backup.json"]
        with patch("optimum.configuration_utils.__version__", "2.0rc1"):
            self.assertEqual(FakeConfig.get_configuration_file(files), FakeConfig.CONFIG_NAME)

    def test_configuration_file_without_version_separator(self):
        with tempfile.TemporaryDirectory() as tmpdirname:
            root = Path(tmpdirname)
            filename = "variants/fake_config1.10.json"
            (root / "variants").mkdir()
            (root / filename).write_text(json.dumps({"attribute": 10}))
            (root / FakeConfig.CONFIG_NAME).write_text(json.dumps({"configuration_files": [filename]}))

            with patch("optimum.configuration_utils.__version__", "1.10"):
                self.assertEqual(FakeConfig.from_pretrained(root).attribute, 10)

    def test_create_and_test_config_from_and_save_pretrained(self):
        config_first = FakeConfig(attribute=10)

        with tempfile.TemporaryDirectory() as tmpdirname:
            config_first.save_pretrained(tmpdirname)
            config_second = FakeConfig.from_pretrained(tmpdirname)

        self.assertEqual(config_second.to_dict(), config_first.to_dict())


@is_staging_test
class ConfigPushToHubTester(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        login(token=TOKEN)

    def test_push_to_hub(self):
        config = FakeConfig(attribute=15)

        with TemporaryHubRepo(token=TOKEN) as tmp_repo:
            config.push_to_hub(tmp_repo.repo_id, token=TOKEN)

            new_config = FakeConfig.from_pretrained(tmp_repo.repo_id, token=TOKEN)
            for k, v in config.to_dict().items():
                if k != "optimum_version" and k != "transformers_version":
                    self.assertEqual(v, getattr(new_config, k))

    def test_push_to_hub_in_organization(self):
        config = FakeConfig(attribute=15)

        with TemporaryHubRepo(namespace="valid_org", token=TOKEN) as tmp_repo:
            config.push_to_hub(tmp_repo.repo_id, token=TOKEN)
            new_config = FakeConfig.from_pretrained(tmp_repo.repo_id, token=TOKEN)
            for k, v in config.to_dict().items():
                if k != "optimum_version" and k != "transformers_version":
                    self.assertEqual(v, getattr(new_config, k))
