from unittest import TestCase

from transformers import BartConfig

from optimum.utils.input_generators import BartDummyTextInputGenerator
from optimum.utils.normalized_config import NormalizedConfigManager


class BartDummyPaddingSideTest(TestCase):
    def test_left_padding(self):
        normalized_config = NormalizedConfigManager.get_normalized_config_class("bart")(BartConfig())
        generator = BartDummyTextInputGenerator("feature-extraction", normalized_config, padding_side="left")

        mask = generator.generate("attention_mask")

        self.assertTrue((mask[:, 0] == 0).all())
        self.assertTrue((mask[:, -1] == 1).all())
