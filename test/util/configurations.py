import unittest

from src.util.experiment.config import Config
import json


class ConfigurationTestSuite(unittest.TestCase):
    """
    Test set to verify that configuration schema matches that of the dataclasses used in
    the implementation.
    """

    # TODO: Fix this for packaging the thing.
    DEFAULT_CONFIG_PATH: str = "../config/default.maml.json"

    def test_smoke_schema(self):
        with open(self.DEFAULT_CONFIG_PATH, 'r') as f:
            file_content = f.read().strip()
        parsed = Config.from_json(file_content)
        parsed_schema = Config.schema().loads(file_content)
        self.assertEqual(parsed, parsed_schema)

    def test_smoke_json(self):
        with open(self.DEFAULT_CONFIG_PATH, 'r') as f:
            file_content = f.read().strip()
        parsed = Config.from_json(file_content).to_dict()

        parsed_schema = json.loads(file_content)
        self.assertEqual(parsed, parsed_schema)
