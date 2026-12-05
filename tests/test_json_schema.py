from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import unittest
from unittest.mock import patch

try:
    from jsonschema import Draft7Validator
except ImportError:
    Draft7Validator = None

from core.config.json_schema import get_json_schema
from core.register.registryhub import RegistryHub
from tools.component_catalog import main


@unittest.skipIf(Draft7Validator is None, 'JSON Schema 验证测试需要可选依赖 jsonschema')
class JsonSchemaTests(unittest.TestCase):
    def setUp(self):
        self.hub = RegistryHub()

        @self.hub.model.register('Example.v1')
        class Model:
            def __init__(self, width, dropout=0.0):
                raise AssertionError('Schema 生成不能创建模型')

        @self.hub.model.register('Flexible')
        def flexible(**kwargs):
            raise AssertionError('Schema 生成不能调用工厂')

        @self.hub.model.register('Invalid')
        def invalid(required, /):
            raise AssertionError('Schema 生成不能调用工厂')

        @self.hub.task.register('Train')
        class Task:
            def __init__(self, ctx, *, hook_manager, epochs=1, **kwargs):
                raise AssertionError('Schema 生成不能创建任务')

        self.schema = get_json_schema(discover=False, register_hub=self.hub)
        Draft7Validator.check_schema(self.schema)
        self.validator = Draft7Validator(self.schema)
        self.config = {
            'mate': {'seed': 42, 'experiment': 'example', 'lr': 0.001},
            'task': {'type': 'Train'},
            'model': {'type': 'Example.v1', 'params': {'width': 128}},
        }

    def test_valid_shapes_case_insensitivity_defaults_and_references(self):
        self.validator.validate(self.config)
        config = deepcopy(self.config)
        config['MODEL'] = config.pop('model')
        config['MODEL']['type'] = 'EXAMPLE.V1'
        config['MODEL']['name'] = None
        config['MODEL']['params']['width'] = '@lr'
        self.validator.validate(config)
        config['MODEL'] = [config['MODEL'], {'type': 'Flexible', 'params': {
            'nested': {'items': ['@model', {'lr': '@lr'}]},
        }}]
        config['task']['params'] = {'epochs': '@epochs', 'custom': True}
        self.validator.validate(config)
        config['MODEL'] = []
        self.validator.validate(config)
        del config['MODEL']
        self.validator.validate(config)
        json.dumps(self.schema, allow_nan=False)

    def test_reject_invalid_fields_and_constructor_arguments(self):
        changes = [
            (('task', 'name'), 'invalid'),
            (('task', 'params'), {'context': '@ctx'}),
            (('task', 'params'), {'hook_manager': '@manager'}),
            (('task', 'params'), {'ctx': '@ctx'}),
            (('model', 'type'), 'Unknown'),
            (('model', 'type'), 'ExampleXv1'),
            (('model', 'type'), 'Example.v1\n'),
            (('model', 'name'), '   '),
            (('model', 'name'), 'task'),
            (('model', 'param'), {}),
            (('model', 'params'), None),
            (('model', 'params'), []),
            (('model', 'params'), {}),
            (('model', 'params'), {'width': 128, 'dropuot': 0.1}),
            (('mate', 'seed'), True),
            (('mate', 'seed'), -1),
            (('mate', 'seed'), 2**32),
            (('mate', 'experiment'), '\t'),
            (('mate', 'MODEL'), 'conflict'),
            (('mate', '_memory'), {}),
            (('mate', ' '), 1),
            (('unregistered_scope',), {'type': 'Example.v1'}),
            (('task',), [{'type': 'Train'}]),
            (('model',), {'type': 'Invalid', 'params': {'required': 1}}),
        ]
        for path, value in changes:
            with self.subTest(path=path, value=value):
                config = deepcopy(self.config)
                parent = config
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                self.assertFalse(self.validator.is_valid(config))

    def test_required_fields_cannot_be_omitted(self):
        for path in [('mate',), ('task',), ('mate', 'seed'), ('mate', 'experiment'),
                     ('task', 'type'), ('model', 'type'), ('model', 'params')]:
            with self.subTest(path=path):
                config = deepcopy(self.config)
                parent = config
                for key in path[:-1]:
                    parent = parent[key]
                del parent[path[-1]]
                self.assertFalse(self.validator.is_valid(config))

    def test_new_registrations_appear_after_regeneration(self):
        config = deepcopy(self.config)
        config['model'] = {'type': 'NewModel'}
        self.assertFalse(self.validator.is_valid(config))
        self.hub.model.register('NewModel')(lambda: None)
        updated = get_json_schema(discover=False, register_hub=self.hub)
        Draft7Validator(updated).validate(config)

    def test_required_task_params_and_injected_arguments(self):
        @self.hub.task.register('WithModel')
        class Task:
            def __init__(self, context, model, hook_manager):
                raise AssertionError('不能创建任务')

        validator = Draft7Validator(get_json_schema(discover=False, register_hub=self.hub))
        config = deepcopy(self.config)
        config['task'] = {'type': 'WithModel'}
        self.assertFalse(validator.is_valid(config))
        config['task']['params'] = {'model': '@model'}
        validator.validate(config)

    def test_empty_registry_produces_valid_schema_without_task_options(self):
        schema = get_json_schema(discover=False, register_hub=RegistryHub())
        Draft7Validator.check_schema(schema)
        self.assertFalse(Draft7Validator(schema).is_valid(self.config))


class JsonSchemaCliTests(unittest.TestCase):
    def test_cli_exports_json_schema(self):
        schema = get_json_schema(discover=False, register_hub=RegistryHub())
        output = io.StringIO()
        with patch('tools.component_catalog.get_json_schema', return_value=schema), \
                redirect_stdout(output):
            self.assertEqual(main(['json-schema']), 0)
        self.assertEqual(json.loads(output.getvalue()), schema)


if __name__ == '__main__':
    unittest.main()
