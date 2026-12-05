"""将注册目录导出为编辑器可用的 JSON Schema；不替代运行时配置检查。"""

import json
import re

from core.config.schema import RUNTIME_NAMES
from core.register.catalog import get_catalog


def _name_pattern(name):
    # 不使用 (?i)，以兼容编辑器使用的 JavaScript 正则表达式。
    letters = [f'[{char.lower()}{char.upper()}]' if char.isascii() and char.isalpha()
               else re.escape(char) for char in name]
    # $ 允许末尾换行；注册表查找要求整个名字精确匹配。
    return '^' + ''.join(letters) + r'$(?![\s\S])'


def _ref(name):
    return {'$ref': '#/definitions/' + name.replace('~', '~0').replace('/', '~1')}


def _component_schema(component):
    task = component['scope'] == 'task'
    params = {
        'type': 'object',
        'description': '构造参数；支持 @名称 引用。参数值类型和范围由组件检查。',
        'properties': {},
        'additionalProperties': component['accepts_extra_params'],
    }
    for field in component['params']:
        description = '必填构造参数，无默认值。' if field['required'] else '可省略，使用构造默认值。'
        if field['annotation']:
            description += f" Python 类型标注：{field['annotation']}（仅提示）。"
        value = {'description': description}
        if field['default_serializable']:
            value['default'] = field['default']
            default_text = json.dumps(field['default'], ensure_ascii=False, allow_nan=False)
            value['description'] += f' 默认值：{default_text}。'
        elif 'default_repr' in field:
            value['description'] += f" 默认值：{field['default_repr']}。"
        params['properties'][field['name']] = value
    if component['required']:
        params['required'] = component['required']
    if task:
        injected = {'context', 'hook_manager'} | {
            item['name'] for item in component['injected_params']
            if item['kind'] in ('POSITIONAL_OR_KEYWORD', 'KEYWORD_ONLY')
        }
        params['propertyNames'] = {'not': {'enum': sorted(injected)}}
    result = {
        'title': component['type'],
        'type': 'object',
        'properties': {
            'type': {
                'type': 'string',
                'pattern': _name_pattern(component['type']),
                'default': component['type'],
                'description': '已注册的组件类型，忽略大小写。',
            },
            'params': params,
        },
        'required': ['type'] + (['params'] if component['required'] else []),
        'additionalProperties': False,
    }
    if not task:
        result['properties']['name'] = {
            'description': '实例名称，区分大小写。省略或为 null 时：单组件取注册域名，列表项取 type。',
            'anyOf': [
                {'type': 'string', 'pattern': r'\S', 'not': {'enum': sorted(RUNTIME_NAMES)}},
                {'type': 'null'},
            ],
        }
    if not component['configurable']:
        result['description'] = '不能通过配置构造：' + '；'.join(component['issues'])
        result['not'] = {}
    return result


def get_json_schema(*, discover=True, register_hub=None):
    """读取真实构造签名生成 Draft 7 Schema，不实例化组件或求值类型标注。"""
    catalog = get_catalog(discover=discover, register_hub=register_hub)
    scopes = [item['scope'] for item in catalog['scopes']]
    definitions = {}
    reserved = sorted(set(scopes) | RUNTIME_NAMES)
    properties = {
        'mate': {
            'type': 'object',
            'description': '实验元数据；除 seed 和 experiment 外，可添加不与注册域或保留名冲突的字段。',
            'properties': {
                'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2**32 - 1},
                'experiment': {'type': 'string', 'pattern': r'\S'},
            },
            'required': ['seed', 'experiment'],
            'propertyNames': {
                'type': 'string', 'pattern': r'\S',
                'not': {'anyOf': [{'pattern': _name_pattern(name)} for name in reserved]},
            },
            'additionalProperties': True,
        },
        'task': _ref('component:task'),
    }
    patterns = {}
    # 无任务注册时，仍生成有效 Schema，但任何 task 都不能通过。
    definitions['component:task'] = False
    for item in catalog['scopes']:
        scope = item['scope']
        definitions[f'component:{scope}'] = {
            'oneOf': [_component_schema(component) for component in item['types']],
        }
        if scope in ('mate', 'task'):
            continue
        definitions[f'scope:{scope}'] = {
            'description': '一个组件字典或组件字典列表。',
            'anyOf': [
                _ref(f'component:{scope}'),
                {'type': 'array', 'items': _ref(f'component:{scope}')},
            ],
        }
        properties[scope] = _ref(f'scope:{scope}')
        patterns[_name_pattern(scope)] = _ref(f'scope:{scope}')
    return {
        '$schema': 'http://json-schema.org/draft-07/schema#',
        'title': 'Deeplatform 实验配置',
        'description': '由 python -m tools.component_catalog json-schema 生成。新增组件或修改构造参数后请重新生成。'
                       '引用解析、名称冲突、依赖环和组件业务约束仍由运行时检查。',
        'type': 'object',
        'properties': properties,
        'patternProperties': patterns,
        'required': ['mate', 'task'],
        'additionalProperties': False,
        'definitions': definitions,
    }
