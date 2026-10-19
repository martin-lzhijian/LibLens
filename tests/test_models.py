import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from liblens.models import SourceSpec, canonical, identify, load_sources


def test_canonical_json_preserves_unicode_and_orders_keys():
    assert canonical({'z': '中文', 'a': [2, 1]}) == b'{"a":[2,1],"z":"\xe4\xb8\xad\xe6\x96\x87"}'
    assert identify('a', {'b': 1}) != identify('b', {'b': 1})
    with pytest.raises(ValueError):
        canonical({'bad': float('nan')})


def test_load_typed_sources():
    spec = load_sources(Path('sources/libraries.toml'))
    assert spec.transform.parser_version
    assert len(spec.pages) == 9
    assert json.loads(canonical(spec))['library']['slug'] == 'airflow'
    with pytest.raises(ValidationError):
        spec.library.slug = 'luigi'


def test_inventory_rejects_duplicates_and_escape():
    data = load_sources(Path('sources/libraries.toml')).model_dump()
    data['pages'] = [data['pages'][0], data['pages'][0]]
    with pytest.raises(ValidationError, match='Duplicate'):
        SourceSpec.model_validate(data)
    data['pages'] = [{**data['pages'][0], 'path': '../other.html'}]
    with pytest.raises(ValidationError):
        SourceSpec.model_validate(data)
