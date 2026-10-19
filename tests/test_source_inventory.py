import tomllib
from pathlib import Path
from urllib.parse import urljoin, urlsplit


def test_inventory_is_pinned_and_airflow_only():
    spec = tomllib.loads(Path('sources/libraries.toml').read_text())
    library = spec['library']
    assert library['slug'] == 'airflow'
    assert library['package_name'] == 'apache-airflow'
    assert library['version'] == '3.3.2'
    root = library['official_url']
    assert '/stable/' not in root
    urls = [urljoin(root, page['path']) for page in spec['pages']]
    assert len(urls) == len(set(urls)) == 9
    assert len({page['key'] for page in spec['pages']}) == 9
    for page, url in zip(spec['pages'], urls, strict=True):
        assert urlsplit(url).hostname == 'airflow.apache.org'
        assert urlsplit(url).path.startswith('/docs/apache-airflow/3.3.2/')
        assert page['expected_markers']
        assert page['purpose']
    assert library['license_url'] in urls
    assert {'dags', 'tasks', 'cron', 'quick-start'} <= {page['key'] for page in spec['pages']}
