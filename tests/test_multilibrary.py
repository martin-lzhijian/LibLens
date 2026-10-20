from pathlib import Path

import pytest

from liblens.artifacts import (
    IntegrityError,
    file_digests,
    load_bundle,
    record_files,
    validate_corpus,
)
from liblens.ingestion import compile_capture
from liblens.models import LibrarySpec, SnapshotManifest, canonical, load_sources

GOLDEN = Path('tests/fixtures/airflow-golden/4083b76c5daca9485674011ea58b63e87efcb383a436b84b129c34f81cf2f0f4')


def test_pre_expansion_airflow_bytes_are_unchanged():
    original = load_bundle(GOLDEN)
    rebuilt = compile_capture(original.manifest.capture, GOLDEN)
    assert rebuilt.snapshot_id == GOLDEN.name
    assert canonical(rebuilt.manifest) + b'\n' == (GOLDEN / 'manifest.json').read_bytes()
    for name, body in record_files(rebuilt).items():
        assert body == (GOLDEN / name).read_bytes()


def test_library_identity_isolates_matching_page_keys():
    original = load_bundle(GOLDEN)
    capture = original.manifest.capture
    library = capture.spec.library.model_copy(update={'slug': 'scrapy', 'package_name': 'Scrapy'})
    changed = capture.model_copy(update={'spec': capture.spec.model_copy(update={'library': library})})
    other = compile_capture(changed, GOLDEN)
    assert other.manifest.scope == 'single-library'
    assert other.documents[0].library_slug == 'scrapy'
    assert other.documents[0].id != original.documents[0].id
    assert other.passages[0].id != original.passages[0].id


def test_cross_library_documents_are_rejected():
    original = load_bundle(GOLDEN)
    altered = original.model_copy(update={'documents': (original.documents[0].model_copy(update={'library_slug': 'scrapy'}),)})
    altered = altered.model_copy(update={'manifest': altered.manifest.model_copy(update={'files': file_digests(record_files(altered))})})
    with pytest.raises(IntegrityError, match='library'):
        validate_corpus(altered)


@pytest.mark.parametrize('slug', ['airflow', 'scrapy', 'pymupdf', 'lancedb', 'spacy'])
def test_registry_selects_its_own_library(slug):
    from liblens.cli import parser, selected_spec
    args = parser().parse_args(['crawl', '--library', slug])
    assert selected_spec(args).library.slug == slug


def test_extraction_requires_explicit_library_identity():
    import inspect

    from liblens.extract import extract_document
    assert inspect.signature(extract_document).parameters['library_slug'].default is inspect.Parameter.empty


@pytest.mark.parametrize('slug', ['pymupdf', 'lancedb', 'spacy'])
def test_rolling_sites_cannot_claim_a_pinned_release(tmp_path, slug):
    path = tmp_path / 'source.toml'
    body = Path(f'sources/{slug}.toml').read_text()
    path.write_text(body.replace('version = "rolling-2026-10-20"', 'version = "3.7.0"'))
    with pytest.raises(ValueError, match='rolling'):
        load_sources(path)


def test_official_source_rejects_off_origin_redirect(tmp_path):
    path = tmp_path / 'source.toml'
    body = Path('sources/scrapy.toml').read_text()
    path.write_text(body + '\nallowed_redirect_urls = ["https://example.org/escape"]\n')
    with pytest.raises(ValueError, match='redirect escapes'):
        load_sources(path)


def test_library_package_must_be_explicit():
    data = load_bundle(GOLDEN).manifest.capture.spec.library.model_dump(mode='json')
    data['slug'] = 'scrapy'
    del data['package_name']
    with pytest.raises(ValueError, match='package_name'):
        LibrarySpec.model_validate(data)


def test_airflow_scope_must_match_replay():
    data = load_bundle(GOLDEN).manifest.model_dump(mode='json')
    data['scope'] = 'single-library'
    with pytest.raises(ValueError, match='airflow-only'):
        SnapshotManifest.model_validate(data)


def test_airflow_scope_cannot_describe_another_library():
    data = load_bundle(GOLDEN).manifest.model_dump(mode='json')
    data['capture']['spec']['library']['slug'] = 'scrapy'
    with pytest.raises(ValueError, match='airflow-only'):
        SnapshotManifest.model_validate(data)


@pytest.mark.parametrize('url', [
    'http://airflow.apache.org/docs/apache-airflow/3.3.2/',
    'https://airflow.apache.org.attacker.test/docs/apache-airflow/3.3.2/',
    'https://docs.scrapy.org/en/latest/',
])
def test_production_source_rejects_wrong_origin(tmp_path, url):
    source = tmp_path / 'source.toml'
    source.write_text(Path('sources/libraries.toml').read_text().replace('https://airflow.apache.org/docs/apache-airflow/3.3.2/', url))
    with pytest.raises(ValueError, match='official HTTPS'):
        load_sources(source)
