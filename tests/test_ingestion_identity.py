from pathlib import Path

import pytest

from liblens.crawl import CaptureError
from liblens.ingestion import ingest
from liblens.models import CaptureFailure, load_sources


@pytest.mark.asyncio
async def test_failed_ingest_audits_selected_library(tmp_path, monkeypatch):
    import liblens.ingestion as ingestion
    import liblens.storage as storage

    source = load_sources(Path('sources/libraries.toml'))
    source = source.model_copy(update={'library': source.library.model_copy(update={'slug': 'scrapy', 'package_name': 'Scrapy'})})
    failure = CaptureFailure(run_id='failure-fixture', page_key='overview', requested_url='https://docs.scrapy.org/en/latest/', attempted_at='2026-10-20T00:00:00+00:00', attempt=1, error='robots unavailable')
    recorded = []

    async def fail_capture(**kwargs):
        raise CaptureError(failure.run_id, failure.attempted_at, (failure,))

    monkeypatch.setattr(ingestion, 'load_sources', lambda path: source)
    monkeypatch.setattr(ingestion, 'crawl', fail_capture)
    monkeypatch.setattr(storage, 'record_capture_failure', lambda *args, **kwargs: recorded.append((args, kwargs)))
    with pytest.raises(CaptureError):
        await ingest(sources=Path('unused.toml'), data_dir=tmp_path, database_url='unused')
    assert recorded[0][1]['library_slug'] == 'scrapy'
    assert recorded[0][1]['package_name'] == 'Scrapy'
    assert recorded[0][0][2] == (failure,)
    assert not (tmp_path / 'bundles').exists()
