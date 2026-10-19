from __future__ import annotations

import pytest
from test_crawl import Site, spec_for

from liblens.ingestion import compile_capture
from liblens.models import Interaction

pytestmark = pytest.mark.browser


async def test_browser_interaction_snapshot_can_be_processed(tmp_path):
    from liblens.crawl import capture_sources

    site = Site()
    try:
        site.page('''<p>Shared text.</p><button id="switch" onclick="document.querySelector('#example').innerHTML='<pre>second example</pre>'">Switch</button><div id="example"><pre>first example</pre></div>''')
        interaction = Interaction(label='second', control_selector='#switch', ready_selector='#example', region_selector='#example', expected_markers=('second example',))
        spec = spec_for(site, interactions=(interaction,))
        capture, _ = await capture_sources(spec, data_dir=tmp_path)
        corpus = compile_capture(capture, tmp_path)
        text = '\n'.join(p.text for p in corpus.passages)
        assert 'first example' in text
        assert 'second example' in text
        assert text.count('Shared text.') == 1
    finally:
        site.close()
