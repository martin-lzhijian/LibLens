"""Allow single-library publications beyond Airflow."""

import sqlalchemy as sa
from alembic import op

revision = "0002_multi_library"
down_revision = "0001_corpus"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    for table in ("libraries", "snapshot_libraries"):
        checks = [
            check
            for check in inspector.get_check_constraints(table)
            if all(
                token in check["sqltext"]
                for token in ("library_slug", "package_name", "'airflow'", "'apache-airflow'")
            )
        ]
        if len(checks) != 1:
            raise RuntimeError(f"Expected one legacy Airflow check on {table}")
        op.drop_constraint(checks[0]["name"], table, type_="check")
        op.create_check_constraint(
            f"ck_{table}_library_slug",
            table,
            "library_slug ~ '^[a-z0-9]+(-[a-z0-9]+)*$'",
        )
        op.create_check_constraint(
            f"ck_{table}_package_name",
            table,
            "package_name ~ '^[A-Za-z0-9][A-Za-z0-9._-]*$'",
        )
    fetch_checks = [
        check
        for check in inspector.get_check_constraints("fetches")
        if all(token in check["sqltext"] for token in ("status", "attempt", "failure_position"))
    ]
    if len(fetch_checks) != 1:
        raise RuntimeError("Expected one legacy fetch outcome check")
    op.drop_constraint(fetch_checks[0]["name"], "fetches", type_="check")
    op.create_check_constraint(
        "fetches_check",
        "fetches",
        "(outcome = 'succeeded' AND status IS NOT NULL AND status >= 200 AND status < 300 AND final_url IS NOT NULL AND browser_config IS NOT NULL AND attempt IS NULL AND error IS NULL AND failure_position IS NULL) OR (outcome = 'failed' AND attempt IS NOT NULL AND attempt > 0 AND error IS NOT NULL AND failure_position IS NOT NULL AND failure_position >= 0 AND final_url IS NULL AND browser_config IS NULL)",
    )
    for table in (
        "libraries",
        "ingestion_runs",
        "artifacts",
        "fetches",
        "fetch_artifacts",
        "snapshots",
        "snapshot_libraries",
        "snapshot_pages",
        "snapshot_evidence",
        "documents",
        "passages",
    ):
        op.execute(
            f"CREATE OR REPLACE TRIGGER no_truncate_{table} BEFORE TRUNCATE ON {table} "
            "FOR EACH STATEMENT EXECUTE FUNCTION liblens_immutable()"
        )
    op.execute("""
CREATE OR REPLACE FUNCTION liblens_fetch_insert_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM fetches WHERE capture_id = NEW.capture_id) THEN RETURN NEW; END IF;
    PERFORM 1 FROM ingestion_runs WHERE run_id = NEW.run_id FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'foreign key requires a visible source run' USING ERRCODE = '23503';
    END IF;
    IF EXISTS (SELECT 1 FROM fetches WHERE run_id = NEW.run_id AND library_slug IS DISTINCT FROM NEW.library_slug) THEN
        RAISE EXCEPTION 'source run library mismatch';
    END IF;
    IF EXISTS (SELECT 1 FROM snapshots WHERE source_run_id = NEW.run_id AND state = 'published') THEN
        RAISE EXCEPTION 'immutable published source run membership';
    END IF;
    RETURN NEW;
END $$;

CREATE OR REPLACE FUNCTION liblens_complete_snapshot() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE s snapshots%ROWTYPE; d documents%ROWTYPE; page jsonb; block jsonb;
        expected integer; actual integer; source_run ingestion_runs%ROWTYPE; selected_library text;
BEGIN
    SELECT * INTO s FROM snapshots WHERE snapshot_id = NEW.snapshot_id;
    IF s.state != 'published' THEN
        RAISE EXCEPTION 'staging snapshot cannot commit';
    END IF;
    SELECT * INTO source_run FROM ingestion_runs WHERE run_id = s.source_run_id FOR UPDATE;
    IF source_run.operation != 'capture' OR source_run.outcome != 'succeeded' OR
       source_run.run_id IS DISTINCT FROM s.manifest #>> '{capture,run_id}' OR
       source_run.started_at IS DISTINCT FROM s.manifest #>> '{capture,started_at}' OR
       source_run.finished_at IS DISTINCT FROM s.manifest #>> '{capture,finished_at}' OR
       s.transform_config IS DISTINCT FROM s.manifest->'transform' THEN
        RAISE EXCEPTION 'source provenance differs from manifest';
    END IF;
    IF s.manifest->>'schema_version' IS DISTINCT FROM '1' OR
       jsonb_typeof(s.manifest->'files') IS DISTINCT FROM 'array' OR
       jsonb_array_length(s.manifest->'files') IS DISTINCT FROM 3 OR
       (SELECT count(DISTINCT value->>'name') FROM jsonb_array_elements(s.manifest->'files')) != 3 OR
       jsonb_typeof(s.manifest #> '{capture,captures}') IS DISTINCT FROM 'array' OR
       jsonb_typeof(s.manifest #> '{capture,failures}') IS DISTINCT FROM 'array' OR
       jsonb_typeof(s.manifest #> '{capture,evidence}') IS DISTINCT FROM 'array' OR
       s.transform_config IS DISTINCT FROM s.manifest #> '{capture,spec,transform}' THEN
        RAISE EXCEPTION 'invalid manifest configuration';
    END IF;
    selected_library := s.manifest #>> '{capture,spec,library,slug}';
    IF selected_library IS NULL OR selected_library = '' OR
       s.manifest->>'scope' IS DISTINCT FROM
           (CASE WHEN selected_library = 'airflow' THEN 'airflow-only' ELSE 'single-library' END) THEN
        RAISE EXCEPTION 'single-library publication scope required';
    END IF;
    SELECT count(*) INTO actual FROM snapshot_libraries WHERE snapshot_id = s.snapshot_id;
    IF actual != 1 THEN RAISE EXCEPTION 'one snapshot library required'; END IF;
    IF EXISTS (SELECT 1 FROM snapshot_libraries l WHERE l.snapshot_id = s.snapshot_id AND
               ((to_jsonb(l) - 'snapshot_id' - 'library_slug') || jsonb_build_object('slug', l.library_slug))
                  IS DISTINCT FROM s.manifest #> '{capture,spec,library}') THEN
        RAISE EXCEPTION 'library differs from manifest';
    END IF;
    IF EXISTS (
        SELECT 1 FROM snapshot_libraries sl JOIN libraries l USING (library_slug)
        WHERE sl.snapshot_id = s.snapshot_id AND sl.package_name IS DISTINCT FROM l.package_name
    ) THEN RAISE EXCEPTION 'library package differs from registered library'; END IF;
    IF EXISTS (
        SELECT 1 FROM fetches f WHERE f.run_id = s.source_run_id AND
        f.library_slug IS DISTINCT FROM selected_library
    ) THEN RAISE EXCEPTION 'source run library mismatch'; END IF;
    expected := jsonb_array_length(s.manifest #> '{capture,spec,pages}');
    IF expected IS NULL OR expected = 0 THEN RAISE EXCEPTION 'missing expected pages'; END IF;
    SELECT count(*) INTO actual FROM snapshot_pages WHERE snapshot_id = s.snapshot_id;
    IF actual != expected THEN RAISE EXCEPTION 'page inventory mismatch'; END IF;
    SELECT count(*) INTO actual FROM documents WHERE snapshot_id = s.snapshot_id;
    IF actual != expected THEN RAISE EXCEPTION 'document inventory mismatch'; END IF;
    FOR page IN SELECT value FROM jsonb_array_elements(s.manifest #> '{capture,spec,pages}') LOOP
        IF NOT EXISTS (SELECT 1 FROM snapshot_pages WHERE snapshot_id = s.snapshot_id AND page_key = page->>'key') THEN
            RAISE EXCEPTION 'expected page missing';
        END IF;
    END LOOP;
    IF EXISTS (
        SELECT 1 FROM snapshot_pages p
        LEFT JOIN LATERAL jsonb_array_elements(s.manifest #> '{capture,captures}') WITH ORDINALITY c(value, n)
          ON c.value->>'page_key' = p.page_key
        WHERE p.snapshot_id = s.snapshot_id AND
          (c.value IS NULL OR c.value->>'id' IS DISTINCT FROM p.capture_id OR p.position != c.n - 1)
    ) THEN RAISE EXCEPTION 'selected capture differs from manifest'; END IF;
    IF (SELECT count(*) FROM fetches WHERE run_id = s.source_run_id AND outcome = 'succeeded') != expected THEN
        RAISE EXCEPTION 'source capture inventory mismatch';
    END IF;
    IF EXISTS (
        SELECT 1 FROM snapshot_pages p JOIN fetches f ON f.capture_id = p.capture_id
        JOIN LATERAL jsonb_array_elements(s.manifest #> '{capture,captures}') c ON c->>'id' = f.capture_id
        WHERE p.snapshot_id = s.snapshot_id AND
        jsonb_build_object('id', f.capture_id, 'run_id', f.run_id, 'page_key', f.page_key,
          'requested_url', f.requested_url, 'final_url', f.final_url, 'retrieved_at', f.retrieved_at,
          'status', f.status, 'headers', to_jsonb(f.headers), 'browser', f.browser_config,
          'redirects', to_jsonb(f.redirects), 'diagnostics', f.diagnostics,
          'artifacts', COALESCE((SELECT jsonb_agg(jsonb_build_object(
            'artifact', jsonb_build_object('sha256', a.sha256, 'size', a.size),
            'role', u.role, 'label', u.label, 'ordinal', u.ordinal, 'media_type', u.media_type)
            ORDER BY u.position) FROM fetch_artifacts u JOIN artifacts a USING (sha256)
            WHERE u.capture_id = f.capture_id), '[]'::jsonb)) IS DISTINCT FROM c
    ) THEN RAISE EXCEPTION 'capture provenance differs from manifest'; END IF;
    IF COALESCE((SELECT jsonb_agg(jsonb_build_object(
        'run_id', f.run_id, 'page_key', f.page_key, 'requested_url', f.requested_url,
        'attempted_at', f.retrieved_at, 'attempt', f.attempt, 'error', f.error, 'status', f.status)
        ORDER BY f.failure_position) FROM fetches f
        WHERE f.run_id = s.source_run_id AND f.outcome = 'failed'), '[]'::jsonb)
        IS DISTINCT FROM s.manifest #> '{capture,failures}' THEN
        RAISE EXCEPTION 'source failure provenance differs from manifest';
    END IF;
    IF COALESCE((SELECT jsonb_agg(jsonb_build_object(
        'artifact', jsonb_build_object('sha256', a.sha256, 'size', a.size),
        'role', e.role, 'label', e.label, 'ordinal', e.ordinal, 'media_type', e.media_type)
        ORDER BY e.position) FROM snapshot_evidence e JOIN artifacts a USING (sha256)
        WHERE e.snapshot_id = s.snapshot_id), '[]'::jsonb)
        IS DISTINCT FROM s.manifest #> '{capture,evidence}' THEN
        RAISE EXCEPTION 'evidence differs from manifest';
    END IF;
    FOR d IN SELECT * FROM documents WHERE snapshot_id = s.snapshot_id LOOP
        IF d.library_slug IS DISTINCT FROM selected_library THEN
            RAISE EXCEPTION 'document library mismatch';
        END IF;
        IF NOT EXISTS (SELECT 1 FROM fetches f WHERE f.capture_id = d.capture_id AND
            f.outcome = 'succeeded' AND f.run_id = s.source_run_id AND
            f.library_slug = d.library_slug AND
            f.requested_url = d.source_url AND f.final_url = d.final_url) THEN
            RAISE EXCEPTION 'document URL or source run mismatch';
        END IF;
        IF (SELECT count(*) FROM fetch_artifacts WHERE capture_id = d.capture_id AND role = 'response') != 1 OR
           (SELECT count(*) FROM fetch_artifacts WHERE capture_id = d.capture_id AND role = 'rendered') != 1 THEN
            RAISE EXCEPTION 'missing required capture artifact';
        END IF;
        SELECT value INTO page FROM jsonb_array_elements(s.manifest #> '{capture,spec,pages}')
            WHERE value->>'key' = d.page_key;
        IF EXISTS ((SELECT value->>'label' FROM jsonb_array_elements(page->'interactions'))
                   EXCEPT (SELECT label FROM fetch_artifacts WHERE capture_id = d.capture_id AND role = 'variant')) OR
           EXISTS ((SELECT label FROM fetch_artifacts WHERE capture_id = d.capture_id AND role = 'variant')
                   EXCEPT (SELECT value->>'label' FROM jsonb_array_elements(page->'interactions'))) THEN
            RAISE EXCEPTION 'variant inventory mismatch';
        END IF;
        FOR block IN SELECT jsonb_path_query(d.blocks, 'strict $.** ? (@.source_sha256 != null)') LOOP
            IF NOT EXISTS (SELECT 1 FROM fetch_artifacts WHERE capture_id = d.capture_id AND
                role IN ('rendered', 'variant') AND sha256 = block->>'source_sha256') THEN
                RAISE EXCEPTION 'block source not a rendered capture artifact';
            END IF;
        END LOOP;
        IF EXISTS (SELECT 1 FROM jsonb_array_elements(d.blocks) WITH ORDINALITY b(value, n)
                   WHERE (b.value->>'ordinal')::integer != b.n - 1) THEN
            RAISE EXCEPTION 'block ordinal gap';
        END IF;
        SELECT count(*) INTO actual FROM passages WHERE snapshot_id = s.snapshot_id AND document_id = d.document_id;
        IF actual = 0 OR EXISTS (
            SELECT 1 FROM passages WHERE snapshot_id = s.snapshot_id AND document_id = d.document_id
            AND (ordinal >= actual OR block_end > d.block_count)
        ) THEN RAISE EXCEPTION 'passage ordinal or range invalid'; END IF;
        IF EXISTS (
            SELECT 1 FROM jsonb_array_elements(d.blocks) WITH ORDINALITY b(value, n)
            WHERE b.value->>'kind' != 'heading' AND
            (SELECT count(*) FROM passages p WHERE p.snapshot_id = s.snapshot_id AND
             p.document_id = d.document_id AND p.block_start <= b.n - 1 AND p.block_end > b.n - 1) != 1
        ) THEN RAISE EXCEPTION 'content block coverage mismatch'; END IF;
    END LOOP;
    FOR page IN SELECT value FROM jsonb_array_elements(s.manifest->'files') LOOP
        CASE page->>'name'
            WHEN 'libraries.jsonl' THEN SELECT count(*) INTO actual FROM snapshot_libraries WHERE snapshot_id = s.snapshot_id;
            WHEN 'documents.jsonl' THEN SELECT count(*) INTO actual FROM documents WHERE snapshot_id = s.snapshot_id;
            WHEN 'passages.jsonl' THEN SELECT count(*) INTO actual FROM passages WHERE snapshot_id = s.snapshot_id;
            ELSE RAISE EXCEPTION 'unknown manifest file';
        END CASE;
        IF actual != (page->>'count')::integer THEN RAISE EXCEPTION 'manifest count mismatch'; END IF;
    END LOOP;
    IF (SELECT count(*) FROM snapshot_evidence WHERE snapshot_id = s.snapshot_id) !=
       jsonb_array_length(s.manifest #> '{capture,evidence}') THEN
        RAISE EXCEPTION 'evidence inventory mismatch';
    END IF;
    RETURN NULL;
END $$;
""")


def downgrade() -> None:
    raise RuntimeError("Destructive corpus downgrade is intentionally unsupported")
