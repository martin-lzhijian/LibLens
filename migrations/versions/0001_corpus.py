"""Create immutable Airflow corpus publication schema."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

metadata = sa.MetaData()

libraries = sa.Table(
    "libraries",
    metadata,
    sa.Column("library_slug", sa.Text, primary_key=True),
    sa.Column("package_name", sa.Text, nullable=False, unique=True),
    sa.CheckConstraint("library_slug = 'airflow' AND package_name = 'apache-airflow'"),
)
ingestion_runs = sa.Table(
    "ingestion_runs",
    metadata,
    sa.Column("run_id", sa.Text, primary_key=True),
    sa.Column("operation", sa.Text, nullable=False),
    sa.Column("started_at", sa.Text, nullable=False),
    sa.Column("finished_at", sa.Text),
    sa.Column("outcome", sa.Text, nullable=False),
    sa.Column("snapshot_id", sa.Text),
    sa.Column("diagnostics", JSONB, nullable=False),
    sa.CheckConstraint("operation IN ('capture', 'import')"),
    sa.CheckConstraint("outcome IN ('running', 'succeeded', 'failed')"),
    sa.CheckConstraint("operation != 'capture' OR outcome != 'running'"),
)
artifacts = sa.Table(
    "artifacts",
    metadata,
    sa.Column("sha256", sa.Text, primary_key=True),
    sa.Column("size", sa.BigInteger, nullable=False),
    sa.Column("relative_path", sa.Text, nullable=False, unique=True),
    sa.CheckConstraint("sha256 ~ '^[0-9a-f]{64}$' AND size >= 0"),
    sa.CheckConstraint("relative_path = 'raw/sha256/' || left(sha256, 2) || '/' || sha256"),
)
fetches = sa.Table(
    "fetches",
    metadata,
    sa.Column("capture_id", sa.Text, primary_key=True),
    sa.Column("run_id", sa.Text, sa.ForeignKey("ingestion_runs.run_id"), nullable=False),
    sa.Column("library_slug", sa.Text, sa.ForeignKey("libraries.library_slug"), nullable=False),
    sa.Column("page_key", sa.Text, nullable=False),
    sa.Column("outcome", sa.Text, nullable=False),
    sa.Column("requested_url", sa.Text, nullable=False),
    sa.Column("final_url", sa.Text),
    sa.Column("retrieved_at", sa.Text, nullable=False),
    sa.Column("status", sa.Integer),
    sa.Column("headers", ARRAY(sa.Text, dimensions=2), nullable=False),
    sa.Column("browser_config", JSONB(none_as_null=True)),
    sa.Column("redirects", ARRAY(sa.Text), nullable=False),
    sa.Column("diagnostics", JSONB, nullable=False),
    sa.Column("attempt", sa.Integer),
    sa.Column("error", sa.Text),
    sa.Column("failure_position", sa.Integer),
    sa.UniqueConstraint("capture_id", "library_slug", "page_key", "outcome"),
    sa.UniqueConstraint("run_id", "failure_position"),
    sa.CheckConstraint("outcome IN ('succeeded', 'failed')"),
    sa.CheckConstraint(
        "(outcome = 'succeeded' AND status IS NOT NULL AND status >= 200 AND status < 300 AND final_url IS NOT NULL AND browser_config IS NOT NULL AND attempt IS NULL AND error IS NULL AND failure_position IS NULL) OR (outcome = 'failed' AND attempt IS NOT NULL AND attempt > 0 AND error IS NOT NULL AND failure_position IS NOT NULL AND failure_position >= 0 AND final_url IS NULL AND browser_config IS NULL)"
    ),
)
sa.Index("ix_fetches_run_id", fetches.c.run_id)
fetch_artifacts = sa.Table(
    "fetch_artifacts",
    metadata,
    sa.Column("capture_id", sa.Text, sa.ForeignKey("fetches.capture_id"), primary_key=True),
    sa.Column("position", sa.Integer, primary_key=True),
    sa.Column("sha256", sa.Text, sa.ForeignKey("artifacts.sha256"), nullable=False),
    sa.Column("role", sa.Text, nullable=False),
    sa.Column("label", sa.Text, nullable=False),
    sa.Column("ordinal", sa.Integer, nullable=False),
    sa.Column("media_type", sa.Text, nullable=False),
    sa.UniqueConstraint("capture_id", "role", "label"),
    sa.UniqueConstraint("capture_id", "ordinal"),
    sa.CheckConstraint("position >= 0 AND ordinal >= 0"),
    sa.CheckConstraint("role IN ('response', 'rendered', 'variant', 'robots')"),
    sa.CheckConstraint("role != 'rendered' OR label = 'primary'"),
)
sa.Index("ix_fetch_artifacts_sha256", fetch_artifacts.c.sha256)
for role in ("response", "rendered"):
    sa.Index(
        f"uq_fetch_{role}",
        fetch_artifacts.c.capture_id,
        unique=True,
        postgresql_where=fetch_artifacts.c.role == role,
    )

snapshots = sa.Table(
    "snapshots",
    metadata,
    sa.Column("snapshot_id", sa.Text, primary_key=True),
    sa.Column("manifest", JSONB, nullable=False),
    sa.Column("transform_config", JSONB, nullable=False),
    sa.Column(
        "source_run_id",
        sa.Text,
        sa.ForeignKey("ingestion_runs.run_id", deferrable=True, initially="DEFERRED"),
        nullable=False,
    ),
    sa.Column("state", sa.Text, nullable=False),
    sa.CheckConstraint("snapshot_id ~ '^[0-9a-f]{64}$'"),
    sa.CheckConstraint("state IN ('staging', 'published')"),
)
snapshot_libraries = sa.Table(
    "snapshot_libraries",
    metadata,
    sa.Column("snapshot_id", sa.Text, sa.ForeignKey("snapshots.snapshot_id"), primary_key=True),
    sa.Column("library_slug", sa.Text, sa.ForeignKey("libraries.library_slug"), primary_key=True),
    *[
        sa.Column(name, sa.Text, nullable=False)
        for name in (
            "package_name",
            "name",
            "description",
            "category",
            "version",
            "official_url",
            "license_name",
            "license_url",
            "license_evidence",
            "attribution",
        )
    ],
    sa.Column("capability_tags", ARRAY(sa.Text), nullable=False),
    sa.CheckConstraint("library_slug = 'airflow' AND package_name = 'apache-airflow'"),
)
sa.Index(
    "ix_snapshot_libraries_category",
    snapshot_libraries.c.category,
    snapshot_libraries.c.snapshot_id,
)
sa.Index("ix_snapshot_libraries_tags", snapshot_libraries.c.capability_tags, postgresql_using="gin")
snapshot_pages = sa.Table(
    "snapshot_pages",
    metadata,
    sa.Column("snapshot_id", sa.Text, primary_key=True),
    sa.Column("page_key", sa.Text, primary_key=True),
    sa.Column("library_slug", sa.Text, nullable=False),
    sa.Column("capture_id", sa.Text, nullable=False),
    sa.Column("outcome", sa.Text, nullable=False, server_default="succeeded"),
    sa.Column("position", sa.Integer, nullable=False),
    sa.ForeignKeyConstraint(
        ["snapshot_id", "library_slug"],
        ["snapshot_libraries.snapshot_id", "snapshot_libraries.library_slug"],
    ),
    sa.ForeignKeyConstraint(
        ["capture_id", "library_slug", "page_key", "outcome"],
        ["fetches.capture_id", "fetches.library_slug", "fetches.page_key", "fetches.outcome"],
    ),
    sa.UniqueConstraint("snapshot_id", "page_key", "library_slug", "capture_id"),
    sa.UniqueConstraint("snapshot_id", "position"),
    sa.CheckConstraint("outcome = 'succeeded' AND position >= 0"),
)
snapshot_evidence = sa.Table(
    "snapshot_evidence",
    metadata,
    sa.Column("snapshot_id", sa.Text, sa.ForeignKey("snapshots.snapshot_id"), primary_key=True),
    sa.Column("position", sa.Integer, primary_key=True),
    sa.Column("sha256", sa.Text, sa.ForeignKey("artifacts.sha256"), nullable=False),
    sa.Column("role", sa.Text, nullable=False),
    sa.Column("label", sa.Text, nullable=False),
    sa.Column("ordinal", sa.Integer, nullable=False),
    sa.Column("media_type", sa.Text, nullable=False),
    sa.CheckConstraint("position >= 0 AND ordinal >= 0"),
    sa.CheckConstraint("role IN ('response', 'rendered', 'variant', 'robots')"),
)
sa.Index("ix_snapshot_evidence_sha256", snapshot_evidence.c.sha256)
documents = sa.Table(
    "documents",
    metadata,
    sa.Column("snapshot_id", sa.Text, primary_key=True),
    sa.Column("document_id", sa.Text, primary_key=True),
    sa.Column("library_slug", sa.Text, nullable=False),
    sa.Column("page_key", sa.Text, nullable=False),
    sa.Column("capture_id", sa.Text, nullable=False),
    sa.Column("source_url", sa.Text, nullable=False),
    sa.Column("final_url", sa.Text, nullable=False),
    sa.Column("title", sa.Text, nullable=False),
    sa.Column("blocks", JSONB, nullable=False),
    sa.Column("content_hash", sa.Text, nullable=False),
    sa.Column("block_count", sa.Integer, nullable=False),
    sa.UniqueConstraint("snapshot_id", "page_key"),
    sa.UniqueConstraint("snapshot_id", "library_slug", "source_url"),
    sa.ForeignKeyConstraint(
        ["snapshot_id", "page_key", "library_slug", "capture_id"],
        [
            "snapshot_pages.snapshot_id",
            "snapshot_pages.page_key",
            "snapshot_pages.library_slug",
            "snapshot_pages.capture_id",
        ],
    ),
    sa.CheckConstraint("document_id ~ '^[0-9a-f]{64}$' AND content_hash ~ '^[0-9a-f]{64}$'"),
    sa.CheckConstraint(
        "jsonb_typeof(blocks) = 'array' AND jsonb_array_length(blocks) = block_count AND block_count > 0"
    ),
)
sa.Index("ix_documents_library", documents.c.snapshot_id, documents.c.library_slug)
sa.Index("ix_documents_capture_id", documents.c.capture_id)
passages = sa.Table(
    "passages",
    metadata,
    sa.Column("snapshot_id", sa.Text, primary_key=True),
    sa.Column("passage_id", sa.Text, primary_key=True),
    sa.Column("document_id", sa.Text, nullable=False),
    sa.Column("ordinal", sa.Integer, nullable=False),
    sa.Column("heading_path", ARRAY(sa.Text), nullable=False),
    sa.Column("source_anchor", sa.Text),
    sa.Column("block_start", sa.Integer, nullable=False),
    sa.Column("block_end", sa.Integer, nullable=False),
    sa.Column("text", sa.Text, nullable=False),
    sa.Column("display_content", sa.Text, nullable=False),
    sa.Column("content_hash", sa.Text, nullable=False),
    sa.Column("oversized", sa.Boolean, nullable=False),
    sa.UniqueConstraint("snapshot_id", "document_id", "ordinal"),
    sa.ForeignKeyConstraint(
        ["snapshot_id", "document_id"], ["documents.snapshot_id", "documents.document_id"]
    ),
    sa.CheckConstraint("ordinal >= 0 AND block_start >= 0 AND block_end > block_start"),
    sa.CheckConstraint("length(text) > 0 AND length(display_content) > 0"),
    sa.CheckConstraint("passage_id ~ '^[0-9a-f]{64}$' AND content_hash ~ '^[0-9a-f]{64}$'"),
)


revision = "0001_corpus"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    metadata.create_all(op.get_bind())
    op.execute("""
CREATE FUNCTION liblens_immutable() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'immutable % record', TG_TABLE_NAME;
END $$;

CREATE FUNCTION liblens_run_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.operation = 'capture' OR TG_OP = 'DELETE' OR
       NEW.run_id IS DISTINCT FROM OLD.run_id OR
       NEW.operation IS DISTINCT FROM OLD.operation OR
       NEW.started_at IS DISTINCT FROM OLD.started_at OR
       NEW.snapshot_id IS DISTINCT FROM OLD.snapshot_id THEN
        RAISE EXCEPTION 'immutable source run or import identity';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION liblens_snapshot_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.state != 'staging' THEN
            RAISE EXCEPTION 'snapshot must begin staging';
        END IF;
        RETURN NEW;
    END IF;
    IF OLD.state = 'published' OR TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'immutable snapshot';
    END IF;
    IF NEW.state != 'published' OR
       (to_jsonb(NEW) - 'state') IS DISTINCT FROM (to_jsonb(OLD) - 'state') THEN
        RAISE EXCEPTION 'only staging to published transition allowed';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION liblens_child_guard() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE sid text; current_state text;
BEGIN
    IF TG_OP != 'INSERT' THEN
        sid := OLD.snapshot_id;
        SELECT state INTO current_state FROM snapshots WHERE snapshot_id = sid FOR UPDATE;
        IF current_state IS NULL THEN
            RAISE EXCEPTION 'foreign key requires a visible snapshot' USING ERRCODE = '23503';
        END IF;
        IF current_state = 'published' THEN
            RAISE EXCEPTION 'immutable published snapshot child';
        END IF;
    END IF;
    IF TG_OP != 'DELETE' THEN
        sid := NEW.snapshot_id;
        SELECT state INTO current_state FROM snapshots WHERE snapshot_id = sid FOR UPDATE;
        IF current_state IS NULL THEN
            RAISE EXCEPTION 'foreign key requires a visible snapshot' USING ERRCODE = '23503';
        END IF;
        IF current_state = 'published' THEN
            RAISE EXCEPTION 'immutable published snapshot child';
        END IF;
        RETURN NEW;
    END IF;
    RETURN OLD;
END $$;

CREATE FUNCTION liblens_fetch_insert_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM fetches WHERE capture_id = NEW.capture_id) THEN RETURN NEW; END IF;
    PERFORM 1 FROM ingestion_runs WHERE run_id = NEW.run_id FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'foreign key requires a visible source run' USING ERRCODE = '23503';
    END IF;
    IF EXISTS (SELECT 1 FROM snapshots WHERE source_run_id = NEW.run_id AND state = 'published') THEN
        RAISE EXCEPTION 'immutable published source run membership';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION liblens_fetch_artifact_guard() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE source_run text;
BEGIN
    IF EXISTS (SELECT 1 FROM fetch_artifacts WHERE capture_id = NEW.capture_id AND position = NEW.position) THEN RETURN NEW; END IF;
    SELECT run_id INTO source_run FROM fetches WHERE capture_id = NEW.capture_id;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'foreign key requires a visible fetch' USING ERRCODE = '23503';
    END IF;
    PERFORM 1 FROM ingestion_runs WHERE run_id = source_run FOR UPDATE;
    IF EXISTS (SELECT 1 FROM snapshot_pages p JOIN snapshots s USING (snapshot_id)
               WHERE p.capture_id = NEW.capture_id AND s.state = 'published') THEN
        RAISE EXCEPTION 'immutable published capture artifact membership';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION liblens_complete_snapshot() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE s snapshots%ROWTYPE; d documents%ROWTYPE; page jsonb; block jsonb;
        expected integer; actual integer; source_run ingestion_runs%ROWTYPE;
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
    IF s.manifest->>'scope' IS DISTINCT FROM 'airflow-only' OR
       s.manifest #>> '{capture,spec,library,slug}' IS DISTINCT FROM 'airflow' THEN
        RAISE EXCEPTION 'only Airflow publication allowed';
    END IF;
    SELECT count(*) INTO actual FROM snapshot_libraries WHERE snapshot_id = s.snapshot_id;
    IF actual != 1 THEN RAISE EXCEPTION 'one snapshot library required'; END IF;
    IF EXISTS (SELECT 1 FROM snapshot_libraries l WHERE l.snapshot_id = s.snapshot_id AND
               ((to_jsonb(l) - 'snapshot_id' - 'library_slug') || jsonb_build_object('slug', l.library_slug))
                  IS DISTINCT FROM s.manifest #> '{capture,spec,library}') THEN
        RAISE EXCEPTION 'library differs from manifest';
    END IF;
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
        IF NOT EXISTS (SELECT 1 FROM fetches f WHERE f.capture_id = d.capture_id AND
            f.outcome = 'succeeded' AND f.run_id = s.source_run_id AND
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

CREATE TRIGGER guard_run BEFORE UPDATE OR DELETE ON ingestion_runs
FOR EACH ROW EXECUTE FUNCTION liblens_run_guard();
CREATE TRIGGER guard_snapshot BEFORE INSERT OR UPDATE OR DELETE ON snapshots
FOR EACH ROW EXECUTE FUNCTION liblens_snapshot_guard();
CREATE CONSTRAINT TRIGGER complete_snapshot AFTER INSERT OR UPDATE ON snapshots
DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION liblens_complete_snapshot();
CREATE TRIGGER guard_fetch_insert BEFORE INSERT ON fetches
FOR EACH ROW EXECUTE FUNCTION liblens_fetch_insert_guard();
CREATE TRIGGER guard_fetch_artifact_insert BEFORE INSERT ON fetch_artifacts
FOR EACH ROW EXECUTE FUNCTION liblens_fetch_artifact_guard();
""")
    for table in ("libraries", "artifacts", "fetches", "fetch_artifacts"):
        op.execute(
            f"CREATE TRIGGER immutable_{table} BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION liblens_immutable()"
        )
    for table in metadata.tables:
        op.execute(
            f"CREATE TRIGGER no_truncate_{table} BEFORE TRUNCATE ON {table} "
            "FOR EACH STATEMENT EXECUTE FUNCTION liblens_immutable()"
        )
    for table in (
        "snapshot_libraries",
        "snapshot_pages",
        "snapshot_evidence",
        "documents",
        "passages",
    ):
        op.execute(
            f"CREATE TRIGGER guard_{table} BEFORE INSERT OR UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION liblens_child_guard()"
        )


def downgrade() -> None:
    raise RuntimeError("Destructive corpus downgrade is intentionally unsupported")
