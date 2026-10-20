"""Normalize parent visibility guards on previously deployed databases."""

from alembic import op

revision = "0003_visible_parents"
down_revision = "0002_multi_library"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
CREATE OR REPLACE FUNCTION liblens_child_guard() RETURNS trigger LANGUAGE plpgsql AS $$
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

CREATE OR REPLACE FUNCTION liblens_fetch_artifact_guard() RETURNS trigger LANGUAGE plpgsql AS $$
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
""")


def downgrade() -> None:
    raise RuntimeError("Parent visibility guard normalization is forward-only")
