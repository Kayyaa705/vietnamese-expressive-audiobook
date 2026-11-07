"""Validate and display-ready partial pilot results without neural imports.

Generation keeps its nonzero process status when samples fail. This UI helper
permits inspection only when a fresh, complete manifest proves which samples
succeeded. It neither edits manifests/audio nor grants listening acceptance.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


def _sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _same_json(left, right):
    """Compare JSON types as well as values (True must not equal seed 1)."""
    try:
        options = {'sort_keys': True, 'separators': (',', ':'), 'allow_nan': False}
        return json.dumps(left, **options) == json.dumps(right, **options)
    except (TypeError, ValueError) as error:
        raise ValueError('Pilot fields must be finite JSON values') from error


def _validate_plan(plan):
    if not isinstance(plan, list) or not plan:
        raise ValueError('Pilot plan must be a nonempty list')
    case_ids = []
    for item in plan:
        if not isinstance(item, dict):
            raise ValueError('Pilot plan items must be objects')
        case_id = item.get('case_id')
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError('Pilot plan case_id must be a nonempty string')
        case_ids.append(case_id)
    if len(set(case_ids)) != len(case_ids):
        raise ValueError('Pilot plan contains duplicate case_id values')
    return case_ids


def validate_pilot_manifest(plan, generated_path, checkpoint_hash):
    """Return rows only after checking plan, identity, statuses and actual WAVs.

    All plan fields must remain identical, including order, seed, intensity and
    reference mode. Failed rows remain failed and need a recorded error. Every
    successful row must belong to the supplied checkpoint and unchanged WAV.
    This function is also the read-only loading path when generation is disabled.
    """
    expected_ids = _validate_plan(plan)
    if not isinstance(checkpoint_hash, str) or not checkpoint_hash:
        raise ValueError('Expected checkpoint hash must be a nonempty string')
    rows = _read_json(generated_path)
    if not isinstance(rows, list) or len(rows) != len(plan):
        raise ValueError('Pilot manifest must be a list containing every planned case')
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError('Pilot manifest rows must be objects')
    actual_ids = [row.get('case_id') for row in rows]
    if actual_ids != expected_ids:
        raise ValueError('Pilot case_ids differ, are duplicated, or are out of order')
    run_key = None
    for item, row in zip(plan, rows):
        case_id = item['case_id']
        if any(name not in row or not _same_json(value, row[name])
               for name, value in item.items()):
            raise ValueError(f'Pilot plan fields changed for {case_id}')
        row_key = row.get('run_key')
        if not isinstance(row_key, str) or not row_key.strip():
            raise ValueError(f'Pilot run_key is missing for {case_id}')
        if run_key is None:
            run_key = row_key
        elif run_key != row_key:
            raise ValueError('Pilot manifest combines different generation runs')
        status = row.get('status')
        if status == 'ok':
            if row.get('checkpoint_hash') != checkpoint_hash:
                raise ValueError(f'Pilot checkpoint differs for {case_id}')
            path = row.get('path')
            if not isinstance(path, str) or not path or not Path(path).is_file():
                raise ValueError(f'Pilot WAV is missing for {case_id}')
            if row.get('audio_hash') != _sha256(path):
                raise ValueError(f'Pilot WAV hash differs for {case_id}')
        elif status == 'failed':
            error = row.get('error')
            if not isinstance(error, str) or not error.strip():
                raise ValueError(f'Failed pilot case has no error: {case_id}')
        else:
            raise ValueError(f'Unknown pilot status for {case_id}: {status!r}')
    return rows


def _validate_fresh_run(path, rows, checkpoint_hash, started_ns):
    path = Path(path)
    if not path.is_file() or path.stat().st_mtime_ns < started_ns:
        raise ValueError('Generation did not publish fresh run metadata')
    run = _read_json(path)
    if not isinstance(run, dict):
        raise ValueError('Generation run metadata must be an object')
    counts = {'planned': len(rows), 'ok': sum(row['status'] == 'ok' for row in rows),
              'failed': sum(row['status'] == 'failed' for row in rows)}
    if any(type(run.get(name)) is not int or run[name] != value for name, value in counts.items()):
        raise ValueError('Generation run counts differ from the pilot manifest')
    if run.get('key') != rows[0]['run_key'] or run.get('checkpoint') != checkpoint_hash:
        raise ValueError('Generation run identity/checkpoint differs from the pilot manifest')


def run_partial_pilot(stage, plan_path, checkpoint, outdir, expectedplan, *, cfg=None, config_path=None):
    """Run generation and return ``(rows, stage_error)`` for proven results.

    ``stage`` has the notebook's ``stage(name, *args)`` interface. ``stage_error``
    is empty on success; on a fresh manifest-backed partial failure it is the
    original RuntimeError text. Stale manifests, wrong checkpoints, missing or
    modified audio, incomplete results and other failures re-raise the original
    process RuntimeError. A failed status never becomes an accepted pilot.
    """
    _validate_plan(expectedplan)
    plan_path, checkpoint, outdir = Path(plan_path), Path(checkpoint), Path(outdir)
    if not _same_json(_read_json(plan_path), expectedplan):
        raise ValueError('Generation plan file differs from the expected pilot plan')
    checkpoint_hash = _sha256(checkpoint)
    context = None
    if cfg is not None:
        from runtime_controls import capture_generation_context
        if config_path is None: raise ValueError('config_path is required with cfg')
        context = capture_generation_context(cfg, config_path, checkpoint, plan_path)
    def publish_context():
        if context is not None:
            from runtime_controls import publish_generation_context
            publish_generation_context(context, cfg, config_path, checkpoint, plan_path, outdir)
    generated_path, run_path = outdir / 'generated.json', outdir / 'run.json'
    started_ns = time.time_ns()
    try:
        stage('generate', '--plan', plan_path, '--checkpoint', checkpoint, '--out', outdir)
    except RuntimeError as error:
        valid_partial = False
        try:
            if _sha256(checkpoint) != checkpoint_hash:
                raise ValueError('Checkpoint changed during pilot generation')
            rows = validate_pilot_manifest(expectedplan, generated_path, checkpoint_hash)
            _validate_fresh_run(run_path, rows, checkpoint_hash, started_ns)
            valid_partial = (any(row['status'] == 'ok' for row in rows) and
                             any(row['status'] == 'failed' for row in rows))
        except (OSError, ValueError, TypeError):
            # Preserve the original process error; stale files must never make
            # an unrelated CUDA/model/process failure look like partial success.
            pass
        if not valid_partial:
            raise
        publish_context()
        return rows, str(error)
    if _sha256(checkpoint) != checkpoint_hash:
        raise ValueError('Checkpoint changed during pilot generation')
    rows = validate_pilot_manifest(expectedplan, generated_path, checkpoint_hash)
    _validate_fresh_run(run_path, rows, checkpoint_hash, started_ns)
    if any(row['status'] == 'failed' for row in rows):
        raise ValueError('Generation returned success despite failed pilot rows')
    publish_context()
    return rows, ''
