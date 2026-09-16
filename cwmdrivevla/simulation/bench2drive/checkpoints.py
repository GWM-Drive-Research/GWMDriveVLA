"""Per-route progress; a progress file is never a worker completion marker."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .results import _write_atomic


DRIVING_STATUSES = {
    'Perfect', 'Completed', 'Failed', 'Failed - Agent got blocked',
    'Failed - Agent deviated from the route', 'Failed - Agent timed out',
    'Failed - TickRuntimeError: RuntimeError, tick_count > 4000',
}


def validate_records(records: list[dict[str, Any]]) -> None:
    """Only finite, canonical driving outcomes can become resumable evidence."""
    if not isinstance(records, list):
        raise ValueError('malformed route checkpoint records')
    json.dumps(records, allow_nan=False)
    for record in records:
        try:
            row = record['predictions']['closed_loop']
            if not record['sample_id'] or row['route_id'] != record['sample_id']:
                raise ValueError('route checkpoint record ID differs')
            if row['status'] not in DRIVING_STATUSES:
                raise ValueError(f"unclassified/infrastructure route status: {row['status']}")
            for name in ('score_route', 'score_penalty', 'score_composed'):
                if type(row['scores'][name]) not in (int, float):
                    raise ValueError('malformed route checkpoint scores')
        except (KeyError, TypeError) as exc:
            raise ValueError('malformed canonical route checkpoint') from exc


def load_progress(output_dir: Path, worker_id: int, signature: str,
                  expected_ids: list[str]) -> list[dict[str, Any]]:
    path = output_dir / 'workers' / f'worker-{worker_id:05d}.progress.json'
    if not path.is_file():
        return []
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or value.get('signature') != signature or value.get('worker_id') != worker_id:
        raise ValueError('route checkpoint identity differs from this run')
    records = value.get('records')
    validate_records(records)
    ids = [record.get('sample_id') for record in records]
    if len(ids) > len(expected_ids) or ids != expected_ids[:len(ids)]:
        raise ValueError('route checkpoint is not the expected ordered prefix')
    return records


def save_progress(output_dir: Path, worker_id: int, signature: str,
                  records: list[dict[str, Any]]) -> None:
    path = output_dir / 'workers' / f'worker-{worker_id:05d}.progress.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reject non-finite outputs before they become resumable evidence.
    validate_records(records)
    _write_atomic(path, {'schema_version': 1, 'worker_id': worker_id,
                         'signature': signature, 'records': records})
