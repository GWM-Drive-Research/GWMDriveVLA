"""Prepare native DriveBase inputs, extract features and predict by token.

Uses GWMDriveVLA datasets, processors and registered models. Training is exposed
through tools/train.py and scoring through tools/eval.py.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def json_value(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'features', 'predict'])
    parser.add_argument('--config', nargs='+', required=True)
    parser.add_argument('--index', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--conditions', nargs='+', default=['clean'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world-size', type=int, default=1)
    parser.add_argument('--metric-index', type=Path, help='JSONL with token and metric_cache paths')
    parser.add_argument('--roster', type=Path, help='Ordered text file of split token IDs')
    args = parser.parse_args()
    from gwmdrivevla.utils.config import load_configs, normalized_config
    cfg = normalized_config(load_configs(args.config))
    if not 0 <= args.rank < args.world_size:
        parser.error('rank must be between zero and world-size minus one')
    if args.output.exists():
        raise FileExistsError('Use a new output path: ' + str(args.output))
    if args.command == 'prepare':
        from gwmdrivevla.datasets import build_dataset
        dataset = build_dataset(cfg)
        order = list(range(len(dataset)))
        if args.roster:
            tokens = args.roster.read_text().splitlines()
            positions = {str(t): i for i, t in enumerate(dataset.sample_ids)}
            if len(tokens) != len(set(tokens)):
                raise ValueError('Duplicate roster tokens')
            order = [positions[t] for t in tokens]
        metric = {}
        if args.metric_index:
            metric = {r['token']: r['metric_cache'] for r in map(json.loads, args.metric_index.read_text().splitlines())}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            for i in order:
                sample = dataset[i]
                token = str(sample['meta']['sample_id'])
                for camera, images in sample.get('sensors', {}).get('images', {}).items():
                    if any(not isinstance(image, (str, Path)) for image in images):
                        raise ValueError(
                            f'{token}/{camera}: prepare requires file-backed images. '
                            'Provide the original scene-log SENSOR_ROOT and camera data_path '
                            'metadata, or export custom/synthetic images to files first.'
                        )
                role = 'train' if cfg['DATA']['SPLIT'] in {'train', 'navtrain'} else 'eval'
                row = {'token': token, 'role': role, 'canonical': sample}
                if metric:
                    row['metric_cache'] = metric[token]
                stream.write(json.dumps(row, default=json_value) + '\n')
        return
    if args.index is None:
        parser.error('--index is required for features and predict')
    import torch
    from gwmdrivevla.models import build_model
    from gwmdrivevla.models.drivebase.data import read_index, read_row, online_batch
    from gwmdrivevla.models.drivebase.processor import DriveBaseProcessor
    rows = read_index(args.index)
    cfg.setdefault('RUN', {})['MODE'] = 'train' if args.command == 'features' else 'eval'
    cfg['MODEL']['CONFIG']['USE_CACHED_VLM'] = args.command == 'predict'
    if args.command == 'predict':
        cfg['MODEL'].pop('ADAPTER', None)  # the supplied features already encode the adapter
    model = build_model(cfg, device=args.device).to(args.device).eval()
    processor = DriveBaseProcessor(cfg)
    width = model.width
    selected = list(rows)[args.rank::args.world_size]
    args.output.mkdir(parents=True)
    with (args.output/'index.jsonl' if args.command == 'features' else args.output/'predictions.jsonl').open('x') as stream:
        for token in selected:
            row = rows[token]
            exported = {k: v for k, v in row.items() if k != 'conditions'}
            exported['conditions'] = {}
            for condition in args.conditions:
                with torch.inference_mode():
                    if args.command == 'features':
                        batch = online_batch(rows, [token], {token: condition}, processor, args.device)
                        hidden = model.encode(batch)[0].cpu()
                        cache = {'token': token, 'last_hidden_state': hidden}
                        cache.update({k: batch[k][0].cpu() for k in ['history_trajectory', 'status_feature', 'trajectory']})
                        target = args.output/condition/(hashlib.sha256(token.encode()).hexdigest()+'.pt')
                        target.parent.mkdir(exist_ok=True)
                        torch.save(cache, target)
                        exported['conditions'][condition] = {'feature_path': str(target.resolve())}
                    else:
                        value = read_row(row, width, condition)
                        batch = {k: v.unsqueeze(0).to(args.device) for k, v in value.items()}
                        seed = int.from_bytes(hashlib.sha256(f'8101:{token}:0'.encode()).digest()[:4], 'big')
                        torch.manual_seed(seed)
                        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
                        poses = model(batch)['pred_traj'][0].float().cpu()
                        if poses.shape != (8, 3) or not torch.isfinite(poses).all():
                            raise ValueError('Invalid trajectory for ' + token)
                        record = {'sample_id': token, 'dataset': 'navsim', 'task': 'planning',
                                  'condition': condition, 'eval_seed': 8101,
                                  'predictions': {'planning': {'trajectory': poses.tolist(), 'representation': 'absolute',
                                   'coordinate_system': 'x_forward_y_left_z_up', 'interval_seconds': 0.5}}}
                        # One file per condition is consumable by the common scorer.
                        folder = args.output/condition; folder.mkdir(exist_ok=True)
                        with (folder/'predictions.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
                        stream.write(json.dumps(record)+'\n')
            if args.command == 'features': stream.write(json.dumps(exported, default=json_value)+'\n')
            stream.flush()
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')


if __name__ == '__main__':
    main()
