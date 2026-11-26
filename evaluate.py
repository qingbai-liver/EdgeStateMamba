"""Evaluate one saved model on one explicit split, using checkpoint inference settings."""
import argparse
import importlib
import json
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', help='Optional external JSON settings; defaults to checkpoint settings')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--dataset_root')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    trainer = importlib.import_module('train')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    checkpoint = trainer.load_checkpoint(Path(args.checkpoint), device)
    saved = checkpoint.get('config', {})
    config = json.loads(Path(args.config).read_text()) if args.config else dict(saved)
    if not config.get('dataset'):
        raise ValueError('Dataset settings are missing; use a training checkpoint or provide --config')
    base = trainer.build_parser()
    unknown = set(config) - {a.dest for a in base._actions}
    if unknown:
        raise ValueError('Unknown config keys: ' + ', '.join(sorted(unknown)))
    base.set_defaults(**config)
    opt = base.parse_args([])
    network_build = checkpoint.get('network_build')
    legacy_build = isinstance(network_build, str) and network_build.startswith('edge_state_mamba_from_scratch_')
    if network_build != trainer.NETWORK_BUILD_ID and not legacy_build:
        raise ValueError('Checkpoint network_build does not match EdgeStateMamba')
    if saved.get('dataset', opt.dataset) != opt.dataset:
        raise ValueError('Checkpoint dataset differs from the requested dataset')
    for name in ('color_mode', 'img_size', 'normalization', 'channels', 'edge_hidden_channels', 'maximum_edge_mix', 'mask_threshold', 'pred_threshold', 'metric_boundary_kernel', 'boundary_tolerance'):
        if name in saved:
            setattr(opt, name, saved[name])
    # Default to the full model when the checkpoint has no ablation setting.
    opt.ablation = saved.get('ablation', 'full')
    if args.dataset_root:
        opt.dataset_root = args.dataset_root
    model = trainer.build_model(opt).to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    pairs = trainer.discover_split(opt.dataset_root, args.split, opt.image_dir_name, opt.mask_dir_name,
        allow_normal_without_mask=bool(opt.dataset == 'BUSI' and opt.allow_normal_without_mask))
    loader = trainer.build_loader(pairs, opt.test_batchsize, opt.img_size, args.split, opt.color_mode,
        augmentation=False, photometric_augmentation=False, normalization=opt.normalization,
        mask_threshold=opt.mask_threshold, shuffle=False, num_workers=0,
        pin_memory=device.type == 'cuda', seed=42, drop_last=False)
    with torch.no_grad():
        metrics = trainer.evaluate(loader, model, opt, device)
    trainer.write_json(Path(args.output), dict(dataset=opt.dataset, split=args.split, ablation=opt.ablation,
        network_build=trainer.NETWORK_BUILD_ID, metrics=metrics, config_used=vars(opt)))
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
