import argparse
from pathlib import Path
import tensorflow as tf
from dataset import load_images, paired_generator
from model import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--moving', required=True)
    p.add_argument('--fixed', required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--epochs', required=True, type=int)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--occlusion', action='store_true')
    p.add_argument('--resume', help='Optional full training-model weights')
    p.add_argument('--seed', type=int)
    args = p.parse_args()
    if args.epochs < 1 or args.steps < 1:
        p.error('epochs and steps must be positive')
    if args.seed is not None:
        tf.keras.utils.set_random_seed(args.seed)
    moving, fixed = load_images(args.moving), load_images(args.fixed)
    if moving.keys() != fixed.keys():
        raise ValueError('Moving and fixed archives must have identical training section IDs')
    if not moving:
        raise ValueError('Empty training archives')
    model, affine = build_model()
    if args.resume:
        model.load_weights(args.resume)
    args.output.mkdir(parents=True, exist_ok=False)
    generator = paired_generator(moving, fixed, args.occlusion, args.seed)
    model.fit(generator, epochs=args.epochs, steps_per_epoch=args.steps)
    model.save_weights(str(args.output / 'training.weights.h5'))
    affine.save_weights(str(args.output / 'affine.weights.h5'))


if __name__ == '__main__':
    main()
