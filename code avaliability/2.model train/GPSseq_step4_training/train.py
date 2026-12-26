import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description='Train GPS-seq deformable registration')
    p.add_argument('--fixed', type=Path, required=True)
    p.add_argument('--moving', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--steps-per-epoch', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seed', type=int)
    a = p.parse_args()
    if min(a.epochs, a.steps_per_epoch, a.batch_size) < 1:
        p.error('Training counts must be positive')
    import tensorflow as tf
    from dataset import load_pairs, train_generator
    from model import build_model
    if a.seed is not None:
        tf.keras.utils.set_random_seed(a.seed)
    fixed, moving, _ = load_pairs(a.fixed, a.moving)
    a.output.mkdir(parents=True, exist_ok=False)
    model = build_model()
    model.fit(train_generator(fixed, moving, a.batch_size, a.seed),
              epochs=a.epochs, steps_per_epoch=a.steps_per_epoch, verbose=2)
    model.save_weights(str(a.output / 'vxm_model.weights.h5'))


if __name__ == '__main__':
    main()
