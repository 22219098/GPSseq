import argparse
import csv
from pathlib import Path
import keras
import tensorflow as tf
from models.generator import get_resnet_generator
from models.discriminator import get_discriminator
from models.cyclegan import CycleGan
from training.losses import generator_loss_fn, discriminator_loss_fn
from data.preprocess import preprocess_raw_image, preprocess_template_image
from data.augmentation import preprocess_pair


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--modality', choices=['bright_field', 'dark_field'], required=True)
    p.add_argument('--stage', choices=['base', 'enhance'], required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--lambda-cycle', type=float, choices=[10., 15.], required=True)
    p.add_argument('--epochs', type=int)
    p.add_argument('--samples', type=int)
    p.add_argument('--seed', type=int)
    args = p.parse_args()
    enhanced = args.stage == 'enhance'
    if args.lambda_cycle != (15 if enhanced else 10):
        p.error('Use cycle weight 10 for base and 15 for enhance')
    if enhanced and not args.resume:
        p.error('Supply the base checkpoint with --resume')
    epochs = args.epochs if args.epochs is not None else (4 if enhanced and args.modality == 'bright_field' else 10 if enhanced or args.modality == 'dark_field' else 14)
    samples = args.samples if args.samples is not None else (50000 if enhanced else 5000)
    if epochs <= 0 or samples <= 0:
        p.error('epochs and samples must be positive')
    if args.seed is not None:
        keras.utils.set_random_seed(args.seed)
    with args.manifest.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    pairs = []
    for row in rows:
        if row['split'] != 'train' or row['modality'] != args.modality:
            continue
        pair = tuple(str((args.manifest.parent / row[k]).resolve()) for k in ('histology_path', 'atlas_path'))
        if not all(Path(x).is_file() for x in pair):
            raise FileNotFoundError(pair)
        pairs.append(pair)
    if not pairs or len({x[0] for x in pairs}) != len(pairs):
        raise ValueError('Training pairs must be nonempty and unique by histology image')
    if samples > len(pairs):
        raise ValueError('Requested samples exceed training pairs; specify --samples explicitly')
    args.output.mkdir(parents=True, exist_ok=False)
    ds = tf.data.Dataset.from_tensor_slices((list(x[0] for x in pairs), list(x[1] for x in pairs)))
    if enhanced:
        ds = ds.map(preprocess_pair, num_parallel_calls=tf.data.AUTOTUNE).cache().prefetch(tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda x,y: (preprocess_raw_image(x), preprocess_template_image(y)), num_parallel_calls=tf.data.AUTOTUNE).cache()
    ds = ds.shuffle(55000 if enhanced else len(pairs), seed=args.seed).take(samples).batch(1)
    gen_G = get_resnet_generator(name='generator_G')
    gen_F = get_resnet_generator(name='generator_F')
    disc_X = get_discriminator(name='discriminator_X')
    disc_Y = get_discriminator(name='discriminator_Y')
    model = CycleGan(gen_G, gen_F, disc_X, disc_Y, lambda_cycle=args.lambda_cycle, lambda_identity=0.5)
    lr, beta = (5e-5, 0.7) if enhanced else (2e-4, 0.5)
    model.compile(*(keras.optimizers.Adam(lr, beta_1=beta) for _ in range(4)), generator_loss_fn, discriminator_loss_fn)

    model(tf.zeros((1, 256, 256, 1)))
    if args.resume:
        model.load_weights(str(args.resume))
    callbacks = [keras.callbacks.ModelCheckpoint(str(args.output / 'cyclegan.weights.h5'), save_weights_only=True)]
    model.fit(ds.repeat() if enhanced else ds, epochs=epochs, steps_per_epoch=samples if enhanced else None, callbacks=callbacks)
    gen_G.save_weights(str(args.output / f'genG_{args.modality}.weights.h5'))


if __name__ == '__main__':
    main()
