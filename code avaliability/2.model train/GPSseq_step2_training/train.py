import argparse
import json
from pathlib import Path
import tensorflow as tf
from model import build_model, configure_trainable
from dataset import load_manifest, make_generator


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--image-root', default='.')
    p.add_argument('--schedule', required=True, help='JSON list of stages')
    p.add_argument('--output', required=True)
    p.add_argument('--initial-weights')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=None)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('Batch size must be positive')
    schedule = json.loads(Path(args.schedule).read_text())
    if not isinstance(schedule, list) or not schedule:
        p.error('Schedule must be a nonempty list')
    for s in schedule:
        if s['stage'] not in ('head', 'norm', 'tail', 'full') or not isinstance(s['epochs'], int) or s['epochs'] < 1 or s['learning_rate'] <= 0:
            p.error(f'Invalid stage: {s}')
    if args.seed is not None:
        tf.keras.utils.set_random_seed(args.seed)
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    df = load_manifest(args.manifest, args.image_root)
    train = make_generator(df[df.split == 'train'], args.batch_size, True, args.seed)
    val_df = df[df.split == 'validation']
    val = make_generator(val_df, args.batch_size, False, args.seed) if not val_df.empty else None
    steps = train.n // args.batch_size
    if not steps:
        p.error('Training split must contain at least one full batch')
    model = build_model(weights=None if args.initial_weights else 'imagenet')
    if args.initial_weights:
        model.load_weights(args.initial_weights)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    for i, s in enumerate(schedule, 1):
        configure_trainable(model, s['stage'], s.get('tail_layers', 0))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=s['learning_rate']), loss='mean_squared_error')

        def full_batches():
            while True:
                x, y = next(train)
                if len(x) == args.batch_size:
                    yield x.astype('float32'), y.astype('float32')
        ds = tf.data.Dataset.from_generator(full_batches, output_signature=(
            tf.TensorSpec((args.batch_size, 224, 224, 3), tf.float32),
            tf.TensorSpec((args.batch_size, 9), tf.float32)))
        model.fit(ds, epochs=s['epochs'], steps_per_epoch=steps, validation_data=val)
        model.save_weights(str(out / f'{i:02d}_{s["stage"]}.weights.h5'))
    model.save_weights(str(out / 'localization.weights.h5'))


if __name__ == '__main__':
    main()
