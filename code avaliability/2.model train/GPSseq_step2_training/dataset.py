from pathlib import Path
import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from tensorflow.keras.preprocessing.image import ImageDataGenerator

COORDS = ['ox', 'oy', 'oz', 'ux', 'uy', 'uz', 'vx', 'vy', 'vz']


def gray_scale(img):

    return np.repeat(rgb2gray(img)[..., None], 3, axis=-1)


def load_manifest(path, root):
    df = pd.read_csv(path)
    required = ['Filenames', 'split', *COORDS]
    if not set(required).issubset(df.columns):
        raise ValueError(f'Required columns: {required}')
    if not df['split'].isin(['train', 'validation', 'test']).all():
        raise ValueError('Invalid split label')
    if df['Filenames'].isna().any():
        raise ValueError('Missing image path')
    df['Filenames'] = df['Filenames'].map(lambda p: str((Path(root) / p).resolve()))
    if df['Filenames'].duplicated().any():
        raise ValueError('Duplicate image paths in manifest')
    df[COORDS] = df[COORDS].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(df[COORDS].to_numpy()).all():
        raise ValueError('Non-finite coordinates')
    missing = [p for p in df['Filenames'] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing images; first: {missing[0]}')
    if 'source_id' in df:
        if df['source_id'].isna().any() or (df.groupby('source_id')['split'].nunique() > 1).any():
            raise ValueError('Missing source ID or source shared across splits')
    return df


def make_generator(df, batch_size=8, shuffle=True, seed=None):
    if df.empty:
        raise ValueError('Empty dataset split')
    generator = ImageDataGenerator(
        preprocessing_function=gray_scale,
        samplewise_std_normalization=True,
    ).flow_from_dataframe(
        df, x_col='Filenames', y_col=COORDS, target_size=(224, 224),
        batch_size=batch_size, color_mode='rgb', shuffle=shuffle,
        class_mode='raw', seed=seed, interpolation='nearest')
    if generator.n != len(df):
        raise ValueError('ImageDataGenerator rejected manifest rows')
    return generator
