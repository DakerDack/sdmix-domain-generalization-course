"""Build loader-compatible DSADS NPY files from the official UCI segments."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.data.acquire import OUTPUT, RAW, digest, write_json

DESTINATION = Path('data/processed/dsads_rebuilt/dsads')


def read_segments(root, activities=19, subjects=8, segments=60):
    count = activities * subjects * segments * 5
    x = np.empty((count, 9, 125), dtype=np.float32)
    y = np.empty((count, 3), dtype=np.int64)
    index = 0
    for person in range(subjects):
        for activity in range(activities):
            for segment in range(1, segments + 1):
                path = root / f'a{activity + 1:02}' / f'p{person + 1}' / f's{segment:02}.txt'
                block = np.loadtxt(path, delimiter=',', dtype=np.float32)
                if block.shape != (125, 45) or not np.isfinite(block).all():
                    raise ValueError(f'Invalid DSADS segment: {path}, shape={block.shape}')
                x[index:index + 5] = block.T.reshape(5, 9, 125)
                y[index:index + 5] = [(activity, person, position) for position in range(5)]
                index += 5
    return x, y


def main():
    if DESTINATION.exists():
        raise FileExistsError(f'Existing rebuild preserved: {DESTINATION}')
    marker, = (RAW / 'dsads/extracted').rglob('a01/p1/s01.txt')
    x, y = read_segments(marker.parents[2])
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DESTINATION.parent) as work:
        output = Path(work) / 'dsads'
        output.mkdir()
        np.save(output / 'dsads_x.npy', x, allow_pickle=False)
        np.save(output / 'dsads_y.npy', y, allow_pickle=False)
        output.rename(DESTINATION)
    write_json(OUTPUT / 'dsads_rebuild.json', {
        'status': 'official-source rebuild; no original NPY comparison',
        'source': digest(RAW / 'dsads/dsads_256.zip'),
        'arrays': {name: {**digest(DESTINATION / f'dsads_{name}.npy'), 'shape': list(array.shape),
                          'dtype': str(array.dtype)} for name, array in [('x', x), ('y', y)]},
        'row_order': ['zero-based subject', 'zero-based activity', 'original segment number', 'sensor position'],
        'positions': ['torso', 'right arm', 'left arm', 'right leg', 'left leg'],
        'label_columns': ['activity', 'subject', 'position'],
    })
    print(f'Rebuilt official DSADS: X{x.shape}, y{y.shape}; no training')


if __name__ == '__main__':
    main()
