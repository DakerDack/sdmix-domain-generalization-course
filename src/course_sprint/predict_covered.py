"""Offline inference for one preprocessed tri-axis window from a new user."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.course_sprint import motion
from src.course_sprint.position_resolution import PUBLIC, HASH, contracts, forest_for, read
from src.course_sprint.run import plan


def predict_window(window):
    """Average the twelve covered-model probabilities, never score the training cohort."""
    x = np.asarray(window, dtype=float)
    if x.shape != (3, 64) or not np.isfinite(x).all():
        raise ValueError('Provide one finite 3 x 64 window in m/s^2 at 25 Hz')
    cfg, params = contracts()
    manifest = read(PUBLIC/'models.json')
    if manifest['config'] != HASH:
        raise ValueError('Wrong model generation')
    feats = motion.features(x[None], params['bands_hz'])
    probs = []
    for fold in range(4):
        for seed in cfg['seeds']:
            model = forest_for(f'covered-{fold}', seed, manifest)
            probs.append(model.predict_proba(feats)[0])
    scores = np.mean(probs, axis=0)
    labels = plan()['labels']
    return dict(label=labels[int(scores.argmax())], scores=dict(zip(labels, scores.tolist())),
                models=len(probs), scope='PAMAP2 covered sites only; experimental, uncalibrated')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('window', type=Path, help='Numeric .npy [3,64], native axes, 25 Hz, SI acceleration')
    args = parser.parse_args()
    print(json.dumps(predict_window(np.load(args.window, allow_pickle=False)), indent=2))
