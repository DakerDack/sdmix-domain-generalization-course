"""Direction-scoped access to one source release and the approved Stage A settings."""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/data/stage_a.v1.json'
DIRECTIONS = {'uci_har_to_pamap2': ('uci_har', 'pamap2'), 'pamap2_to_uci_har': ('pamap2', 'uci_har')}
RELEASES = {'uci_har': 'UCI HAR Dataset', 'pamap2': 'PAMAP2_Dataset'}


def settings():
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    contract = json.loads((ROOT / config['label_contract']).read_text(encoding='utf-8'))
    for key in ('labels', 'label_mapping'):
        config[key] = contract[key]
    config['label_mapping'] = {dataset: {int(raw): unified for raw, unified in mapping.items()}
                               for dataset, mapping in config['label_mapping'].items()}
    return config


@dataclass(frozen=True)
class SourceAccess:
    """Application access check. The OS governs what this process can actually read."""

    direction: str
    root: Path

    @classmethod
    def for_direction(cls, direction, source_root=None):
        dataset, _ = DIRECTIONS[direction]
        root = Path(source_root) if source_root is not None else ROOT / 'data/raw' / dataset / 'extracted' / RELEASES[dataset]
        return cls(direction, root)

    def __post_init__(self):
        root = self.root.resolve()
        if root.name != RELEASES[self.source]:
            raise PermissionError(f'{self.direction} requires the {RELEASES[self.source]} source release')
        if not root.is_dir():
            raise FileNotFoundError(root)
        object.__setattr__(self, 'root', root)

    @property
    def source(self):
        return DIRECTIONS[self.direction][0]

    @property
    def target(self):
        return DIRECTIONS[self.direction][1]

    def path(self, dataset, relative):
        if dataset != self.source:
            raise PermissionError(f'Dataset {dataset} is not the source for {self.direction}')
        relative = Path(relative)
        if relative.is_absolute() or '..' in relative.parts or relative.anchor:
            raise PermissionError('Only release-relative source paths are allowed')
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise PermissionError('Path escapes the source root')
        return path
