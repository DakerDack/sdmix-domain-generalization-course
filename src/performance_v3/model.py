"""Small gated local-posture residual on the unchanged invariant-motion CNN."""
from torch import nn

from src.models.cnn import ActivityCNN


class HybridCNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        p = cfg['model']
        self.motion = ActivityCNN(classes=5, bottleneck=64)
        self.posture = nn.Sequential(nn.Linear(6, p['posture_width']), nn.ReLU(),
                                     nn.Linear(p['posture_width'], 64), nn.Tanh())
        self.residual_scale = p['residual_scale']
        self.penalty_weight = p['residual_l2_weight']
        self.ablation = 'full'

    @property
    def classifier(self):
        return self.motion.classifier

    def pose_residual(self, x):
        return self.posture(x[:, 3:9].mean(2))

    def features(self, x):
        motion = self.motion.features(x[:, :3])
        pose = self.residual_scale * x[:, 9].mean(1, keepdim=True) * self.pose_residual(x)
        if self.ablation == 'no_posture':
            return motion
        if self.ablation == 'no_motion':
            return pose
        return motion + pose

    def regularizer(self, x):
        return self.penalty_weight * self.pose_residual(x).square().mean()

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(candidate, cfg):
    return ActivityCNN(classes=5, bottleneck=64) if candidate['model'] == 'single' else HybridCNN(cfg)
