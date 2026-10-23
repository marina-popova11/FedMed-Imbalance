import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

class WSConv2d(nn.Conv2d):
    """Свёртка со стандартизацией весов (Weight Standardization)."""
    def forward(self, x):
        w = self.weight
        mean = w.mean(dim=(1, 2, 3), keepdim=True)
        var = w.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        w = (w - mean) / torch.sqrt(var + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)

def _replace_conv_with_ws(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d) and not isinstance(child, WSConv2d):
            new = WSConv2d(
                child.in_channels, child.out_channels, child.kernel_size,
                stride=child.stride, padding=child.padding,
                dilation=child.dilation, groups=child.groups,
                bias=(child.bias is not None),
            )
            new.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                new.bias.data.copy_(child.bias.data)
            setattr(module, name, new)
        else:
            _replace_conv_with_ws(child)


def build_model(norm="bn", pretrained=True, num_classes=14):
    """
    norm: "bn"   - обычный ResNet-50 с BatchNorm (как в этапе 1)
          "gn"   - ResNet-50 с GroupNorm
          "gnws" - GroupNorm + Weight Standardization
          "bit"  - готовый GroupNorm+WS ResNet-50 из библиотеки timm (BiT)
    pretrained: брать ли предобученные веса
    """
    if norm == "bit":
        import timm
        return timm.create_model("resnetv2_50x1_bit",
                                 pretrained=pretrained, num_classes=num_classes)

    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None

    if norm == "bn":
        model = resnet50(weights=weights)
    elif norm in ("gn", "gnws"):
        model = resnet50(
            weights=None,
            norm_layer=lambda c: nn.GroupNorm(32, c),
            zero_init_residual=True,
        )
        if pretrained:
            src = resnet50(weights=weights)
            res = model.load_state_dict(src.state_dict(), strict=False)
            assert len(res.missing_keys) == 0, res.missing_keys
        if norm == "gnws":
            _replace_conv_with_ws(model)
    else:
        raise ValueError(f"unknown norm: {norm}")

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model