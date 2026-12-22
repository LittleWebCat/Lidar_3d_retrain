"""Weight-space ensemble of a fine-tuned model and the original nuScenes weights (WiSE-FT,
Wortsman et al. 2022): theta = alpha * fine-tuned + (1 - alpha) * pretrained.

    /home/adas/miniconda3/envs/open-mmlab/bin/python wise_ft.py out/ft/all/model.pth 0.7 out/ft/all_wise07/model.pth

Fine-tuning on one short drive narrows what the model has seen (e.g. a large flatbed truck absent
from the training part of the drive is missed); averaging the weights keeps much of the gain on
this sensor and restores the pretrained model's breadth. Both models share the architecture and the
same initialisation, so their weights interpolate cleanly (BatchNorm statistics included).
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_centerpoint import MODELS  # noqa: E402


def main():
    ft_path, alpha, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    ft = torch.load(ft_path, map_location="cpu")
    pre = torch.load(MODELS["pillar"][2], map_location="cpu")["state_dict"]
    sd = {}
    for k, v in ft["state_dict"].items():
        if k in pre and v.is_floating_point() and pre[k].shape == v.shape:
            sd[k] = alpha * v + (1 - alpha) * pre[k].to(v.dtype)
        else:
            sd[k] = v
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(dict(state_dict=sd, meta=dict(ft["meta"], wise_alpha=alpha, finetuned=os.path.abspath(ft_path))), out)
    print(f"wrote {out} (alpha {alpha})")


if __name__ == "__main__":
    main()
