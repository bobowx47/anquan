import torch
import numpy as np
from PIL import ImageDraw
import random

class SLCutoutPIL(object):
    def __init__(self, n_holes, length, cut_fact=None):
        self.n_holes = n_holes
        self.length = length
        self.cut_fact = cut_fact
        if self.cut_fact is not None:
            assert length < 0, "length must be set to -1 but {} if cut_fact is not None!".format(length)

    def __call__(self, x):
        img_draw = ImageDraw.Draw(x)
        h, w = x.size[0], x.size[1]  # HWC

        # 拷贝实例变量到局部变量，方便处理
        _cut_fact = self.cut_fact
        _length = self.length

        # 检查是否处于无效状态：
        # (cut_fact未提供 且 length是无效的-1)
        if _cut_fact is None and _length < 0:
            # 如果是，我们强制使用 main_mlc.py 中定义的默认 cut_fact
            _cut_fact = 0.5

        # 现在我们基于修正后的局部变量来计算 cutout 尺寸
        if _cut_fact is not None:
            # （1）修复了拼写错误：使用 _cut_fact (来自 self.cut_fact)
            h_cutout = int(_cut_fact * h)
            w_cutout = int(_cut_fact * w)
        else:
            # （2）处理了逻辑错误：
            # 只有当 _cut_fact 为 None 且 _length 为正数时，才会执行这里
            h_cutout = int(_length)
            w_cutout = int(_length)
            
        for i in range(self.n_holes):
            y_c = np.random.randint(h)
            x_c = np.random.randint(w)

            y1 = np.clip(y_c - h_cutout // 2, 0, h)
            y2 = np.clip(y_c + h_cutout // 2, 0, h)
            x1 = np.clip(x_c - w_cutout // 2, 0, w)
            x2 = np.clip(x_c + w_cutout // 2, 0, w)
            fill_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            img_draw.rectangle([x1, y1, x2, y2], fill=fill_color)

        return x

class CutoutPIL(object):
    def __init__(self, cutout_factor=0.5):
        self.cutout_factor = cutout_factor

    def __call__(self, x):
        img_draw = ImageDraw.Draw(x)
        h, w = x.size[0], x.size[1]  # HWC
        h_cutout = int(self.cutout_factor * h + 0.5)
        w_cutout = int(self.cutout_factor * w + 0.5)
        y_c = np.random.randint(h)
        x_c = np.random.randint(w)

        y1 = np.clip(y_c - h_cutout // 2, 0, h)
        y2 = np.clip(y_c + h_cutout // 2, 0, h)
        x1 = np.clip(x_c - w_cutout // 2, 0, w)
        x2 = np.clip(x_c + w_cutout // 2, 0, w)
        fill_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        img_draw.rectangle([x1, y1, x2, y2], fill=fill_color)

        return x

class Cutout(object):
    """Randomly mask out one or more patches from an image.

    Args:
        n_holes (int): Number of patches to cut out of each image.
        length (int): The length (in pixels) of each square patch.
    """
    def __init__(self, n_holes, length):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        """
        Args:
            img (Tensor): Tensor image of size (C, H, W).
        Returns:
            Tensor: Image with n_holes of dimension length x length cut out of it.
        """
        h = img.size(1)
        w = img.size(2)

        mask = np.ones((h, w), np.float32)

        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1: y2, x1: x2] = 0.

        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask

        return img
