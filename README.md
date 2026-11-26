# Project 1：用 NumPy 复现 OpenCLIP ViT-B/32 图像塔

本仓库是 Python 程序设计课程项目一的提交代码。目标是在**不使用 PyTorch / OpenCLIP** 的条件下，
仅用 NumPy 实现 OpenCLIP ViT-B/32 图像塔的一次前向计算：输入预处理后的图像张量
`[B, 3, 224, 224]`，输出每张图一行 `[B, 512]` 的单位长度特征向量。

权重由课程提供，不训练任何参数。本次实现只修改了 `image_encoder.py`，
`assets/reference_outputs.npz` 从未作为编码器输入。

`python check.py --stage all` 的八个检查项全部通过：

```
assets       PASS: 152 matching visual tensors and ten image/reference pairs
preprocess   PASS shape=(10, 3, 224, 224) max_abs=0.000e+00 mean_abs=0.000e+00
patches      PASS shape=(2, 49, 3072)     max_abs=0.000e+00 mean_abs=0.000e+00
tokens       PASS shape=(2, 50, 768)      max_abs=4.578e-05 mean_abs=1.267e-06
block0       PASS shape=(2, 50, 768)      max_abs=5.871e-06 mean_abs=3.174e-07
last_tokens  PASS shape=(2, 50, 768)      max_abs=4.864e-05 mean_abs=2.729e-06
output       PASS shape=(10, 512)         max_abs=5.662e-07 mean_abs=8.256e-08
batch        PASS shape=(3, 512)          max_abs=4.768e-07 mean_abs=7.593e-08
Requested numerical checks passed. The reference file is never an encoder input.
```

## 目录结构

```
project1/
├── image_encoder.py        # 本次实现的文件：六个 TODO（patchify / 注意力 / block / embed / 输出）
├── helpers.py              # 课程提供：LayerNorm、精确 erf GELU、softmax、单位化
├── preprocess_image.py     # 课程提供：缩放、中心裁剪、CLIP 均值方差归一化
├── runtime.py              # 课程提供：加载权重与图像
├── check.py                # 课程提供：逐阶段数值比对
├── run.py                  # 课程提供：命令行，生成 output_tokens.npz
├── transformer_steps.py    # 课程提供：单 block 的逐行算术示例
├── config.json             # 模型结构配置
├── requirements.txt        # 依赖清单
├── PPT-CODE-MAP.txt        # 讲义页码与代码行的对应
├── SOURCE-MANIFEST.json    # 附件来源与校验信息
├── weights/
│   ├── manifest.json       # 152 个张量的名称、形状、dtype 与 SHA-256
│   └── image_encoder.npz   # 视觉权重（未上传，见下文“数据与权重”）
├── assets/                 # 10 张测试图、图像清单、参考输出（reference_outputs.npz）
├── lecture-demos/          # 课堂示例与示例图片
├── practice/               # 12 道 NumPy 练习题（课程附件）
├── docs/                   # 实验报告 PDF
├── ASSIGNMENT.md           # 课程原始任务说明
└── output_tokens.npz       # 10 张图的输出结果（可重新生成）
```

## 环境与依赖

- Python 3.9 及以上（开发环境 3.12；3.8 环境也能跑通 `check.py`）
- `numpy >= 1.24`、`Pillow >= 9.2`（`imageio` 只有 `lecture-demos/` 的课堂示例会用到）
- 纯 CPU，不需要 GPU、PyTorch、OpenCLIP，也不需要联网

```bash
python -m pip install -r requirements.txt
```

## 数据与权重

- `assets/`：10 张测试图（`images.json` 记录了来源与 SHA-256）和 `reference_outputs.npz`，
  已包含在仓库中，`check.py` 直接可用。
- `weights/image_encoder.npz`：152 个视觉权重张量，**共 326 MB**，超过 GitHub 单文件 100 MB
  的限制，因此没有上传。请从课程附件 `project1-numpy-student.zip` 中取出该文件，放回
  `weights/` 目录即可；`weights/manifest.json` 里有每个张量的 SHA-256，可用
  `python check.py --stage assets` 校验文件是否正确。

## 运行

在仓库根目录执行：

```bash
python check.py --stage assets      # 校验 152 个张量与 10 组图像/参考
python check.py --stage all         # 七个数值阶段依次比对
python run.py --output output_tokens.npz
```

也可以只查一个阶段，顺序为
`preprocess → patches → tokens → block0 → last_tokens → output → batch`：

```bash
python check.py --stage patches
```

用自己准备的图片编码（输出为 `[N, 512]` 的 float32，每行模长为 1）：

```bash
python run.py --images path/to/a.jpg path/to/b.png --output my_tokens.npz
```

## 实现内容

六个 TODO 全部位于 `image_encoder.py`，只使用 `reshape`、`transpose`、`@`、广播与索引：

| TODO | 函数 | 形状变化 |
| --- | --- | --- |
| 01 | `ImageEncoder.patchify` | `[B,3,224,224] → [B,49,3072]` |
| 02 | `MultiHeadAttention.split_heads` | `[B,N,768] → [B,12,N,64]` |
| 03 | `MultiHeadAttention.__call__` | 缩放点积分数、加权、合并头、输出投影 |
| 04 | `TransformerBlock.__call__` | 两条残差 + GELU MLP |
| 05 | `ImageEncoder.embed` | `[B,49,3072] → [B,50,768]`（投影、CLS、位置编码） |
| 06 | `ImageEncoder.__call__` | `[B,50,768] → [B,768] → [B,512]` |

实现时按课程约定的几条规则处理：线性层权重按 `[out,in]` 存储，前向写 `W.T`；
`visual.proj` 已经是 `[in,out]`，不再转置；patch 投影没有 bias；
每个 block 只有两条残差、没有 LayerScale；LayerNorm 的 `eps=1e-5`，激活用精确 erf GELU。

## 实验报告

完整的方法、代码说明、逐阶段误差与问题记录见
[`docs/实验报告_成荣涛_2025681117.pdf`](docs/实验报告_成荣涛_2025681117.pdf)。
