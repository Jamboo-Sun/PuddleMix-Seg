# PuddleMix-Seg

PuddleMix-Seg 的公开代码、模型结构说明、数据分组清单、许可证和使用说明已整理到百度网盘压缩包中。

## 百度网盘下载

- 文件名：`PuddleMix-Seg-GitHub-public.zip`
- 分享链接：https://pan.baidu.com/s/14NN7yNtQt_a3KeJyvZroMw
- 提取码：`r3ur`

## 压缩包内容

- `model.py`：PuddleMix-Seg 完整模型结构
- `mix_attention.py`：轻量级混合注意力模块 LHAM
- `ddrnet23_slim_upstream.py`：DDRNet-23-slim 主干实现
- `data/manifest.csv`：984 组图像和掩膜的划分清单
- `data/groups.csv`：训练集、验证集和测试集的分组信息
- `data/links.csv`：时序关联和视觉相似性关联记录
- `data/verification.json`：数据划分核验结果
- `requirements.txt`：运行依赖
- `NOTICE.md` 和许可证文件：第三方代码与数据来源说明

压缩包包含模型代码和数据划分元数据。原始 Puddle-1000 图片、掩膜和训练权重不包含在该压缩包中。
