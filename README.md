# 当代人工智能作业三：CIFAR-10 图像分类

> GitHub 仓库链接：[https://github.com/crystal632/AI-Assignment3-CIFAR10](https://github.com/crystal632/AI-Assignment3-CIFAR10)

## 1. 项目内容
- 数据集：CIFAR-10，50,000 张训练图像、10,000 张测试图像，10 类，图像大小 32×32。
- 划分：原始 50,000 张训练图像按固定随机种子划分为 45,000 张训练集和 5,000 张验证集；官方 10,000 张测试集只用于最终评估。
- 模型：自定义 CNN，包含卷积、Batch Normalization、ReLU、最大池化和 Dropout。
- 优化：AdamW、权重衰减、余弦退火学习率调度；训练集使用随机裁剪和随机水平翻转。
- 输出：训练/验证 loss 与 accuracy 曲线、测试集混淆矩阵、每类 precision/recall/F1、误分类样本图。

## 2. 环境安装
建议使用 Python 3.10/3.11。安装 PyTorch 时请根据自己的 CPU/GPU 环境选择官方安装命令，然后执行：

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. 运行
```bash
python train.py --epochs 2 --batch-size 128 --lr 0.001 --seed 42
```
首次运行会自动下载 CIFAR-10。若网络或显存不足，可将 `--batch-size` 改为 64，或将 `--workers` 改为 0。CPU 训练可能需要较长时间。

## 4. 结果文件
训练完成后检查 `outputs/`：
- `best_model.pt`：验证集准确率最高的模型参数
- `history.json`：每轮训练/验证指标
- `metrics.json`：测试集总准确率、每类指标及混淆矩阵数值
- `training_curves.png`：loss/accuracy 曲线
- `confusion_matrix.png`：测试集混淆矩阵
- `misclassified_examples.png`：误分类样本示例
- `predictions.npz`：测试集真实标签、预测标签和概率

## 5. 可复现性
固定随机种子为 42。测试集不参与训练和模型选择；模型按验证集准确率选取，最后仅对最佳模型进行一次测试评估。不同硬件、PyTorch 版本及算子实现可能带来轻微数值差异。

## 6. 提交前检查
1. 运行完整训练和测试流程，确认 `outputs/metrics.json` 与图像文件已生成。
2. 根据真实输出填写实验报告中的测试准确率、每类结果和误分类分析。
3. 将 `model.py`、`train.py`、`requirements.txt`、`README.md` 推送到 GitHub。
4. 将实际 GitHub 仓库 URL 填入 PDF 报告首页。
5. 报告不超过 5 页，导出 PDF 后上传课程提供的坚果云链接。

**注意：本项目不预填虚构准确率。报告中的结果必须来自你实际运行生成的 `outputs/metrics.json`。**
