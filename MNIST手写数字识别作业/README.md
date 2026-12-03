# MNIST 手写数字识别作业

## 当前环境

- Python 3.9.7
- torch 2.8.0+cpu
- torchvision 0.23.0+cpu
- matplotlib 3.9.4

运行环境已具备 PyTorch 和 torchvision，无需重复安装。若在其他环境运行，可先安装 `requirements.txt` 中的依赖。

## 训练

在该目录的上一级运行：

```powershell
python .\MNIST手写数字识别作业\train_mnist.py --student-id "<your-id>" --student-name "<your-name>"
```

默认使用 torchvision 下载的 MNIST，训练 3 轮。运行后在 `输出` 目录生成 loss 曲线、测试结果与签名汇总图、卷积特征图、训练日志和模型权重。

首次不带签名的基准运行可加 `--no-signature`，结果默认单独写入 `输出/基准运行`，不会覆盖正式签名结果。

## 提交图片

按作业要求提交以下三张图：

1. `输出/torch版本终端_实际截图.png`
2. `输出/训练准确率与签名.png`
3. `输出/卷积特征图.png`

签名字段请在本地运行时通过命令行参数填写，不要把个人信息保存在公开仓库。旧的终端样式示意图不作为提交材料。
