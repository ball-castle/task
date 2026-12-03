# CIFAR-10 三类分类实验

## 数据和类别

本实验使用 CIFAR-10 官方 Python 版本，仅保留 `automobile`、`bird` 和 `cat` 三类。官方训练集每类 5,000 张，测试集每类 1,000 张。每幅 32×32 RGB 图像按 R、G、B 通道展平为 3,072 维特征。

官方数据页：https://cave.cs.toronto.edu/kriz/cifar.html  
Python 压缩包 MD5：`c58f30108f718f92721af3b95e74349a`

## 运行

本程序将 SVM 参数搜索和 Nyström RBF 特征映射放在 CUDA GPU 上运行。建议使用 NVIDIA GPU 和 Python 3.11。

1. 在本目录创建独立环境并安装 CUDA 12.8 版 PyTorch 与其他依赖：

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
   ```

2. 下载 CIFAR-10 Python 压缩包，核对上述 MD5，并解压到 `数据集\cifar-10-batches-py`。
3. 在本目录运行：

   ```powershell
   .\.venv\Scripts\python.exe .\实验程序.py
   ```

   或者指定解压目录：

   ```powershell
   .\.venv\Scripts\python.exe .\实验程序.py --data-dir "D:\datasets\cifar-10-batches-py"
   ```

程序只用官方训练集中的 20%（每类 1,000 张）作参数验证。选定参数后，模型使用全部 15,000 张训练图像重训，最终只在官方测试集 3,000 张图像上评估。

## 方法说明

- Gaussian Bayes 对每个像素通道使用类别条件独立的高斯分布，并设置方差下限。
- Fisher 使用共享的池化对角类内协方差和迹缩放正则项。
- 线性和 RBF SVM 均按一对多平方铰链损失拟合，并由 PyTorch L-BFGS 在 CUDA 上优化。RBF 核以 128 个训练样本构造 Nyström 近似映射。
- 参数搜索比较线性 SVM 的 C，以及 RBF SVM 的 C 和 γ。Bayes/Fisher、数据处理、指标和绘图按本实验实现；SVM 优化器及 GPU 张量运算使用 PyTorch。
- 高阶验证比较 RGB 与灰度的 Bayes 结果、不同汽车类先验下的 Fisher 结果，以及线性和近似 RBF SVM 的参数表现。

结果、CSV 表格和图形写入 `结果`。
