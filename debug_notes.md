# 调试记录

### 报错事件一：MNIST 数据集下载超时或失败

- **现象**：运行 `train_simple_cnn.py` 时，程序卡在 `Downloading http://yann.lecun.com/exdb/mnist/...` 很久，最终报 `urllib.error.URLError: <urlopen error [WinError 10060] 由于连接方在一段时间后没有正确答复或连接的主机没有反应，连接尝试失败。>`
- **原因分析**：`torchvision` 默认从原始国外服务器或 AWS 镜像拉取 MNIST 数据，国内网络环境访问这些服务器常常不稳定，导致 HTTP 超时或中断。
- **修改点（解决方案）**：
  采用离线下载方式：
  1. 使用迅雷或浏览器手动下载 4 个数据集文件：`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`。
  2. 在 `hw05` 目录下新建路径 `data/MNIST/raw/`。
  3. 将这 4 个压缩包不解压，直接拖入 `raw/` 文件夹。
  4. 再次运行代码，`torchvision` 检测到文件存在，自动跳过下载，直接读取成功。

### 报错事件二：Tensor 所在设备不匹配 (CPU/GPU 冲突)

- **现象**：`RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`
- **原因分析**：模型已经加载到了 GPU (`model.to(device)`)，但是在数据遍历时，忘了将数据 `images` 和 `labels` 移动到 GPU 上，导致前向传播时 CPU 的张量传给了 GPU 的模型。
- **修改点**：
  在训练循环和评估循环中，获取到 DataLoader 的数据后，加上 `.to(device)` 方法：
  ```python
  for images, labels in train_loader:
      images, labels = images.to(device), labels.to(device) # 新增此行