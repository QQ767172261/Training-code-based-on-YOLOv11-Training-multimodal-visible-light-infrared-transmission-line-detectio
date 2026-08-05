无人机智慧巡检-  **可见光 - 红外输电线路数据集**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cf2f89160edd444dad1006ce1da47311.png)

训练集：280，测试集：400，验证集：200
图片总数：880
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ef41d84b52af4ee5ab216fb02f3fed5a.png)

【采集平台：使用DJI Phantom 4 Pro Plus v2.0无人机，搭载FLIR Vue Pro R红外相机（同时获取VL和IR图像）】
【裁剪与尺寸统一：将对齐后的图像裁剪并resize至256×256，保证所有样本尺寸一致】
【像素级标注：手动标注每张图像中输电线路的像素级ground truth（GT），用于模型训练与评估】
【数据来源，有对应的论文】
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/76859da66906406397f6e793d2bb4a42.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9ae2dcb993e74cfaabb63fc91d656d57.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6bf88a8a2eee4058ac1a5673d1a06b95.png)

以下文字及代码仅供参考学习使用。
基于 **YOLOv11** 的训练代码。

### ⚠️ 关键技术说明：关于“像素级标注”与 YOLO

你提到数据集中包含**“像素级标注（Ground Truth）”**。
- **YOLO系列（包括v11）** 是**目标检测**算法，它使用的是**边界框**标注，而不是像素级的语义分割标注。
- **解决方案**：
    1.  **转换标注**：你需要将像素级标注（通常是掩码图）转换为边界框（.txt格式，包含 `class x_center y_center width height`）。
    2.  **输入模式**：由于你有可见光（VL）和红外（IR）两组图像，YOLOv11 原生支持 3 通道输入。常见的做法是将 IR 图像作为第 4 通道（RGBA模式），或者将 IR 图像复制三份凑成 3 通道，或者直接融合（如将 VL 和 IR 叠加）。
    - *注：下面的代码默认假设你已经将数据整理为 YOLO 标准格式（图片+txt标签）。*

---

### 1. 数据集配置 (`transmission_line.yaml`)

请创建此文件，并根据你实际存放图片的路径修改 `train`, `val`, `test` 的路径。

```yaml
# transmission_line.yaml
path: ./datasets/transmission_line  # 数据集根目录
train: images/train  # 训练集图片文件夹 (280张)
val: images/val      # 验证集图片文件夹 (200张)
test: images/test    # 测试集图片文件夹 (400张)

# 类别定义
nc: 1
names:
  - power_line  # 输电线路
```

---

### 2. YOLOv11 训练代码 (`train.py`)

针对输电线路**细长、背景复杂（天空、树木干扰）**的特点，我在代码中做了一些针对性配置。

```python
from ultralytics import YOLO
import warnings

# 忽略警告
warnings.filterwarnings('ignore')

def train_power_line_model():
    # 1. 加载 YOLOv11 模型
    # 推荐使用 yolo11n.pt (Nano) 或 yolo11s.pt (Small)
    # 因为数据集较小 (880张)，过大的模型容易过拟合，小模型泛化性更好且推理快
    model = YOLO('yolo11n.pt')  

    # 2. 开始训练
    results = model.train(
        data='transmission_line.yaml', # 数据集配置文件
        epochs=300,                    # 训练轮数 (数据量小，建议多训几轮)
        imgsz=256,                     # 输入尺寸 (必须与你的数据集裁剪尺寸一致)
        batch=16,                      # 批次大小 (根据你的显存调整，256尺寸可以设大一点)
        name='yolo11_powerline_v1',    # 实验名称
        project='runs/train',          # 保存路径
        device=0,                      # 使用 GPU 0，若无 GPU 设为 'cpu'
        workers=4,                     # 数据加载线程数
        
        # --- 针对输电线路检测的优化参数 ---
        patience=50,                   # 早停机制，防止过拟合
        lr0=0.01,                      # 初始学习率
        lrf=0.01,                      # 最终学习率
        momentum=0.937,                # 动量
        weight_decay=0.0005,           # 权重衰减
        warmup_epochs=3.0,             # 预热轮数
        warmup_momentum=0.8,           # 预热动量
        
        # 数据增强 (输电线路细长，需谨慎使用增强)
        hsv_h=0.015,                   # 色调增强 (红外图通常不需要，但在混合训练时有用)
        hsv_s=0.7,                     # 饱和度增强
        hsv_v=0.4,                     # 亮度增强 (适应不同光照下的可见光图)
        flipud=0.5,                    # 上下翻转 (非常重要，线路可能在上方也可能在下方)
        fliplr=0.5,                    # 左右翻转
        mosaic=0.5,                    # Mosaic增强 (0.5-1.0，有助于检测小目标线路)
        mixup=0.0,                     # MixUp增强 (对于细长物体可能产生噪点，建议关闭或设低)
    )

    # 3. 验证与测试
    # 验证集指标
    metrics_val = model.val()
    
    # 测试集指标 (使用你划分好的400张测试图)
    # 注意：这里需要指定 data 参数指向测试集配置，或者直接读取验证时的最佳权重
    model.val(split='test', data='transmission_line.yaml')

if __name__ == '__main__':
    train_power_line_model()
```

---

### 3. 数据处理建议 (针对你的数据集)

由于你提到使用了 **DJI Phantom 4 + FLIR Vue Pro R**，这意味着你拥有成对的 **VL (可见光)** 和 **IR (红外)** 图像。为了最大化利用这些数据进行 YOLO 训练，建议采用以下两种策略之一：

#### 策略 A：通道融合 (推荐)
YOLOv11 默认输入是 3 通道。你可以将红外图和可见光图融合。
- **方法**：将红外图像（单通道）复制 3 份作为 RGB，或者将红外图作为“热图”叠加在可见光图上。
- **代码修改**：无需修改训练代码，只需在预处理阶段将图片处理好放入 `images/` 文件夹。

#### 策略 B：多模态输入 (高级)
如果你想让模型同时“看”到 VL 和 IR 的原始信息（共 4 通道：R, G, B, IR）。
- **代码修改**：需要修改 YOLOv11 的模型配置文件，将输入层从 `3` 改为 `4`。
- **修改位置**：在 `ultralytics/cfg/models/v11/yolo11n.yaml` 中，将第一层的 `3` 改为 `4`，然后重新加载权重进行训练。

### 4. 预期结果

运行上述代码后，你将在 `runs/train/yolo11_powerline_v1` 目录下看到：
- **混淆矩阵**：查看是否有误检（如将树木误检为线路）。
- **PR 曲线**：评估在不同置信度下的检测准确率。
- **最佳权重**：`weights/best.pt`，用于后续的推理。
