# YOLOv8-seg Person Mask Generator

基于 YOLOv8-seg 的 C++ 实例分割推理工程，用于提取图像中 Person 类的掩膜。

## 功能特性

- ✅ 使用 YOLOv8-seg ONNX 模型进行推理
- ✅ 支持批量处理文件夹中的图片
- ✅ 输出黑白两色掩膜图（白色=Person，黑色=背景）
- ✅ Letterbox 预处理保持图像比例
- ✅ NMS 后处理去除重复检测
- ✅ 支持多 Person 场景的掩膜合并

## 工程结构

```
yolo26test/
├── CMakeLists.txt          # CMake 构建配置
├── README.md               # 本文件
├── include/
│   └── yolo_segmentation.hpp    # YOLO 分割类头文件
├── src/
│   ├── main.cpp            # 主程序入口
│   └── yolo_segmentation.cpp    # YOLO 推理实现
├── models/                 # 模型文件夹（需自行放置）
│   └── yolov8x-seg.onnx   # YOLOv8-seg 模型
├── input/                  # 输入图片文件夹
└── output/                 # 输出掩膜文件夹
```

## 环境要求

- C++17 编译器
- CMake >= 3.16
- OpenCV >= 4.5
- ONNX Runtime >= 1.12

### macOS 安装依赖

```bash
# 安装 OpenCV
brew install opencv

# 安装 ONNX Runtime
brew install onnxruntime
```

### Ubuntu 安装依赖

```bash
# 安装 OpenCV
sudo apt-get install libopencv-dev

# 安装 ONNX Runtime (需要手动下载或使用 pip 安装 Python 版后提取)
# 参考: https://onnxruntime.ai/docs/install/
```

## 构建工程

```bash
# 克隆仓库
git clone https://github.com/kiritio-173/yolo26test.git
cd yolo26test

# 创建构建目录
mkdir build && cd build

# 配置
cmake ..

# 编译
make -j4
```

## 使用方法

### 准备模型

下载 YOLOv8-seg ONNX 模型并放置在 `models/` 目录：

```bash
# 使用 ultralytics 导出
pip install ultralytics
yolo export model=yolov8x-seg.pt format=onnx simplify

# 将导出的 yolov8x-seg.onnx 复制到 models/ 目录
cp yolov8x-seg.onnx models/
```

### 运行程序

```bash
./yolo26test <model_path> <input_folder> <output_folder>
```

### 示例

```bash
# 基本用法
./yolo26test models/yolov8x-seg.onnx input/ output/

# 完整示例
mkdir -p input output
# 将测试图片放入 input/ 目录
./yolo26test models/yolov8x-seg.onnx input/ output/
# 查看 output/ 目录生成的 *_mask.jpg 文件
```

## 输入输出

### 输入

- 格式：JPG, JPEG, PNG, BMP, WebP
- 位置：`input_folder` 指定的文件夹

### 输出

- 格式：JPG（灰度图）
- 命名：`<原文件名>_mask.jpg`
- 像素值：
  - 255 (白色)：Person 区域
  - 0 (黑色)：背景区域

## 算法流程

1. **预处理**
   - Letterbox resize 保持宽高比
   - 归一化到 [0, 1]
   - BGR → RGB
   - HWC → CHW

2. **推理**
   - ONNX Runtime 运行模型
   - 获取检测框和分割原型

3. **后处理**
   - 解析检测框（中心点+宽高 → 左上角+右下角）
   - 掩膜系数与原型相乘生成掩膜
   - Sigmoid 激活
   - 缩放到原图尺寸

4. **输出**
   - 合并所有 Person 掩膜
   - 二值化输出

## 性能优化

可通过修改 `yolo_segmentation.hpp` 中的参数调整：

```cpp
conf_threshold_ = 0.25f;  // 置信度阈值（越高越严格）
nms_threshold_ = 0.45f;   // NMS IoU 阈值（越低去重越严格）
```

## 待改进项

- [ ] 支持 GPU/CUDA 加速
- [ ] 多线程并行处理多张图片
- [ ] 支持视频输入
- [ ] 支持其他类别分割
- [ ] 掩膜边缘优化

## 许可证

MIT License

## 作者

Created by OpenClaw Assistant

## 更新日志

### v1.0.0 (2026-02-28)
- 🎉 初始版本发布
- 支持 YOLOv8-seg ONNX 推理
- Person 类掩膜提取
- 批量图片处理
