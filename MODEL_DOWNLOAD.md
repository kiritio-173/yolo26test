# 模型下载说明

由于网络限制，模型文件 `yolov8x-seg.onnx` 需要手动下载。

## 下载方式

### 方式1：从 Ultralytics 官方下载

```bash
# 使用 Python 下载
pip install ultralytics
yolo export model=yolov8x-seg.pt format=onnx

# 复制到 models 目录
cp yolov8x-seg.onnx models/
```

### 方式2：直接下载 ONNX 模型

访问以下链接下载：
- https://github.com/ultralytics/assets/releases
- 搜索 `yolov8x-seg.onnx` 并下载

### 方式3：使用较小的模型（推荐测试用）

```bash
# 下载 yolov8n-seg.onnx (小模型，速度快)
curl -L -o models/yolov8n-seg.onnx \
  "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.onnx"
```

## 模型大小对比

| 模型 | 大小 | 速度 | 精度 |
|------|------|------|------|
| yolov8n-seg.onnx | ~6MB | 快 | 较低 |
| yolov8s-seg.onnx | ~23MB | 较快 | 中等 |
| yolov8m-seg.onnx | ~68MB | 中等 | 较高 |
| yolov8l-seg.onnx | ~147MB | 较慢 | 高 |
| yolov8x-seg.onnx | ~265MB | 最慢 | 最高 |

## 测试图片

测试图片 `test_person.jpg` 已创建，包含两个简化的人形轮廓。

或者使用自己的图片放入 `input/` 目录。

## 运行测试

```bash
# 编译项目
cd build
make -j4

# 运行（使用小模型测试）
./yolo26test models/yolov8n-seg.onnx input/ output/

# 或使用完整模型
./yolo26test models/yolov8x-seg.onnx input/ output/
```

## 预期输出

```
========================================
YOLOv8-seg Person Mask Generator
========================================
Model: models/yolov8x-seg.onnx
Input: input/
Output: output/

Loading model...
Model loaded!

[1] Processing: test_person.jpg
  ✓ Saved mask to: output/test_person_mask.jpg (Found X person(s))

========================================
Processing Complete!
Total images: 1
Successful: 1
Failed: 0
========================================
```

## 输出文件

- `output/*.jpg` - 黑白掩膜图（白色=Person，黑色=背景）
