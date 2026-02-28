#include "yolo_segmentation.hpp"
#include <algorithm>
#include <numeric>
#include <memory>

namespace yolo {

YoloSegmentation::YoloSegmentation(const std::string& model_path, const std::string& log_level) 
    : env_(ORT_LOGGING_LEVEL_ERROR, log_level.c_str()) {
    
    // 配置会话选项
    session_options_.SetIntraOpNumThreads(4);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    // 加载模型
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);
    
    // 获取输入信息
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = session_->GetInputNameAllocated(0, allocator);
    input_names_.push_back(input_name.get());
    
    auto input_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    input_shape_ = std::vector<int64_t>(input_shape.begin(), input_shape.end());
    
    if (input_shape_.size() >= 4) {
        input_height_ = static_cast<int>(input_shape_[2]);
        input_width_ = static_cast<int>(input_shape_[3]);
    }
    
    std::cout << "Model loaded successfully!" << std::endl;
    std::cout << "Input shape: " << input_height_ << "x" << input_width_ << std::endl;
}

cv::Mat YoloSegmentation::preprocess(const cv::Mat& image, float& scale, cv::Size& pad) {
    int orig_w = image.cols;
    int orig_h = image.rows;
    
    // 计算缩放比例 (letterbox)
    scale = std::min(static_cast<float>(input_width_) / orig_w,
                     static_cast<float>(input_height_) / orig_h);
    
    int new_w = static_cast<int>(orig_w * scale);
    int new_h = static_cast<int>(orig_h * scale);
    
    // 计算填充
    pad.width = (input_width_ - new_w) / 2;
    pad.height = (input_height_ - new_h) / 2;
    
    // Resize
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    
    // 创建填充后的图像
    cv::Mat padded(input_height_, input_width_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(pad.width, pad.height, new_w, new_h)));
    
    // 转换为 float32 并归一化
    cv::Mat float_img;
    padded.convertTo(float_img, CV_32FC3, 1.0 / 255.0);
    
    // BGR -> RGB
    cv::cvtColor(float_img, float_img, cv::COLOR_BGR2RGB);
    
    // HWC -> CHW
    std::vector<cv::Mat> chw(3);
    cv::split(float_img, chw);
    
    cv::Mat input_tensor(input_height_ * input_width_ * 3, 1, CV_32FC1);
    float* data = input_tensor.ptr<float>();
    
    for (int c = 0; c < 3; ++c) {
        memcpy(data + c * input_height_ * input_width_, 
               chw[c].data, 
               input_height_ * input_width_ * sizeof(float));
    }
    
    return input_tensor.reshape(1, {1, 3, input_height_, input_width_});
}

float YoloSegmentation::iou(const Box& a, const Box& b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);
    
    float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    float union_area = area_a + area_b - intersection;
    
    return union_area > 0 ? intersection / union_area : 0;
}

std::vector<int> YoloSegmentation::nms(const std::vector<Box>& boxes) {
    std::vector<int> indices(boxes.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    std::sort(indices.begin(), indices.end(), 
              [&boxes](int a, int b) { return boxes[a].confidence > boxes[b].confidence; });
    
    std::vector<int> keep;
    while (!indices.empty()) {
        int current = indices[0];
        keep.push_back(current);
        
        std::vector<int> new_indices;
        for (size_t i = 1; i < indices.size(); ++i) {
            if (iou(boxes[current], boxes[indices[i]]) < nms_threshold_) {
                new_indices.push_back(indices[i]);
            }
        }
        indices = new_indices;
    }
    
    return keep;
}

std::vector<SegmentationResult> YoloSegmentation::postprocess(
    const std::vector<Ort::Value>& output_tensors,
    int orig_width, int orig_height,
    float scale, const cv::Size& pad) {
    
    std::vector<SegmentationResult> results;
    
    // YOLOv8-seg 输出: 
    // output0: [1, 116, 8400] - 检测结果 (84 + 32 掩膜系数)
    // output1: [1, 32, 160, 160] - 分割原型
    
    const float* detections = output_tensors[0].GetTensorData<float>();
    const float* prototypes = output_tensors[1].GetTensorData<float>();
    
    auto output0_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    auto output1_shape = output_tensors[1].GetTensorTypeAndShapeInfo().GetShape();
    
    int num_anchors = static_cast<int>(output0_shape[2]);
    int num_classes = 80;
    int num_mask_coeffs = 32;
    int proto_h = static_cast<int>(output1_shape[2]);
    int proto_w = static_cast<int>(output1_shape[3]);
    
    std::vector<Box> boxes;
    std::vector<std::vector<float>> mask_coeffs_list;
    
    // 解析检测结果
    for (int i = 0; i < num_anchors; ++i) {
        const float* det = detections + i * (num_classes + 4 + num_mask_coeffs);
        
        // 找到最大置信度类别
        float max_conf = 0;
        int max_cls = -1;
        for (int c = 0; c < num_classes; ++c) {
            if (det[4 + c] > max_conf) {
                max_conf = det[4 + c];
                max_cls = c;
            }
        }
        
        // 只保留 Person 类 (class_id = 0)
        if (max_cls != PERSON_CLASS_ID || max_conf < conf_threshold_) {
            continue;
        }
        
        // 解析框坐标 (中心点 + 宽高 -> 左上角 + 右下角)
        float cx = det[0];
        float cy = det[1];
        float w = det[2];
        float h = det[3];
        
        Box box;
        box.x1 = cx - w / 2;
        box.y1 = cy - h / 2;
        box.x2 = cx + w / 2;
        box.y2 = cy + h / 2;
        box.confidence = max_conf;
        box.class_id = max_cls;
        box.class_name = class_names_[max_cls];
        
        boxes.push_back(box);
        
        // 保存掩膜系数
        std::vector<float> coeffs(num_mask_coeffs);
        for (int m = 0; m < num_mask_coeffs; ++m) {
            coeffs[m] = det[4 + num_classes + m];
        }
        mask_coeffs_list.push_back(coeffs);
    }
    
    // NMS
    std::vector<int> keep_indices = nms(boxes);
    
    // 生成分割掩膜
    for (int idx : keep_indices) {
        SegmentationResult result;
        result.box = boxes[idx];
        
        // 计算掩膜: mask = prototype @ mask_coeffs
        cv::Mat mask(proto_h, proto_w, CV_32FC1);
        
        for (int y = 0; y < proto_h; ++y) {
            for (int x = 0; x < proto_w; ++x) {
                float val = 0;
                for (int c = 0; c < num_mask_coeffs; ++c) {
                    val += prototypes[c * proto_h * proto_w + y * proto_w + x] * mask_coeffs_list[idx][c];
                }
                mask.at<float>(y, x) = val;
            }
        }
        
        // Sigmoid 激活
        cv::Mat sigmoid_mask;
        cv::exp(-mask, sigmoid_mask);
        sigmoid_mask = 1.0f / (1.0f + sigmoid_mask);
        
        // 缩放到原图尺寸 (考虑 letterbox)
        cv::Mat resized_mask;
        cv::resize(sigmoid_mask, resized_mask, cv::Size(input_width_, input_height_), 0, 0, cv::INTER_LINEAR);
        
        // 去除填充
        int crop_x = pad.width;
        int crop_y = pad.height;
        int crop_w = static_cast<int>(orig_width * scale);
        int crop_h = static_cast<int>(orig_height * scale);
        
        cv::Mat cropped = resized_mask(cv::Rect(crop_x, crop_y, crop_w, crop_h));
        
        // 缩放到原始尺寸
        cv::Mat final_mask;
        cv::resize(cropped, final_mask, cv::Size(orig_width, orig_height), 0, 0, cv::INTER_LINEAR);
        
        // 二值化 (0 或 255)
        cv::Mat binary_mask;
        cv::threshold(final_mask, binary_mask, 0.5, 255, cv::THRESH_BINARY);
        binary_mask.convertTo(result.mask, CV_8UC1);
        
        results.push_back(result);
    }
    
    return results;
}

std::vector<SegmentationResult> YoloSegmentation::infer(const cv::Mat& image) {
    float scale;
    cv::Size pad;
    
    // 预处理
    cv::Mat input_tensor = preprocess(image, scale, pad);
    
    // 创建输入 tensor
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<int64_t> input_shape = {1, 3, input_height_, input_width_};
    
    Ort::Value input_ort = Ort::Value::CreateTensor<float>(
        allocator.GetInfo(),
        input_tensor.ptr<float>(),
        input_tensor.total(),
        input_shape.data(),
        input_shape.size()
    );
    
    // 运行推理
    std::vector<Ort::Value> output_tensors = session_->Run(
        Ort::RunOptions{nullptr},
        input_names_.data(),
        &input_ort,
        1,
        nullptr,  // 输出名称会自动处理
        0
    );
    
    // 获取输出名称（第一次运行时）
    if (output_names_.empty()) {
        auto output_count = session_->GetOutputCount();
        for (size_t i = 0; i < output_count; ++i) {
            auto output_name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(strdup(output_name.get()));
        }
    }
    
    // 后处理
    return postprocess(output_tensors, image.cols, image.rows, scale, pad);
}

cv::Mat YoloSegmentation::getPersonMask(const cv::Mat& image) {
    auto results = infer(image);
    
    // 创建黑色背景
    cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(0));
    
    // 合并所有 Person 掩膜
    for (const auto& result : results) {
        if (result.box.class_id == PERSON_CLASS_ID) {
            cv::bitwise_or(mask, result.mask, mask);
        }
    }
    
    return mask;
}

} // namespace yolo
