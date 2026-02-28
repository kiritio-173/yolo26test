#ifndef YOLO_SEGMENTATION_HPP
#define YOLO_SEGMENTATION_HPP

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <iostream>

namespace yolo {

// 检测框结构
struct Box {
    float x1, y1, x2, y2;
    float confidence;
    int class_id;
    std::string class_name;
};

// 分割结果结构
struct SegmentationResult {
    Box box;
    cv::Mat mask;  // 分割掩膜 (0-255)
};

class YoloSegmentation {
public:
    YoloSegmentation(const std::string& model_path, 
                     const std::string& log_level = "ERROR");
    ~YoloSegmentation() = default;

    // 推理单张图片
    std::vector<SegmentationResult> infer(const cv::Mat& image);
    
    // 获取 Person 类的掩膜 (黑白图)
    cv::Mat getPersonMask(const cv::Mat& image);
    
    // 设置置信度阈值
    void setConfidenceThreshold(float thresh) { conf_threshold_ = thresh; }
    void setNmsThreshold(float thresh) { nms_threshold_ = thresh; }

private:
    // 预处理
    cv::Mat preprocess(const cv::Mat& image, float& scale, cv::Size& pad);
    
    // 后处理
    std::vector<SegmentationResult> postprocess(
        const std::vector<Ort::Value>& output_tensors,
        int orig_width, int orig_height,
        float scale, const cv::Size& pad);
    
    // NMS
    std::vector<int> nms(const std::vector<Box>& boxes);
    
    // 计算 IoU
    float iou(const Box& a, const Box& b);

    // ONNX Runtime 相关
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    Ort::SessionOptions session_options_;
    
    // 输入输出信息
    std::vector<int64_t> input_shape_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
    
    // 模型参数
    int input_width_ = 640;
    int input_height_ = 640;
    float conf_threshold_ = 0.25f;
    float nms_threshold_ = 0.45f;
    
    // COCO 类别 (YOLOv8-seg 默认 80 类)
    std::vector<std::string> class_names_ = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
        "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };
    
    // Person 类的 ID
    const int PERSON_CLASS_ID = 0;
};

} // namespace yolo

#endif // YOLO_SEGMENTATION_HPP
