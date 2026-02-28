#include <iostream>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "yolo_segmentation.hpp"

namespace fs = std::filesystem;

void printUsage(const char* program_name) {
    std::cout << "Usage: " << program_name << " <model_path> <input_folder> <output_folder>" << std::endl;
    std::cout << std::endl;
    std::cout << "Arguments:" << std::endl;
    std::cout << "  model_path     Path to yolov8x-seg.onnx model" << std::endl;
    std::cout << "  input_folder   Folder containing input images" << std::endl;
    std::cout << "  output_folder  Folder to save output masks" << std::endl;
    std::cout << std::endl;
    std::cout << "Example:" << std::endl;
    std::cout << "  " << program_name << " models/yolov8x-seg.onnx input/ output/" << std::endl;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        printUsage(argv[0]);
        return 1;
    }
    
    std::string model_path = argv[1];
    std::string input_folder = argv[2];
    std::string output_folder = argv[3];
    
    // 检查模型文件
    if (!fs::exists(model_path)) {
        std::cerr << "Error: Model file not found: " << model_path << std::endl;
        return 1;
    }
    
    // 检查输入文件夹
    if (!fs::exists(input_folder)) {
        std::cerr << "Error: Input folder not found: " << input_folder << std::endl;
        return 1;
    }
    
    // 创建输出文件夹
    fs::create_directories(output_folder);
    
    std::cout << "========================================" << std::endl;
    std::cout << "YOLOv8-seg Person Mask Generator" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Model: " << model_path << std::endl;
    std::cout << "Input: " << input_folder << std::endl;
    std::cout << "Output: " << output_folder << std::endl;
    std::cout << std::endl;
    
    // 加载模型
    std::cout << "Loading model..." << std::endl;
    yolo::YoloSegmentation yolo(model_path);
    std::cout << "Model loaded!" << std::endl << std::endl;
    
    // 支持的图片格式
    std::vector<std::string> extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"};
    
    // 遍历输入文件夹
    int processed = 0;
    int success = 0;
    
    for (const auto& entry : fs::directory_iterator(input_folder)) {
        if (!entry.is_regular_file()) continue;
        
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        
        // 检查是否为图片文件
        if (std::find(extensions.begin(), extensions.end(), ext) == extensions.end()) {
            continue;
        }
        
        std::string input_path = entry.path().string();
        std::string filename = entry.path().stem().string();
        std::string output_path = output_folder + "/" + filename + "_mask.jpg";
        
        std::cout << "[" << ++processed << "] Processing: " << entry.path().filename().string() << std::endl;
        
        // 读取图片
        cv::Mat image = cv::imread(input_path);
        if (image.empty()) {
            std::cerr << "  Warning: Failed to load image: " << input_path << std::endl;
            continue;
        }
        
        try {
            // 推理
            auto results = yolo.infer(image);
            
            // 生成 Person 掩膜
            cv::Mat mask = yolo.getPersonMask(image);
            
            // 保存掩膜
            if (cv::imwrite(output_path, mask)) {
                std::cout << "  ✓ Saved mask to: " << output_path;
                
                // 统计检测到的 Person 数量
                int person_count = 0;
                for (const auto& r : results) {
                    if (r.box.class_id == 0) person_count++;
                }
                std::cout << " (Found " << person_count << " person(s))" << std::endl;
                success++;
            } else {
                std::cerr << "  ✗ Failed to save: " << output_path << std::endl;
            }
            
        } catch (const std::exception& e) {
            std::cerr << "  ✗ Error processing image: " << e.what() << std::endl;
        }
    }
    
    std::cout << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Processing Complete!" << std::endl;
    std::cout << "Total images: " << processed << std::endl;
    std::cout << "Successful: " << success << std::endl;
    std::cout << "Failed: " << (processed - success) << std::endl;
    std::cout << "========================================" << std::endl;
    
    return 0;
}
