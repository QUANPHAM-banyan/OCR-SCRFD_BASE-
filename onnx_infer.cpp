// Minimal ONNX Runtime C++ inference scaffold for the character detector.
//
// This program deliberately reports raw model outputs instead of decoding
// detections. Export the PyTorch model first, then confirm output ordering and
// shapes before adding stride decoding, NMS, and plate-text reconstruction.

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct PreprocessedImage {
    std::vector<float> chw;
    float scale;
    int pad_x;
    int pad_y;
    int original_width;
    int original_height;
};

PreprocessedImage preprocess_image(const std::string& image_path, int input_size) {
    const cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        throw std::runtime_error("Could not read image: " + image_path);
    }

    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

    const float scale = std::min(
        static_cast<float>(input_size) / static_cast<float>(gray.cols),
        static_cast<float>(input_size) / static_cast<float>(gray.rows));
    const int resized_width = static_cast<int>(gray.cols * scale);
    const int resized_height = static_cast<int>(gray.rows * scale);

    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(resized_width, resized_height),
               0.0, 0.0, cv::INTER_LINEAR);

    cv::Mat canvas(input_size, input_size, CV_8UC1, cv::Scalar(128));
    const int pad_x = (input_size - resized_width) / 2;
    const int pad_y = (input_size - resized_height) / 2;
    resized.copyTo(canvas(cv::Rect(pad_x, pad_y, resized_width, resized_height)));

    const std::size_t plane_size =
        static_cast<std::size_t>(input_size) * static_cast<std::size_t>(input_size);
    std::vector<float> chw(3 * plane_size);
    for (int y = 0; y < input_size; ++y) {
        const auto* row = canvas.ptr<std::uint8_t>(y);
        for (int x = 0; x < input_size; ++x) {
            const float value = static_cast<float>(row[x]) / 255.0F;
            const std::size_t pixel =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(input_size) +
                static_cast<std::size_t>(x);
            // process.py converts to grayscale and replicates it across RGB.
            chw[pixel] = value;
            chw[plane_size + pixel] = value;
            chw[2 * plane_size + pixel] = value;
        }
    }

    return {std::move(chw), scale, pad_x, pad_y, bgr.cols, bgr.rows};
}

void print_shape(const std::vector<std::int64_t>& shape) {
    std::cout << '[';
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) std::cout << ", ";
        std::cout << shape[i];
    }
    std::cout << ']';
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <model.onnx> <image> [input-size]\n";
        return 2;
    }

    try {
        const std::string model_path = argv[1];
        const std::string image_path = argv[2];
        const int input_size = argc == 4 ? std::stoi(argv[3]) : 640;
        if (input_size <= 0) {
            throw std::invalid_argument("input-size must be a positive integer");
        }

        PreprocessedImage image = preprocess_image(image_path, input_size);

        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "scrfd_ocr_inference");
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_options.SetIntraOpNumThreads(1);

        const std::filesystem::path model_file(model_path);
        Ort::Session session(env, model_file.c_str(), session_options);
        Ort::AllocatorWithDefaultOptions allocator;

        if (session.GetInputCount() != 1) {
            throw std::runtime_error("Expected one model input; found " +
                                     std::to_string(session.GetInputCount()));
        }
        auto input_name = session.GetInputNameAllocated(0, allocator);
        const char* input_names[] = {input_name.get()};
        const std::vector<std::int64_t> input_shape = {
            1, 3, input_size, input_size};
        auto memory_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, image.chw.data(), image.chw.size(),
            input_shape.data(), input_shape.size());

        const std::size_t output_count = session.GetOutputCount();
        std::vector<Ort::AllocatedStringPtr> output_names;
        std::vector<const char*> output_name_ptrs;
        output_names.reserve(output_count);
        output_name_ptrs.reserve(output_count);
        for (std::size_t i = 0; i < output_count; ++i) {
            output_names.push_back(session.GetOutputNameAllocated(i, allocator));
            output_name_ptrs.push_back(output_names.back().get());
        }

        auto outputs = session.Run(
            Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
            output_name_ptrs.data(), output_name_ptrs.size());

        std::cout << "Input image: " << image_path << '\n'
                  << "Original size: " << image.original_width << 'x'
                  << image.original_height << '\n'
                  << "Model input: [1, 3, " << input_size << ", "
                  << input_size << "]\n"
                  << "Letterbox scale/padding: " << image.scale << ", "
                  << image.pad_x << ", " << image.pad_y << '\n'
                  << "Raw model outputs (" << outputs.size() << "):\n";

        for (std::size_t i = 0; i < outputs.size(); ++i) {
            std::cout << "  " << output_names[i].get() << ": ";
            if (!outputs[i].IsTensor()) {
                std::cout << "non-tensor output\n";
                continue;
            }
            const auto info = outputs[i].GetTensorTypeAndShapeInfo();
            std::cout << "shape=";
            print_shape(info.GetShape());
            std::cout << ", elements=" << info.GetElementCount() << '\n';
        }

        std::cout << "Postprocessing is not implemented yet. Confirm the exported "
                     "ONNX output order/shapes before adding decode and NMS.\n";
    } catch (const Ort::Exception& error) {
        std::cerr << "ONNX Runtime error: " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
