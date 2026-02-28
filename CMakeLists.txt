cmake_minimum_required(VERSION 3.16)
project(yolo26test VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找依赖包
find_package(OpenCV REQUIRED)

# ONNX Runtime 路径设置
set(ONNXRUNTIME_ROOT_PATH "")

# 尝试常见安装路径
if(APPLE)
    list(APPEND ONNXRUNTIME_SEARCH_PATHS
        "/usr/local/onnxruntime"
        "/opt/onnxruntime"
        "$ENV{HOME}/onnxruntime"
        "/opt/homebrew/opt/onnxruntime"
        "/opt/homebrew/Cellar/onnxruntime"
    )
else()
    list(APPEND ONNXRUNTIME_SEARCH_PATHS
        "/usr/local/onnxruntime"
        "/opt/onnxruntime"
        "$ENV{HOME}/onnxruntime"
    )
endif()

# 搜索 ONNX Runtime
foreach(path ${ONNXRUNTIME_SEARCH_PATHS})
    if(EXISTS ${path}/include/onnxruntime_cxx_api.h)
        set(ONNXRUNTIME_ROOT_PATH ${path})
        message(STATUS "Found ONNX Runtime at: ${path}")
        break()
    endif()
endforeach()

# 如果找不到，使用 brew 前缀
if(NOT ONNXRUNTIME_ROOT_PATH)
    execute_process(
        COMMAND brew --prefix onnxruntime
        OUTPUT_VARIABLE BREW_ONNX_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(BREW_ONNX_PATH AND EXISTS ${BREW_ONNX_PATH}/include/onnxruntime_cxx_api.h)
        set(ONNXRUNTIME_ROOT_PATH ${BREW_ONNX_PATH})
        message(STATUS "Found ONNX Runtime via brew at: ${BREW_ONNX_PATH}")
    endif()
endif()

# 收集源文件
set(SOURCES
    src/main.cpp
    src/yolo_segmentation.cpp
)

# 创建可执行文件
add_executable(${PROJECT_NAME} ${SOURCES})

# 设置头文件路径
target_include_directories(${PROJECT_NAME} PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

# 链接 OpenCV
target_link_libraries(${PROJECT_NAME}
    ${OpenCV_LIBS}
)

# 链接 ONNX Runtime
if(ONNXRUNTIME_ROOT_PATH)
    target_include_directories(${PROJECT_NAME} PRIVATE ${ONNXRUNTIME_ROOT_PATH}/include)
    
    if(APPLE)
        target_link_libraries(${PROJECT_NAME} 
            ${ONNXRUNTIME_ROOT_PATH}/lib/libonnxruntime.dylib
        )
    else()
        target_link_libraries(${PROJECT_NAME} 
            ${ONNXRUNTIME_ROOT_PATH}/lib/libonnxruntime.so
        )
    endif()
    
    target_compile_definitions(${PROJECT_NAME} PRIVATE ONNXRUNTIME_AVAILABLE)
else()
    message(WARNING "ONNX Runtime not found! Please install it or set ONNXRUNTIME_ROOT_PATH manually.")
    message(STATUS "You can download ONNX Runtime from: https://github.com/microsoft/onnxruntime/releases")
endif()

# 复制模型文件夹到构建目录
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_SOURCE_DIR}/models $<TARGET_FILE_DIR:${PROJECT_NAME}>/models
    COMMENT "Copying models directory..."
)

# 安装目标
install(TARGETS ${PROJECT_NAME}
    RUNTIME DESTINATION bin
)

# 打印配置信息
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")
if(ONNXRUNTIME_ROOT_PATH)
    message(STATUS "ONNX Runtime: Found at ${ONNXRUNTIME_ROOT_PATH}")
else()
    message(STATUS "ONNX Runtime: Not found (will need manual setup)")
endif()
