#define CL_TARGET_OPENCL_VERSION 200
#include "fft_cl.h"

#include <CL/cl.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include <windows.h>

namespace {
std::string g_lastError;

std::string ReadKernelFile(const std::wstring& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};

    LARGE_INTEGER size{};
    if (!GetFileSizeEx(h, &size)) {
        CloseHandle(h);
        return {};
    }

    std::string data(static_cast<size_t>(size.QuadPart), '\0');
    DWORD read = 0;
    if (size.QuadPart > 0 &&
        !ReadFile(h, data.data(), static_cast<DWORD>(data.size()), &read, nullptr)) {
        CloseHandle(h);
        return {};
    }
    CloseHandle(h);
    return data;
}

std::string LoadKernelSource() {
    WCHAR exePath[MAX_PATH] = {};
    if (GetModuleFileNameW(nullptr, exePath, MAX_PATH) == 0) {
        return {};
    }

    WCHAR* slash = wcsrchr(exePath, L'\\');
    if (slash) *(slash + 1) = 0;

    const std::wstring candidates[] = {
        std::wstring(exePath) + L"fft.cl",
        L"fft.cl",
        L"..\\fft.cl",
        L"..\\..\\fft.cl",
        L"..\\..\\..\\fft.cl"
    };

    for (const auto& candidate : candidates) {
        std::string source = ReadKernelFile(candidate);
        if (!source.empty()) return source;
    }
    return {};
}

bool SelectDevice(cl_platform_id& platform, cl_device_id& device) {
    cl_uint count = 0;
    if (clGetPlatformIDs(0, nullptr, &count) != CL_SUCCESS || count == 0) {
        g_lastError = "OpenCL-платформы не найдены.";
        return false;
    }

    std::vector<cl_platform_id> platforms(count);
    clGetPlatformIDs(count, platforms.data(), nullptr);

    for (cl_platform_id p : platforms) {
        cl_uint deviceCount = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &deviceCount) != CL_SUCCESS || deviceCount == 0) {
            continue;
        }

        std::vector<cl_device_id> devices(deviceCount);
        clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, deviceCount, devices.data(), nullptr);
        platform = p;
        device = devices[0];
        return true;
    }

    g_lastError = "OpenCL-устройства не найдены.";
    return false;
}

bool Run1DFFT(cl_command_queue queue, cl_kernel kernel, cl_mem buffer,
    int length, int log2Length, float sign) {
    cl_int n = length;
    cl_int logN = log2Length;
    cl_float s = sign;

    cl_int err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &buffer);
    if (err != CL_SUCCESS) {
        g_lastError = "clSetKernelArg #1 failed";
        return false;
    }
    err = clSetKernelArg(kernel, 1, sizeof(cl_int), &n);
    if (err != CL_SUCCESS) {
        g_lastError = "clSetKernelArg #2 failed";
        return false;
    }
    err = clSetKernelArg(kernel, 2, sizeof(cl_int), &logN);
    if (err != CL_SUCCESS) {
        g_lastError = "clSetKernelArg #3 failed";
        return false;
    }
    err = clSetKernelArg(kernel, 3, sizeof(cl_float), &s);
    if (err != CL_SUCCESS) {
        g_lastError = "clSetKernelArg #4 failed";
        return false;
    }

    size_t local = std::min<size_t>(1024, static_cast<size_t>(length));
    if (local == 0) local = 1;
    size_t global = static_cast<size_t>(length);

    err = clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        g_lastError = "clEnqueueNDRangeKernel failed";
        return false;
    }

    clFinish(queue);
    return true;
}
}

int NextPow2(int value) {
    int result = 1;
    while (result < value) result <<= 1;
    return result;
}

const char* LastOpenCLError() {
    return g_lastError.c_str();
}

bool FFT2D_OpenCL(ComplexVec& data, int width, int height, bool inverse) {
    g_lastError.clear();

    if (width <= 0 || height <= 0 || width > 1024 || height > 1024) {
        g_lastError = "Размер изображения должен быть 1..1024x1..1024.";
        return false;
    }

    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    if (!SelectDevice(platform, device)) {
        return false;
    }

    cl_int err = 0;
    cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    if (!context) {
        g_lastError = "clCreateContext failed";
        return false;
    }

    cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, nullptr, &err);
    if (!queue) {
        g_lastError = "clCreateCommandQueue failed";
        clReleaseContext(context);
        return false;
    }

    std::string source = LoadKernelSource();
    if (source.empty()) {
        g_lastError = "Не удалось найти fft.cl рядом с exe или в рабочей папке.";
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    const char* sourcePtr = source.c_str();
    size_t sourceSize = source.size();
    cl_program program = clCreateProgramWithSource(context, 1, &sourcePtr, &sourceSize, &err);
    if (!program) {
        g_lastError = "clCreateProgramWithSource failed";
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    err = clBuildProgram(program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t logSize = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        std::string log(logSize, '\0');
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
        g_lastError = "Ошибка компиляции OpenCL-ядра:\n" + log;
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    cl_kernel kernel = clCreateKernel(program, "fft1D", &err);
    if (!kernel) {
        g_lastError = "Нет ядра fft1D в OpenCL-скрипте.";
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<cl_float2> host(total);
    for (size_t i = 0; i < total; ++i) {
        host[i].x = static_cast<float>(data[i].real());
        host[i].y = static_cast<float>(data[i].imag());
    }

    cl_mem buffer = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        total * sizeof(cl_float2), host.data(), &err);
    if (!buffer) {
        g_lastError = "clCreateBuffer failed";
        clReleaseKernel(kernel);
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    const int logW = [] (int v) {
        int r = 0; while ((1 << r) < v) ++r; return r; }(width);
    const int logH = [] (int v) {
        int r = 0; while ((1 << r) < v) ++r; return r; }(height);
    const float sign = inverse ? 1.0f : -1.0f;

    if (!Run1DFFT(queue, kernel, buffer, width, logW, sign)) {
        clReleaseMemObject(buffer);
        clReleaseKernel(kernel);
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, total * sizeof(cl_float2), host.data(), 0, nullptr, nullptr);
    std::vector<cl_float2> transposed(total);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            transposed[static_cast<size_t>(x) * height + y] = host[static_cast<size_t>(y) * width + x];
        }
    }
    clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, total * sizeof(cl_float2), transposed.data(), 0, nullptr, nullptr);

    if (!Run1DFFT(queue, kernel, buffer, height, logH, sign)) {
        clReleaseMemObject(buffer);
        clReleaseKernel(kernel);
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, total * sizeof(cl_float2), transposed.data(), 0, nullptr, nullptr);

    const float norm = inverse ? 1.0f / static_cast<float>(width * height) : 1.0f;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const cl_float2 v = transposed[static_cast<size_t>(x) * height + y];
            data[static_cast<size_t>(y) * width + x] = Complex(v.x * norm, v.y * norm);
        }
    }

    clReleaseMemObject(buffer);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    return true;
}
