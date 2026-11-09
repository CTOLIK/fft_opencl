#define CL_TARGET_OPENCL_VERSION 200
#define NOMINMAX
#include "fft_cl.h"

#include <CL/cl.h>
#include <string>
#include <vector>
#include <windows.h>

namespace {
// Сюда записывается последняя ошибка для показа в окне приложения.
std::string g_lastError;

// Читает текстовый файл через Win32 API, чтобы корректно работать с Unicode-путями Windows.
std::string ReadKernelFile(const std::wstring& path) {
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return {};

    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0 ||
        size.QuadPart > static_cast<LONGLONG>(MAXDWORD)) {
        CloseHandle(file);
        return {};
    }

    std::string source(static_cast<size_t>(size.QuadPart), '\0');
    DWORD bytesRead = 0;
    const BOOL ok = ReadFile(file, source.data(), static_cast<DWORD>(source.size()), &bytesRead, nullptr);
    CloseHandle(file);
    if (!ok || bytesRead != source.size()) return {};
    return source;
}

// Ищет fft.cl сначала возле exe, затем в текущей папке и нескольких папках выше.
std::string LoadKernelSource() {
    WCHAR exePath[MAX_PATH] = {};
    if (GetModuleFileNameW(nullptr, exePath, MAX_PATH) == 0) return {};

    WCHAR* slash = wcsrchr(exePath, L'\\');
    if (slash) *(slash + 1) = 0; // Оставить путь к каталогу, убрать имя exe.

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

// Выбирает первое устройство, найденное на доступных OpenCL-платформах.
bool SelectDevice(cl_platform_id& platform, cl_device_id& device) {
    cl_uint platformCount = 0;
    if (clGetPlatformIDs(0, nullptr, &platformCount) != CL_SUCCESS || platformCount == 0) {
        g_lastError = "OpenCL-платформы не найдены.";
        return false;
    }

    std::vector<cl_platform_id> platforms(platformCount);
    if (clGetPlatformIDs(platformCount, platforms.data(), nullptr) != CL_SUCCESS) {
        g_lastError = "Не удалось получить список OpenCL-платформ.";
        return false;
    }

    for (cl_platform_id p : platforms) {
        cl_uint deviceCount = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &deviceCount) != CL_SUCCESS || deviceCount == 0) continue;
        std::vector<cl_device_id> devices(deviceCount);
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, deviceCount, devices.data(), nullptr) == CL_SUCCESS) {
            platform = p;
            device = devices[0];
            return true;
        }
    }

    g_lastError = "OpenCL-устройства не найдены.";
    return false;
}

// Выполняет одну серию 1D FFT. Одна work-group обрабатывает одну строку массива.
// batchCount задаёт, сколько таких независимых строк (или столбцов после транспонирования) обработать.
bool Run1DFFT(cl_command_queue queue, cl_kernel kernel, cl_mem buffer,
    int length, int batchCount, int log2Length, float sign) {
    cl_int n = length;
    cl_int logN = log2Length;
    cl_float fftSign = sign;

    // Аргументы должны совпадать по порядку с параметрами ядра fft1D в fft.cl.
    cl_int err = clSetKernelArg(kernel, 0, sizeof(buffer), &buffer);
    if (err == CL_SUCCESS) err = clSetKernelArg(kernel, 1, sizeof(n), &n);
    if (err == CL_SUCCESS) err = clSetKernelArg(kernel, 2, sizeof(logN), &logN);
    if (err == CL_SUCCESS) err = clSetKernelArg(kernel, 3, sizeof(fftSign), &fftSign);
    if (err != CL_SUCCESS) {
        g_lastError = "Не удалось задать аргументы OpenCL-ядра.";
        return false;
    }

    // В ядре локальный массив содержит всю 1D последовательность; поэтому размер work-group = length.
    // Глобальный диапазон состоит из batchCount групп: всего length * batchCount рабочих элементов.
    const size_t local = static_cast<size_t>(length);
    const size_t global = local * static_cast<size_t>(batchCount);
    err = clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        g_lastError = "clEnqueueNDRangeKernel failed (" + std::to_string(err) + ")";
        return false;
    }
    err = clFinish(queue); // Дождаться завершения вычислений, прежде чем читать или менять буфер.
    if (err != CL_SUCCESS) {
        g_lastError = "clFinish failed (" + std::to_string(err) + ")";
        return false;
    }
    return true;
}

// Для FFT radix-2 длина равна 2^log2Length. Значение передаётся ядру для реверса битов.
int Log2Pow2(int value) {
    int result = 0;
    while ((1 << result) < value) ++result;
    return result;
}
}

// Округляет положительное число вверх до ближайшей степени двойки.
// Это нужно, поскольку реализованный алгоритм FFT radix-2 работает с такими размерами.
int NextPow2(int value) {
    int result = 1;
    while (result < value) result <<= 1;
    return result;
}

// Возвращает текст последней ошибки; строка хранится внутри этого модуля.
const char* LastOpenCLError() {
    return g_lastError.c_str();
}

// Двумерная FFT раскладывается на две серии одномерных преобразований:
// 1) преобразовать все строки;
// 2) транспонировать матрицу, чтобы её столбцы стали строками;
// 3) преобразовать эти строки;
// 4) транспонирование результата при чтении возвращает исходную раскладку.
// Для обратного преобразования дополнительно делим результат на width * height.
bool FFT2D_OpenCL(ComplexVec& data, int width, int height, bool inverse) {
    g_lastError.clear();

    // Ядро имеет локальный буфер на 1024 элемента и алгоритм radix-2;
    // также проверяем размер входного вектора, чтобы избежать обращения за его пределы.
    if (width <= 0 || height <= 0 || width > 1024 || height > 1024 ||
        (width & (width - 1)) != 0 || (height & (height - 1)) != 0 ||
        data.size() != static_cast<size_t>(width) * static_cast<size_t>(height)) {
        g_lastError = "Размеры должны быть степенями двойки от 1 до 1024, а буфер должен совпадать с W×H.";
        return false;
    }

    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    if (!SelectDevice(platform, device)) return false;

    // OpenCL context содержит выбранное устройство; queue ставит на него команды в порядке вызова.
    cl_int err = CL_SUCCESS;
    cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    if (!context || err != CL_SUCCESS) {
        g_lastError = "clCreateContext failed (" + std::to_string(err) + ")";
        return false;
    }

    cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, nullptr, &err);
    if (!queue || err != CL_SUCCESS) {
        g_lastError = "clCreateCommandQueue failed (" + std::to_string(err) + ")";
        clReleaseContext(context);
        return false;
    }

    // OpenCL-код компилируется драйвером во время запуска приложения.
    const std::string source = LoadKernelSource();
    if (source.empty()) {
        g_lastError = "Не удалось найти fft.cl рядом с exe или в рабочей папке.";
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    const char* sourcePtr = source.c_str();
    const size_t sourceSize = source.size();
    cl_program program = clCreateProgramWithSource(context, 1, &sourcePtr, &sourceSize, &err);
    if (!program || err != CL_SUCCESS) {
        g_lastError = "clCreateProgramWithSource failed (" + std::to_string(err) + ")";
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    err = clBuildProgram(program, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t logSize = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        std::string log(logSize, '\0');
        if (logSize) clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
        g_lastError = "Ошибка компиляции OpenCL-ядра:\n" + log;
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    cl_kernel kernel = clCreateKernel(program, "fft1D", &err);
    if (!kernel || err != CL_SUCCESS) {
        g_lastError = "Не удалось создать OpenCL-ядро fft1D.";
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    // OpenCL использует float2, поэтому копируем std::complex<double> в буфер float2.
    // Эта конверсия задаёт точность вычислений на GPU (32-битные float).
    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<cl_float2> host(total);
    for (size_t i = 0; i < total; ++i) {
        host[i].x = static_cast<float>(data[i].real());
        host[i].y = static_cast<float>(data[i].imag());
    }

    cl_mem buffer = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        total * sizeof(cl_float2), host.data(), &err);
    if (!buffer || err != CL_SUCCESS) {
        g_lastError = "clCreateBuffer failed (" + std::to_string(err) + ")";
        clReleaseKernel(kernel);
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return false;
    }

    // По соглашению FFT: forward имеет exp(-i*angle), inverse — exp(+i*angle).
    const float sign = inverse ? 1.0f : -1.0f;

    // Каждая группа обрабатывает одну строку. Вызов обязан покрывать все height строк.
    bool ok = Run1DFFT(queue, kernel, buffer, width, height, Log2Pow2(width), sign);
    if (ok) {
        err = clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, total * sizeof(cl_float2), host.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            g_lastError = "Не удалось прочитать результат FFT строк.";
            ok = false;
        }
    }

    // Транспонирование меняет линейный индекс y*width+x на x*height+y.
    // Теперь прежние столбцы лежат подряд и их можно обработать тем же ядром.
    std::vector<cl_float2> transposed(total);
    if (ok) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                transposed[static_cast<size_t>(x) * height + y] = host[static_cast<size_t>(y) * width + x];
            }
        }
        err = clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, total * sizeof(cl_float2), transposed.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            g_lastError = "Не удалось записать транспонированное изображение.";
            ok = false;
        }
    }

    // После транспонирования имеется width последовательностей длины height.
    if (ok) ok = Run1DFFT(queue, kernel, buffer, height, width, Log2Pow2(height), sign);
    if (ok) {
        err = clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, total * sizeof(cl_float2), transposed.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            g_lastError = "Не удалось прочитать результат FFT столбцов.";
            ok = false;
        }
    }

    if (ok) {
        // Нормировка выполняется только один раз после двух измерений обратного FFT.
        const float norm = inverse ? 1.0f / static_cast<float>(total) : 1.0f;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const cl_float2 value = transposed[static_cast<size_t>(x) * height + y];
                data[static_cast<size_t>(y) * width + x] = Complex(value.x * norm, value.y * norm);
            }
        }
    }

    // OpenCL handles освобождаются в обратном порядке создания при успехе и ошибке вычислений.
    clReleaseMemObject(buffer);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    return ok;
}
