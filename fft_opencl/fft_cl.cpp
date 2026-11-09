#define CL_TARGET_OPENCL_VERSION 200
#include "fft_cl.h"
#include <CL/cl.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <windows.h>          // ← ДОБАВЛЕНО (для CreateFileW / GetModuleFileNameW)

int nextPow2(int n) { int p = 1; while (p < n) p <<= 1; return p; }

static std::string g_lastErr;
const char* LastOpenCLError() { return g_lastErr.c_str(); }

// ===== НАДЁЖНОЕ ЧТЕНИЕ fft.cl (wide-путь, UTF-8 дружелюбно) =====
static std::string ReadFileUtf8(const std::wstring& widePath) {
    HANDLE h = CreateFileW(widePath.c_str(), GENERIC_READ, FILE_SHARE_READ,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        WCHAR msg[512];
        _snwprintf_s(msg, _countof(msg), _TRUNCATE,
            L"CreateFileW FAIL, GetLastError=%lu, path=%s",
            GetLastError(), widePath.c_str());
        OutputDebugStringW(msg);
        OutputDebugStringW(L"\n");
        return {};
    }
    LARGE_INTEGER size{};
    GetFileSizeEx(h, &size);
    std::string data;
    data.resize((size_t)size.QuadPart);
    DWORD read = 0;
    ReadFile(h, data.data(), (DWORD)data.size(), &read, nullptr);
    CloseHandle(h);
    return data;
}
// ================================================================

static bool GetDevice(cl_platform_id& plat, cl_device_id& dev) {
    cl_uint n = 0;
    if (clGetPlatformIDs(0, nullptr, &n) != CL_SUCCESS || n == 0) {
        g_lastErr = "Нет OpenCL-платформ. Установите runtime (Intel oneAPI / CUDA / AMD).";
        return false;
    }
    std::vector<cl_platform_id> plats(n);
    clGetPlatformIDs(n, plats.data(), nullptr);
    for (auto p : plats) {
        cl_uint nd = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) == CL_SUCCESS && nd > 0) {
            std::vector<cl_device_id> devs(nd);
            clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, devs.data(), nullptr);
            plat = p; dev = devs[0];
            return true;
        }
    }
    g_lastErr = "Ни одна платформа не вернула устройств";
    return false;
}

// ---------------- Ядро один раз на весь вызов ----------------
static bool RunFFT1D(cl_command_queue q, cl_kernel kern, cl_mem buf,
    int N, int logN, float sign,
    size_t global, size_t local)
{
    cl_int nN = N, lN = logN;
    cl_int err;
    clSetKernelArg(kern, 0, sizeof(cl_mem), &buf);
    clSetKernelArg(kern, 1, sizeof(cl_int), &nN);
    clSetKernelArg(kern, 2, sizeof(cl_int), &lN);
    clSetKernelArg(kern, 3, sizeof(cl_float), &sign);

    size_t g[1] = { global };
    size_t l[1] = { local };
    err = clEnqueueNDRangeKernel(q, kern, 1, nullptr, g, l, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) { g_lastErr = "clEnqueueNDRangeKernel failed"; return false; }
    clFinish(q);
    return true;
}

// ---------------- FFT 2D на GPU ----------------
bool fft2D_OpenCL(ComplexVec& img, int W, int H, bool invert) {
    g_lastErr.clear();
    if (W > 1024 || H > 1024) { g_lastErr = "W,H ≤ 1024"; return false; }

    cl_platform_id plat; cl_device_id dev;
    if (!GetDevice(plat, dev)) return false;

    char dname[256]; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, nullptr);
    printf("OpenCL device: %s  [%s, W=%d H=%d]\n", dname, invert ? "inverse" : "forward", W, H);

    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (!ctx) { g_lastErr = "clCreateContext failed"; return false; }

    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, nullptr, &err);
    if (!q) { g_lastErr = "clCreateCommandQueue failed"; return false; }

    // ===== ЧТЕНИЕ fft.cl с fallback (без абсолютных путей) =====
    std::wstring clPath;

    // 1. Сначала — ТОЧНО рядом с .exe
    {
        WCHAR exePath[MAX_PATH];
        GetModuleFileNameW(nullptr, exePath, MAX_PATH);
        WCHAR* slash = wcsrchr(exePath, L'\\');
        if (slash) *(slash + 1) = 0;
        clPath = std::wstring(exePath) + L"fft.cl";
        OutputDebugStringW(L"Try (exe folder): ");
        OutputDebugStringW(clPath.c_str());
        OutputDebugStringW(L"\n");
    }

    std::string src = ReadFileUtf8(clPath);

    // 2. Fallback — относительно cwd
    if (src.empty()) {
        src = ReadFileUtf8(L"fft.cl");
    }

    // 3. Fallback — из папки проекта (на 1-3 уровня выше .exe)
    if (src.empty()) {
        for (const wchar_t* rel : { L"..\\fft.cl", L"..\\..\\fft.cl", L"..\\..\\..\\fft.cl" }) {
            src = ReadFileUtf8(rel);
            if (!src.empty()) {
                OutputDebugStringW(L"found via rel: ");
                OutputDebugStringW(rel);
                OutputDebugStringW(L"\n");
                break;
            }
        }
    }

    if (src.empty()) {
        g_lastErr = "Не удалось прочитать fft.cl (рядом с .exe, cwd, папка проекта).";
        return false;
    }

    {
        WCHAR dbg[64];
        _snwprintf_s(dbg, _countof(dbg), _TRUNCATE, L"src.size() = %zu\n", src.size());
        OutputDebugStringW(dbg);
    }
    // ==========================================================

    const char* sptr = src.c_str(); size_t slen = src.size();
    cl_program prog = clCreateProgramWithSource(ctx, 1, &sptr, &slen, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-std=CL1.2", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t lsz = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &lsz);
        std::string log(lsz, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, log.data(), nullptr);
        g_lastErr = "Ошибка компиляции ядра:\n" + log;
        return false;
    }
    cl_kernel kern = clCreateKernel(prog, "fft1D", &err);
    if (!kern) { g_lastErr = "Нет ядра fft1D"; return false; }

    size_t ne = (size_t)W * H;
    size_t nb = ne * sizeof(cl_float2);
    std::vector<cl_float2> host(ne);
    for (size_t i = 0; i < ne; ++i)
        host[i] = { (float)img[i].real(), (float)img[i].imag() };

    cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, nb, host.data(), &err);
    if (!buf) { g_lastErr = "clCreateBuffer failed"; return false; }

    int logW = 0; while ((1 << logW) < W) ++logW;
    int logH = 0; while ((1 << logH) < H) ++logH;
    float sign = invert ? +1.0f : -1.0f;

    // ---- 1) строки: W нитей × H блоков ----
    if (!RunFFT1D(q, kern, buf, W, logW, sign, (size_t)W * H, (size_t)W)) return false;

    // ---- 2) транспонировать ----
    clEnqueueReadBuffer(q, buf, CL_TRUE, 0, nb, host.data(), 0, nullptr, nullptr);
    std::vector<cl_float2> T(ne);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            T[(size_t)x * H + y] = host[(size_t)y * W + x];
    clEnqueueWriteBuffer(q, buf, CL_TRUE, 0, nb, T.data(), 0, nullptr, nullptr);

    // ---- 3) столбцы: теперь "строки" длиной H, H нитей × W блоков ----
    if (!RunFFT1D(q, kern, buf, H, logH, sign, (size_t)H * W, (size_t)H)) return false;

    // ---- 4) транспонировать обратно + при invert разделить на W*H ----
    clEnqueueReadBuffer(q, buf, CL_TRUE, 0, nb, T.data(), 0, nullptr, nullptr);
    float norm = invert ? 1.0f / ((float)W * (float)H) : 1.0f;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            cl_float2 v = T[(size_t)x * H + y];
            img[(size_t)y * W + x] = Complex(v.x * norm, v.y * norm);
        }

    {
        float mn = 1e30f, mx = -1e30f;
        for (size_t i = 0; i < ne; ++i) {
            float v = (float)img[i].real();
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        printf("  [%s] min=%.4f max=%.4f  norm=1/%g\n",
            invert ? "inv" : "fwd", mn, mx, (invert ? (float)W * H : 1.0f));
    }

    clReleaseMemObject(buf);
    clReleaseKernel(kern);
    clReleaseProgram(prog);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    return true;
}