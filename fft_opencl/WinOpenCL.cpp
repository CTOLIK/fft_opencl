#include <windows.h>
#include <commdlg.h>
#include <chrono>
#include <cmath>
#include <string>

#include "image.h"
#include "fft_cl.h"
#include "Resource.h"

namespace {
constexpr int kMaxLoadString = 100;

HINSTANCE g_hInst = nullptr;
WCHAR g_title[kMaxLoadString] = {};
WCHAR g_windowClass[kMaxLoadString] = {};

Image g_input;
Image g_output;
ComplexVec g_spectrum;
int g_origW = 0;
int g_origH = 0;
int g_padW = 0;
int g_padH = 0;
double g_msFwd = 0.0;
double g_msInv = 0.0;
double g_psnr = -1.0;
double g_mse = -1.0;
int g_maxErr = -1;

ATOM MyRegisterClass(HINSTANCE instance);
BOOL InitInstance(HINSTANCE instance, int cmdShow);
LRESULT CALLBACK WndProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam);
INT_PTR CALLBACK About(HWND dlg, UINT message, WPARAM wParam, LPARAM lParam);

void ResetSpectrum() {
    g_spectrum.assign(static_cast<size_t>(g_padW) * static_cast<size_t>(g_padH), Complex(0.0, 0.0));
    for (int y = 0; y < g_origH; ++y) {
        for (int x = 0; x < g_origW; ++x) {
            g_spectrum[static_cast<size_t>(y) * g_padW + x] = Complex(g_input.pixels[static_cast<size_t>(y) * g_origW + x] / 255.0, 0.0);
        }
    }
}

void OpenImage(HWND hwnd) {
    OPENFILENAMEW ofn = {}; 
    WCHAR file[MAX_PATH] = L"";
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd;
    ofn.lpstrFilter = L"PNG Files\0*.png\0All Files\0*.*\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    if (!GetOpenFileNameW(&ofn)) return;

    char utf8[MAX_PATH * 3] = {};
    WideCharToMultiByte(CP_UTF8, 0, file, -1, utf8, sizeof(utf8), nullptr, nullptr);

    int w = 0, h = 0, channels = 0;
    unsigned char* pixels = stbi_load(utf8, &w, &h, &channels, 1);
    if (!pixels) {
        MessageBoxW(hwnd, L"Не удалось открыть PNG.", L"Ошибка", MB_ICONERROR);
        return;
    }

    g_origW = w;
    g_origH = h;
    g_padW = NextPow2(w);
    g_padH = NextPow2(h);
    g_input.LoadFromGrayscale(pixels, w, h);
    ResetSpectrum();
    g_output = Image{};
    g_msFwd = 0.0;
    g_msInv = 0.0;
    g_psnr = -1.0;
    g_mse = -1.0;
    g_maxErr = -1;

    stbi_image_free(pixels);
    InvalidateRect(hwnd, nullptr, TRUE);
}

void DoForward(HWND hwnd) {
    if (g_spectrum.empty()) {
        MessageBoxW(hwnd, L"Сначала откройте картинку.", L"Информация", MB_ICONINFORMATION);
        return;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    if (!FFT2D_OpenCL(g_spectrum, g_padW, g_padH, false)) {
        MessageBoxA(hwnd, LastOpenCLError(), "OpenCL", MB_ICONERROR);
        return;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    g_msFwd = std::chrono::duration<double, std::milli>(t1 - t0).count();
    InvalidateRect(hwnd, nullptr, TRUE);
}

void DoInverse(HWND hwnd) {
    if (g_spectrum.empty()) {
        MessageBoxW(hwnd, L"Сначала выполните прямое БПФ.", L"Информация", MB_ICONINFORMATION);
        return;
    }

    ComplexVec restored = g_spectrum;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!FFT2D_OpenCL(restored, g_padW, g_padH, true)) {
        MessageBoxA(hwnd, LastOpenCLError(), "OpenCL", MB_ICONERROR);
        return;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    g_msInv = std::chrono::duration<double, std::milli>(t1 - t0).count();

    g_output.W = g_padW;
    g_output.H = g_padH;
    g_output.pixels.assign(static_cast<size_t>(g_padW) * static_cast<size_t>(g_padH), 0);

    for (size_t i = 0; i < restored.size(); ++i) {
        double v = restored[i].real() * 255.0;
        if (v < 0.0) v = 0.0;
        if (v > 255.0) v = 255.0;
        g_output.pixels[i] = static_cast<uint8_t>(v + 0.5);
    }

    double sum = 0.0;
    int maxErr = 0;
    long count = 0;
    for (int y = 0; y < g_origH; ++y) {
        for (int x = 0; x < g_origW; ++x) {
            int a = g_input.pixels[static_cast<size_t>(y) * g_origW + x];
            int b = g_output.pixels[static_cast<size_t>(y) * g_padW + x];
            int diff = std::abs(a - b);
            maxErr = std::max(maxErr, diff);
            sum += diff;
            ++count;
        }
    }

    if (count > 0) {
        g_mse = sum / count;
        g_psnr = 20.0 * std::log10(255.0 / (std::sqrt(g_mse) + 1e-12));
    }
    g_maxErr = maxErr;
    InvalidateRect(hwnd, nullptr, TRUE);
}

void DoReset(HWND hwnd) {
    if (g_origW == 0 || g_origH == 0) {
        g_spectrum.clear();
        g_output = Image{};
        g_psnr = -1.0;
        g_mse = -1.0;
        g_maxErr = -1;
        InvalidateRect(hwnd, nullptr, TRUE);
        return;
    }
    ResetSpectrum();
    g_output = Image{};
    g_psnr = -1.0;
    g_mse = -1.0;
    g_maxErr = -1;
    InvalidateRect(hwnd, nullptr, TRUE);
}

void SaveResult(HWND hwnd) {
    if (g_output.pixels.empty()) {
        MessageBoxW(hwnd, L"Сначала сделайте обратное БПФ.", L"Информация", MB_ICONINFORMATION);
        return;
    }

    OPENFILENAMEW ofn = {};
    WCHAR file[MAX_PATH] = L"";
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd;
    ofn.lpstrFilter = L"PNG Files\0*.png\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = L"png";
    ofn.Flags = OFN_OVERWRITEPROMPT;
    if (!GetSaveFileNameW(&ofn)) return;

    char utf8[MAX_PATH * 3] = {};
    WideCharToMultiByte(CP_UTF8, 0, file, -1, utf8, sizeof(utf8), nullptr, nullptr);
    stbi_write_png(utf8, g_output.W, g_output.H, 1, g_output.pixels.data(), g_output.W);
}

void DrawAll(HWND hwnd, HDC hdc) {
    RECT client{};
    GetClientRect(hwnd, &client);
    const int width = client.right;
    const int height = client.bottom;
    const int paneWidth = width / 2;
    const int infoHeight = 70;

    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB(0, 0, 0));

    RECT leftTitle{0, 0, paneWidth, 20};
    DrawTextW(hdc, L"Исходное", -1, &leftTitle, DT_CENTER);

    RECT rightTitle{paneWidth, 0, width, 20};
    DrawTextW(hdc, L"Восстановленное", -1, &rightTitle, DT_CENTER);

    if (g_input.W > 0) {
        DrawImageInRect(hdc, g_input, 0, 20, paneWidth, height - infoHeight - 20);
    }
    if (g_output.W > 0) {
        Image crop{};
        crop.W = g_origW;
        crop.H = g_origH;
        crop.pixels.resize(static_cast<size_t>(g_origW) * static_cast<size_t>(g_origH));
        for (int y = 0; y < g_origH; ++y) {
            for (int x = 0; x < g_origW; ++x) {
                crop.pixels[static_cast<size_t>(y) * g_origW + x] =
                    g_output.pixels[static_cast<size_t>(y) * g_padW + x];
            }
        }
        DrawImageInRect(hdc, crop, paneWidth, 20, paneWidth, height - infoHeight - 20);
    }

    MoveToEx(hdc, paneWidth, 20, nullptr);
    LineTo(hdc, paneWidth, height - infoHeight);

    WCHAR buffer[512] = {};
    swprintf_s(buffer, L"Размер: %dx%d (padding: %dx%d) | Прямое: %.2f мс | Обратное: %.2f мс",
        g_origW, g_origH, g_padW, g_padH, g_msFwd, g_msInv);
    RECT infoRect{10, height - infoHeight + 6, width - 10, height - 20};
    DrawTextW(hdc, buffer, -1, &infoRect, DT_LEFT);

    if (g_psnr >= 0.0) {
        swprintf_s(buffer, L"PSNR: %.2f дБ | MSE: %.4f | max error: %d",
            g_psnr, g_mse, g_maxErr);
        infoRect.top += 22;
        infoRect.bottom += 22;
        DrawTextW(hdc, buffer, -1, &infoRect, DT_LEFT);

        if (g_psnr > 40.0) {
            SetTextColor(hdc, RGB(0, 140, 0));
            infoRect.top += 22;
            infoRect.bottom += 22;
            DrawTextW(hdc, L"✓ БПФ работает корректно (PSNR > 40 дБ)", -1, &infoRect, DT_LEFT);
        } else {
            SetTextColor(hdc, RGB(200, 0, 0));
            infoRect.top += 22;
            infoRect.bottom += 22;
            DrawTextW(hdc, L"✗ Проверьте алгоритм (PSNR < 40 дБ)", -1, &infoRect, DT_LEFT);
        }
    }
}
}

int APIENTRY wWinMain(_In_ HINSTANCE instance,
    _In_opt_ HINSTANCE,
    _In_ LPWSTR,
    _In_ int cmdShow) {
    LoadStringW(instance, IDS_APP_TITLE, g_title, kMaxLoadString);
    LoadStringW(instance, IDC_WINOPENCL, g_windowClass, kMaxLoadString);
    MyRegisterClass(instance);
    if (!InitInstance(instance, cmdShow)) return FALSE;

    HACCEL accel = LoadAccelerators(instance, MAKEINTRESOURCE(IDC_WINOPENCL));
    MSG msg{};
    while (GetMessage(&msg, nullptr, 0, 0)) {
        if (!TranslateAccelerator(msg.hwnd, accel, &msg)) {
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }
    }
    return static_cast<int>(msg.wParam);
}

ATOM MyRegisterClass(HINSTANCE instance) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(WNDCLASSEX);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = instance;
    wc.hIcon = LoadIcon(instance, MAKEINTRESOURCE(IDI_WINOPENCL));
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = g_windowClass;
    wc.hIconSm = LoadIcon(wc.hInstance, MAKEINTRESOURCE(IDI_SMALL));
    return RegisterClassExW(&wc);
}

BOOL InitInstance(HINSTANCE instance, int cmdShow) {
    g_hInst = instance;
    HWND hwnd = CreateWindowW(g_windowClass, L"FFT OpenCL — image", WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, 0, 1000, 700, nullptr, nullptr, instance, nullptr);
    if (!hwnd) return FALSE;

    HMENU menu = CreateMenu();
    HMENU fileMenu = CreatePopupMenu();
    HMENU processMenu = CreatePopupMenu();
    HMENU helpMenu = CreatePopupMenu();

    AppendMenuW(fileMenu, MF_STRING, IDM_OPEN, L"&Open PNG…\tCtrl+O");
    AppendMenuW(fileMenu, MF_STRING, IDM_SAVE, L"&Save result…\tCtrl+S");
    AppendMenuW(fileMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(fileMenu, MF_STRING, IDM_EXIT, L"E&xit");
    AppendMenuW(processMenu, MF_STRING, IDM_FFT_FWD, L"&Forward FFT\tF5");
    AppendMenuW(processMenu, MF_STRING, IDM_FFT_INV, L"&Inverse FFT\tF7");
    AppendMenuW(processMenu, MF_STRING, IDM_RESET, L"&Reset");
    AppendMenuW(helpMenu, MF_STRING, IDM_ABOUT, L"&About");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(fileMenu), L"&File");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(processMenu), L"&Process");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(helpMenu), L"&Help");
    SetMenu(hwnd, menu);

    ShowWindow(hwnd, cmdShow);
    UpdateWindow(hwnd);
    return TRUE;
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_COMMAND: {
        const int id = LOWORD(wParam);
        switch (id) {
        case IDM_OPEN: OpenImage(hwnd); break;
        case IDM_SAVE: SaveResult(hwnd); break;
        case IDM_FFT_FWD: DoForward(hwnd); break;
        case IDM_FFT_INV: DoInverse(hwnd); break;
        case IDM_RESET: DoReset(hwnd); break;
        case IDM_ABOUT: DialogBox(g_hInst, MAKEINTRESOURCE(IDD_ABOUTBOX), hwnd, About); break;
        case IDM_EXIT: DestroyWindow(hwnd); break;
        default: return DefWindowProc(hwnd, message, wParam, lParam);
        }
        break;
    }
    case WM_KEYDOWN: {
        if (GetKeyState(VK_CONTROL) & 0x8000) {
            if (wParam == 'O') OpenImage(hwnd);
            else if (wParam == 'S') SaveResult(hwnd);
        } else if (wParam == VK_F5) {
            DoForward(hwnd);
        } else if (wParam == VK_F7) {
            DoInverse(hwnd);
        }
        break;
    }
    case WM_PAINT: {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(hwnd, &ps);
        DrawAll(hwnd, hdc);
        EndPaint(hwnd, &ps);
        break;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        break;
    default:
        return DefWindowProc(hwnd, message, wParam, lParam);
    }
    return 0;
}

INT_PTR CALLBACK About(HWND dlg, UINT message, WPARAM wParam, LPARAM lParam) {
    UNREFERENCED_PARAMETER(lParam);
    switch (message) {
    case WM_INITDIALOG:
        return TRUE;
    case WM_COMMAND:
        if (LOWORD(wParam) == IDOK || LOWORD(wParam) == IDCANCEL) {
            EndDialog(dlg, LOWORD(wParam));
            return TRUE;
        }
        break;
    }
    return FALSE;
}
