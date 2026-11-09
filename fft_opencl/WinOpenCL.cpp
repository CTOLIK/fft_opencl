// Минимальный Win32-интерфейс: открыть PNG, прямое/обратное FFT, сохранить результат.
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "image.h"
#include "fft_cl.h"
#include "third_party/stb_image.h"
#include "third_party/stb_image_write.h"

namespace {
enum Command { Open = 1, Save, Forward, Inverse, Reset, Exit };
constexpr wchar_t kWindowClass[] = L"SimpleFFTWindow";

Image original, restored;
ComplexVec values;
int sourceW = 0, sourceH = 0;
int fftW = 0, fftH = 0;
bool transformed = false;
double forwardMs = 0, inverseMs = 0;
double mse = -1, psnr = -1;
int maxError = -1;

void ResetData() {
    values.assign(static_cast<size_t>(fftW) * fftH, Complex{});
    for (int y = 0; y < sourceH; ++y)
        for (int x = 0; x < sourceW; ++x)
            values[static_cast<size_t>(y) * fftW + x] =
                Complex(original.pixels[static_cast<size_t>(y) * sourceW + x] / 255.0, 0.0);
    transformed = false;
    restored = {};
    mse = psnr = -1;
    maxError = -1;
}

void OpenImage(HWND window) {
    OPENFILENAMEW dialog{};
    WCHAR path[MAX_PATH]{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = window;
    dialog.lpstrFilter = L"Images\0*.png;*.jpg;*.jpeg;*.bmp\0All files\0*.*\0";
    dialog.lpstrFile = path;
    dialog.nMaxFile = MAX_PATH;
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    if (!GetOpenFileNameW(&dialog)) return;

    char utf8[MAX_PATH * 3]{};
    WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8, sizeof(utf8), nullptr, nullptr);
    int w = 0, h = 0, channels = 0;
    unsigned char* pixels = stbi_load(utf8, &w, &h, &channels, 1);
    if (!pixels) {
        MessageBoxW(window, L"Не удалось загрузить изображение.", L"Ошибка", MB_ICONERROR);
        return;
    }

    sourceW = w;
    sourceH = h;
    fftW = NextPow2(w);
    fftH = NextPow2(h);
    original.LoadFromGrayscale(pixels, w, h);
    stbi_image_free(pixels);
    ResetData();
    forwardMs = inverseMs = 0;
    InvalidateRect(window, nullptr, TRUE);
}

void ForwardFFT(HWND window) {
    if (values.empty() || transformed) {
        MessageBoxW(window, transformed ? L"Уже преобразовано. Сначала выберите «Сброс»." : L"Сначала откройте изображение.",
            L"Информация", MB_ICONINFORMATION);
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    if (!FFT2D_OpenCL(values, fftW, fftH, false)) {
        MessageBoxA(window, LastOpenCLError(), "OpenCL", MB_ICONERROR);
        return;
    }
    forwardMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    transformed = true;
    InvalidateRect(window, nullptr, TRUE);
}

void InverseFFT(HWND window) {
    if (!transformed) {
        MessageBoxW(window, L"Сначала выполните прямое БПФ.", L"Информация", MB_ICONINFORMATION);
        return;
    }
    ComplexVec result = values;
    const auto start = std::chrono::steady_clock::now();
    if (!FFT2D_OpenCL(result, fftW, fftH, true)) {
        MessageBoxA(window, LastOpenCLError(), "OpenCL", MB_ICONERROR);
        return;
    }
    inverseMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    restored.W = fftW;
    restored.H = fftH;
    restored.pixels.resize(result.size());
    for (size_t i = 0; i < result.size(); ++i) {
        const double gray = std::clamp(result[i].real() * 255.0, 0.0, 255.0);
        restored.pixels[i] = static_cast<uint8_t>(gray + 0.5);
    }

    // MSE — средняя квадратичная ошибка по исходным пикселям (padding не учитывается).
    double squaredError = 0;
    maxError = 0;
    for (int y = 0; y < sourceH; ++y) {
        for (int x = 0; x < sourceW; ++x) {
            const int a = original.pixels[static_cast<size_t>(y) * sourceW + x];
            const int b = restored.pixels[static_cast<size_t>(y) * fftW + x];
            const int error = std::abs(a - b);
            squaredError += static_cast<double>(error) * error;
            maxError = std::max(maxError, error);
        }
    }
    const double count = static_cast<double>(sourceW) * sourceH;
    mse = squaredError / count;
    // Для полного совпадения PSNR математически равен бесконечности;
    // в интерфейсе показываем 99 дБ как удобное конечное значение.
    psnr = mse == 0 ? 99.0 : 20.0 * std::log10(255.0 / std::sqrt(mse));
    InvalidateRect(window, nullptr, TRUE);
}

void SaveImage(HWND window) {
    if (restored.pixels.empty()) {
        MessageBoxW(window, L"Сначала выполните обратное БПФ.", L"Информация", MB_ICONINFORMATION);
        return;
    }
    OPENFILENAMEW dialog{};
    WCHAR path[MAX_PATH] = L"result.png";
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = window;
    dialog.lpstrFilter = L"PNG image\0*.png\0";
    dialog.lpstrFile = path;
    dialog.nMaxFile = MAX_PATH;
    dialog.lpstrDefExt = L"png";
    dialog.Flags = OFN_OVERWRITEPROMPT;
    if (!GetSaveFileNameW(&dialog)) return;

    std::vector<uint8_t> cropped(static_cast<size_t>(sourceW) * sourceH);
    for (int y = 0; y < sourceH; ++y)
        for (int x = 0; x < sourceW; ++x)
            cropped[static_cast<size_t>(y) * sourceW + x] = restored.pixels[static_cast<size_t>(y) * fftW + x];

    char utf8[MAX_PATH * 3]{};
    WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8, sizeof(utf8), nullptr, nullptr);
    if (!stbi_write_png(utf8, sourceW, sourceH, 1, cropped.data(), sourceW))
        MessageBoxW(window, L"Не удалось сохранить PNG.", L"Ошибка", MB_ICONERROR);
}

void Paint(HWND window, HDC dc) {
    RECT client{};
    GetClientRect(window, &client);
    const int width = client.right;
    const int height = client.bottom;
    const int pane = width / 2;
    const int titleHeight = 28;
    const int infoHeight = 82; // Три отдельные строки: размеры/время, метрики, оценка.
    const int imageHeight = std::max(0, height - titleHeight - infoHeight);
    const int infoTop = height - infoHeight;

    // Фон обеих панелей одинаковый даже до загрузки изображения.
    HBRUSH background = CreateSolidBrush(RGB(240, 240, 240));
    RECT leftPanel{0, titleHeight, pane, titleHeight + imageHeight};
    RECT rightPanel{pane, titleHeight, width, titleHeight + imageHeight};
    FillRect(dc, &leftPanel, background);
    FillRect(dc, &rightPanel, background);
    DeleteObject(background);

    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(0, 0, 0));
    RECT leftTitle{0, 0, pane, titleHeight};
    RECT rightTitle{pane, 0, width, titleHeight};
    DrawTextW(dc, L"Исходное", -1, &leftTitle, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    DrawTextW(dc, L"Восстановленное", -1, &rightTitle, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

    if (!original.pixels.empty()) DrawImageInRect(dc, original, 0, titleHeight, pane, imageHeight);
    if (!restored.pixels.empty()) {
        Image crop{};
        crop.W = sourceW;
        crop.H = sourceH;
        crop.pixels.resize(static_cast<size_t>(sourceW) * sourceH);
        for (int y = 0; y < sourceH; ++y)
            for (int x = 0; x < sourceW; ++x)
                crop.pixels[static_cast<size_t>(y) * sourceW + x] = restored.pixels[static_cast<size_t>(y) * fftW + x];
        DrawImageInRect(dc, crop, pane, titleHeight, pane, imageHeight);
    }

    HPEN divider = CreatePen(PS_SOLID, 1, RGB(170, 170, 170));
    HPEN oldPen = static_cast<HPEN>(SelectObject(dc, divider));
    MoveToEx(dc, pane, 0, nullptr);
    LineTo(dc, pane, infoTop);
    MoveToEx(dc, 0, infoTop, nullptr);
    LineTo(dc, width, infoTop);
    SelectObject(dc, oldPen);
    DeleteObject(divider);

    WCHAR text[256]{};
    RECT line{10, infoTop + 4, width - 10, infoTop + 25};
    swprintf_s(text, L"Размер: %dx%d (FFT %dx%d) | Прямое: %.1f мс | Обратное: %.1f мс",
        sourceW, sourceH, fftW, fftH, forwardMs, inverseMs);
    DrawTextW(dc, text, -1, &line, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    if (psnr >= 0) {
        line.top += 24;
        line.bottom += 24;
        swprintf_s(text, L"MSE: %.5f | PSNR: %.2f дБ | Максимальная ошибка: %d / 255", mse, psnr, maxError);
        SetTextColor(dc, RGB(0, 0, 0));
        DrawTextW(dc, text, -1, &line, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        line.top += 24;
        line.bottom += 24;
        const bool successful = psnr >= 40.0;
        SetTextColor(dc, successful ? RGB(0, 125, 0) : RGB(190, 0, 0));
        DrawTextW(dc, successful
            ? L"✓ Преобразование успешно: качество восстановления высокое (PSNR ≥ 40 дБ)"
            : L"✗ Преобразование неточное: проверьте FFT (PSNR < 40 дБ)",
            -1, &line, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    }
}

LRESULT CALLBACK WindowProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
    if (message == WM_COMMAND) {
        switch (LOWORD(wParam)) {
        case Open: OpenImage(window); break;
        case Save: SaveImage(window); break;
        case Forward: ForwardFFT(window); break;
        case Inverse: InverseFFT(window); break;
        case Reset: ResetData(); InvalidateRect(window, nullptr, TRUE); break;
        case Exit: DestroyWindow(window); break;
        }
        return 0;
    }
    if (message == WM_PAINT) {
        PAINTSTRUCT ps{};
        HDC dc = BeginPaint(window, &ps);
        Paint(window, dc);
        EndPaint(window, &ps);
        return 0;
    }
    if (message == WM_DESTROY) {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProc(window, message, wParam, lParam);
}

HMENU MakeMenu() {
    HMENU bar = CreateMenu();
    HMENU file = CreatePopupMenu();
    HMENU fft = CreatePopupMenu();
    AppendMenuW(file, MF_STRING, Open, L"Открыть PNG…\tCtrl+O");
    AppendMenuW(file, MF_STRING, Save, L"Сохранить результат…\tCtrl+S");
    AppendMenuW(file, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(file, MF_STRING, Exit, L"Выход");
    AppendMenuW(fft, MF_STRING, Forward, L"Прямое БПФ\tF5");
    AppendMenuW(fft, MF_STRING, Inverse, L"Обратное БПФ\tF7");
    AppendMenuW(fft, MF_STRING, Reset, L"Сброс");
    AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(file), L"Файл");
    AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(fft), L"Обработка");
    return bar;
}
}

int APIENTRY wWinMain(HINSTANCE instance, HINSTANCE, LPWSTR, int show) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WindowProc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = kWindowClass;
    if (!RegisterClassExW(&wc)) return 1;

    HWND window = CreateWindowW(kWindowClass, L"FFT OpenCL — image", WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, 1000, 700, nullptr, MakeMenu(), instance, nullptr);
    if (!window) return 1;
    ShowWindow(window, show);

    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        if (message.message == WM_KEYDOWN) {
            const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
            if (ctrl && message.wParam == 'O') SendMessageW(window, WM_COMMAND, Open, 0);
            else if (ctrl && message.wParam == 'S') SendMessageW(window, WM_COMMAND, Save, 0);
            else if (message.wParam == VK_F5) SendMessageW(window, WM_COMMAND, Forward, 0);
            else if (message.wParam == VK_F7) SendMessageW(window, WM_COMMAND, Inverse, 0);
            else { TranslateMessage(&message); DispatchMessageW(&message); }
        } else {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
    return static_cast<int>(message.wParam);
}
