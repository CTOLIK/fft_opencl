// Минимальный Win32-интерфейс: открыть PNG, прямое/обратное FFT, сохранить результат.
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#include <algorithm>
#include <chrono>
#include <cmath>

#include "image.h"
#include "fft_cl.h"
#include "third_party/stb_image.h"
#include "third_party/stb_image_write.h"

namespace {
// Идентификаторы команд меню. Ресурсный файл для меню больше не нужен.
enum Command { Open = 1, Save, Forward, Inverse, Reset, Exit };
constexpr wchar_t kWindowClass[] = L"SimpleFFTWindow";

Image original, restored;
ComplexVec values;              // Исходные пиксели, затем спектр после прямого FFT.
int sourceW = 0, sourceH = 0;    // Настоящий размер изображения.
int fftW = 0, fftH = 0;          // Размер после дополнения до степени двойки.
bool transformed = false;        // Защита от случайного повторного прямого FFT.
double forwardMs = 0, inverseMs = 0;
double mse = -1, psnr = -1;
int maxError = -1;

// Заполняет FFT-буфер яркостью [0,1], а добавленную область — нулями.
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

// Показывает стандартный диалог Windows и загружает изображение как grayscale.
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

// Прямое преобразование заменяет исходный массив его комплексным спектром.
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

// Обратное FFT делаем на копии спектра: исходный спектр остаётся доступен до сброса.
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

    // Вернуть значения яркости в диапазон байта. Хвост padding тоже сохраняем,
    // но при показе и сравнении берём только исходный размер.
    restored.W = fftW;
    restored.H = fftH;
    restored.pixels.resize(result.size());
    for (size_t i = 0; i < result.size(); ++i) {
        const double gray = std::clamp(result[i].real() * 255.0, 0.0, 255.0);
        restored.pixels[i] = static_cast<uint8_t>(gray + 0.5);
    }

    // Считаем настоящую среднеквадратичную ошибку только для исходных пикселей.
    double squaredError = 0;
    maxError = 0;
    for (int y = 0; y < sourceH; ++y) {
        for (int x = 0; x < sourceW; ++x) {
            const int a = original.pixels[static_cast<size_t>(y) * sourceW + x];
            const int b = restored.pixels[static_cast<size_t>(y) * fftW + x];
            const int error = std::abs(a - b);
            squaredError += error * error;
            maxError = std::max(maxError, error);
        }
    }
    const double count = static_cast<double>(sourceW) * sourceH;
    mse = squaredError / count;
    psnr = mse == 0 ? 99.0 : 20.0 * std::log10(255.0 / std::sqrt(mse));
    InvalidateRect(window, nullptr, TRUE);
}

// Сохраняет восстановленное изображение, отрезая нулевой padding до исходного размера.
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

    // stb принимает UTF-8. Создаём компактный буфер без padding для записи PNG.
    std::vector<uint8_t> cropped(static_cast<size_t>(sourceW) * sourceH);
    for (int y = 0; y < sourceH; ++y)
        for (int x = 0; x < sourceW; ++x)
            cropped[static_cast<size_t>(y) * sourceW + x] = restored.pixels[static_cast<size_t>(y) * fftW + x];

    char utf8[MAX_PATH * 3]{};
    WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8, sizeof(utf8), nullptr, nullptr);
    if (!stbi_write_png(utf8, sourceW, sourceH, 1, cropped.data(), sourceW))
        MessageBoxW(window, L"Не удалось сохранить PNG.", L"Ошибка", MB_ICONERROR);
}

// Отображает две grayscale-панели и краткие параметры обработки.
void Paint(HWND window, HDC dc) {
    RECT client{};
    GetClientRect(window, &client);
    const int width = client.right, height = client.bottom;
    const int pane = width / 2, infoHeight = 58;
    SetBkMode(dc, TRANSPARENT);
    RECT left{0, 0, pane, 22}, right{pane, 0, width, 22};
    DrawTextW(dc, L"Исходное", -1, &left, DT_CENTER);
    DrawTextW(dc, L"Восстановленное", -1, &right, DT_CENTER);

    if (!original.pixels.empty()) DrawImageInRect(dc, original, 0, 22, pane, height - infoHeight - 22);
    if (!restored.pixels.empty()) {
        Image crop{};
        crop.W = sourceW;
        crop.H = sourceH;
        crop.pixels.resize(static_cast<size_t>(sourceW) * sourceH);
        for (int y = 0; y < sourceH; ++y)
            for (int x = 0; x < sourceW; ++x)
                crop.pixels[static_cast<size_t>(y) * sourceW + x] = restored.pixels[static_cast<size_t>(y) * fftW + x];
        DrawImageInRect(dc, crop, pane, 22, pane, height - infoHeight - 22);
    }

    MoveToEx(dc, pane, 22, nullptr);
    LineTo(dc, pane, height - infoHeight);
    WCHAR text[256]{};
    swprintf_s(text, L"Размер: %dx%d (FFT %dx%d) | Прямое: %.1f мс | Обратное: %.1f мс",
        sourceW, sourceH, fftW, fftH, forwardMs, inverseMs);
    RECT info{8, height - infoHeight + 4, width - 8, height - 30};
    DrawTextW(dc, text, -1, &info, DT_LEFT);
    if (psnr >= 0) {
        swprintf_s(text, L"MSE: %.5f | PSNR: %.2f дБ | максимальная ошибка: %d", mse, psnr, maxError);
        info.top += 24;
        DrawTextW(dc, text, -1, &info, DT_LEFT);
    }
}

// Окно Win32 получает команды меню и системные сообщения.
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
        Paint(window, BeginPaint(window, &ps));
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
