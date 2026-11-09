
// WinOpenCL.cpp : БПФ изображения с OpenCL и Win32 GUI
#include <windows.h>
#include <commdlg.h>          // ← OpenFileName / SaveFileName
#include "framework.h"
#include "Resource.h"
#include "WinOpenCL.h"
#include "fft_cl.h"
#include "image.h"
#include <chrono>

#include "third_party/stb_image.h"
#include "third_party/stb_image_write.h"


#define MAX_LOADSTRING 100

HINSTANCE hInst;
WCHAR szTitle[MAX_LOADSTRING];
WCHAR szWindowClass[MAX_LOADSTRING];

// ---------- Состояние приложения ----------
static Image   g_img, g_restored;
static ComplexVec g_spec;                 // спектр
static int     g_W = 0, g_H = 0;          // размер с padding
static int     g_origW = 0, g_origH = 0;
static double  g_msFwd = 0, g_msInv = 0;
static double  g_psnr = -1, g_mse = -1;
static int     g_maxErr = -1;

ATOM                MyRegisterClass(HINSTANCE);
BOOL                InitInstance(HINSTANCE, int);
LRESULT CALLBACK    WndProc(HWND, UINT, WPARAM, LPARAM);
INT_PTR CALLBACK    About(HWND, UINT, WPARAM, LPARAM);

// ---------- Открытие PNG ----------
static void OpenImage(HWND hWnd) {
    OPENFILENAMEW ofn = {};
    WCHAR file[MAX_PATH] = L"";
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hWnd;
    ofn.lpstrFilter = L"PNG Files\0*.png\0All Files\0*.*\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
    if (!GetOpenFileNameW(&ofn)) return;

    char utf8[MAX_PATH * 3];
    WideCharToMultiByte(CP_UTF8, 0, file, -1, utf8, sizeof(utf8), nullptr, nullptr);

    int w, h, ch;
    unsigned char* data = stbi_load(utf8, &w, &h, &ch, 1);
    if (!data) { MessageBoxW(hWnd, L"Не удалось загрузить файл", L"Ошибка", MB_ICONERROR); return; }

    g_origW = w; g_origH = h;
    g_W = nextPow2(w); g_H = nextPow2(h);
    g_img.LoadFromGrayscale(data, w, h);
    stbi_image_free(data);

    // Заполняем ComplexVec с padding
    g_spec.assign((size_t)g_W * g_H, Complex(0, 0));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            g_spec[(size_t)y * g_W + x] = Complex(g_img.pixels[(size_t)y * w + x] / 255.0, 0.0);

    g_restored = Image{};
    g_psnr = g_mse = -1; g_maxErr = -1;
    InvalidateRect(hWnd, nullptr, TRUE);
}

// ---------- Прямое БПФ ----------
static void DoFwd(HWND hWnd) {
    if (g_spec.empty()) { MessageBoxW(hWnd, L"Сначала откройте PNG", L"Инфо", MB_ICONINFORMATION); return; }
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!fft2D_OpenCL(g_spec, g_W, g_H, false)) MessageBoxA(hWnd, LastOpenCLError(), "OpenCL", MB_ICONERROR);
    auto t1 = std::chrono::high_resolution_clock::now();
    g_msFwd = std::chrono::duration<double, std::milli>(t1 - t0).count();
    InvalidateRect(hWnd, nullptr, TRUE);
}

// ---------- Обратное БПФ + сравнение ----------
static void DoInv(HWND hWnd) {
    if (g_spec.empty()) { MessageBoxW(hWnd, L"Сначала сделайте прямое БПФ", L"Инфо", MB_ICONINFORMATION); return; }
    ComplexVec rec = g_spec;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!fft2D_OpenCL(rec, g_W, g_H, true))
        MessageBoxA(hWnd, LastOpenCLError(), "OpenCL", MB_ICONERROR);
    auto t1 = std::chrono::high_resolution_clock::now();
    g_msInv = std::chrono::duration<double, std::milli>(t1 - t0).count();

    g_restored.W = g_W; g_restored.H = g_H;
    g_restored.pixels.assign((size_t)g_W * g_H, 0);
    for (size_t i = 0; i < rec.size(); ++i) {
        double v = rec[i].real() * 255.0;
        if (v < 0) v = 0; if (v > 255) v = 255;
        g_restored.pixels[i] = (uint8_t)(v + 0.5);
    }
    double sum = 0; int mx = 0; long cnt = 0;
    for (int y = 0; y < g_origH; ++y)
        for (int x = 0; x < g_origW; ++x) {
            int a = g_img.pixels[(size_t)y * g_origW + x];
            int b = g_restored.pixels[(size_t)y * g_W + x];
            int e = a > b ? a - b : b - a;
            if (e > mx) mx = e;
            sum += e; ++cnt;
        }
    g_maxErr = mx;
    g_mse = sum / cnt;
    g_psnr = 20.0 * std::log10(255.0 / (std::sqrt(g_mse) + 1e-12));
    InvalidateRect(hWnd, nullptr, TRUE);
}

// ---------- Сброс БПФ ----------
static void DoReset(HWND hWnd) {
    g_spec.assign((size_t)g_W * g_H, Complex(0, 0));
    for (int y = 0; y < g_origH; ++y)
        for (int x = 0; x < g_origW; ++x)
            g_spec[(size_t)y * g_W + x] = Complex(g_img.pixels[(size_t)y * g_origW + x] / 255.0, 0.0);
    g_restored = Image{};
    g_psnr = g_mse = -1; g_maxErr = -1;
    InvalidateRect(hWnd, nullptr, TRUE);
}

// ---------- Сохранение ----------
static void DoSave(HWND hWnd) {
    if (g_restored.pixels.empty()) {
        MessageBoxW(hWnd, L"Нет результата (сначала обратное БПФ)", L"Инфо", MB_ICONINFORMATION); return;
    }
    OPENFILENAMEW ofn = {};
    WCHAR file[MAX_PATH] = L"";
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hWnd;
    ofn.lpstrFilter = L"PNG Files\0*.png\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrDefExt = L"png";
    ofn.Flags = OFN_OVERWRITEPROMPT;
    if (!GetSaveFileNameW(&ofn)) return;

    char utf8[MAX_PATH * 3];
    WideCharToMultiByte(CP_UTF8, 0, file, -1, utf8, sizeof(utf8), nullptr, nullptr);
    stbi_write_png(utf8, g_restored.W, g_restored.H, 1,
        g_restored.pixels.data(), g_restored.W);
}

// ---------- Отрисовка ----------
static void DrawAll(HWND hWnd, HDC hdc) {
    RECT client; GetClientRect(hWnd, &client);
    int cw = client.right, chh = client.bottom;
    int infoH = 60;
    int paneW = cw / 2;

    char dbg[256];
    //sprintf_s(dbg, "img=%dx%d  dst=%dx%d  ratio %.3f vs %.3f",
    //    g_img.W, g_img.H, paneW, chh - infoH - 20,
    //    (double)g_img.W / g_img.H,
    //    (double)paneW / (chh - infoH - 20));
    //OutputDebugStringA(dbg);  // смотрите в VS Output → Debug

  /*  static bool once = false;
    if (!once) { once = true; MessageBoxA(hWnd, dbg, "dbg", 0); }*/

    // заголовки
    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB(0, 0, 0));

    RECT rl{ 0,0,paneW,20 }; DrawTextW(hdc, L"Исходное", -1, &rl, DT_CENTER);
    RECT rr{ paneW,0,cw,20 }; DrawTextW(hdc, L"Восстановленное", -1, &rr, DT_CENTER);

    Image tmp;
    if (g_img.W) DrawImageInRect(hdc, g_img, 0, 20, paneW, chh - infoH - 20);

    // в DrawAll заменить блок отрисовки правой панели:
    if (g_restored.W) {
        Image crop;
        crop.W = g_origW;
        crop.H = g_origH;
        crop.pixels.resize((size_t)g_origW * g_origH);
        for (int y = 0; y < g_origH; ++y)
            for (int x = 0; x < g_origW; ++x)
                crop.pixels[(size_t)y * g_origW + x] = g_restored.pixels[(size_t)y * g_W + x];
        DrawImageInRect(hdc, crop, paneW, 20, paneW, chh - infoH - 20);
    }
    //if (g_restored.W) DrawImageInRect(hdc, g_restored, paneW, 20, paneW, chh - infoH - 20);

    // рамка между панелями
    MoveToEx(hdc, paneW, 20, nullptr); LineTo(hdc, paneW, chh - infoH);

    // Информация
    WCHAR buf[512];
    swprintf_s(buf, L"Размер: %dx%d (padding: %dx%d) | Прямое: %.2f мс | Обратное: %.2f мс",
        g_origW, g_origH, g_W, g_H, g_msFwd, g_msInv);
    RECT ri{ 10, chh - infoH + 6, cw - 10, chh - 40 };
    DrawTextW(hdc, buf, -1, &ri, DT_LEFT);

    if (g_psnr >= 0) {
        swprintf_s(buf, L"PSNR: %.2f дБ  |  MSE: %.4f  |  макс. ошибка: %d (из 255)",
            g_psnr, g_mse, g_maxErr);
        ri.top += 22; ri.bottom += 22;
        DrawTextW(hdc, buf, -1, &ri, DT_LEFT);
        // оценка
        if (g_psnr > 40) {
            SetTextColor(hdc, RGB(0, 140, 0));
            ri.top += 22; ri.bottom += 22;
            DrawTextW(hdc, L"✓ БПФ работает корректно (PSNR > 40 дБ)", -1, &ri, DT_LEFT);
        }
        else {
            SetTextColor(hdc, RGB(200, 0, 0));
            ri.top += 22; ri.bottom += 22;
            DrawTextW(hdc, L"✗ Проверьте алгоритм (PSNR < 40 дБ)", -1, &ri, DT_LEFT);
        }
    }
}

// ---------- WinMain и стандартный каркас ----------
int APIENTRY wWinMain(_In_ HINSTANCE hInstance,
    _In_opt_ HINSTANCE hPrevInstance,
    _In_ LPWSTR lpCmdLine,
    _In_ int nCmdShow)
{
    UNREFERENCED_PARAMETER(hPrevInstance);
    UNREFERENCED_PARAMETER(lpCmdLine);

    LoadStringW(hInstance, IDS_APP_TITLE, szTitle, MAX_LOADSTRING);
    LoadStringW(hInstance, IDC_WINOPENCL, szWindowClass, MAX_LOADSTRING);
    MyRegisterClass(hInstance);
    if (!InitInstance(hInstance, nCmdShow)) return FALSE;

    HACCEL hAccelTable = LoadAccelerators(hInstance, MAKEINTRESOURCE(IDC_WINOPENCL));
    MSG msg;
    while (GetMessage(&msg, nullptr, 0, 0)) {
        if (!TranslateAccelerator(msg.hwnd, hAccelTable, &msg)) {
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }
    }
    return (int)msg.wParam;
}

ATOM MyRegisterClass(HINSTANCE hInstance) {
    WNDCLASSEXW wcex = {};
    wcex.cbSize = sizeof(WNDCLASSEX);
    wcex.style = CS_HREDRAW | CS_VREDRAW;
    wcex.lpfnWndProc = WndProc;
    wcex.hInstance = hInstance;
    wcex.hIcon = LoadIcon(hInstance, MAKEINTRESOURCE(IDI_WINOPENCL));
    wcex.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wcex.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wcex.lpszMenuName = nullptr;              // меню программное!
    wcex.lpszClassName = szWindowClass;
    wcex.hIconSm = LoadIcon(wcex.hInstance, MAKEINTRESOURCE(IDI_SMALL));
    return RegisterClassExW(&wcex);
}

BOOL InitInstance(HINSTANCE hInstance, int nCmdShow) {
    hInst = hInstance;
    HWND hWnd = CreateWindowW(szWindowClass, L"БПФ изображения — OpenCL",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, 0, 1000, 700,
        nullptr, nullptr, hInstance, nullptr);
    if (!hWnd) return FALSE;

    // Меню программно
    HMENU hMenuBar = CreateMenu();
    HMENU hFile = CreatePopupMenu();
    HMENU hProc = CreatePopupMenu();
    HMENU hHelp = CreatePopupMenu();
    AppendMenuW(hFile, MF_STRING, IDM_OPEN, L"&Открыть PNG…\tCtrl+O");
    AppendMenuW(hFile, MF_STRING, IDM_SAVE, L"&Сохранить результат…\tCtrl+S");
    AppendMenuW(hFile, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(hFile, MF_STRING, IDM_EXIT, L"В&ыход");
    AppendMenuW(hProc, MF_STRING, IDM_FFT_FWD, L"&Прямое БПФ\tF5");
    AppendMenuW(hProc, MF_STRING, IDM_FFT_INV, L"&Обратное БПФ\tF7");
    AppendMenuW(hProc, MF_STRING, IDM_RESET, L"&Сброс");
    AppendMenuW(hHelp, MF_STRING, IDM_ABOUT, L"&О программе");
    AppendMenuW(hMenuBar, MF_POPUP, (UINT_PTR)hFile, L"&Файл");
    AppendMenuW(hMenuBar, MF_POPUP, (UINT_PTR)hProc, L"&Обработка");
    AppendMenuW(hMenuBar, MF_POPUP, (UINT_PTR)hHelp, L"&Справка");
    SetMenu(hWnd, hMenuBar);
    ShowWindow(hWnd, nCmdShow);
    UpdateWindow(hWnd);
    return TRUE;
}

LRESULT CALLBACK WndProc(HWND hWnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_COMMAND: {
        int wmId = LOWORD(wParam);
        switch (wmId) {
        case IDM_OPEN:    OpenImage(hWnd); break;
        case IDM_SAVE:    DoSave(hWnd);    break;
        case IDM_FFT_FWD: DoFwd(hWnd);     break;
        case IDM_FFT_INV: DoInv(hWnd);     break;
        case IDM_RESET:   DoReset(hWnd);   break;
        case IDM_ABOUT:   DialogBox(hInst, MAKEINTRESOURCE(IDD_ABOUTBOX), hWnd, About); break;
        case IDM_EXIT:    DestroyWindow(hWnd); break;
        default: return DefWindowProc(hWnd, message, wParam, lParam);
        }
        break;
    }
    case WM_KEYDOWN: {
        if (GetKeyState(VK_CONTROL) & 0x8000) {
            if (wParam == 'O') OpenImage(hWnd);
            else if (wParam == 'S') DoSave(hWnd);
        }
        else if (wParam == VK_F5)  DoFwd(hWnd);
        else if (wParam == VK_F7)    DoInv(hWnd);
        break;
    }
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hWnd, &ps);
        DrawAll(hWnd, hdc);
        EndPaint(hWnd, &ps);
    } break;
    case WM_DESTROY:
        PostQuitMessage(0);
        break;
    default:
        return DefWindowProc(hWnd, message, wParam, lParam);
    }
    return 0;
}

INT_PTR CALLBACK About(HWND hDlg, UINT message, WPARAM wParam, LPARAM lParam) {
    UNREFERENCED_PARAMETER(lParam);
    switch (message) {
    case WM_INITDIALOG: return (INT_PTR)TRUE;
    case WM_COMMAND:
        if (LOWORD(wParam) == IDOK || LOWORD(wParam) == IDCANCEL) {
            EndDialog(hDlg, LOWORD(wParam));
            return (INT_PTR)TRUE;
        }
        break;
    }
    return (INT_PTR)FALSE;
}