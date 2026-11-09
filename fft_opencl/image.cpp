#include "image.h"
#include <windows.h>
#include <algorithm>

void Image::LoadFromGrayscale(const uint8_t* src, int w, int h) {
    W = w; H = h;
    pixels.assign(src, src + (size_t)w * h);
}

void DrawImageInRect(HDC hdc, const Image& img, int dstX, int dstY, int dstW, int dstH) {
    if (img.pixels.empty() || img.W <= 0 || img.H <= 0) return;

    // ---- 1) Коэффициент масштабирования: 1:1, если влезает; иначе уменьшение ----
    double sx = (double)dstW / (double)img.W;
    double sy = (double)dstH / (double)img.H;
    double s = (sx < sy ? sx : sy);
    if (s > 1.0) s = 1.0;                 // ← НЕ увеличиваем больше 1:1

    int drawW = (int)(img.W * s + 0.5);
    int drawH = (int)(img.H * s + 0.5);
    if (drawW < 1) drawW = 1;
    if (drawH < 1) drawH = 1;

    int drawX = dstX + (dstW - drawW) / 2;
    int drawY = dstY + (dstH - drawH) / 2;

    // ---- 2) Grayscale → RGB ----
    std::vector<uint8_t> rgb((size_t)img.W * img.H * 3);
    for (size_t i = 0; i < (size_t)img.W * img.H; ++i) {
        uint8_t v = img.pixels[i];
        rgb[i * 3 + 0] = v; rgb[i * 3 + 1] = v; rgb[i * 3 + 2] = v;
    }

    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = img.W;
    bi.bmiHeader.biHeight = -img.H;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 24;
    bi.bmiHeader.biCompression = BI_RGB;

    // ---- 3) Фон панели ----
    HBRUSH br = CreateSolidBrush(RGB(240, 240, 240));
    RECT fr = { dstX, dstY, dstX + dstW, dstY + dstH };
    FillRect(hdc, &fr, br);
    DeleteObject(br);

    SetStretchBltMode(hdc, COLORONCOLOR);
    StretchDIBits(hdc,
        drawX, drawY, drawW, drawH,
        0, 0, img.W, img.H,
        rgb.data(), &bi, DIB_RGB_COLORS, SRCCOPY);
}