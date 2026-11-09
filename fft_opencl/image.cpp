#define NOMINMAX
#include "image.h"

#include <algorithm>
#include <windows.h>

void Image::LoadFromGrayscale(const uint8_t* src, int w, int h) {
    W = w;
    H = h;
    pixels.assign(src, src + static_cast<size_t>(w) * static_cast<size_t>(h));
}

void DrawImageInRect(HDC hdc, const Image& img, int dstX, int dstY, int dstW, int dstH) {
    if (img.pixels.empty() || img.W <= 0 || img.H <= 0 || dstW <= 0 || dstH <= 0) return;

    // Масштабируем и вверх, и вниз, сохраняя пропорции: так небольшие изображения
    // занимают доступную область, а большие аккуратно уменьшаются до её границ.
    const double scale = std::min(static_cast<double>(dstW) / img.W,
                                  static_cast<double>(dstH) / img.H);
    const int drawW = std::max(1, static_cast<int>(img.W * scale + 0.5));
    const int drawH = std::max(1, static_cast<int>(img.H * scale + 0.5));
    const int drawX = dstX + (dstW - drawW) / 2;
    const int drawY = dstY + (dstH - drawH) / 2;

    // GDI 24-bit bitmap rows должны быть кратны четырём байтам.
    const size_t rowBytes = (static_cast<size_t>(img.W) * 3 + 3) & ~size_t(3);
    std::vector<uint8_t> rgb(rowBytes * static_cast<size_t>(img.H), 0);
    for (int y = 0; y < img.H; ++y) {
        for (int x = 0; x < img.W; ++x) {
            const uint8_t gray = img.pixels[static_cast<size_t>(y) * img.W + x];
            const size_t p = static_cast<size_t>(y) * rowBytes + static_cast<size_t>(x) * 3;
            rgb[p + 0] = gray;
            rgb[p + 1] = gray;
            rgb[p + 2] = gray;
        }
    }

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = img.W;
    bmi.bmiHeader.biHeight = -img.H; // Отрицательная высота: строки идут сверху вниз.
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 24;
    bmi.bmiHeader.biCompression = BI_RGB;

    SetStretchBltMode(hdc, HALFTONE);
    SetBrushOrgEx(hdc, 0, 0, nullptr);
    StretchDIBits(hdc, drawX, drawY, drawW, drawH,
        0, 0, img.W, img.H, rgb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
}
