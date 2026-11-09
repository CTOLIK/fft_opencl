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
    if (img.pixels.empty() || img.W <= 0 || img.H <= 0) return;

    const double sx = static_cast<double>(dstW) / static_cast<double>(img.W);
    const double sy = static_cast<double>(dstH) / static_cast<double>(img.H);
    double scale = std::min(sx, sy);
    if (scale > 1.0) scale = 1.0;

    int drawW = static_cast<int>(img.W * scale + 0.5);
    int drawH = static_cast<int>(img.H * scale + 0.5);
    if (drawW < 1) drawW = 1;
    if (drawH < 1) drawH = 1;

    const int drawX = dstX + (dstW - drawW) / 2;
    const int drawY = dstY + (dstH - drawH) / 2;

    std::vector<uint8_t> rgb(static_cast<size_t>(img.W) * static_cast<size_t>(img.H) * 3);
    for (size_t i = 0; i < static_cast<size_t>(img.W) * static_cast<size_t>(img.H); ++i) {
        const uint8_t value = img.pixels[i];
        rgb[i * 3 + 0] = value;
        rgb[i * 3 + 1] = value;
        rgb[i * 3 + 2] = value;
    }

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = img.W;
    bmi.bmiHeader.biHeight = -img.H;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 24;
    bmi.bmiHeader.biCompression = BI_RGB;

    HBRUSH brush = CreateSolidBrush(RGB(240, 240, 240));
    RECT frame{ dstX, dstY, dstX + dstW, dstY + dstH };
    FillRect(hdc, &frame, brush);
    DeleteObject(brush);

    SetStretchBltMode(hdc, COLORONCOLOR);
    StretchDIBits(hdc,
        drawX, drawY, drawW, drawH,
        0, 0, img.W, img.H,
        rgb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
}
