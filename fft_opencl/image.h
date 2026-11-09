#pragma once

#include <vector>
#include <cstdint>
#include <windows.h>

struct Image {
    int W = 0;
    int H = 0;
    std::vector<uint8_t> pixels;

    void LoadFromGrayscale(const uint8_t* src, int w, int h);
};

void DrawImageInRect(HDC hdc, const Image& img, int dstX, int dstY, int dstW, int dstH);
