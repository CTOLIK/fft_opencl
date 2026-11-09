#pragma once
#include <windows.h>          // ← ЭТА СТРОКА ДОЛЖНА БЫТЬ ДО ВСЕХ ОБЪЯВЛЕНИЙ
#include <vector>
#include <cstdint>

struct Image {
    int W = 0, H = 0;
    std::vector<uint8_t> pixels;
    void LoadFromGrayscale(const uint8_t* src, int w, int h);
};

void DrawImageInRect(HDC hdc, const Image& img, int dstX, int dstY, int dstW, int dstH);