#pragma once
#include <complex>
#include <vector>
using Complex = std::complex<double>;
using ComplexVec = std::vector<Complex>;

int  nextPow2(int n);
bool fft2D_OpenCL(ComplexVec& img, int W, int H, bool invert);
const char* LastOpenCLError();   // для отображения в UI