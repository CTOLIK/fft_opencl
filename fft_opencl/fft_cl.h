#pragma once

#include <complex>
#include <vector>

using Complex = std::complex<double>;
using ComplexVec = std::vector<Complex>;

int NextPow2(int value);
bool FFT2D_OpenCL(ComplexVec& data, int width, int height, bool inverse);
const char* LastOpenCLError();
