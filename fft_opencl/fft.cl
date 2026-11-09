// Одномерное radix-2 FFT для одной последовательности длиной N.
// Одну work-group ядра вызывающая сторона выделяет на каждую строку/колонку.
__kernel void fft1D(
    __global float2* data, // Общий буфер изображения: комплексные числа (real, imag).
    const int N,           // Длина одной преобразуемой последовательности; степень двойки.
    const int logn,        // log2(N), нужен для перестановки элементов в обратном битовом порядке.
    const float sign       // -1 для прямого FFT, +1 для обратного FFT.
) {
    // Все элементы текущей последовательности размещаются в локальной памяти группы.
    // Host-код ограничивает N значением 1024, соответствующим размеру этого массива.
    __local float2 values[1024];

    // tid — номер элемента внутри одной последовательности.
    // blk — номер строки (или столбца) среди параллельно запущенных последовательностей.
    const int tid = get_local_id(0);
    const int blk = get_group_id(0);

    // FFT radix-2 с бабочками Даниэльсона—Ланцоша сначала требует переставить вход
    // в bit-reversed порядке. Например, для 3 бит: 001 превращается в 100.
    int reversed = 0;
    for (int bit = 0; bit < logn; ++bit) {
        if (tid & (1 << bit)) {
            reversed |= 1 << (logn - 1 - bit);
        }
    }

    // Исходная последовательность для группы начинается по адресу blk*N.
    values[tid] = data[blk * N + reversed];
    barrier(CLK_LOCAL_MEM_FENCE); // Все элементы должны быть загружены до начала бабочек.

    // На каждом этапе длина объединяемых блоков удваивается: 2, 4, 8, ..., N.
    // Внутри каждого блока вычисляются пары a ± w*b; w — комплексный поворотный множитель.
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1;
        const int offset = tid & (half - 1); // Позиция внутри половины блока, также индекс twiddle.

        // Только элемент из левой половины выполняет бабочку для пары (tid, tid+half).
        // Так у каждой пары ровно один владелец, без конфликтующих записей между потоками.
        if (tid % len < half) {
            const float angle = sign * 2.0f * 3.14159265358979323846f
                * (float)offset / (float)len;
            const float2 twiddle = (float2)(cos(angle), sin(angle));
            const float2 a = values[tid];
            const float2 b = values[tid + half];

            // Умножение комплексных чисел twiddle*b.
            const float2 rotated = (float2)(
                twiddle.x * b.x - twiddle.y * b.y,
                twiddle.x * b.y + twiddle.y * b.x
            );

            values[tid] = (float2)(a.x + rotated.x, a.y + rotated.y);
            values[tid + half] = (float2)(a.x - rotated.x, a.y - rotated.y);
        }

        // Нельзя переходить к следующему размеру бабочки, пока предыдущий этап
        // не закончили все потоки группы: следующий этап читает результаты соседей.
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Записать преобразованную последовательность обратно на её прежнее место.
    // Обратная нормировка делается на host-стороне после обоих измерений 2D FFT.
    data[blk * N + tid] = values[tid];
}
