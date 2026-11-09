// Одномерное radix-2 FFT для одной последовательности длиной N.
// Host запускает одну work-group на каждую строку или колонку.
__kernel void fft1D(
    __global float2* data, // Комплексные значения в глобальной памяти (real, imag).
    const int N,           // Длина преобразования: степень двойки, максимум 1024.
    const int logn,        // log2(N), нужно для начальной перестановки элементов.
    const float sign       // -1: прямое FFT; +1: обратное FFT.
) {
    // Вся последовательность этой группы хранится в быстрой локальной памяти.
    __local float2 values[1024];

    const int tid = get_local_id(0); // Позиция потока внутри последовательности.
    const int row = get_group_id(0); // Номер независимой строки/колонки.

    // Переставляем исходные значения в порядке с обращёнными битами индекса.
    // Для индекса 3 (011₂), например, при logn=3 получим 110₂ (6).
    int reversed = 0;
    for (int bit = 0; bit < logn; ++bit) {
        reversed |= ((tid >> bit) & 1) << (logn - 1 - bit);
    }
    values[tid] = data[row * N + reversed];
    barrier(CLK_LOCAL_MEM_FENCE); // До бабочек все потоки должны завершить загрузку.

    // Итеративный алгоритм Cooley–Tukey. Размер каждого объединяемого блока удваивается.
    // В каждой бабочке вычисляются a + w*b и a - w*b, где w — комплексный поворот.
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len / 2;
        const int offset = tid & (half - 1);

        // Каждый поток левой половины пары отвечает за обе записи этой бабочки.
        // Поток правой половины ничего не пишет, поэтому гонки записи отсутствуют.
        if ((tid % len) < half) {
            const float angle = sign * 2.0f * 3.14159265358979323846f
                * (float)offset / (float)len;
            const float2 w = (float2)(cos(angle), sin(angle));
            const float2 a = values[tid];
            const float2 b = values[tid + half];
            const float2 wb = (float2)(
                w.x * b.x - w.y * b.y,
                w.x * b.y + w.y * b.x
            );

            values[tid] = (float2)(a.x + wb.x, a.y + wb.y);
            values[tid + half] = (float2)(a.x - wb.x, a.y - wb.y);
        }

        // Барьер внутри цикла важен: следующий этап читает результаты текущего.
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Группа записывает вычисленную последовательность на исходное место.
    data[row * N + tid] = values[tid];
}
