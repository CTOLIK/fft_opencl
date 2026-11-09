// Одномерное FFT radix-2. Каждая work-group преобразует одну строку массива.
__kernel void fft1D(__global float2* data, const int N, const int logn, const float sign) {
    // Длина N не превышает 1024; рабочая группа хранит последовательность локально.
    __local float2 values[1024];
    const int tid = get_local_id(0);  // индекс элемента внутри строки
    const int row = get_group_id(0);  // индекс строки/колонки в пакете

    // Перестановка входа в bit-reversed порядке, требуемая итеративным FFT Cooley–Tukey.
    int reversed = 0;
    for (int bit = 0; bit < logn; ++bit)
        reversed |= ((tid >> bit) & 1) << (logn - 1 - bit);
    values[tid] = data[row * N + reversed];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Размер бабочки растёт: 2, 4, 8, ..., N. На каждом этапе выполняются a ± w*b.
    for (int len = 2; len <= N; len <<= 1) {
        const int halfLen = len / 2; // 'half' зарезервировано в OpenCL, поэтому имя halfLen.
        const int offset = tid & (halfLen - 1);

        // Один поток левой половины пары обновляет обе позиции, исключая гонку записи.
        if ((tid % len) < halfLen) {
            const float angle = sign * 2.0f * 3.14159265358979323846f * (float)offset / (float)len;
            const float2 w = (float2)(cos(angle), sin(angle));
            const float2 a = values[tid];
            const float2 b = values[tid + halfLen];
            const float2 wb = (float2)(w.x * b.x - w.y * b.y, w.x * b.y + w.y * b.x);
            values[tid] = (float2)(a.x + wb.x, a.y + wb.y);
            values[tid + halfLen] = (float2)(a.x - wb.x, a.y - wb.y);
        }
        // Следующий этап читает текущие результаты, значит всем потокам нужен барьер.
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    data[row * N + tid] = values[tid];
}
