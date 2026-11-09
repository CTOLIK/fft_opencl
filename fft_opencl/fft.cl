__kernel void fft1D(
    __global float2* data,
    const int N,
    const int logn,
    const float sign
) {
    __local float2 s[1024];
    int tid = get_local_id(0);
    int blk = get_group_id(0);

    // ---- 1) bit-reversal на входе ----
    int rev = 0;
    for (int i = 0; i < logn; ++i)
        if (tid & (1 << i)) rev |= 1 << (logn - 1 - i);
    s[tid] = data[blk * N + rev];
    barrier(CLK_LOCAL_MEM_FENCE);

    // ---- 2) butterfly: пары (tid, tid+hl) на каждом шаге ----
    for (int len = 2; len <= N; len <<= 1) {
        int hl = len >> 1;
        int jj = tid & (hl - 1);          // в каком "элементе" блока
        int i0 = tid - jj;                // левый край блока
        int i1 = i0 + hl;                 // правая половинка того же блока
        // Если tid в правой половинке — "хвост" = i1 - (tid - i1) ...
        // Проще: у нас каждая нить делает ровно ОДИН butterfly:
        //   левые нити (tid % len < hl)   — пишут в i0 и i1  (a,b)
        //   правые нити не работают — РАСПАРАЛЛЕЛИВАЕМ
        if (tid % len < hl) {
            float ang = sign * 2.0f * 3.14159265358979323846f
                * (float)jj / (float)len;
            float2 w = (float2)(cos(ang), sin(ang));
            float2 a = s[tid];
            float2 b = s[tid + hl];
            float2 t = (float2)(w.x * b.x - w.y * b.y,
                w.x * b.y + w.y * b.x);
            s[tid] = (float2)(a.x + t.x, a.y + t.y);
            s[tid + hl] = (float2)(a.x - t.x, a.y - t.y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // ---- 3) результат уже в естественном порядке ----
    data[blk * N + tid] = s[tid];
}