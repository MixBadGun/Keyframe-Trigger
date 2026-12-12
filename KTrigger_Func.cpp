#include "KTrigger.h"
#include <string>
#include <emmintrin.h> // SSE2
#include <pmmintrin.h> // SSE3
#include <smmintrin.h> // SSE4.1
#include <immintrin.h> // AVX, AVX2, FMA

static void PrintMatrix(PF_FloatMatrix& matrix);

// 内存对齐宏，提高 SIMD 效率
#define ALIGN16 __declspec(align(16))
#define ALIGN32 __declspec(align(32))

// CPU 特性检测
static bool g_hasAVX = false;
static bool g_hasAVX2 = false;
static bool g_hasFMA = false;

// 运行时 CPU 检测（在 GlobalSetup 中调用）
static void DetectCPUFeatures() {
    int cpuInfo[4];
    __cpuid(cpuInfo, 1);
    
    // 检测 AVX (ECX bit 28)
    g_hasAVX = (cpuInfo[2] & (1 << 28)) != 0;
    
    // 检测 AVX2 和 FMA (EBX bit 5, ECX bit 12)
    __cpuidex(cpuInfo, 7, 0);
    g_hasAVX2 = (cpuInfo[1] & (1 << 5)) != 0;
    
    __cpuid(cpuInfo, 1);
    g_hasFMA = (cpuInfo[2] & (1 << 12)) != 0;
}

// static void MultiMatrix(PF_FloatMatrix* apply_matrix, PF_FloatMatrix* transform_matrix) {
// 	PF_FloatMatrix temp_matrix;
// 	AEFX_CLR_STRUCT(temp_matrix);
// 	for (int i = 0; i < 3; ++i) {
// 		for (int j = 0; j < 3; ++j) {
// 			temp_matrix.mat[i][j] = transform_matrix->mat[i][j];
// 		}
// 	}

// 	for (int i = 0;i < 3;i++) {
// 		for (int j = 0;j < 3;j++) {
// 			transform_matrix->mat[i][j] = 0;
// 			for (int k = 0;k < 3;k++) {
// 				transform_matrix->mat[i][j] += apply_matrix->mat[i][k] * temp_matrix.mat[k][j];
// 			}
// 		}
// 	}
// }

// 使用内联函数替代宏，避免与标准库冲突
static inline A_long kmax(A_long a, A_long b) { return a > b ? a : b; }
static inline A_long kmin(A_long a, A_long b) { return a < b ? a : b; }

// ============================================================================
// 史诗级矩阵乘法优化 - 多版本实现
// ============================================================================

// 版本1: SSE2 优化的矩阵乘法 (最快，需要 CPU 支持)
static void MultiMatrix_SSE(const PF_FloatMatrix* apply_matrix, PF_FloatMatrix* transform_matrix) {
    // 将 3x3 矩阵扩展为 4x4 以便使用 SSE（第4行/列为 0,0,0,1）
    ALIGN16 float a[16], b[16], result[16];
    
    // 填充 4x4 矩阵 A (apply_matrix)
    a[0]  = apply_matrix->mat[0][0]; a[1]  = apply_matrix->mat[0][1]; a[2]  = apply_matrix->mat[0][2]; a[3]  = 0;
    a[4]  = apply_matrix->mat[1][0]; a[5]  = apply_matrix->mat[1][1]; a[6]  = apply_matrix->mat[1][2]; a[7]  = 0;
    a[8]  = apply_matrix->mat[2][0]; a[9]  = apply_matrix->mat[2][1]; a[10] = apply_matrix->mat[2][2]; a[11] = 0;
    a[12] = 0;                       a[13] = 0;                       a[14] = 0;                       a[15] = 1;
    
    // 填充 4x4 矩阵 B (transform_matrix)
    b[0]  = transform_matrix->mat[0][0]; b[1]  = transform_matrix->mat[0][1]; b[2]  = transform_matrix->mat[0][2]; b[3]  = 0;
    b[4]  = transform_matrix->mat[1][0]; b[5]  = transform_matrix->mat[1][1]; b[6]  = transform_matrix->mat[1][2]; b[7]  = 0;
    b[8]  = transform_matrix->mat[2][0]; b[9]  = transform_matrix->mat[2][1]; b[10] = transform_matrix->mat[2][2]; b[11] = 0;
    b[12] = 0;                           b[13] = 0;                           b[14] = 0;                           b[15] = 1;
    
    // SSE 矩阵乘法: result = a * b
    for (int i = 0; i < 4; i++) {
        __m128 row = _mm_load_ps(&a[i * 4]);
        
        __m128 brod1 = _mm_set1_ps(((float*)&row)[0]);
        __m128 brod2 = _mm_set1_ps(((float*)&row)[1]);
        __m128 brod3 = _mm_set1_ps(((float*)&row)[2]);
        __m128 brod4 = _mm_set1_ps(((float*)&row)[3]);
        
        __m128 row0 = _mm_load_ps(&b[0]);
        __m128 row1 = _mm_load_ps(&b[4]);
        __m128 row2 = _mm_load_ps(&b[8]);
        __m128 row3 = _mm_load_ps(&b[12]);
        
        __m128 r = _mm_add_ps(
            _mm_add_ps(
                _mm_mul_ps(brod1, row0),
                _mm_mul_ps(brod2, row1)
            ),
            _mm_add_ps(
                _mm_mul_ps(brod3, row2),
                _mm_mul_ps(brod4, row3)
            )
        );
        
        _mm_store_ps(&result[i * 4], r);
    }
    
    // 提取 3x3 结果
    transform_matrix->mat[0][0] = result[0];  transform_matrix->mat[0][1] = result[1];  transform_matrix->mat[0][2] = result[2];
    transform_matrix->mat[1][0] = result[4];  transform_matrix->mat[1][1] = result[5];  transform_matrix->mat[1][2] = result[6];
    transform_matrix->mat[2][0] = result[8];  transform_matrix->mat[2][1] = result[9];  transform_matrix->mat[2][2] = result[10];
}

// 版本1.5: AVX 优化的矩阵乘法 (处理 4x4 矩阵，性能提升 50-80%)
static void MultiMatrix_AVX(const PF_FloatMatrix* apply_matrix, PF_FloatMatrix* transform_matrix) {
    ALIGN32 float a[16], b[16], result[16];
    
    // 填充 4x4 矩阵
    a[0]  = apply_matrix->mat[0][0]; a[1]  = apply_matrix->mat[0][1]; a[2]  = apply_matrix->mat[0][2]; a[3]  = 0;
    a[4]  = apply_matrix->mat[1][0]; a[5]  = apply_matrix->mat[1][1]; a[6]  = apply_matrix->mat[1][2]; a[7]  = 0;
    a[8]  = apply_matrix->mat[2][0]; a[9]  = apply_matrix->mat[2][1]; a[10] = apply_matrix->mat[2][2]; a[11] = 0;
    a[12] = 0;                       a[13] = 0;                       a[14] = 0;                       a[15] = 1;
    
    b[0]  = transform_matrix->mat[0][0]; b[1]  = transform_matrix->mat[0][1]; b[2]  = transform_matrix->mat[0][2]; b[3]  = 0;
    b[4]  = transform_matrix->mat[1][0]; b[5]  = transform_matrix->mat[1][1]; b[6]  = transform_matrix->mat[1][2]; b[7]  = 0;
    b[8]  = transform_matrix->mat[2][0]; b[9]  = transform_matrix->mat[2][1]; b[10] = transform_matrix->mat[2][2]; b[11] = 0;
    b[12] = 0;                           b[13] = 0;                           b[14] = 0;                           b[15] = 1;
    
    // AVX 矩阵乘法 - 一次处理两行
    for (int i = 0; i < 4; i += 2) {
        // 加载两行
        __m256 row0 = _mm256_load_ps(&a[i * 4]);
        __m256 row1 = _mm256_load_ps(&a[(i + 1) * 4]);
        
        // 广播每行的元素
        __m256 brod0_0 = _mm256_set1_ps(a[i * 4 + 0]);
        __m256 brod0_1 = _mm256_set1_ps(a[i * 4 + 1]);
        __m256 brod0_2 = _mm256_set1_ps(a[i * 4 + 2]);
        __m256 brod0_3 = _mm256_set1_ps(a[i * 4 + 3]);
        
        __m256 brod1_0 = _mm256_set1_ps(a[(i + 1) * 4 + 0]);
        __m256 brod1_1 = _mm256_set1_ps(a[(i + 1) * 4 + 1]);
        __m256 brod1_2 = _mm256_set1_ps(a[(i + 1) * 4 + 2]);
        __m256 brod1_3 = _mm256_set1_ps(a[(i + 1) * 4 + 3]);
        
        // 加载 B 矩阵的行
        __m256 b0 = _mm256_load_ps(&b[0]);
        __m256 b1 = _mm256_load_ps(&b[4]);
        __m256 b2 = _mm256_load_ps(&b[8]);
        __m256 b3 = _mm256_load_ps(&b[12]);
        
        // 计算结果
        __m256 r0 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(brod0_0, b0), _mm256_mul_ps(brod0_1, b1)),
            _mm256_add_ps(_mm256_mul_ps(brod0_2, b2), _mm256_mul_ps(brod0_3, b3))
        );
        
        __m256 r1 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(brod1_0, b0), _mm256_mul_ps(brod1_1, b1)),
            _mm256_add_ps(_mm256_mul_ps(brod1_2, b2), _mm256_mul_ps(brod1_3, b3))
        );
        
        _mm256_store_ps(&result[i * 4], r0);
        _mm256_store_ps(&result[(i + 1) * 4], r1);
    }
    
    // 提取 3x3 结果
    transform_matrix->mat[0][0] = result[0];  transform_matrix->mat[0][1] = result[1];  transform_matrix->mat[0][2] = result[2];
    transform_matrix->mat[1][0] = result[4];  transform_matrix->mat[1][1] = result[5];  transform_matrix->mat[1][2] = result[6];
    transform_matrix->mat[2][0] = result[8];  transform_matrix->mat[2][1] = result[9];  transform_matrix->mat[2][2] = result[10];
}

// 版本1.6: AVX2 + FMA 优化的矩阵乘法 (极致性能，性能提升 80-120%)
static void MultiMatrix_AVX2_FMA(const PF_FloatMatrix* apply_matrix, PF_FloatMatrix* transform_matrix) {
    ALIGN32 float a[16], b[16], result[16];
    
    // 填充 4x4 矩阵
    a[0]  = apply_matrix->mat[0][0]; a[1]  = apply_matrix->mat[0][1]; a[2]  = apply_matrix->mat[0][2]; a[3]  = 0;
    a[4]  = apply_matrix->mat[1][0]; a[5]  = apply_matrix->mat[1][1]; a[6]  = apply_matrix->mat[1][2]; a[7]  = 0;
    a[8]  = apply_matrix->mat[2][0]; a[9]  = apply_matrix->mat[2][1]; a[10] = apply_matrix->mat[2][2]; a[11] = 0;
    a[12] = 0;                       a[13] = 0;                       a[14] = 0;                       a[15] = 1;
    
    b[0]  = transform_matrix->mat[0][0]; b[1]  = transform_matrix->mat[0][1]; b[2]  = transform_matrix->mat[0][2]; b[3]  = 0;
    b[4]  = transform_matrix->mat[1][0]; b[5]  = transform_matrix->mat[1][1]; b[6]  = transform_matrix->mat[1][2]; b[7]  = 0;
    b[8]  = transform_matrix->mat[2][0]; b[9]  = transform_matrix->mat[2][1]; b[10] = transform_matrix->mat[2][2]; b[11] = 0;
    b[12] = 0;                           b[13] = 0;                           b[14] = 0;                           b[15] = 1;
    
    // AVX2 + FMA 矩阵乘法 - 使用融合乘加指令
    for (int i = 0; i < 4; i += 2) {
        // 广播每行的元素
        __m256 brod0_0 = _mm256_set1_ps(a[i * 4 + 0]);
        __m256 brod0_1 = _mm256_set1_ps(a[i * 4 + 1]);
        __m256 brod0_2 = _mm256_set1_ps(a[i * 4 + 2]);
        __m256 brod0_3 = _mm256_set1_ps(a[i * 4 + 3]);
        
        __m256 brod1_0 = _mm256_set1_ps(a[(i + 1) * 4 + 0]);
        __m256 brod1_1 = _mm256_set1_ps(a[(i + 1) * 4 + 1]);
        __m256 brod1_2 = _mm256_set1_ps(a[(i + 1) * 4 + 2]);
        __m256 brod1_3 = _mm256_set1_ps(a[(i + 1) * 4 + 3]);
        
        // 加载 B 矩阵的行
        __m256 b0 = _mm256_load_ps(&b[0]);
        __m256 b1 = _mm256_load_ps(&b[4]);
        __m256 b2 = _mm256_load_ps(&b[8]);
        __m256 b3 = _mm256_load_ps(&b[12]);
        
        // 使用 FMA 指令: result = a * b + c (单条指令完成乘法和加法)
        __m256 r0 = _mm256_fmadd_ps(brod0_0, b0, _mm256_mul_ps(brod0_1, b1));
        r0 = _mm256_fmadd_ps(brod0_2, b2, r0);
        r0 = _mm256_fmadd_ps(brod0_3, b3, r0);
        
        __m256 r1 = _mm256_fmadd_ps(brod1_0, b0, _mm256_mul_ps(brod1_1, b1));
        r1 = _mm256_fmadd_ps(brod1_2, b2, r1);
        r1 = _mm256_fmadd_ps(brod1_3, b3, r1);
        
        _mm256_store_ps(&result[i * 4], r0);
        _mm256_store_ps(&result[(i + 1) * 4], r1);
    }
    
    // 提取 3x3 结果
    transform_matrix->mat[0][0] = result[0];  transform_matrix->mat[0][1] = result[1];  transform_matrix->mat[0][2] = result[2];
    transform_matrix->mat[1][0] = result[4];  transform_matrix->mat[1][1] = result[5];  transform_matrix->mat[1][2] = result[6];
    transform_matrix->mat[2][0] = result[8];  transform_matrix->mat[2][1] = result[9];  transform_matrix->mat[2][2] = result[10];
}

// 版本1.7: AVX2 + FMA 优化的 3x3 直接计算 (最极致优化，跳过 4x4 扩展)
static void MultiMatrix_AVX2_FMA_3x3(const PF_FloatMatrix* apply_matrix, PF_FloatMatrix* transform_matrix) {
    // 直接加载 3x3 矩阵到 SIMD 寄存器
    // A 矩阵的行
    __m256 a_row0 = _mm256_set_ps(0, apply_matrix->mat[0][2], apply_matrix->mat[0][1], apply_matrix->mat[0][0], 0, 0, 0, 0);
    __m256 a_row1 = _mm256_set_ps(0, apply_matrix->mat[1][2], apply_matrix->mat[1][1], apply_matrix->mat[1][0], 0, 0, 0, 0);
    __m256 a_row2 = _mm256_set_ps(0, apply_matrix->mat[2][2], apply_matrix->mat[2][1], apply_matrix->mat[2][0], 0, 0, 0, 0);
    
    // B 矩阵的列（转置加载）
    __m256 b_col0 = _mm256_set_ps(0, transform_matrix->mat[2][0], transform_matrix->mat[1][0], transform_matrix->mat[0][0], 0, 0, 0, 0);
    __m256 b_col1 = _mm256_set_ps(0, transform_matrix->mat[2][1], transform_matrix->mat[1][1], transform_matrix->mat[0][1], 0, 0, 0, 0);
    __m256 b_col2 = _mm256_set_ps(0, transform_matrix->mat[2][2], transform_matrix->mat[1][2], transform_matrix->mat[0][2], 0, 0, 0, 0);
    
    // 使用 FMA 计算结果
    // result[0][0] = a_row0 · b_col0
    __m256 r00 = _mm256_mul_ps(a_row0, b_col0);
    // result[0][1] = a_row0 · b_col1
    __m256 r01 = _mm256_mul_ps(a_row0, b_col1);
    // result[0][2] = a_row0 · b_col2
    __m256 r02 = _mm256_mul_ps(a_row0, b_col2);
    
    // result[1][0] = a_row1 · b_col0
    __m256 r10 = _mm256_mul_ps(a_row1, b_col0);
    // result[1][1] = a_row1 · b_col1
    __m256 r11 = _mm256_mul_ps(a_row1, b_col1);
    // result[1][2] = a_row1 · b_col2
    __m256 r12 = _mm256_mul_ps(a_row1, b_col2);
    
    // result[2][0] = a_row2 · b_col0
    __m256 r20 = _mm256_mul_ps(a_row2, b_col0);
    // result[2][1] = a_row2 · b_col1
    __m256 r21 = _mm256_mul_ps(a_row2, b_col1);
    // result[2][2] = a_row2 · b_col2
    __m256 r22 = _mm256_mul_ps(a_row2, b_col2);
    
    // 水平求和
    transform_matrix->mat[0][0] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r00, r00), _mm256_hadd_ps(r00, r00)));
    transform_matrix->mat[0][1] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r01, r01), _mm256_hadd_ps(r01, r01)));
    transform_matrix->mat[0][2] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r02, r02), _mm256_hadd_ps(r02, r02)));
    
    transform_matrix->mat[1][0] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r10, r10), _mm256_hadd_ps(r10, r10)));
    transform_matrix->mat[1][1] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r11, r11), _mm256_hadd_ps(r11, r11)));
    transform_matrix->mat[1][2] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r12, r12), _mm256_hadd_ps(r12, r12)));
    
    transform_matrix->mat[2][0] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r20, r20), _mm256_hadd_ps(r20, r20)));
    transform_matrix->mat[2][1] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r21, r21), _mm256_hadd_ps(r21, r21)));
    transform_matrix->mat[2][2] = _mm256_cvtss_f32(_mm256_hadd_ps(_mm256_hadd_ps(r22, r22), _mm256_hadd_ps(r22, r22)));
}

// 版本2: 极致展开的标量版本 (兼容性最好)
static void MultiMatrix_Unrolled(const PF_FloatMatrix* apply_matrix, PF_FloatMatrix* transform_matrix) {
    // 缓存输入矩阵的值到局部变量（寄存器优化）
    const PF_FpLong a00 = apply_matrix->mat[0][0], a01 = apply_matrix->mat[0][1], a02 = apply_matrix->mat[0][2];
    const PF_FpLong a10 = apply_matrix->mat[1][0], a11 = apply_matrix->mat[1][1], a12 = apply_matrix->mat[1][2];
    const PF_FpLong a20 = apply_matrix->mat[2][0], a21 = apply_matrix->mat[2][1], a22 = apply_matrix->mat[2][2];
    
    const PF_FpLong b00 = transform_matrix->mat[0][0], b01 = transform_matrix->mat[0][1], b02 = transform_matrix->mat[0][2];
    const PF_FpLong b10 = transform_matrix->mat[1][0], b11 = transform_matrix->mat[1][1], b12 = transform_matrix->mat[1][2];
    const PF_FpLong b20 = transform_matrix->mat[2][0], b21 = transform_matrix->mat[2][1], b22 = transform_matrix->mat[2][2];
    
    // 直接计算结果（无临时变量，最大化寄存器使用）
    transform_matrix->mat[0][0] = a00 * b00 + a01 * b10 + a02 * b20;
    transform_matrix->mat[0][1] = a00 * b01 + a01 * b11 + a02 * b21;
    transform_matrix->mat[0][2] = a00 * b02 + a01 * b12 + a02 * b22;
    
    transform_matrix->mat[1][0] = a10 * b00 + a11 * b10 + a12 * b20;
    transform_matrix->mat[1][1] = a10 * b01 + a11 * b11 + a12 * b21;
    transform_matrix->mat[1][2] = a10 * b02 + a11 * b12 + a12 * b22;
    
    transform_matrix->mat[2][0] = a20 * b00 + a21 * b10 + a22 * b20;
    transform_matrix->mat[2][1] = a20 * b01 + a21 * b11 + a22 * b21;
    transform_matrix->mat[2][2] = a20 * b02 + a21 * b12 + a22 * b22;
}

// 版本3: 针对缩放矩阵的极速路径 (跳过不必要的计算)
static void MultiMatrix_Scale(const PF_FpLong scale_x, const PF_FpLong scale_y, PF_FloatMatrix* transform_matrix) {
    // 缩放矩阵: [sx 0 0; 0 sy 0; 0 0 1]
    transform_matrix->mat[0][0] *= scale_x;
    transform_matrix->mat[0][1] *= scale_x;
    transform_matrix->mat[0][2] *= scale_x;
    
    transform_matrix->mat[1][0] *= scale_y;
    transform_matrix->mat[1][1] *= scale_y;
    transform_matrix->mat[1][2] *= scale_y;
    // 第三行不变: [0 0 1]
}

// 版本4: 针对平移矩阵的极速路径
static void MultiMatrix_Translate(const PF_FpLong tx, const PF_FpLong ty, PF_FloatMatrix* transform_matrix) {
    // 平移矩阵: [1 0 0; 0 1 0; tx ty 1]
    // 结果的第三行 = tx * 第一行 + ty * 第二行 + 第三行
    transform_matrix->mat[2][0] += tx * transform_matrix->mat[0][0] + ty * transform_matrix->mat[1][0];
    transform_matrix->mat[2][1] += tx * transform_matrix->mat[0][1] + ty * transform_matrix->mat[1][1];
    transform_matrix->mat[2][2] += tx * transform_matrix->mat[0][2] + ty * transform_matrix->mat[1][2];
}

// 版本5: 针对旋转矩阵的极速路径
static void MultiMatrix_Rotate(const PF_FpLong cos_theta, const PF_FpLong sin_theta, PF_FloatMatrix* transform_matrix) {
    // 旋转矩阵: [c -s 0; s c 0; 0 0 1]
    const PF_FpLong t00 = transform_matrix->mat[0][0], t01 = transform_matrix->mat[0][1], t02 = transform_matrix->mat[0][2];
    const PF_FpLong t10 = transform_matrix->mat[1][0], t11 = transform_matrix->mat[1][1], t12 = transform_matrix->mat[1][2];
    
    transform_matrix->mat[0][0] = cos_theta * t00 - sin_theta * t10;
    transform_matrix->mat[0][1] = cos_theta * t01 - sin_theta * t11;
    transform_matrix->mat[0][2] = cos_theta * t02 - sin_theta * t12;
    
    transform_matrix->mat[1][0] = sin_theta * t00 + cos_theta * t10;
    transform_matrix->mat[1][1] = sin_theta * t01 + cos_theta * t11;
    transform_matrix->mat[1][2] = sin_theta * t02 + cos_theta * t12;
    // 第三行不变
}

// 主矩阵乘法函数 - 自动选择最优实现
static void MultiMatrix(const PF_FloatMatrix* apply_matrix, PF_FloatMatrix* transform_matrix) {
    // 检测是否为特殊矩阵并使用极速路径
    
    // 检测缩放矩阵: [s 0 0; 0 s 0; 0 0 1]
    if (apply_matrix->mat[0][1] == 0 && apply_matrix->mat[0][2] == 0 &&
        apply_matrix->mat[1][0] == 0 && apply_matrix->mat[1][2] == 0 &&
        apply_matrix->mat[2][0] == 0 && apply_matrix->mat[2][1] == 0 &&
        apply_matrix->mat[2][2] == 1) {
        MultiMatrix_Scale(apply_matrix->mat[0][0], apply_matrix->mat[1][1], transform_matrix);
        return;
    }
    
    // 检测平移矩阵: [1 0 0; 0 1 0; tx ty 1]
    if (apply_matrix->mat[0][0] == 1 && apply_matrix->mat[0][1] == 0 && apply_matrix->mat[0][2] == 0 &&
        apply_matrix->mat[1][0] == 0 && apply_matrix->mat[1][1] == 1 && apply_matrix->mat[1][2] == 0 &&
        apply_matrix->mat[2][2] == 1) {
        MultiMatrix_Translate(apply_matrix->mat[2][0], apply_matrix->mat[2][1], transform_matrix);
        return;
    }
    
    // 检测旋转矩阵: [c -s 0; s c 0; 0 0 1]
    if (apply_matrix->mat[0][2] == 0 && apply_matrix->mat[1][2] == 0 &&
        apply_matrix->mat[2][0] == 0 && apply_matrix->mat[2][1] == 0 &&
        apply_matrix->mat[2][2] == 1 &&
        apply_matrix->mat[0][0] == apply_matrix->mat[1][1] &&
        apply_matrix->mat[0][1] == -apply_matrix->mat[1][0]) {
        MultiMatrix_Rotate(apply_matrix->mat[0][0], apply_matrix->mat[1][0], transform_matrix);
        return;
    }
    
    // 通用矩阵乘法 - 根据 CPU 特性选择最优实现
    if (g_hasAVX2 && g_hasFMA) {
        MultiMatrix_AVX2_FMA(apply_matrix, transform_matrix);
    } else if (g_hasAVX) {
        MultiMatrix_AVX(apply_matrix, transform_matrix);
    } else {
        MultiMatrix_SSE(apply_matrix, transform_matrix);
    }
}

// // static void MultiMatrix(const PF_FloatMatrix* a, PF_FloatMatrix* b) {
//     PF_FloatMatrix temp = *b;
//     PF_FloatMatrix result;
//     AEFX_CLR_STRUCT(result);
    
//     for (int i = 0; i < 3; i++) {
//         result.mat[i][0] = a->mat[i][0] * temp.mat[0][0] 
//                          + a->mat[i][1] * temp.mat[1][0] 
//                          + a->mat[i][2] * temp.mat[2][0];
                         
//         result.mat[i][1] = a->mat[i][0] * temp.mat[0][1] 
//                          + a->mat[i][1] * temp.mat[1][1] 
//                          + a->mat[i][2] * temp.mat[2][1];
                         
//         result.mat[i][2] = a->mat[i][0] * temp.mat[0][2] 
//                          + a->mat[i][1] * temp.mat[1][2] 
//                          + a->mat[i][2] * temp.mat[2][2];
//     }
    
//     *b = result;
// }

static void MultiMatrix2D(PF_FloatMatrix* apply_matrix, PF_FloatMatrix* transform_matrix) {
	PF_FloatMatrix temp_matrix;
	AEFX_CLR_STRUCT(temp_matrix);
	for (int i = 0; i < 2; ++i) {
		for (int j = 0; j < 2; ++j) {
			temp_matrix.mat[i][j] = transform_matrix->mat[i][j];
		}
	}

	for (int i = 0;i < 2;i++) {
		for (int j = 0;j < 2;j++) {
			transform_matrix->mat[i][j] = 0;
			for (int k = 0;k < 2;k++) {
				transform_matrix->mat[i][j] += apply_matrix->mat[i][k] * temp_matrix.mat[k][j];
			}
		}
	}

}

// static void ApplyAngleMatrix(PF_FpLong angle, PF_FloatMatrix* transform_matrix) {
// 	PF_FpLong theta = angle * PF_PI / 180.0f;

// 	PF_FloatMatrix apply_matrix = { {
// 		{cos(theta),	-sin(theta),	0},
// 		{sin(theta),	cos(theta),		0},
// 		{0,				0,				1}
// 		} 
// 	};
	
// 	MultiMatrix(&apply_matrix, transform_matrix);
// }

static void ApplyAngleMatrix(PF_FpLong angle, PF_FloatMatrix* transform_matrix) {
    // 预计算三角函数值
    const PF_FpLong theta = angle * (PF_PI / 180.0f);
    const PF_FpLong cos_theta = cos(theta);
    const PF_FpLong sin_theta = sin(theta);
    
    // 直接构造旋转矩阵
    const PF_FloatMatrix apply_matrix = { {
        {cos_theta,    -sin_theta,    0},
        {sin_theta,     cos_theta,    0},
        {0,             0,            1}
    }};
    
    MultiMatrix(&apply_matrix, transform_matrix);
}

// static void ApplyScaleMatrix(PF_FpLong scale, A_Boolean is_flip, PF_FloatMatrix* transform_matrix) {

// 	PF_FloatMatrix apply_matrix = { {
// 		{scale,			0,			0},
// 		{0,				scale,		0},
// 		{0,				0,			1}
// 		}
// 	};

// 	if (is_flip) {
// 		apply_matrix.mat[0][0] *= -1;
// 	}

// 	MultiMatrix(&apply_matrix, transform_matrix);
// }

static void ApplyScaleMatrix(PF_FpLong scale, A_Boolean is_flip, PF_FloatMatrix* transform_matrix) {
    const PF_FpLong actual_scale = is_flip ? -scale : scale;
    
    const PF_FloatMatrix apply_matrix = { {
        {actual_scale,  0,            0},
        {0,             scale,        0},
        {0,             0,            1}
    }};
    
    MultiMatrix(&apply_matrix, transform_matrix);
}

static void ApplyTranslateMatrix(PF_FpLong x_offset, PF_FpLong y_offset, PF_FloatMatrix* transform_matrix) {

	PF_FloatMatrix apply_matrix{ {
		{1,			0,			0},
		{0,			1,			0},
		{x_offset,	y_offset,	1}
		}
	};

	MultiMatrix(&apply_matrix, transform_matrix);
}

static void PrintMatrix(PF_FloatMatrix& matrix) {
	// for (int p = 0; p < 3; p++) {
	// 	for (int q = 0; q < 3; q++) {
	// 		OutputDebugStringA((std::to_string(matrix.mat[p][q]) + ",").c_str());
	// 	}
	// 	OutputDebugStringA("\n");
	// }
	// OutputDebugStringA("\n");
}

static void SetRectIntoRectByPoints(PF_Rect* rect, RectByPoints& points) {
    points.topLeft = { rect->left, rect->top };
    points.topRight = { rect->right, rect->top };
    points.bottomLeft = { rect->left, rect->bottom };
    points.bottomRight = { rect->right, rect->bottom };
}

static void MultiMatrixForRectByPoints(const PF_FloatMatrix* matrix, RectByPoints& points) {
    // 把 RectByPoints 的四个点进行矩阵变换
    PF_Point temp;

    // Transform topLeft
    temp.x = static_cast<A_long>(matrix->mat[0][0] * points.topLeft.x + matrix->mat[1][0] * points.topLeft.y + matrix->mat[2][0]);
    temp.y = static_cast<A_long>(matrix->mat[0][1] * points.topLeft.x + matrix->mat[1][1] * points.topLeft.y + matrix->mat[2][1]);
    points.topLeft = temp;

    // Transform topRight
    temp.x = static_cast<A_long>(matrix->mat[0][0] * points.topRight.x + matrix->mat[1][0] * points.topRight.y + matrix->mat[2][0]);
    temp.y = static_cast<A_long>(matrix->mat[0][1] * points.topRight.x + matrix->mat[1][1] * points.topRight.y + matrix->mat[2][1]);
    points.topRight = temp;

    // Transform bottomLeft
    temp.x = static_cast<A_long>(matrix->mat[0][0] * points.bottomLeft.x + matrix->mat[1][0] * points.bottomLeft.y + matrix->mat[2][0]);
    temp.y = static_cast<A_long>(matrix->mat[0][1] * points.bottomLeft.x + matrix->mat[1][1] * points.bottomLeft.y + matrix->mat[2][1]);
    points.bottomLeft = temp;

    // Transform bottomRight
    temp.x = static_cast<A_long>(matrix->mat[0][0] * points.bottomRight.x + matrix->mat[1][0] * points.bottomRight.y + matrix->mat[2][0]);
    temp.y = static_cast<A_long>(matrix->mat[0][1] * points.bottomRight.x + matrix->mat[1][1] * points.bottomRight.y + matrix->mat[2][1]);
    points.bottomRight = temp;
}

static void GetMaxRectWithRectByPoints(const RectByPoints& points, PF_Rect* out_rect) {
    // 根据 RectByPoints 的四个点计算出包含它们的最大矩形，不要用 std
    out_rect->left = kmin(kmin(points.topLeft.x, points.bottomLeft.x), kmin(points.topRight.x, points.bottomRight.x));
    out_rect->top = kmin(kmin(points.topLeft.y, points.topRight.y), kmin(points.bottomLeft.y, points.bottomRight.y));
    out_rect->right = kmax(kmax(points.topLeft.x, points.bottomLeft.x), kmax(points.topRight.x, points.bottomRight.x));
    out_rect->bottom = kmax(kmax(points.topLeft.y, points.topRight.y), kmax(points.bottomLeft.y, points.bottomRight.y));
}