# SoftmaxV2 算子分析

## 1. 总览

`softmax_v2` 计算的是稳定形式的 softmax：

```text
y_i = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
```

这里的 `max` 和 `sum` 都是在 softmax 指定的 `axis` 上做的。host 侧 tiling 会先把输入 shape 按归约轴合并成三段：

```text
原始 shape = [d0, d1, ..., dk, ..., dn]
axis = k

a1 = d0 * d1 * ... * d(k-1)
r  = dk
a0 = d(k+1) * ... * dn

合并后形态 = [a1, r, a0]
```

其中 `r` 是 softmax 的归约长度。`a0 == 1` 时，归约轴在最后一维，可以看成 `[A, R]`，这类模板叫 `AR`；`a0 != 1` 时，归约轴后面还有数据，可以看成 `[A1, R, A0]`，这类模板叫 `ARA`。

`softmax_v2` 当前有 5 种 tiling：

| tiling | key | 形态 | 大致用途 |
| --- | ---: | --- | --- |
| `AR_SMALL_R` | `500` | `[A, R]` | `R <= 16` 的小尾轴特化，会转置数据提高向量利用率 |
| `AR_FULL_LOAD` | `1000` | `[A, R]` | 每次把完整 R 轴放进 UB，保存 `exp(x - max)` 后做归一化 |
| `AR_RECOMPUTE` | `2000` | `[A, R]` | R 较大或 full load 不合适时，用多次读/重算换 UB 空间 |
| `ARA_FULL_LOAD` | `10000` | `[A1, R, A0]` | 归约轴不是最后一维，按 A0 分块且 R 可较完整地在 UB 内处理 |
| `ARA_RECOMPUTE` | `20000` | `[A1, R, A0]` | ARA 场景下用多轮扫 R 和重算换 UB 空间 |

device 侧入口在 `activation/softmax_v2/op_kernel/softmax_v2_apt.cpp`。它不负责选择 tiling，只读取 host 侧已经写好的 tiling key：

```cpp
if (TILING_KEY_IS(TILINGKEY_AR_SMALL_R)) {
    SOFTMAX_V2_AR_SMALL_R_IMPL(DTYPE_X, DTYPE_Y);
} else if (TILING_KEY_IS(TILINGKEY_AR)) {
    SOFTMAX_V2_AR_IMPL(DTYPE_X, DTYPE_Y);
} else if (TILING_KEY_IS(TILINGKEY_AR_RECOMPUTE)) {
    SOFTMAX_V2_AR_RECOMPUTE_IMPL(DTYPE_X, DTYPE_Y);
} else if (TILING_KEY_IS(TILINGKEY_ARA)) {
    SOFTMAX_V2_ARA_IMPL(DTYPE_X, DTYPE_Y);
} else if (TILING_KEY_IS(TILINGKEY_ARA_RECOMPUTE)) {
    SOFTMAX_V2_ARA_RECOMPUTE_IMPL(DTYPE_X, DTYPE_Y);
}
```

## 2. Tiling 是在哪里定义和运行的

### 2.1 tiling 数据结构和 key

tiling 数据结构、优先级和 key 定义在：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_tiling.h
```

关键常量：

```cpp
TEMPLATE_AR_SMALL_R_PRIORITY     = 50;
TEMPLATE_AR_FULL_LOAD_PRIORITY   = 100;
TEMPLATE_AR_RECOMPUTE_PRIORITY   = 200;
TEMPLATE_ARA_FULL_LOAD_PRIORITY  = 300;
TEMPLATE_ARA_RECOMPUTE_PRIORITY  = 400;

TILINGKEY_AR_SMALL_R      = 500;
TILINGKEY_AR              = 1000;
TILINGKEY_AR_RECOMPUTE    = 2000;
TILINGKEY_ARA             = 10000;
TILINGKEY_ARA_RECOMPUTE   = 20000;
```

priority 越小越先尝试，所以顺序是：

```text
AR_SMALL_R -> AR_FULL_LOAD -> AR_RECOMPUTE -> ARA_FULL_LOAD -> ARA_RECOMPUTE
```

### 2.2 tiling 入口

tiling 入口在：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_base_tiling.cpp
```

核心函数：

```cpp
ge::graphStatus TilingForSoftmaxV2(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}
```

`DoTilingImpl(context)` 会根据 op type 找到已经注册的 tiling 模板，然后按 priority 调用各模板的 `IsCapable()`。第一个满足条件并且 `DoOpTiling()` 成功的模板，会通过 `GetTilingKey()` 写入 tiling key，再通过 `PostTiling()` 保存 tiling data、block dim、workspace 等信息。

`SoftmaxV2` 本身注册在同一个文件：

```cpp
IMPL_OP_OPTILING(SoftmaxV2)
    .Tiling(TilingForSoftmaxV2)
    .TilingParse<SoftmaxV2CompileInfo>(TilingPrepareForSoftmaxV2);
```

`log_softmax_v2` 也复用了这个 tiling 入口，只是 op type 是 `LogSoftmaxV2`。

### 2.3 shape 信息在哪里生成

`a1_ / r_ / a0_` 定义在 `SoftmaxV2TilingBase`：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_tiling.h
```

赋值在：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_base_tiling.cpp
SoftmaxV2TilingBase::GetShapeAttrsInfo()
```

核心逻辑：

```cpp
a1_ = 1;
r_ = xShape_[reduceAxes_];
a0_ = 1;

for (int i = 0; i < xShapeSize_; i++) {
    if (i < reduceAxes_) {
        a1_ *= xShape_[i];
    } else if (i > reduceAxes_) {
        a0_ *= xShape_[i];
    }
}
```

也就是说，所有 tiling 模板判断条件里的 `a1_ / r_ / a0_` 都来自这里。

### 2.4 UB 和 core 信息在哪里获取

UB 大小、core 数、vector register 长度等平台信息在 host tiling 阶段获取：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_base_tiling.cpp
SoftmaxV2TilingBase::GetPlatformInfo()
TilingPrepareForSoftmaxV2AscendC()
```

核心逻辑是通过 `PlatformAscendC` 获取：

```cpp
aicoreParams_.numBlocks = ascendcPlatform.GetCoreNumAiv();
ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeTemp);
aicoreParams_.ubSize = static_cast<int64_t>(ubSizeTemp);
```

因此 `ubFactor`、`factorMax` 等都是真实依据当前平台 UB 大小算出来的。

## 3. 每种 tiling 的 host 条件

### 3.1 AR_SMALL_R

host 文件：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_ar_small_r_tiling.cpp
```

注册：

```cpp
REGISTER_OPS_TILING_TEMPLATE(SoftmaxV2, SoftmaxV2TilingArSmallR, TEMPLATE_AR_SMALL_R_PRIORITY);
```

判断条件：

```cpp
bool SoftmaxV2TilingArSmallR::IsCapable()
{
    OP_CHECK_IF((a0_ != 1) || (r_ > 16) ||
        (a1_ >= coreNum * 5 && a1_ <= coreNum * 160),
        ..., return false);
    return true;
}
```

等价地说，只有满足下面条件才走 small-r：

```text
a0_ == 1
r_ <= 16
a1_ < coreNum * 5 或 a1_ > coreNum * 160
```

这个模板是小 R 特化。它并不是所有 `R <= 16` 都走；如果 A 行数处在普通 AR 模板比较舒服的范围，会主动让给 `AR_FULL_LOAD`。

### 3.2 AR_FULL_LOAD

host 文件：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_ar_full_load_tiling.cpp
```

注册：

```cpp
REGISTER_OPS_TILING_TEMPLATE(SoftmaxV2, SoftmaxV2TilingAR, TEMPLATE_AR_FULL_LOAD_PRIORITY);
```

判断条件：

```text
a0_ == 1
r_ <= 16384
DoOpTiling 中 ubFactor > 0
```

`ubFactor` 表示 UB 一次能处理多少行完整 R：

```cpp
ubFactor =
    (ubSize - 1024 - 512) /
    (rAligned * 4
     + 2 * rAligned * xDtypeSize
     + 2 * rAligned * yDtypeSize);
```

分母的意思是一行 R 需要：

```text
fp32 tmp:      rAligned * 4
input 双缓冲:  2 * rAligned * xDtypeSize
output 双缓冲: 2 * rAligned * yDtypeSize
```

如果 `ubFactor <= 0`，说明 UB 连一行完整 R 的 full-load 处理都放不下，模板失败。

### 3.3 AR_RECOMPUTE

host 文件：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_ar_recompute_tiling.cpp
```

注册：

```cpp
REGISTER_OPS_TILING_TEMPLATE(SoftmaxV2, SoftmaxV2TilingARRecompute, TEMPLATE_AR_RECOMPUTE_PRIORITY);
```

判断条件：

```text
a0_ == 1
```

它是 AR 形态下的兜底版本。`DoOpTiling()` 仍然会检查 UB 是否足够放基本 buffer，并计算：

```text
ubFactor        每次沿 R 处理多少元素
ubFactorTail    R 方向尾块
aBlockFactor    每个 core 处理多少行 A
aLoopCountCeil  R 方向需要多少个 UB 块
basicBlockLoop / mainFoldCount  跨 UB 块二分累加参数
```

### 3.4 ARA_FULL_LOAD

host 文件：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_ara_full_load_tiling.cpp
```

注册：

```cpp
REGISTER_OPS_TILING_TEMPLATE(SoftmaxV2, SoftmaxV2ARATiling, TEMPLATE_ARA_FULL_LOAD_PRIORITY);
```

判断条件：

```text
a0_ != 1
DoOpTiling 中 factorMax > 0
```

`a0_ != 1` 表示归约轴不是最后一维。该模板按 A0 方向切块，每个 tile 形态近似：

```text
[R, tileA0Len]
```

`factorMax` 根据 UB 大小和 `R * tileA0Len` 所需空间决定一次能处理多少个 A0 基础块。

### 3.5 ARA_RECOMPUTE

host 文件：

```text
activation/softmax_v2/op_host/arch35/softmax_v2_ara_recompute_tiling.cpp
```

注册：

```cpp
REGISTER_OPS_TILING_TEMPLATE(SoftmaxV2, SoftmaxV2ARARecomputeTiling, TEMPLATE_ARA_RECOMPUTE_PRIORITY);
```

判断条件：

```text
a0_ != 1
```

它是 ARA 形态下的兜底版本。host 侧会按固定的 `binAddRFactor = 128` 切 R，并计算跨 R 块累加所需的 cache 参数。

## 4. Device 侧总入口

device kernel 入口在：

```text
activation/softmax_v2/op_kernel/softmax_v2_apt.cpp
```

它根据 tiling key 选择具体实现：

```text
500    -> activation/softmax_v2/op_kernel/arch35/softmax_v2_ar_small_r.h
1000   -> activation/softmax_v2/op_kernel/arch35/softmax_v2_ar_full_load.h
2000   -> activation/softmax_v2/op_kernel/arch35/softmax_v2_ar_recompute.h
10000  -> activation/softmax_v2/op_kernel/arch35/softmax_v2_ara_full_load.h
20000  -> activation/softmax_v2/op_kernel/arch35/softmax_v2_ara_recompute.h
```

`TILING_KEY_IS(...)` 只是读取 host 侧已经写入的 key，并不负责决定走哪种 tiling。

## 5. 每种 tiling 的计算方式

### 5.1 AR_FULL_LOAD：标准且最容易理解的实现

kernel 文件：

```text
activation/softmax_v2/op_kernel/arch35/softmax_v2_ar_full_load.h
```

处理形态：

```text
[A, R]
```

其中每次 UB 可以装下 `ubA` 行，每行完整 R。整体流程：

```text
Init()
  设置当前 core 的 GM 起始地址
  分配 input/output 双缓冲和 fp32 tmp buffer

Process()
  当前 core 的 A 行按 ubFactor 分块
  每块调用 ProcessUB()

ProcessUB()
  CopyInX()
  FirstNormCompute()
  SecondNormCompute()
  CopyOutY()
```

`FirstNormCompute()` 对每一行做：

```text
maxVal = max(x[0:R])
tmp[i] = exp(x[i] - maxVal)
```

这里 `tmp` 存在 UB 的 fp32 buffer 中。

`SecondNormCompute()` 对每一行做：

```text
sumVal = sum(tmp[0:R])
y[i] = tmp[i] / sumVal
```

当 R 较小时，直接 reduce sum 后除法；当 R 较大时，先把多个 vector 段折叠求和到 `reduceSumTempTensor`，再调用 `SecondNormComputePost()` 完成除法。

这个模板的关键设计是：完整 R 可以在 UB 中保存，所以读入一次 x 后，中间的 `exp(x - max)` 不需要落 GM。

### 5.2 AR_SMALL_R：小 R 的转置特化

kernel 文件：

```text
activation/softmax_v2/op_kernel/arch35/softmax_v2_ar_small_r.h
```

处理形态：

```text
[A, R]，且 R <= 16
```

它的核心特点是先转置：

```text
[tileA0Len, R] -> [R, tileA0Len]
```

小 R 时，如果直接沿 R 做 vector 运算，单行有效元素太少，vector lane 利用率低。转置后可以把很多 A 行并在一起处理，让 vector 更满。

主流程：

```text
CopyInAndTransPose()
  从 GM 读 [tileA0Len, R]
  转成 UB 中的 [R, tileA0Len]

CalcMaxSubExp()
  对每个 A 位置跨 R 求 max
  计算 exp(x - max)

CalcReduceSum()
  对 R 做 reduce sum

CalcOutput()
  y = exp(x - max) / sum

CalcTranspose()
  把结果转回 [tileA0Len, R]

CopyOutY()
  写回 GM
```

它还做了 preload：处理当前 tile 计算时，提前搬入下一个 tile，减少搬运等待。

### 5.3 AR_RECOMPUTE：AR 形态的省 UB 版本

kernel 文件：

```text
activation/softmax_v2/op_kernel/arch35/softmax_v2_ar_recompute.h
```

处理形态：

```text
[A, R]
```

它用于 R 较大或 full-load buffer 不合适的场景。核心思路是：

```text
不保存整行 exp(x - max)
只保存 max、sum 和少量 cache
最终输出时重新读 x、重算 exp(x - max)
```

每行大致三轮：

```text
第一轮扫 R:
  分 UB 块读 x
  CalculateMaxVF() 更新整行 max

第二轮扫 R:
  再读 x
  MainBlockCastSubExpVF() / FoldBlockCastSubExpVF()
  计算 exp(x - max)
  ReduceSum 得到每个 UB 块的局部和
  UpdateCache() 做跨 UB 块二分累加

第三轮扫 R:
  再读 x
  CalculateOutVF()
  重新计算 exp(x - max)
  y = exp(x - max) / sum
  写回 GM
```

这就是 `recompute` 的含义：用多次读和重算换取更小的 UB 占用。它避免了在 UB 中保存完整 R 的中间数组。

### 5.4 ARA_FULL_LOAD：归约轴非最后一维的 full-load 版本

kernel 文件：

```text
activation/softmax_v2/op_kernel/arch35/softmax_v2_ara_full_load.h
```

处理形态：

```text
[A1, R, A0]
```

由于 `A0 != 1`，同一个 softmax 归约组中的数据在内存中不是简单连续的一整行 `[R]`，而是每个 R 位置后面还有 A0。因此该模板按 A0 切块，每个 tile 近似处理：

```text
[R, tileA0Len]
```

主流程：

```text
Process()
  每个 core 处理若干 tile
  tile 由 (A1 index, A0 tile index) 决定

CopyInX()
  按 R 个 block 搬入，每个 block 搬 tileA0Len 个连续 A0 元素

Compute()
  VFShiftVector()
  VFReduceSum()
  VFCalculateOutput()

CopyOutY()
  按同样布局写回
```

`VFShiftVector()`：

```text
对 tileA0Len 中的每个 A0 位置，跨 R 求 max
计算 exp(x - max)
保存到 xTmpLocal
```

`VFReduceSum()`：

```text
对 R 求和
R <= 2 / 4 / 8 时用专门的小 R 求和路径
R > 8 时用 BinaryAddVF 做二分累加
```

`VFCalculateOutput()`：

```text
y = exp(x - max) / sum
```

它和 AR_FULL_LOAD 的本质一样：能在 UB 中保存当前 tile 的 `exp(x - max)`，所以最后直接在 UB 中完成除法。

### 5.5 ARA_RECOMPUTE：ARA 形态的省 UB 版本

kernel 文件：

```text
activation/softmax_v2/op_kernel/arch35/softmax_v2_ara_recompute.h
```

处理形态：

```text
[A1, R, A0]
```

它按 A0 tile 和 R block 处理，R block 长度由 host tiling 中的 `binAddRFactor` 决定，默认是 128。

每个 tile 的流程：

```text
CalcReduceMax()
  多次 CopyInX()
  分 R block 扫完整个 R
  得到每个 A0 位置的 max

CalcReduceSum()
  再扫 R block
  ProcessMainBlock() / ProcessFoldBlock()
  计算 exp(x - max)
  ProcessSummation() 做局部 reduce 和跨 block 累加
  得到每个 A0 位置的 sum

for each R block:
  CopyInX()
  CalcOutput()
    重新计算 exp(x - max)
    y = exp(x - max) / sum
  CopyOutY()
```

和 AR_RECOMPUTE 一样，它不保存完整 tile 的 `exp(x - max)`。它只保存：

```text
xMaxBuf_  每个 A0 位置的 max
xSumBuf_  每个 A0 位置的 sum
cacheBuffer_  跨 R block 累加缓存
```

输出阶段重新读原始 x，重新做 `exp(x - max)`，再除以 sum。

## 6. 五种实现的对比

| tiling | 主要优化点 | GM 访问 | UB 占用 | 适合场景 |
| --- | --- | --- | --- | --- |
| `AR_SMALL_R` | 转置小 R，提高 vector 利用率 | 读一次、写一次 | 中等 | R 很小且 A 规模不在普通 AR 舒适区间 |
| `AR_FULL_LOAD` | 保存完整 `exp(x-max)`，少重算 | 读一次、写一次 | 较高 | R 能完整放入 UB |
| `AR_RECOMPUTE` | 少存中间结果 | 多次读、写一次 | 较低 | R 大，full-load 不合适 |
| `ARA_FULL_LOAD` | A0 分块，保存当前 tile 中间结果 | 读一次、写一次 | 较高 | axis 后还有维度，当前 tile 可放入 UB |
| `ARA_RECOMPUTE` | ARA 下少存中间结果 | 多次读、写一次 | 较低 | ARA full-load 不合适 |

总体选择逻辑可以概括为：

```text
先按 shape 判断:
  a0 == 1 -> AR 系列
  a0 != 1 -> ARA 系列

AR 系列:
  先尝试 small-r 特化
  再尝试 full-load
  最后用 recompute 兜底

ARA 系列:
  先尝试 full-load
  最后用 recompute 兜底
```

`full-load` 倾向于用更多 UB 保存中间结果，减少 GM 访问和重算；`recompute` 倾向于少占 UB，用多次读取和重新计算换空间。
