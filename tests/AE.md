# Windows x64 编译与 AE 对照清单

用 `Better-Keyframe-Trigger` 的同一提交分别构建 CPU 版和 CUDA 版。默认 CPU 版不需要 CUDA Toolkit 或 Python。使用工程副本，每次仅加载一个同名插件，切换版本后重启 AE。

## 本地编译

把仓库放在 Windows 版 AE SDK 的 `Examples\Effect\Keyframe-Trigger` 下。确认 `Examples` 下有 `Headers`、`Util` 和 `Resources\PiPLtool.exe`。在 VS 2022 **x64 Native Tools Command Prompt** 中进入仓库根目录，执行：

```bat
git rev-parse --short HEAD
set "AE_PLUGIN_BUILD_DIR=%CD%\Win\x64\preview"
msbuild Win\KTrigger.sln /t:Rebuild /p:Configuration=Release /p:Platform=x64 /p:TargetName=KeyframeTrigger /m
```

CPU 产物：`Win\x64\preview\KeyframeTrigger.aex`。

**可选 CUDA 版**：在同一窗口中确认 Python 3 和 CUDA Toolkit 已配置。建议按 [Adobe GPU 构建说明](https://ae-plugins.docsforadobe.dev/intro/gpu-build-instructions/) 选择版本，例如 AE 25.4 / 27.0 x64 使用 CUDA 12.8。运行：

```bat
python --version
"%CUDA_PATH%\bin\nvcc.exe" --version
msbuild Win\KTrigger.sln /t:Rebuild /p:Configuration=Release /p:Platform=x64 /p:KTriggerCUDA=true /m
dumpbin /dependents "%AE_PLUGIN_BUILD_DIR%\KeyframeTrigger-CUDA.aex"
```

CUDA 产物：`Win\x64\preview\KeyframeTrigger-CUDA.aex`。使用独立的中间目录和 PiPL。PTX（compute_75）嵌入插件，不必复制 .cu、.ptx 或 CUDA 运行库。依赖列表不应含 nvcuda.dll 或 cudart。编译失败时记录 SDK 和 Toolkit 版本、第一处错误和文件行号。

## 确认走的是哪条渲染路径

1. 使用 CUDA 版，项目选择 Mercury GPU 加速 (CUDA)，图层最佳质量、全通道、非分场。分别在 8、16 和 32 bpc 下清缓存渲染。用调试器或 NVIDIA 性能工具确认向前覆盖走 `ktComposite`，其余 10 种支持的模式走 `ktBlend`。检查的是实际回调和内核，不能仅凭项目位深判断。记录请求的 `bitdepth`、`what_gpu` 和设备像素格式；AE 可能用浮点缓冲处理低位深工程。
2. 切换到仅软件，或选择溶解、柔光、差异、色相、饱和度、颜色、发光度、Alpha 添加、相除。确认命中 `SmartRender` CPU 路径，传给 AE 的混合模式不变。打开多帧渲染测试中断和续播；有条件时在无 NVIDIA 驱动的机器上检查插件能否加载。
3. 设备初始化时，CUDA 上下文、驱动或 PTX 不可用则拒绝设备。预渲染时检查格式、请求和输入生命周期，再决定是否设置 GPU 标志。设备副本缓存另限 128 MiB。每批最多 32 条绘制、256 次混合；长重复分批且共享源帧。最多同时持有 4 个源，按最大有效输入矩形估算 512 MiB 预算（不含输出、行填充和宿主缓存）。无法安排输入生命周期、超过 4096 条分批后的绘制记录，或变换超出定点范围时返回 CPU。
4. [AE 的 GPU 回调](https://ae-plugins.docsforadobe.dev/effect-basics/command-selectors/)只提供设备缓冲。若已经进入 GPU 渲染才发生设备或内核故障，当前帧会报错，后续预渲染不再使用该设备，直到重新初始化。不要把当前帧失败当作成功回退。

## 无 AE 的开发测试

```bat
python tests/run.py
python tests/run.py --cuda
python tests/run.py --cuda --benchmark
```

第一条只用 MSVC 和 Python。后两条需要 NVIDIA 显卡，使用真实 CUDA 驱动和内核，模拟 AE 回调。无 Toolkit 的开发机也可用 Windows CUDA 版 PyTorch 的 NVRTC 和 Triton 的驱动头文件及导入库运行测试。测试比较双精度参考、非对齐行距、裁剪原点、旋转翻转、重复与跨批复用，并检查回退、取消和出错时的释放。参考算法为预乘色双线性采样；AE 自身的采样与混合仍需实测。

`--cuda` 用真实的插件菜单映射测试 3 种位深 × 11 种模式。低位深测试把输入按 255 或 32768 量化并归一化到浮点 GPU 缓冲，再将内核与独立双精度参考分别量化后比较，允许最多相差 1 个码值。宿主可能在其他阶段舍入或转换颜色，因此仍需逐帧对照。

`--benchmark` 额外测 3840×2160 输出，预热 3 次取 9 次中位数，覆盖 100 个小图、24 个旋转全帧、100 次同源重复，以及 8 bpc 相加和 16 bpc 屏幕。计时含 GPU 渲染回调及同步，不含预渲染、输入上传、上游取帧和 AE 调度。

## 3.0 Beta 1 验收

- 从 2.5.x 打开工程副本。检查旧 29 项、关键帧、图层引用和表达式；扩展默认关闭。保存为新副本后重开，对比原画面。
- 按[节拍环示例](../V3/README.md)检查逐个出生、淡入淡出和随机变化。把同屏上限降到 1，尚未出生的克隆不能挤走当前克隆。更换种子后撤销，画面应恢复。
- 用带帧号的 1 秒片段测试循环、倒放、乒乓、末帧保持；在素材池中留空素材 3，检查其他已选素材仍然可选。用开放和闭合蒙版检查路径首末点和半分辨率预览。
- 翻转及折返开启时播放长时间线，在渲染诊断中检查索引命中。移动同值关键帧、撤销、修改数量表达式或替换输入后，和清缓存的结果比较。复制图层，保证不同实例之间互不串帧。
- 测试 CPU MT 时用至少 512×512 的半透明画面、整数位置、向前或向后覆盖。CUDA 下用同一时间的不同素材连续请求至少三次，检查 GPU 命中；不同的请求范围、宿主状态或只取一张输入时可能为 0。观察密集、稀疏及混合画面的 Fused / Tiled / Adaptive 选择。
- 打开多帧渲染后取消、拖动、切项目并恢复预览，检查未完成画面不会复用。刷新统计只重读最近完成的状态，不应触发额外渲染。

## 先比画面，再计时

使用同一份 30 fps 工程、带帧号的素材、相同预览分辨率和多帧渲染设置。在 8/16/32 bpc 下分别检查 RGB、Alpha 和画面边缘；对照全帧与局部预览的重叠区域。两版输出用无损帧序列对照。

| 场景 | 设置和操作 | 预期 |
|---|---|---|
| 混合与位深 | 用两种不同颜色、半透明边缘、灰阶和透明背景，比较向前覆盖、向后覆盖、相加、相乘、屏幕、叠加、强光、变暗、变亮、排除、相减。换序再测。32 bpc 加入负值和大于 1 的高光 | 和同位深 CPU 版比较 RGB 和 Alpha，记录最大差值及首个差异帧。重点检查叠加与强光的主次顺序、相减负值和边缘色带 |
| 向后覆盖 | 让最早触发的图层完全不透明，后续克隆先与它重合，再移动到只部分重叠 | 重合区保留最早图像；移出部分仍可见。半透明、子像素移动与旋转时不能误删底层 |
| 热缓存刷新 | 第 0、20 帧各设同值触发；数量、速率为 1，起始时间为 0。缓存到第 30 帧后把第二个触发移至第 25 帧 | 最新克隆从源帧 10 变成 5；撤销、重做后分别为 10、5，与冷渲染一致 |
| 长时间线 | 序列数量 10，数量和同屏上限 100，不冻结、不翻转，偏移与角度为 0，累积缩放 100%。随后分别启用偏移、翻转及冻结 | 初始重叠与对照一致；开启变化后，序列位置和翻转奇偶不能因早期克隆过期而重置 |
| 不透明遮挡 | 0–89 帧每帧触发一次，数量 1，最大持续时间 3 秒，同屏 100，向前覆盖，不透明素材完全重合 | 第 89 帧只见最新克隆。再用半透明边缘、部分错位、旋转、相加分别验证，底层贡献应与对照一致 |
| 小区域合成 | 透明 4K 预合成中放小色块，100 次重叠，分别测试整像素、半像素位移、负坐标和半分辨率 | 边缘不缺行、不偏移；局部预览与全画面一致，半透明叠加次数不变 |

冷缓存和热缓存分开记录。固定同一渲染区间，每版各跑 3 次取中位数，附 AE 与 SDK 版本、位深、分辨率、多帧渲染状态和首个差异帧。若有弹窗，请截取原文。模拟测试中的请求次数不能换算为 AE 帧率。
