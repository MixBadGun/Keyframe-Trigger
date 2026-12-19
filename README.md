# Keyframe-Trigger
这是一个可以通过关键帧触发，以克隆图层并从开始播放的 After Effects 插件。

This is an After Effects plugin that can be triggered by keyframes to clone layers and play them from the beginning.

您可以为您的使用语言进行该插件的翻译工作！详情请查看存储库中的 [KTrigger_Strings.cpp](KTrigger_Strings.cpp) 文件。

You can contribute to translating this plugin into your language! For details, please refer to the [KTrigger_Strings.cpp](KTrigger_Strings.cpp) file in this repository.

## 3.0 · 克隆扩展 / Clone extensions

勾选 **启用克隆扩展**，可以给克隆设置寿命、逐个延迟、淡入淡出、独立播放、固定种子随机变化，以及最多六路素材。排列支持网格、圆形、螺旋和蒙版路径。

[用 12 个克隆做节拍环 · 参数说明和诊断](V3/README.md) · [编译与 AE 验收](tests/AE.md)

Select **Enable clone extensions** for per-copy envelopes and delay, clip playback, seeded variation, a six-source pool, grids, circles, spirals and mask paths. The new controls default to off; use project copies when trying the new features.

## 示例 Example

![示例图片](Image/image.png)
![示例图片](Image/image2.png)
![示例图片](Image/image3.png)

## 用法 Usage

你可以查阅下面的文章，最新功能请以最新版本为准。

You can refer to the article below for information. Please note that the latest features are subject to the most recent version.

* [首发专栏](https://www.bilibili.com/opus/1031261835839406084)
* [v1.8 更新 & 使用例](https://www.bilibili.com/opus/1034923669077360658)
* [v2.0 更新 & 使用例](https://www.bilibili.com/opus/1039052240760864803)
* [v2.1 更新 & 使用例](https://www.bilibili.com/opus/1059827757801799682)
* [v2.3 更新 & 使用例](https://www.bilibili.com/opus/1104365177069895705)

## Windows x64：CPU 与 GPU 同一个包 / One package, two renderers

只有一个 `.aex`，CPU 和 CUDA 渲染器都在里面。在效果控件最下方的 **渲染方式** 下拉框里按实例选择 **CPU**（默认）或 **GPU (CUDA)**；GPU 条件不满足时自动回到 CPU。没有 NVIDIA 显卡的机器也能正常加载。

在 SDK 的 `Examples\Effect\Keyframe-Trigger` 目录下，用 VS 2022 x64 Native Tools 命令行运行：

```bat
set "AE_PLUGIN_BUILD_DIR=%CD%\Win\x64\preview"
msbuild Win\KTrigger.sln /t:Rebuild /p:Configuration=Release /p:Platform=x64 /p:TargetName=KeyframeTrigger /m
```

构建只需要 Windows AE SDK，不需要 CUDA Toolkit 或 Python；CUDA 内核以预编译 PTX 的形式随仓库提供（`GPU/KTriggerPtx.h`），运行时按需加载 NVIDIA 驱动。

**8 / 16 / 32 bpc** 均可请求 CUDA。需要 AE 提供 CUDA 浮点缓冲、高质量、全通道、非分场渲染。项目位深和设备像素格式是两回事：内核按 `PF_PixelFormat_GPU_BGRA128` 采样，位深转换由宿主处理。AE 未提供 GPU 渲染、模式不支持或超过资源预算时走 CPU。

| 路径 | 混合模式（沿用原菜单） |
|---|---|
| CUDA 或 CPU | 向前覆盖、向后覆盖、相加、相乘、屏幕、叠加、强光、变暗、变亮、排除、相减 |
| CPU | 溶解、柔光、差异、色相、饱和度、颜色、发光度、Alpha 添加、相除 |

[完整编译、回退条件与验收步骤](tests/AE.md)

The Windows x64 build is a single plug-in with both renderers; pick CPU (default) or GPU (CUDA) per effect instance with the Renderer popup at the bottom of the effect controls. No CUDA Toolkit is needed to build. With high-quality, full-channel progressive CUDA float worlds, 8/16/32-bpc requests can use Foreground Over, Background Over, Add, Multiply, Screen, Overlay, Hard Light, Darken, Lighten, Exclusion and Subtract. Other transfers, and any request the GPU path declines, render on the CPU.

## macOS 打包 Release

在 macOS 上把仓库放到 AE SDK 的 `Examples/Effect/Keyframe-Trigger`（或相同深度，使 `Mac/../../../Headers` 指向 SDK 的 `Examples/Headers`），并安装 Xcode。工程包含 Debug 和 Release 配置，版本号为 3.0.0；Release 不包含渲染诊断控件。Mac 版只走 CPU，因此不显示「渲染方式」下拉框。

命令行打包（arm64 + x86_64 通用二进制）：

```bash
xcodebuild -project Mac/KTrigger.xcodeproj -scheme KTrigger -configuration Release \
  -derivedDataPath /tmp/ktrigger-build \
  CONFIGURATION_BUILD_DIR="$PWD/dist" \
  ARCHS="arm64 x86_64" ONLY_ACTIVE_ARCH=NO \
  build
lipo -info dist/KTrigger.plugin/Contents/MacOS/KTrigger
ditto -c -k --keepParent dist/KTrigger.plugin dist/KeyframeTrigger-3.0.0-mac.zip
```

也可以打开 `Mac/KTrigger.xcodeproj`，选择 KTrigger scheme 和 Release 配置后执行 **Product → Build**。把 `KTrigger.plugin` 复制到 `/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/`（或当前 AE 的 Plug-ins 目录）并重启 AE。

Release 默认使用本机 ad-hoc 签名（`CODE_SIGN_IDENTITY = "-"`），本地测试足够；如需公开分发并通过 Gatekeeper，请在 Signing 中改用 Developer ID Application 并公证 zip。渲染诊断面板仅在 Debug 构建中可见。

## Windows x64 在线编译 / GitHub Actions

推送到 `Better-Keyframe-Trigger` 时，[Windows x64](https://github.com/MixBadGun/Keyframe-Trigger/actions/workflows/windows.yml) 会运行 MSVC 模拟宿主测试并编译现有 PiPL 资源。没有 SDK 时，插件构建任务显示 **Skipped**，不生成插件。

1. 从 [Adobe Developer Console](https://developer.adobe.com/console/servicesandapis/ae) 获取 Windows 版 After Effects C++ Plug-in SDK。ZIP 中应包含同一级目录下的 `Headers`、`Resources`（含 PiPLtool.exe）和 `Util`。
2. 将可信 SDK ZIP 的私有 HTTPS 下载直链配置为仓库 Actions secret `AE_SDK_URL`。链接需支持无需交互的下载。不要把 SDK 或私密链接提交到仓库。
3. 对该分支的工作流选择 **Re-run all jobs** 或推送更新。构建和导出检查通过后，在该次运行的 Artifacts 下载 `KeyframeTrigger-windows-x64`（保留 7 天）。

Push to `Better-Keyframe-Trigger` to run the Windows checks. Set the repository Actions secret `AE_SDK_URL` to a private HTTPS download of the Windows SDK ZIP and re-run all jobs to build the Release x64 plug-in. Only the .aex is uploaded.

## 开发与验证 Development

本分支保留 2.5.x 参数顺序和磁盘 ID。[GPU 渲染实现](GPU/SmartRender.h)与[早期独立实验](experiments/cuda/README.md)分开维护。不要用新版直接覆盖保存 2.4 及更早版本的唯一工程文件。

This branch retains the 2.5.x parameter layout. The [original CUDA benchmark](experiments/cuda/README.md) is separate from the integrated GPU renderer. Work on copies of older projects.

在 VS 2022 x64 Native Tools 命令行中运行 / Run in a VS 2022 x64 Native Tools prompt:

```bat
python tests/run.py
```

测试用模拟宿主运行实际规划和渲染回调代码，覆盖折返、倒放、冻结、触发移动、局部预览、取消及资源释放。实际插件请按[编译与 AE 对照清单](tests/AE.md)验证。

The tests exercise production planning and render callbacks with a mock host. See the [Windows build and AE test checklist](tests/AE.md) for in-host comparisons.
