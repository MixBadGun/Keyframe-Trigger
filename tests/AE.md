# Windows x64 编译与 AE 对照清单

用 `Better-Keyframe-Trigger` 分支和本轮优化前的 `4e88f37` 做对照。两者都是 CPU 插件，不需要 CUDA。使用工程副本，每次仅加载一个同名插件，切换版本后重启 AE。

## 本地编译

把仓库放在 Windows 版 AE SDK 的 `Examples\Effect\Keyframe-Trigger` 下。确认 `Examples` 下有 `Headers`、`Util` 和 `Resources\PiPLtool.exe`。在 VS 2022 **x64 Native Tools Command Prompt** 中进入仓库根目录，执行：

```bat
git rev-parse --short HEAD
set "AE_PLUGIN_BUILD_DIR=%CD%\Win\x64\preview"
msbuild Win\KTrigger.sln /t:Rebuild /p:Configuration=Release /p:Platform=x64 /p:TargetName=KeyframeTrigger /m
```

产物：`Win\x64\preview\KeyframeTrigger.aex`。分开保存两版产物，以提交号区分。编译失败请记录 SDK 版本、第一处编译或链接错误及对应文件行号。

## 先比画面，再计时

使用同一份 30 fps 工程、带帧号的素材、相同预览分辨率和多帧渲染设置。在 8/16/32 bpc 下分别检查 RGB、Alpha 和画面边缘；对照全帧与局部预览的重叠区域。两版输出用无损帧序列对照。

| 场景 | 设置和操作 | 预期 |
|---|---|---|
| 热缓存刷新 | 第 0、20 帧各设同值触发；数量、速率为 1，起始时间为 0。缓存到第 30 帧后把第二个触发移至第 25 帧 | 最新克隆从源帧 10 变成 5；撤销、重做后分别为 10、5，与冷渲染一致 |
| 长时间线 | 序列数量 10，数量和同屏上限 100，不冻结、不翻转，偏移与角度为 0，累积缩放 100%。随后分别启用偏移、翻转及冻结 | 初始重叠与对照一致；开启变化后，序列位置和翻转奇偶不能因早期克隆过期而重置 |
| 不透明遮挡 | 0–89 帧每帧触发一次，数量 1，最大持续时间 3 秒，同屏 100，向前覆盖，不透明素材完全重合 | 第 89 帧只见最新克隆。再用半透明边缘、部分错位、旋转、相加分别验证，底层贡献应与对照一致 |
| 小区域合成 | 透明 4K 预合成中放小色块，100 次重叠，分别测试整像素、半像素位移、负坐标和半分辨率 | 边缘不缺行、不偏移；局部预览与全画面一致，半透明叠加次数不变 |

冷缓存和热缓存分开记录。固定同一渲染区间，每版各跑 3 次取中位数，附 AE 与 SDK 版本、位深、分辨率、多帧渲染状态和首个差异帧。若有弹窗，请截取原文。模拟测试中的请求次数不能换算为 AE 帧率。
