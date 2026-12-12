# Keyframe-Trigger
这是一个可以通过关键帧触发，以克隆图层并从开始播放的 After Effects 插件。

This is an After Effects plugin that can be triggered by keyframes to clone layers and play them from the beginning.

您可以为您的使用语言进行该插件的翻译工作！详情请查看存储库中的 [KTrigger_Strings.cpp](KTrigger_Strings.cpp) 文件。

You can contribute to translating this plugin into your language! For details, please refer to the [KTrigger_Strings.cpp](KTrigger_Strings.cpp) file in this repository.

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

## 开发与验证 Development

本分支保留 2.5.x 参数顺序和磁盘 ID。插件仍走 CPU；[CUDA 实验与实测数据](experiments/cuda/README.md)独立运行。不要用新版直接覆盖保存 2.4 及更早版本的唯一工程文件。

This branch retains the 2.5.x parameter layout. The plug-in runs on CPU; the [CUDA benchmark](experiments/cuda/README.md) is standalone. Work on copies of older projects.

在 VS 2022 x64 Native Tools 命令行中运行 / Run in a VS 2022 x64 Native Tools prompt:

```bat
python tests/run.py
```

测试用模拟宿主运行实际规划和渲染回调代码，覆盖折返、倒放、冻结、触发移动、局部预览、取消及资源释放。AE 内还需对照热缓存与冷渲染：在 30 fps 带帧号素材上，于第 0、20 帧各设一个同值触发，数量和速率为 1，起始时间为 0。在第 30 帧将第二个触发移到第 25 帧；最新克隆应从源第 10 帧变为第 5 帧。检查撤销、重做和局部预览。

The tests exercise production planning and render callbacks with a mock host. In AE, compare warm and cold renders after moving, undoing and redoing an equal-value trigger, including cropped previews.
