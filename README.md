# fourier

从时域走到频域：手写 DFT 与 radix-2 FFT，用它们拆声音、拆图像，也拆开采样、混叠、窗函数和卷积定理。

这是 DeconstruX 的第三个项目。所有演示都在浏览器里实时计算，示例音频与图像频谱由仓库脚本预生成；没有前端框架，也没有运行时下载。

- 项目页面：<https://deconstrux.github.io/fourier/>
- 仓库只包含本项目的代码、数据和讲解，不依赖其他读物。

## 它做什么

- 用三组振幅、频率、相位滑块合成信号，并显示真实 FFT 得到的频谱与 RMS。
- 让方波的部分和随谐波项数增加，观察 Gibbs 过冲。
- 拖动矩形脉冲宽度，看时域宽度与 sinc 主瓣宽度如何互换。
- 采样率与频率可调，实时显示混叠后的表观频率。
- DFT 探索器：N = 64 / 128 / 256，矩形或 Hann 窗，补零，正负频率，bin 读数与泄漏比例。
- FFT 复杂度图：N² 与 N log₂N 的运算量，以及对当前浏览器实测的 FFT 时间。
- 矩形窗与 Hann 窗的旁瓣、主瓣、ENBW 对比；1× / 4× / 16× 补零。
- 二维图像 FFT：低通、高通、带通与手绘掩膜，逆变换预览，保留能量比例。
- 直接卷积与 FFT 卷积的逐点对比。
- 一段 8 kHz、2 秒的线性扫频及其声谱图，可在浏览器里播放。

讲解页面共 11 个编号章节，从“同一段信号的两张图”一直到卷积定理，最后附小结。

## 快速开始

需要 Python 3.10+ 与 NumPy。页面本身只需要一个静态文件服务器。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 重新生成 web/data.js（扫频、声谱图、图像与 FFT 校验数据）
python scripts/build_data.py

# 启动页面
python -m http.server 8813 --directory web
```

打开 <http://localhost:8813>。`web/` 也可以直接用 `file://` 打开：数据以全局变量的形式加载，没有 `fetch`。

## 测试

```bash
python -m unittest discover -s tests -v
node --check web/app.js
```

测试覆盖：

- 朴素 DFT 与逐项求和一致。
- radix-2 FFT 与 DFT 一致。
- 逆变换往返、Parseval 能量守恒。
- Nyquist bin 与频率映射。
- 矩形窗、Hann 窗的求和性质。
- 二维 FFT 与朴素二维 DFT 一致、二维逆变换往返。
- 生成的 `data.js`：FFT 参考值、声谱图尺寸、图像对数谱与能量。

## 重新生成数据

`scripts/build_data.py` 用纯 NumPy 实现 FFT/DFT，生成 `web/data.js`（约 95 KiB）：

- `fftCheck`：64 点复信号及其参考频谱，浏览器启动后可用 `window.FOURIER.crossCheck()` 对比。
- `chirp`：8 kHz、2 秒、180 → 3400 Hz 的线性扫频（int16）与 256 点帧、64 点帧移的 Hann 声谱图（129 × 247，uint8 dB）。
- `image`：64 × 64 的几何灰度图、居中的对数幅度谱和总能量。

页面上的其他频谱都由 `web/app.js` 里的同一份 FFT 现场计算，包括谐波合成器、DFT 探索器、图像二维 FFT 与卷积对比。没有装饰性的假柱状图。

## 代码结构

| 路径 | 作用 |
| --- | --- |
| `web/index.html` | 页面结构与全部交互控件 |
| `web/style.css` | 深色主题、响应式布局 |
| `web/app.js` | radix-2 FFT、DFT、二维 FFT、绘图与交互 |
| `web/data.js` | 由脚本生成的示例数据（不要手改） |
| `scripts/build_data.py` | 生成扫频、声谱图、图像与参考频谱 |
| `tests/test_fourier.py` | 变换与数据的单元测试 |
| `.github/workflows/pages.yml` | 把 `web/` 发布到 GitHub Pages |

## 约定与简化

- DFT 正变换不乘系数，逆变换乘 `1/N`。这是页面统一采用的记账方式；换成两边各 `1/√N` 不会改变物理结论。
- Hann 窗使用周期形式 `0.5 − 0.5cos(2πn/N)`，因此窗和为 `N/2`，幅度读数不需要额外修正。
- FFT 只实现长度是 2 的幂的 radix-2 版本；其他长度可以先补零。
- 连续傅里叶变换只讲公式、直觉和四组配对，不证明收敛定理；冲激按分布理解。
- 声谱图的频率分辨率由帧长决定（8000/256 = 31.25 Hz），时间步由帧移决定（64/8000 = 8 ms）。
- 图像是 64 × 64 的合成几何图；掩膜在频域中心对称，保证逆变换得到实图像。

## 部署

推送到 `main` 后，GitHub Actions 会把 `web/` 作为 Pages 产物发布。仓库设置里需要把 Pages 的来源设为 GitHub Actions。

## License

MIT，见 [LICENSE](LICENSE)。
