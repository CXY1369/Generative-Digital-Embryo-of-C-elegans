# Sample04 胚胎分割查看器

在仓库根目录生成数据。

~~~sh
.venv/bin/python scripts/build_viewer_data.py --embryo Sample04 --frames all
~~~

启动只监听本机回环地址的静态服务。

~~~sh
python -m http.server 8765 --bind 127.0.0.1 --directory viewer
~~~

打开 [Sample04 查看器](http://127.0.0.1:8765/?embryo=Sample04)。页面、three.js 0.170.0 和帧数据均从本机加载。数据目录为 viewer/data/Sample04/。three.js 许可证与文件指纹在 viewer/vendor/。

拖动三维视图可旋转。滚轮缩放，右键拖动平移。用时间轴查看帧，或选择速度后播放。时间轴上的短线按核谱系记录标记子细胞出现的帧，分割标签可能晚于核谱系切换。点击表面选中细胞，侧栏跟随细胞名跨帧显示。核小球的悬停坐标为 x=+AP、y=+DV、z=−LR，单位 µm。剖面保留 DV 坐标小于等于设定值的部分。

科学模式默认使用正交投影与 10 µm 比例尺。展示模式使用透视投影与轮廓，同一帧使用同一组网格。可用 [延迟验收入口](http://127.0.0.1:8765/?embryo=Sample04&debugDelay=150:3000) 为第 150 帧附加 3 秒延迟。

真实分割 · Sample04 · CShaper（Cao 等 2020）。表面经降采样，每个细胞单独提取；细胞之间的缝隙或穿插可能来自显示上的近似，不能据此判断空腔或是否接触。
