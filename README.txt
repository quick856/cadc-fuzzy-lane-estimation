CADC 雪天车道线识别、车辆运动补全与晴天辅助
本地完整序列版本：2026-12-07

完整处理100帧；左标线89帧、右标线95帧、车道中心79帧存在可用曲线与
相应范围。这些数量包含时序预测，不是检测正确率；少量边缘端点缺乏
足够蒙特卡洛支持，保留空值并在逐点状态中标明。

1. 先看结果

双击“查看全部结果.html”，逐帧切换或播放全部100帧。左边为原图，右边为
同图叠加的车道线融合估计，图例只区分左标线、车道中心、右标线和模糊
范围。暂无结果的对象另行注明；具体信息来源放在可展开详情中。
当前晴天约束主要作用于已配准的那段左侧黄色标线。原始图像未被覆盖。

figs/final/frames/                  全100帧原图与估计并排图
figs/final/contact_sheets/          覆盖全部帧的联系表
figs/final/逐帧输出状态.png          三类道路要素的全时段状态
figs/final/位置与模糊范围.png        车前6.5米断面的逐帧位置与范围
datas/derived/current/frame_summary.csv      每帧数值表
datas/derived/current/all_curve_points.csv   全部断面、中心和模糊上下界
datas/derived/current/sequence_results.jsonl 每帧完整曲线、来源与关联
datas/derived/current/reference_evaluation/  晴天参考对照与误差表

“位置可用帧”指该帧存在一段有支持的曲线，不代表整幅图都识别成功。
没有可靠支持的部分留空；图像和历史信息的来源保留在详情及数据字段中。不同物理标线
不连成同一条时间曲线。6.5米断面随车前移，坐标变化不是油漆标线移动。

2. 数据和目录

datas/          所有运行输入、计算数据、内置环境和离线安装包
notebooks/      01至05：数据核验、检测、米制观测/晴天先验、运动融合、结果核验
checkpoints/    CLRNet DLA34 ONNX推理权重、来源和许可证
figs/           raw全部原图；intermediate中间候选；final完整结果
codes/          当前计算、绘图、评价和核验代码

雪天CADC 2019_02_27/0027：100张前视image_00图、100帧点云、100条NovAtel
位姿和原始标定，间隔0.3秒，首末29.7秒。这里只包含实际使用的前视序列。
晴天CADC 2018_04_02/0070：本地50张偶数帧图、50帧点云、100条位姿。
可用图像首末9.8秒；原100条图像时间戳首末9.9秒。晴雪行驶方向相反，
用物理位置配准同一条标线，不按相机中的左右名称对应。

datas/cadc/                 雪天原始数据
datas/clear_reference/      晴天原始数据及独立标定
datas/clear_assistance/     冻结配准、参考、空间划分和先验核验基准
datas/derived/detections.json    100帧、六种增强的CLRNet候选
datas/derived/preparation/      从原始数据重建的米制观测、参考和先验
datas/derived/current/          当前完整结果
datas/runtime/python/           已安装的Windows x64 Python及依赖
datas/installers/               Python压缩包、wheelhouse、哈希锁与离线恢复脚本

3. 方法与本次增量

CLRNet沿用现有DLA34模型及六种亮度/镜像增强，输出候选标线。增强版本
不是独立采集的图像。权重已包含，ONNX Runtime执行CPU推理，无需额外
下载PyTorch或在线模型。激光雷达拟合路面，相机标定将曲线投影到米制
地面坐标。CADC图像已经去畸变，不再重复去畸变。

连续车辆位姿将历史标线转换到当前车辆坐标，形成更新前运动预测，再
与当前图像匹配并用Huber稳健加权Catmull–Rom样条更新。Huber降低少量
异常观测的影响，样条用连续小段曲线表示标线。多条线采用一对一匹配
（匈牙利算法），避免一条新观测同时更新多条历史线。原有走向、位置
残差和创新门控不变；取消固定0.9秒后删除历史的旧时限，只传播仍有
当前空间和走向支持的历史曲线。

左右独立估计，不用3.375米固定宽度生成缺失侧。原有2.65–4.25米间距
只检查两条独立候选能否配成车道，不是宽度标定或缺失侧生成规则。
仅在左右共同支持且顺序、走向相容的断面取中点；相交部分不生成中线。

晴天先验只辅助已配准的同一黄色标线及道路坐标0–6.5米区域：用后方
晴天训练段构建直行和曲率假设，雪天图像更新两者权重；先验作为附加
约束进入原图像与运动融合。离开该物理范围后不用于其他道路分支。
测试段不用于拟合参数；旧0.1977范围缩放系数没有进入当前雪天流程。

4. 模糊范围的固定规则

采用蒙特卡洛不确定度传播法（JCGM 101:2008）：扰动图像、路面、位姿、
残差和先验，再重新求解。同一原始帧的位姿、路面等扰动在左右侧共享。
连续历史按两帧块重采样，各标线使用各自已有历史；同帧锚点不是独立图像。

全序列默认400次抽样，固定随机种子；--mc-draws 3200可提高抽样精度，
不改变方法、分位水平或中心。algorithm_validation.json记录前200次与
400次端点差，400次不代表所有端点已经达到厘米级数值收敛。

q05_m/q95_m（同lower_m/upper_m）是原5%和95%分位，用于区间评价。
mode_m是原稳健中心。若中心落在分位区间外，仅将三角模糊支撑扩为：
fuzzy_lower_m=min(q05_m,mode_m)，fuzzy_upper_m=max(q95_m,mode_m)。
原分位数和中心都不改。图片半透明带使用模糊支撑；评价分别列两种覆盖率。
抽样支持不足的边缘端点留空，并保存有效mask、抽样数与状态，不补造带宽。
名义5%–95%点态范围不等于已经证实90%真实覆盖率。

5. 运行和安装版本

已安装Windows x64 Python 3.11.9及117项锁定依赖，不调用系统Python、
旧每日任务runtime、网络权重或在线字体。主要版本：NumPy 1.26.4、SciPy
1.13.1、pandas 2.3.3、Pillow 11.1.0、Matplotlib 3.9.2、PyYAML 6.0.2、
pyproj 3.6.1、ONNX Runtime 1.19.2、OpenCV headless 4.10.0.84、
JupyterLab 4.2.5、Notebook 7.2.2。requirements.txt列直接依赖，全部
版本和SHA256见datas/installers/requirements-win64-py311.lock。

双击“运行全部.cmd”：从原图执行所有阶段。
双击“启动Notebooks.cmd”：打开notebook，选择CADC repository Python内核。
双击“执行全部Notebooks.cmd”：完整复算五本notebook。

命令行（仓库根目录）：
  .\datas\runtime\python\python.exe codes/run.py all
  .\datas\runtime\python\python.exe codes/run.py track --mc-draws 3200
  .\datas\runtime\python\python.exe codes/run.py figures
  .\datas\runtime\python\python.exe codes/run.py verify

all依次执行data、infer、prepare、track、figures、verify，也可单独运行。
改变抽样数后，再执行figures和verify，使图片与指标一致。

整份复制到其他Windows x64目录即可运行。环境已从零离线重建并实际移动
目录，迁移后导入、CLRNet推理、notebook内核验证通过，见datas/runtime/audit。
启动脚本按当前位置注册内核。如需恢复环境：
  powershell -NoProfile -ExecutionPolicy Bypass -File datas/installers/bootstrap_runtime.ps1
恢复只使用仓库内安装包，不需要网络。中文字体也随仓库提供。

6. 核验、评价与来源

所有100帧保留记录。source_frames列实际历史来源；clear_target单独保存
晴天对应的物理标线，不随当前“左侧/右侧”名称改变身份。
motion_before_update与image_only_tracks保留中间名义曲线，便于核对融合。

晴天误差只比较同一物理位置及可见断面；主指标按道路断面等权，另附全部
frame-station记录、有效帧和独立断面数。原Q区间覆盖、计入缺失的有效
覆盖及模糊支撑覆盖分别报告。晴天参考由可见标线提取、投影和配准得到，
不是测绘真值；没有右侧独立参考，不编造右侧精度或整个CADC的普遍精度。

CADC：https://github.com/mpitropov/cadc_devkit（CC BY-NC 4.0）
CLRNet：Zheng等，CVPR 2022，Cross Layer Refinement Network for Lane Detection。
https://github.com/Turoad/CLRNet
所用ONNX为第三方导出，来源、SHA和许可证在checkpoints内。
Huber：Robust Estimation of a Location Parameter，1964。
JCGM 101:2008：https://www.bipm.org/en/doi/10.59161/jcgm101-2008
Künsch：The Jackknife and the Bootstrap for General Stationary Observations，1989。

旧代码与结果已移到每日任务2026-12-07/cadc_repository_update/previous_release，
不再和当前入口混用。本次继续原CLRNet、运动补全和局部晴天辅助；增量是
全100帧多标线、完整数值/图像和独立运行环境。仅更新本地，未推送GitHub。
