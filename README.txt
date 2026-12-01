CADC 雪天车道线位置与模糊范围估计
2026-12-01 首个可复算版本

一、今天采用的方法

采用 CLRNet（DLA34）从雪天图像提取标线候选，结合激光雷达拟合的路面和
相机标定转换为米制位置，再利用 NovAtel 位姿对齐过去帧的观测，进行 Huber
稳健拟合。使用连续块 Bootstrap、测试时增强分歧及几何误差抽样计算左右
范围。最终用“下端、稳健估计中心、上端”表示三角模糊数。

保留 CLRNet 的原因是当前权重可真实运行、来源和校验值明确，适合作为
独立基线。CLRerNet 是可选对照，但其 CULane 成绩不直接等于本路段雪天
表现。本版没有使用晴天图像、车辙检测或其他日期的预测文件作为输入。

二、目录与内容

datas/
  cadc/2019_02_27/calib/                   相机内外参
  cadc/2019_02_27/0027/labeled/image_00/    100张原始前视图与时间戳
  cadc/2019_02_27/0027/labeled/lidar_points/100帧激光雷达点云与时间戳
  cadc/2019_02_27/0027/labeled/novatel/     100帧定位、姿态、误差标准差
  derived/                               检测、位置、模糊端点、质量与验证结果
  source_manifest.json                   原始文件来源及SHA256
notebooks/                               按01→02→03完整执行的三个notebook
checkpoints/                             CLRNet ONNX权重及来源说明
figs/raw/                                四个示例原图
figs/intermediate/                       网络原始候选、激光雷达路面图
figs/final/                              位置叠加图、时序范围、米制车道图
codes/                                  实际计算模块、统一入口与验证

数据范围为 CADC 2019_02_27/0027；相机首末帧相隔29.7秒，每0.3秒一帧。
本轮按用户要求仅建立本地Git仓库，未配置远程。原始图像、点云和模型权重
采用Git LFS归档，当前工作目录保留完整文件；以后通过Git复制时需安装Git LFS。
计算所需原始数据和网络权重全部随仓库提供，运行时不下载模型或访问外部
数据，不依赖“每日任务”中的文件。Python及科学计算库按requirements.txt
安装；这些通用软件依赖不与原始数据混存。

三、如何从原始图像重算

推荐64位Python 3.9或3.11；本版在Python3.9.21下实测。无需GPU。
从本仓库根目录运行：

  python -m pip install -r requirements.txt
  python codes/run.py all
  python codes/run.py verify

分开执行：

  python codes/run.py infer       # 原图→600次CLRNet推理（100帧×6增强）
  python codes/run.py estimate    # 点云投影、过去7帧关联、200次Bootstrap
  python codes/run.py figures     # 读取计算结果重绘图片

notebooks中三个文件依次对应：原始数据与雷达投影、CLRNet图像识别、时序融合
与模糊估计。它们调用同一套codes，避免复制多份计算公式。02会重新推理，
03会重新估计，不是仅展示以前保存的图片。执行结果随notebook保留。

四、结果表如何理解

datas/derived/lane_estimates.csv每行对应一帧。位置在当前车辆LiDAR坐标下，
纵向向前、横向向左；数值表的固定断面是前方6.5m。图像中的带状范围按
完整局部曲线投影，未把6.5m处的常数延长成整条线。

left/centre/right的lower、mode、upper分别为左标线、中心、右标线的
三角模糊数端点与中心，单位m。mode取同一个联合稳健拟合，车道中心严格
等于两侧标线中心的平均值。端点取Bootstrap的5%/95%分位，必要时扩展到
包含稳健拟合中心。该三角表示是本项目建模约定，不等于已验证90%真值覆盖。

status区分：two_sides_observed两侧均有当帧候选；one_side_and_width_prior
当帧只观测到一侧；history_only由过去帧延续；no_lane_evidence没有可用依据。
这些是证据状态，不是精度标签。无依据时保留空值，时序图对应位置断开。

当前试算100帧中70帧得到估计：37帧两侧候选、16帧单侧加宽度约束、17帧
历史延续；其余30帧未输出位置。这里的70%不是识别准确率。
本序列未提供车道标线真值，本版不报告相对真值的准确率或位置RMSE。
ground_quality.csv的RMSE是点云与拟合路面的偏差，不是标线识别误差。

五、明确的计算设置

CULane DLA34 ONNX输入800×320，截去本相机车头遮挡区域；六种增强为
原图/两种亮度变化及对应水平翻转，解码后还原到原图坐标。
激光雷达先RANSAC筛选路面，再Huber拟合。CADC labeled图像已去畸变、
点云已运动校正，计算不重复去畸变。
历史窗口最多7帧，使用当前及过去观测；航向差超过12度的历史帧不混入。
局部左右标线共用方向、曲率，宽度取常数；适用于当前局部短距离试算。
车道宽度软约束中心3.375m、标准差0.15m、数值范围2.9–4.0m。这些是明确
设定的道路先验，不是CADC官方提供的本路段真值，也不是本次从图像标定的宽度。
Huber阈值1.345，残差尺度下限0.02m；连续块长度2帧，Bootstrap200次。
source/current位姿联合抽样，当前帧到自身的相对定位误差抵消；不同帧误差
因缺少跨时协方差而采用独立假设。同一帧共用一个路面、位姿抽样。
完整设置保存在datas/derived/settings.json与codes/estimation.py中。

六、每天如何更新，避免冗余

新开发和试验先保存到“每日任务/日期”文件夹。当天结束后只将验证过的
运行代码、必要输入/权重、执行后的notebook、代表性图和结果表同步到此仓库。
保留当前标准入口，不增加按日期命名的并行代码副本。试错图、日志、依赖
安装目录及临时下载文件不纳入仓库。Git历史记录每次正式更新。

明日方案见“方法选择与后续融合方案.txt”。连续车辆位姿用于建立道路
曲线和传播状态，不能直接把车辆行驶路线等同车道中心。

七、来源与使用条件

CADC数据来自 https://github.com/mpitropov/cadc_devkit ，采用CC BY-NC 4.0。
原数据署名及非商业使用条件随仓库保留，数据不改作本项目原创。
CLRNet原算法与代码：https://github.com/Turoad/CLRNet （Apache-2.0）。
ONNX为第三方导出，精确来源、校验值及方法文献见checkpoints中的说明。
