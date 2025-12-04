# 多模态学习期中复习

## 第一部分 多模态学习概述

1. 模态(Modality)

(1) 模态是事物发生或被体验的方式，指一种信息类型，和信息被存储时所采用的表示形式。

(2) 感知模态指人类的主要感知形式之一，如视觉或触觉；也可以指一种沟通的通道。

(3) 常见模态包括语言、视觉、听觉、触觉、嗅觉、生理信号等。

2. 多模态学习研究旨在训练能够“看”和“说”（即感知——交互）的AI系统。对人类而言，视觉=感知，语言=交流。

3. 常见多模态任务分类

(1) 视觉 $\rightarrow$ 语言，V $\rightarrow$ L

a. 图像描述 Image Captioning：用语言描述看到的图像

b. 密集图像描述 Dense Image Captionin：图像目标检测找出多个区域，为每个区域生成语言描述

c. 视频描述 Video Discription：理解视频中的时间动作链（连续的图像），生成对视频内容的描述

(2) 视觉+语言 $\rightarrow$ 视觉，V+L $\rightarrow$ V

a. 指代消解/视觉指代表达 Referring Expresion：在给定的图像中根据给定的语言描述，给出/定位指定目标的区域

(3) 视觉+语言 $\rightarrow$ 语言，V+L $\rightarrow$ L

a. 视觉问答/VQA Visual Questioin Answering：根据给定的图像用语言回答问题

b. 视觉对话 Visual Diaglog：根据给定的图像在多轮问题中完成回答，对上下文处理能力有要求

c. 视频问答 Video Question Answering：理解输入视频中的时序动作后，给出指定问题的答案

d. 视觉常识推理 Visual Commonsense Reasoning：与VQA类似但问题是推理性问题，难度更大，需要“Reasoning”即推理来解释原因

(4) 语言 $\rightarrow$ 视觉，L $\rightarrow$ V

a. 文本生成图像 Text-to-Image Synthesis：根据Prompt的描述生成图像，如DALL·E

(5) 视觉+语言 $\rightarrow$ 动作，V+L $\rightarrow$ A

a. 视觉语言导航 Vision and Language Navigation：具身智能体根据视觉感知模块判断所处位置，根据语言指令，确定下一步行动的动作（移动/拾取...）

b. 自动驾驶多模态导航 Self-Driving Multimodal Navigation：多模态传感器输入文本提示、地图与摄像头，控制车辆转向、加减速等，实现自动驾驶。

4. 主要目标与挑战

(1) 计算机视觉

a. 总体目标是弥合像素和语义之间的差距，即”语义理解“

b. 视角、光照、尺度/尺寸、形状变化，遮挡，背景杂乱，类内变化是主要困扰

(2) 自然语言处理

a. 主要目标是让机器理解、生成和推理自然语言的含义

b. 多语言、二义性/歧义、泛化能力（语言语料无穷无尽）是制约语言学习的主要因素

(3) 多模态

a. 主要目标是训练能同时“看”和“说”并实现高级推理的AI

b. 主要挑战

- 表征 Representation：学习统一、多模态共享的表示空间，利用模态间的互补、冗余性

- 对齐 Alignment：找到两个模态之间的对应关系。显式如同步音视频时间轴，隐式如Attention学习图像-文本映射

- 翻译/转换 Translation：把一个模态转换成另一种模态，难点在于翻译是主观而开放的

- 融合 Fusion：把多模态信息融合完成输出，难点在于如何加权、融合时机

- 协同学习 Co-Learning：不同模态之间协同帮助进行知识迁移

## 第二部分 深度学习

1. 线性回归

    线性回归即 $\hat{y_j}=\sum\limits_i w_{ji}x_i+b_j$，考虑整个训练集写作矩阵形式即 $\hat{\textbf{y}}=\textbf{W}^\top\textbf{x}+b$，其中 $\textbf{W}\in\mathbb{R}^{D_{\text{in}}\times D_{\text{out}}}$。

    损失函数为 $\mathcal{L}(\textbf{W},\textbf{b})=\sum\limits_{d=1}^{|D_\text{train}|}l(\hat{\textbf{y}}^{(d)},\textbf{y}^{(d)})$，其中 $\hat{\textbf{y}}^{(d)},\textbf{y}^{(d)}$ 分别表示第 $d$ 个训练样本中的预测&标准答案。
    
    优化目标则是 $\textbf{W}^{*} ,\textbf{b}^{*} =\arg\min \mathcal{L}(\textbf{W},\textbf{b})$。

    实际中我们一般使用L2 Loss，即 $\mathcal{L}(\textbf{W},\textbf{b})=\sum\limits_{d=1}^{|D_\text{train}|}||\hat{\textbf{y}}^{(d)}-\textbf{y}^{(d)}||^2$。
    
    此时优化目标利用最小二乘法有闭式解，我们由于 $\textbf{Y}=\tilde{\textbf{X}}\tilde{\textbf{W}}$，从而 $L(\tilde{\textbf{W}}) = \frac{1}{2} (\tilde{\textbf{X}} \tilde{\textbf{W}} - \textbf{Y})^\top (\tilde{\textbf{X}} \tilde{\textbf{W}} - \textbf{Y})$，进而令 $\frac{\partial\mathcal{L}}{\partial\tilde{\textbf{W}}}= \tilde{\textbf{X}}^\top (\tilde{\textbf{X}} \tilde{\textbf{W}} - \textbf{Y})=0$ 可以得到：

    $$\tilde{\textbf{W}^{*}}=(\tilde{\textbf{X}}^\top\tilde{\textbf{X}})^{-1}\tilde{\textbf{X}}^\top\textbf{Y}$$

    注意这里 $\tilde{\textbf{W}}=\begin{bmatrix}\textbf{W}\\\textbf{b}\end{bmatrix}\in\mathbb{R}^{(D_{\text{in}}+1)\times D_{\text{out}}}, \tilde{\textbf{X}} = \begin{bmatrix} \textbf{X} \,\,|\,\, \textbf{1} \end{bmatrix} \in \mathbb{R}^{D_{\text{train}} \times (D_{\text{in}}+1)}$ 是一个常见变形技巧，和上面略有不同。

2. 单层神经网络、MLP与Light Theory

(1) 单一的FC层=激活函数(全连接层(输入))，注意Linear是其中一个组件，先Linear后Activation。

(2) 光理论 Light Theory：神经网络可以任意逼近任何连续函数的每个可能输入值，即 $\forall \varepsilon>0, \exist g(x), \text{s.t.} |g(x)-f(x)|<\varepsilon$。有三个演变版本。

a. 一个单隐藏层网络（宽度无限）可以逼近任意连续函数。

b. 只需要隐藏层宽度=输入维度 $d+1$，网络深度无限，就能逼近任意连续函数。

c. ResNet只需要隐藏层中有1个神经元，网络深度无限，就能逼近任意连续函数。

3. 梯度下降 Gradient Descent

(1) 常规梯度下降SGD是对一个batch内求和/平均值而言的，即 $\frac{\partial \mathcal{L}(\textbf{W},\textbf{b})}{\partial w_{ji}}=\frac{\partial}{\partial w_{ji}}\sum\limits_{d=1}^{D_{\text{train}}}(\sigma(\textbf{W}^\top\textbf{x}^{(d)}+\textbf{b})-\textbf{y}^{(d)})$（取不取平均没所谓，方向总是一样的）。

(2) 计算batch内梯度并求和太慢了，我们常用minibatch的方法（每次随机取batch里一定的比例）来算梯度，不仅快，而且有一点噪声有利于跳出局部最小值。

4. 激活函数

(1) Sigmoid $y=\sigma(x)=\frac{1}{1+e^{-x}}$

优点：取值在$[0,1]$，可以被解释为概率，梯度定义良好

缺点：计算代价昂贵，不是零中心的（zero-centered），在无穷处梯度消失

为什么非零中心的会导致问题？因为 $\text{sigmoid}(x)$ 的输出始终在 $(0,1)$，梯度也是正的，导致梯度更新方向只由输入 $x_i$ 的符号决定，而不由误差决定，使得权重更新容易陷入“单方向摇摆”（特别是不同维度的$x_i$符合大量相同时），学习效率极差。具体见下。

![non_zero_problem.png](./non_zero_problem.png)

(2) tanh $y=\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}=2\sigma(2x)-1$（注意里面是$2x$）

优点：仍然能够压缩到有限区间$[-1,1]$，零中心的，梯度定义良好

缺点：仍然在无穷处梯度消失

(3) ReLU $y=\text{ReLU}(x)=\max\{0,x\}=\begin{cases}0&,x\le 0\\x&,x\gt 0\end{cases}$

优点：在$x>0$时梯度恒定不消失，易于高效地计算，收敛快

缺点：非零中心的，负区间导致部分神经元死亡

(4) 带泄漏/参数化的ReLU Leaky/Parameterized ReLU $y=\begin{cases}\alpha x&,x\le 0\\x&,x\gt 0\end{cases}$

注意如果是Parameterized，则$\alpha$是一个可学习的参数，Leaky中则是一个小常数如$\alpha=0.01$。

优缺点：大体同ReLU，但在负区间仍有梯度，不至于完全死亡

(5) GeLU $y=x\mathbb{P}(X\le x)=x\Phi(x)=0.5x(1+\tanh[\sqrt{\frac{2}{\pi}}(x+0.0441715x^3)])$

在BERT、GPT中多有使用。注意分布函数我们实际使用的是近似解。

(6) Swish $y=x\sigma(x)=\frac{x}{1+e^{-x}}$

(7) SwiGLU $y=\text{swish}(x\textbf{W})\cdot x\textbf{V}$，swish定义与上文一致。

5. 正则化 Regularization

L2易于产生权重分散的向量（几乎没有某一分量很突出），L1则易于产生稀疏向量（大部分为0）。可以画等高线（圆/菱形）和Loss看切点来解释

6. 归一化 Normalization

(1) BatchNorm (BN) 在每一个Batch内部做归一化（不参与归一化的维度是Channel），核心是让归一化后期望为预设值方差为1，所以是先减均值在除$\sigma$（注意是一次的），再加上bias。适用于视觉中的CNN。

$$\mu_c = \frac{1}{NHW}\sum_{n=1}^{N}\sum_{h=1}^{H}\sum_{w=1}^{W} x_{n,c,h,w},\quad

\sigma_c^2 = \frac{1}{NHW}\sum_{n=1}^{N}\sum_{h=1}^{H}\sum_{w=1}^{W}
(x_{n,c,h,w} - \mu_c)^2$$

$$\hat{x}_{n,c,h,w} =\frac{x_{n,c,h,w} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}},\quad

y_{n,c,h,w} =\gamma_c\frac{x_{n,c,h,w} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}+\beta_c$$

有时候输入是 $N\times D$ 的，此时我们需要考虑令 $H=W=1, C=D$ 即可。

(2) LayerNorm (LN) 不管Batch，我们只看每一个语料自己的embedding维度上归一化（不参与归一化的维度是Batch），对单一一个样本的所有维度归一化。常见于语言任务（RNN、Transformer）中。计算方法与上述类似，注意除的东西是 $CHW$ 以及下标不同即可。

(3) InstanceNorm (IN) 不管Batch的同时不管Channel，只看每个样本点的每个分量内部的 $H*W$ 做归一化。

(4) GroupNorm (GN) LN的变体，把几个Channel当作一个组，组内对组内的Channel以及 $H*W$ 做归一化。

(5) RMSNorm 在维度上和LN是一致的，但在计算时使用 $\hat{x}_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum x_j^2}}$，没有bias，也不减去均值，直接除以均方根。一方面计算量少，一方面深度网络里减均值带来不必要的噪声。

7. 随机失活 Dropout

根据设定的比例随机选取一定的神经元设置为0（即给定hidden_dim，某一些维度随机置0）。

训练时Dropout 让每次前向传播中的部分神经元随机被置0，每一个dropout mask对应一个“子网络”。所以训练过程中其实在训练指数级数量的不同网络。测试时不再随机置0，而是使用完整网络；但要对输出进行缩放，scaling的目的是让测试时的输出与训练时的期望一致。

可以证明，在test时乘以1-drop rate（即keep rate）就能保持期望一致。

8. 模型训练相关

(1) 确认初始的Loss是否正常，例如分类大约是 $\mathcal{L}=\log(C)$

(2) 让模型过拟合一小撮样本，否则模型一定有较大问题

(3) 观察前100个Iteration，找一个能让Loss下降相对更明显的学习率

(4) 粗网格搜索，训练1-5个epoch，初步找出几组可以接受的参数组合（lr、weight decay等）

(5) 细网格搜索，训练更久如10+个epoch，找出最佳组合

(6) 观察Loss曲线和准确率

理想情况下应该是train比test的acc高一些（small gap）或者都很高。

## 第三部分 计算机视觉

1. 卷积

尺寸计算 $W_o=\frac{W_i-F+2P}{S}+1, H_o=\frac{H_i-F+2P}{S}+1$，注意需要确保是整数。

可学习参数量为 $(F\times F\times C_{\text{in}})\times C_{\text{out}}+C_{\text{out}}$，其中$C_{\text{out}}$为卷积核数量，注意单个卷积核的通道数$C$需要和$C_{\text{in}}$一致。加$C_{\text{out}}$是因为bias，而bias对于同一个Filter内的每一个通道每一个位置是共享的，只需要Filter个（即$C_{\text{out}}$个）bias即可。

2. 池化

尺寸计算上可以认为是一种特殊的卷积，一般采用stride=kernel size（但诸如AlexNet没有遵循这一原则），没有可学习参数，且是每个通道独立地去做（这里和卷积不一样），要求满足$C_{\text{out}}=C_{\text{in}}$。

常用的有max和average两种。主要是为了下采样减少后续计算量，提高平移不变性，让特征更健壮以及扩大感受野。

尺寸计算遵循$P=0$的卷积计算公式，注意非整数时向上取整(i.e. floor(·))。

3. 数据增强

随机裁剪（注意测试时是固定裁剪）、混合、旋转、缩放等。增强泛化能力或解决数据缺失的问题。

4. 计算机视觉四种任务：分类、检测、分割（语义上，即分类每个像素，只看是哪类不管是哪个）、实例分割（还要给每个像素所属的不同实例标清）。ImageNet是视觉分类任务中最著名的数据集。而Pascal VOC则是一个早期的目标检测数据集，COCO则是检测+分割+关键点多任务数据集。

5. AlexNet

(1) 整体架构：无新组件，但是合理参数设计是其成功关键，适当的组合了Conv、Maxpool与FC。

(2) Memory、Params与FLOPs计算（注意都是针对每一层去讨论这三个指标）

a. Memory：看Output的Size即可，单位为KB。以AlexNet第一个卷积层为例，首先算出Output的 $C_{\text{out}}=64, H_o=W_o=56$，而一个位置存储一个32-Bit的float数，占4 Byte。KB=Kilo Byte=1024 Byte，因此Memory为 $\frac{(C_{\text{out}}*H_o*W_o)*4 \text{Byte}}{1024 \text{Bytes/KB}}=C_{\text{out}}=64, H_o=W_o=56$，而一个位置存储一个32-Bit的float数，占4 Byte。KB=Kilo Byte=1024 Byte，因此Memory为 $\frac{(64*56*56)*4 \text{Byte}}{1024 \text{Bytes/KB}}=784 \text{KB}$。

注意池化层计算方法类似，但若非整数需要向上取整。而对全连接层相当简单，就是 $\frac{(C_{\text{out}})*4 \text{Byte}}{1024 \text{Bytes/KB}}$ 即可。

b. Params：看给定层中的可训练参数，单位为k（注意这里k指1000而非KB中的1024，而且k实际上是无单位数字而已）。如果是卷积层，是 $C_{\text{out}}\times C_{\text{in}}\times F\times F+C_{\text{out}}$，如果是池化层，是 $0$，如果是全连接层，则为 $C_{\text{out}}\times C_{\text{in}}+|C_{\text{out}}$。特别注意有的时候忽略bias，则把上述加号都去掉。

c. FLOPs：首先我们明确 $1\text{ flop}=1 \text{ mul}+1 \text{ add}$（对于maxpool则是max操作，但按照下面公式算就行）。$\text{FLOPs}= (\text{output中的元素数})\times(\text{得到每个输出所需的op数})=(\text{output的尺寸})\times(\text{每个输出元素连接了多少元素})$。

对于卷积层，我们可以得到 $\text{FLOPs}=(C_{\text{out}} \times H_o \times W_o) \times (C_{\text{in}} \times F \times F)$。

池化层是类似的，但需要注意池化层只在每个通道内部，因此没有 $C_{\text{in}}$ 这一因子，$\text{FLOPs}=(C_{\text{out}} \times H_o \times W_o) \times (F \times F)$。

而对于FC层，我们有 $\text{FLOPs}=(C_{\text{out}} \times H_o \times W_o) \times (C_{\text{in}} \times F \times F)$。实践中往往因为不足0.5M而被舍掉。

6. VGGNet

设计原则是只有 $3\times 3$ 的卷积和 $2\times 2, \text{stride}=2$ 的池化层，堆的深一点。

这种设计原则下还关注了感受野，我们考虑 $2$ 个 $3\times 3$ 的Conv和 $1$ 个 $5\times 5$ 的Conv。二者的感受野是一致的($5\times 5$)，但在通道数 $C$ 一致的情况下，前者的参数量是$2\times 3\times 3\times C^2=18C^2$，FLOPs运算量为$18C^2HW$。后者这两项分别是$25C^2, 25C^2HW$。可见前一种设计在感受野一致的前提下节省了空间与运算量。

7. GoogleNet

(1) 在初始阶段激进的下采样策略，把尺寸变小通道数增多，获取高密度、多种类的feature。

(2) Inception Module

并行地在每个阶段采用不同尺寸的filter做卷积，然后在channel维度上把结果拼起来，丰富特征表达。同时，在每个inception内部做非 $1\times 1$ 卷积前常用 $1\times 1$ 卷积降维，减少计算开销。也有第一阶段引入重叠带padding的maxpool，为了增加非线性表达能力。

(3) Global Average Pooling

在最后使用保持channel不变，压缩输出的单通道内尺寸为 $1\times 1$的卷积。最后在送入FC微调输出维度后Softmax，得到结果。

(4) 辅助分类器 Auxiliary Classifiers

由于当年22层已经算深层网络了，所以需要在中间先输出一次分类结果算一次Loss，否则会面临末尾回传到中间就已经梯度消失/不平滑的问题。注意这只在训练中生效，测试时弃用。

8. ResNet

引入残差连接这一操作，即原本输入的是 $F(x)$ ，现在改为 $H(x)=F(x)-x$，且 $x$ 部分不参与卷积。注意实际上没有执行“减法”操作，而是通过输入时不断加$x$，在Loss那里就会有所体现，从而逼迫模型去学差值。

有时候Conv后得到的尺寸不一样，需要通过 $1\times 1$ 卷积来调节尺寸。

9. 深度分离卷积 Depthwise-Sparse Convolution

传统卷积中，每个kernel是有通道数 $C$ 的，即把对应立体范围内的内容都整合了起来。现在，我们改用一种两阶段卷积。首先是通道数为1的 $C_{\text{in}}$ 个卷积，即类似于池化层的卷积核来操作，每个只在通道内部运算，得到 $C_{\text{in}}$ 个 $H\times W\times 1$ 的张量。

然后，我们用我们预先设定好的 $C_{\text{out}}$ 个 $C_{\text{in}}\times 1\times 1$ 的卷积核在通道维度上整合信息。

我们得到了和传统卷积形状一致的输出。这里可能导致性能下降的因素是，没有办法实现同时跨位置&跨通道的运算，只能是分开整合同一通道内的不同位置与不同通道的信息。

当然从感官上感受，仍然包含了跨位置跨通道的信息，只是自由度没那么高。但是这换来的是参数量的急剧降低。传统卷积所需参数是$C_{\text{out}}\times C_{\text{in}}\times F\times F+C_{\text{out}}$，此时则是$C_{\text{in}}\times F\times F+C_{\text{in}}+C_{\text{out}}\times C_{\text{in}}+C_{\text{out}}$，可见在$C$很大时，大幅减少了参数量。

从运算量角度分析也是同样的，传统卷积的运算量为$(C_{\text{out}}\times H_o \times W_o)\times (C_{\text{in}}\times F\times F)$，而深度分离卷积则为$(C_{\text{in}}\times H_o\times W_o)\times (F\times F)+(C_{\text{out}}\times H_o\times W_o)\times C_{\text{in}}$

10. 目标检测的要求：对于单个物体，先回归给出$(x,y,h,w)$的边框，并分类。

11. 早期的朴素检测思路

(1) 检测=回归

直接让网络预测一个bbox的位置，但不同图像中的物体数量不固定→回归输出维度不固定→很难直接做。  ￼

(2) 检测=分类

对图像的各种裁剪patch做分类，属于某类就认为有物体。但需要对很多patch运行CNN→非常慢，也无法处理多个物体/类别并存的问题。

12. 选择性搜索 Selective Search

一种选框(Region Proposal)的方法，分为四步。

![selective_search.png](./selective_search.png)

首先切分为很多个小块，然后计算所有相邻的区域的相似度并送入$S$。$S$非空时循环，每次选出相似度最高的两个区域合并，从$S$中删除与两个区域相邻的区域的相似度并重新计算新区域与原相邻区域的相似度并送回$S$，然后把新区域加入$R$。

S为空标明已经整合为了一个大区域，但是最终我们是从R里面选择区域（R里面有很多，一开始的，最后的，选择的过程很复杂，略）。

13. R-CNN

对于每一个Selective Search得到的候选区域RoI，先经过裁剪缩放送入预训练的CNN，得到输出的feature后同时干两个事：SVMs分类（多个SVM判断是不是这类）+Bbox回归。Bbox用另一个CNN，只需要去掉Softmax改成一个FC并用L2Loss即可。

训练时三个Loss：ConvNet的CELoss（使用时去掉Softmax和这个Loss），L2回归Loss，SVMs分类HingeLoss。

问题：推理慢（2000次CNN调用）、训练更慢（无法端到端，三个部分分开训就更慢了）、Selective Search提RoI也很慢且不可学习、区域裁剪引入变形。

14. Fast R-CNN

仍然是在原图上Selective Search先得到RoI，但我们会把原图直接送入ConvNet（仅这一次），然后把RoI映射到Feature Map上，之后ROI Pooling在把一个大小不固定的ROI，切成 $7\times 7$ 份，然后每份取一个最大值，这样就得到了固定大小的 $7\times 7$ 特征（不做跨通道操作，通道保留）。随后接FC得到高维向量，分别用FC做分类、回归，得到的Loss相加。

改善了不可以端到端训练（没有完全解决）、解决了过多调用CNN这两个问题，速度大幅提升；用RoIPooling替代区域裁剪，减少变形准确率提高；但没有解决Selective Search的问题，速度仍然受制约。

15. Faster R-CNN

Faster R-CNN 首先将原图送入 CNN backbone，得到 feature map。在 feature map 上通过 RPN（对每个位置的多尺度 anchor）预测 objectness 和 bounding box 偏移量，经 NMS 后得到一组粗略 proposals。

这些 proposals 映射到 feature map 上并经过 ROI Pooling，再由 Fast R-CNN Head 进行分类和更精细的边框回归。整个网络具有 RPN 的二分类 + 回归损失、ROI Head 的分类 + 回归损失，共 4 个 loss，能够端到端共同训练。

RPN 完全替代了 Selective Search，使得 proposal 生成可学习且极快，从而显著提升检测速度和精度。

16. ROI Align（用于Mask R-CNN等Segmentation即像素级的任务中）

ROI Pooling和ROI Align都是均匀切分大，但是ROI Pooling本身要先把坐标取整，然后切分如果除不干净会有分的略微不均匀；ROI Align不取整坐标，就直接除留小数，分为 $7\times 7$个bin，这些顶点也是留小数坐标，然后每个bin内算出4个采样点，最后使用双线性插值在每个采样点的浮点位置采样得到一个特征值，最后取平均。因此最终仍然输出固定的 $7\times 7$ 大小特征。

17. YOLO

(1) 工作原理

以上所有都算2阶段的检测模型，YOLO则是一阶段的。将图像划分为一个粗糙的网格(如7x7)；每个网格单元直接负责预测位于该单元中心的物体(要求中心点应该落在网格内，且若格子覆盖了多个也只管一个)的边界框(若干个)和类别概率(包括背景类)。
本质上是将RPN和检测头的功能融合在了一起。每个框输出 $(dx,dy,dh,dw,confidence)$ （对应RPN的输出）与 $C$ 个分类指标（对应最终的多分类输出）。整个输出 $S\times S\times (5B+C)$ 个内容。

推理时，对每个框的per-class，给出一个 $\text{class score} = \text{Pr}(\text{Class}_i | \text{Object}) \cdot \text{Pr}(\text{Object}) \cdot \text{IoU}^{\text{truth}}_{\text{pred}}= \text{Pr}(\text{Class}_i) \cdot \text{IoU}^{\text{truth}}_{\text{pred}}$，用于做框排序和per-class NMS。

Pros:速度极快，可以达到实时甚至超实时（>100 FPS）；可端到端训练。

Cons:早期YOLO在定位精度上不如Faster R-CNN等两阶段方法，尤其是对小目标的检测。

(2) Focal Loss

$FL(p_t)=-(1-p_t)^{\gamma}\log{p_t}$，其中$\gamma$w为参数。

$p_t$ 越大（越容易），$(1 - p_t)^\gamma$ 越接近 $0$；$p_t$ 小（难分类），权重几乎不变。$\gamma$ 通常取 $2$。这让模型 忽略绝大多数简单背景样本，
把注意力放在：难分的背景/前景上。

(3) IoU

$\text{IoU}=\frac{\text{交集面积}}{\text{并集面积}}$。两种用途，一种是训练时算出得分里那个IoU，一种是推理时NMS去重用到IoU。

$\text{Iou Loss}=1-\text{IoU}$

IoU 的致命问题：IoU在没有重叠时=0，完全无法反向传播；IoU只看重叠，不看距离、形状一致性（可以让两个框的交集一样大，但中心差很远、长宽比例完全不对，IoU 也可能一样，但这些框显然不是“好框”）

所以 IoU 本身 无法作为回归损失。

于是后来提出：**G**IoU（解决框**不相交**），**D**IoU（解决框**中心距离**），**C**IoU（解决框**长宽形状**不一致）。

(4) 其他指标

- mAP score: mean average precision

- FPS: frames per second

18. 分割任务与U-Net

(1) 古早思路：滑动窗口滑小patch后用CNN分类，但大量重叠导致重复计算效率极低。

(2) Fully Convolutional Network：构建仅有下采样和上采样组成的全卷积网络（即没有FC，但仍可能有池化）。下采样压缩可以用池化，上采样则需要用反池化等手段。

(3) Max Unpooling：最大反池化，在最大池化中记录最大元素的位置，反池化时原来最大元素的恢复到原位置，其他位置置0，但分辨率仍然不够。

(4) Transposed Convolution：可学习卷积（称为反卷积/转置卷积是不恰当的），属于可学习的上采样（而非固定不可学习的）。直观理解是输入元素乘以卷积核，按步长放置到输出画布，重叠区域求和。

尺寸满足 $W_{\text{out}}=(W_{\text{in}}-1)\times \text{S}-2\text{P}+F$，这里 $P$ 指的是从完整卷积核中移除的边界大小。

(5) U-Net：简单理解为引入残差连接的Fully Convolutional Network，为了避免减轻bottelneck的压力，同级之间引入残差连接。

## 第四部分 自然语言处理

1. One-Hot编码与手动特征编码（注意无论何种词编码都需要首先对每个词分配一个index，编码指的是变为向量的过程）

按照类似于enum的编码方式，对应序号为几就在哪里放1，其他位置为0的向量。有$L$个词时表示代价为$L^2$且没有任何特征关系，过于稀疏。

一种方式是按照手动特征编码，但是消耗大、维度固定且受人为影响大。

2. BoW词袋句子编码

统计句子中每个词出现多少次，然后把它放到一个向量里。出现一次，对应的位置就多一个。简单但丢失词序，且过于稀疏。

3. Bag of Bigrams相邻袋句子编码

把相邻两个词（即一个bigram）作为一个index单位，不再为每个单词单独分配（除非要增强精细单个词表达）。这包含了顺序信息但是存储代价进一步提高。但是难以区分含大量相同词汇的句子。

4. Sparse Representation稀疏表示句子编码

只是一个BoW变体，在数据结构上的优化，实际上没有记录顺序。维护indices与values两个向量，一个存出现了哪些词（直接存对应序号），一个存出现的次数。

5. 基于上下文的词表示 word2vec：理论基础是分布式假设，即看一个词出现在何种上下文就能确定这个词的含义。由CBOW和Skip-Gram组成。

(1) CBOW

CBOW用于训练中间填词能力，即“filling”类任务。具体而言，给定一个句子后，用一个滑动窗口挖掉窗口中间的词并尝试预测。注意CBOW事实上不考虑顺序。

具体流程是输入$N$个单词的one-hot表示$\textbf{x}\in\mathbb{R}^V$，乘以一个embedding矩阵$\textbf{W}\in\mathbb{R}^{N\times V}$，然后利用$\hat{\textbf{v}}=\frac{1}{N}\sum\limits_{i=1}^N \textbf{W}\textbf{x}$，$\hat{\textbf{v}}\in\mathbb{R}^N$得到隐藏层。

隐藏层再乘以一个投影矩阵$\textbf{W}'\in\mathbb{R}^{V\times N}$得到$\text{z}=\textbf{W}'\hat{\textbf{v}}$，其中 $\textbf{z}\in\mathbb{R}^V$，最后利用$\hat{\textbf{y}}=\text{softmax}(\textbf{z})$取最大的位置为1，其余为0，得到一个one-hot向量$\hat{\textbf{y}}$，查表得到单词。

反向传播时会利用softmax产生的Loss来更新这两个矩阵。

概率角度，可以认为是最大化中心词在给定上下问下的概率$p(w\mid \text{context}(w))=\frac{\exp(\sum\limits_c \textbf{W}\textbf{x}_c)^\top (\textbf{W}\textbf{x}_w)}{\sum\limits_{i=1}^V\exp[(\textbf{Wx}_i)^\top(\textbf{Wx}_i)]}$


(2) Skip-Gram

反过来的CBOW，给定中间次预测上下文。得到hidden后再乘一个"反"embedding矩阵，得到同一个大小为V的vector，我们让K个指定词（K< V）出现的可能性尽可能大。这个时候取top-k且仍然不关心顺序（只看给定中间词，可能出现哪些上下文与之有关）。

6. 衡量相似度更常用余弦相似度而非距离，因为距离会受到出现频次的影响。

7. 语义线性结构：词向量不是随机的点，而是遵循某种几何规律。我们可以用“向量运算”表达语义关系，例如king - man + woman ≈ queen。

词向量之间的差可以表示语义关系，这些语义差是可加、可减、可组合的（线性结构）

8. 概率序列模型

语言模型本质是估计 $P(w_1, w_2, …, w_T)$，也就是整句话出现的联合概率。按照链式法则有 $P(w_1, w_2, …, w_T) = \prod\limits_{t=1}^T P(w_t \mid w_1, …, w_{t-1})$

(1) $N$-gram模型：假设句子中某个词只取决于前面 $N-1$ 个词，例如在Bigram假设下（二元），$P(w_t\mid w_1,w_2,\dots,w_{t-1})=P(w_t\mid w_{t-2},w_{t-1})$，而这种概率是可以用频率估计得到的，即 $P(w_t\mid w_{t-2},w_{t-1})=\frac{\text{count}(w_t,w_{t-1},w_{t-2})}{\text{count}(w_{t-1},w_{t-2})}$。


对一般的$N$-gram就是$P(w_{1:n})=\prod\limits_{k=1}^n P(w_k\mid w_{k-N+1:k-1})=\prod\limits_{k=1}^n \frac{\text{count}(w_{\max\{0,n-N-1\}:n})}{\text{count}(w_{\max\{0,n-N-1\}:n-1})}$。

这种方法的优点是简单易于训练，但缺点是无法捕捉长距离依赖关系，需要大量统计数据且对$N$很敏感。

(2) Unigram模型

一个非常简单的 NN 语言模型：输入一个词并输出它的概率分布；完全忽略上下文。它只是用神经网络替换了计数，但仍不考虑前后词序列信息，无法建模语言的上下文。

(3) 序列建模的分类

![sequence_modeling.png](./sequence_modeling.png)

9. RNN

(1) 核心动机：处理变长序列、参数量不随序列长度增加而变多、参数共享保持可训练性。

(2) 主要架构：分为输入、隐藏和输出三个层。输入即类似prompt，隐藏层是抽象的信息，蕴含了“前文”，输出根据任务需求而定。

$h_t=f(W_h h_{t-1}+W_x x_t+b_h)$是隐藏层的核心建模方式，当前hidden state依赖于上一步的隐藏层和当前的输入。$W_h$负责记忆与更新历史信息（回忆）；$W_x$负责把输入投影到当前隐藏层，融合输入信号（感知）。

$f(\cdot)$为非线性激活函数，常取$\tanh$或$\text{ReLU}$。而输出的建模完全依赖于隐藏层$y_t=g(W_y h_t+b_y)$，$g(\cdot)$是输出层激活函数（可能是softmax或者是线性），$W_y$是hidden到output的矩阵（从回忆中说话）。

注意：所有时间步中的$W_h, W_x, W_y$是共享的。

![RNN_computational_graph.png](./RNN_computational_graph.png)

上图是RNN的计算图，每一个输出$y_i$会产生一个Loss $L_i$，相加得到总Loss。One2Many时，仅有$x_1$作为输入；Many2One时，仅有$y_T$作为输出。

三种生成策略：sampling按照概率分布抽取结构，argmax每一步贪心地取最大的，beam search束搜索保留多种路径（类似top-k）。

(3) Teacher Forcing：训练时，把上一个位置的真实答案当作当前输入，而非上一步自己预测的token当作当前输入。训练会更快，但是可能导致暴露偏差，生成时质量降低（训练-测试行为不一致）。

(4) Truncated Backpropagation Through Time (TBPTT)：截断的反向传播，每前向$T$次就在这$T$个中更新参数，然后再开始之后的片段。和整个的BPTT不同（which is 全部forward完了再backward）。避免了梯度消失/爆炸，训练更高效。

(5) 反向传播

令$W=\begin{bmatrix}W_{hh}\\W_{xh}\end{bmatrix}$，忽略bias，则$h_t=\tanh(W[h_{t-1},x_t])$，于是我们有

$$
\frac{\partial L_T}{\partial W} = \sum_{k=1}^{T} \left( \frac{\partial L_T}{\partial h_T} \cdot \left( \prod_{j=k+1}^{T} \frac{\partial h_j}{\partial h_{j-1}} \right) \cdot \frac{\partial h_k}{\partial W} \right)
$$

其中 $\frac{\partial h_t}{\partial h_{t-1}}=\tanh'(W_{hh}h_{t-1}+W_{xh}x_t)W_{hh}=[1-\tanh^2(W_{hh}h_{t-1}+W_{xh}x_t)]W_{hh}$。从而可以利用 $\frac{\partial L}{\partial W}=\sum\limits_{t=1}^T \frac{\partial L_t}{\partial W}$ 得到结果。

由此可见，分析最长的乘法链条，若矩阵$W_{hh}$的最大奇异值超过1则导致梯度保障，小于1则导致梯度消失。所以我们说RNN无法捕捉长程上下文。

10. LSTM

(1) 基本组成

由四个门/三门一态（遗忘门f、输入门i、输出门o、候选细胞状态c）组成

a. $f_t=\sigma(W_f [h_{t-1},x_t])$ 决定忘掉/记住什么，与上一个细胞状态 $c_{t-1}$ 配合

b. $i_t=\sigma(W_i [h_{t-1},x_t])$ 决定输入什么，与当前输入的候选 $\tilde{c_t}$ 配合

c. $o_t=\sigma(W_o [h_{t-1},x_t])$ 决定输出什么，与当前细胞状态 $c_t$ 配合，决定隐藏层 $h_t$ 是什么

d. $\tilde{c_t}=\tanh(W_c [h_{t-1},x_t])$（只有“态”是相对特殊的tanh，其他都是sigmoid，除了非线性函数其他都一样）计算候选的细胞状态，决定哪些新的信息将会 加入到细胞状态 $c_t$

e. 细胞状态的更新 $c_t=f_t*c_{t-1}+i_t*\tilde{c_t}$ 注意细胞状态是长期记忆

f. 隐藏状态的更新 $h_t=o_t*\tanh(c_t)$ 注意隐藏状态是短期记忆

(2) 反向传播

$$
\begin{aligned}
\frac{\partial C_t}{\partial C_{t-1}} &= 
\frac{\partial C_t}{\partial f_t} \frac{\partial f_t}{\partial h_{t-1}} \frac{\partial h_{t-1}}{\partial C_{t-1}} + 
\frac{\partial C_t}{\partial \tilde{C}_t} \frac{\partial h_t}{\partial C_{t-1}} + 
\frac{\partial C_t}{\partial i_t} \frac{\partial i_t}{\partial h_{t-1}} \frac{\partial h_{t-1}}{\partial C_{t-1}} + 
\frac{\partial C_t}{\partial C_t} \frac{\partial C_t}{\partial C_{t-1}}\\
&= C_{t-1} \sigma'(\cdot) W_f * o_{t-1} \tanh'(C_{t-1}) + \tilde{C}_t \sigma'(\cdot) W_i * o_{t-1} \tanh'(C_{t-1}) + i_t \tanh(\cdot) W_C * o_{t-1} \tanh'(C_{t-1}) + f_t
\end{aligned}
$$

引入加性连接，避免了梯度爆炸/消失。

![LSTM.png](./LSTM.png)

从左到右下面的四个门是$f_t, i_t, \tilde{c_t}, o_t$，上面的线是$c_{t-1}, c_t$，下面的是输入$h_{t-1}$，输出$h_t$。

## 第五部分 跨模态学习

1. 表征：学习能够反映不同模态之间相互作用的表征。主要的三大方法是融合 Fusion，协同 Coordinate与分裂 Fission。

2. 融合 Fusion：模态数大于表征数，需要融合以做“减法”

(1) 早期融合与晚期融合

早期融合指将不同模态的数据在输入模型之前就进行融合，主要适用于同质化高的数据，常见的方法是直接相加或者直接拼接。优点是保留了联合表示，缺点是可能丢失各模态独自的信息。

晚期融合指的是将不同模态的数据在输入独立模型高度抽象化后对各模型输出进行融合，主要适用于同质化低的数据，常见的方法是加权平均或者投票，优点是充分利用各模态独自的信息，缺点是可能丢掉了模态间交互的信息。

(2) 加法融合与乘法融合

加法：$\textbf{z}=f_A(\textbf{a})+f_B(\textbf{b})$，f是编码器（如果早期则没有）。

乘法：朴素乘法融合$\textbf{z}=\textbf{w}(\textbf{x}_A\times \textbf{x}_B)$，维度不变；双线性融合$\textbf{Z}=\textbf{W}(\textbf{x}_A^\top\cdot\textbf{x}_B)$，两个1维向量形成矩阵。两种都是带权重的乘法，乘完了赋权。

(3) Tensor融合

![Tensor_Fusion.png](./Tensor_Fusion.png)

可以认为Bilinear Fusion是Tensor Fusion的一种特殊情况，注意Tensor Fusion需要保留原来低维度的信息，因此需要拼接一个1再做克罗内克积形成张量。如此就可以获得原来模态的信息（以及非最高维的信息）。

Tensor Fusion的计算复杂度、空间复杂度都是很高的。注意一般也要乘对应维度的权重张量 $\textbf{W}$。

(4) 低秩融合

分解权重 $\textbf{W}$——分解输入 $\textbf{z}$——重新计算列向量之间的乘法与加法，得到输出 $\textbf{h}$（不暴力乘为张量）。当然这种表达能力一定是不如完整Tensor Fusion的，但是换来了巨大的性能提升。

3. 协同 Coordinate：模态数等于表征数，需要整合信息以体现彼此的关联

(1) Coordination Function 协调函数，是在多模态学习中，用于描述和度量不同模态之间的协同关系和一致性的一个概念。其核心目的是通过优化模态间的交互，使得模型能够学习到不同模态（如图像、文本、语音等）之间的一致性和互补性，从而更好地融合它们的信息进行任务处理。

形式为$\mathcal{L}=g(f_A(a),f_B(b))$，其中$f$为模型，$g$为衡量二者相似度的函数，常见的有余弦相似度、核函数相似度（如RBF Kernel）、相关系数、内积等。

(2) 典型相关分析 CCA

假设 $\textbf{X}$ 和 $\textbf{Y}$ 分别是两个模态的特征矩阵，目标是找到权重向量 $\textbf{a}$ 和 $\textbf{b}$，使得 $\textbf{X}$ 和 $\textbf{Y}$ 的线性组合 $\mathbf{u} = \textbf{Xa}$ 和 $\mathbf{v} = \textbf{Yb}$ 之间的相关性最大。具体目标是最大化以下目标函数：

$$\text{maximize} \quad \frac{\textbf{a}^\top \textbf{X}^\top \textbf{Y} \textbf{b}}{\sqrt{\textbf{a}^\top \textbf{X}^\top \textbf{X} \textbf{a} \cdot \textbf{b}^\top \textbf{Y}^\top \textbf{Y} \textbf{b}}}$$

(3) CLIP

核心创新点在于InoNCE Loss，最大化了正样本之间的相似度而降低了负样本之间的相似度。注意，正样本指的是相关应当被对齐本身语义相关的两个输出，负样本反之。

$$\mathcal{L}=-\frac{1}{N}\sum\limits_{i=1}^N\frac{\text{sim}(\textbf{z}_A^l,\textbf{z}_B^l)}{\sum\limits_{j=1}^N \text{sim}(\textbf{z}_A^i,\textbf{z}_B^j)}$$

4. 分裂 Fission：模态数小于表征数，把多模态学习的任务拆分为子任务（例如判别+生成），保留每个模态本身的同时也学到共性

(1) 信息论基础

$$H(X)=\mathbb{E}_{X\sim p(x)}[-\log p(X)]$$

$$H(Y\mid X)=\mathbb{E}_{X,Y\sim p(x,y)}[-\log\frac{p(X,Y)}{p(X)}]$$，条件熵描述已知信息$X$下$Y$的不确定程度

$$I(X,Y)=H(X)-H(X\mid Y)=D_{KL}(P_{X,Y}(x,y)||p_X(x)p_Y(y))$$，互信息描述两个变量的依赖程度/共享信息程度

(2) 生成和判别任务

- 生成任务（Generative）：生成任务的目标是通过 解码器从隐空间表示 $\textbf{z}_A$ 或 $\textbf{z}_B$ 重构原始数据。例如，生成模态A和模态B的相关数据。

- 判别任务（Discriminative）：判别任务的目标是通过对模型的输出进行分类或预测（例如，$y$）来判断数据属于哪一类。在图中，模态A和B的表示（通过编码器生成的 $\textbf{z}_A$ 和 $\textbf{z}_B$）会被送入判别器进行分类，最终预测结果 $y$ 用来进行分类。

(3) 损失函数（判别+生成+无重叠）

由三个部分组成，分别是：

- $L_1$ 判别损失：用于训练判别模型的损失，通常用于优化分类任务。它确保模型能够从输入的模态A或模态B中正确地进行分类预测。对于模态A根据 $\textbf{z}_A$ 来预测标签 $y$。对于模态B根据 $\textbf{z}_B$ 来预测标签 $y$。

- $L_2$ 生成损失：用于训练生成模型的损失，目的是通过解码器将编码后的隐空间表示（如 $\textbf{z}_A$, $\textbf{z}_B$）重构回原始数据。生成模型帮助模型从低维表示中恢复出数据的原始结构。

- $L_3$ 无重叠损失：一个约束损失，目标是确保不同模态的表示之间没有重叠，即避免模态A的表示 $\textbf{z}_A$ 和模态B的表示 $\textbf{z}_B$ 过于相似，确保它们各自保持独立性。这个损失鼓励模态A和模态B的隐空间表示尽可能地不重合。

5. 对齐 Alignment：从数据结构中识别和建模多种模态所有元素之间的跨模态连接

6. Image Captioning with RNN

(1) 不带Attention的版本，即把CNN提取的Fearture用MLP送到$h_0$中，而非随机/全0初始化。问题：长程中忘掉了图片的特征。

(2) 带Attention的版本，每一步利用

$$e_{t,i,j} = f(h_{t-1}, z_{i,j})$$

$$\alpha_{t,i,j} = \text{softmax}(e_{t,i,j})$$

$$c_{t} = \sum \alpha_{t,i,j} z_{i,j}$$

来更新Attention矩阵并且计算新的细胞$c_t$。然后输出状态更新为$y_t=g_v(y_{t-1},h_{t-1},c_t)$。$h_t$计算方式不变。

7. Self-Attention

$$\text{Attention}(Q,K,V)=\text{softmax}(\frac{QK^\top}{\sqrt{d_k}})V$$

其中$Q=XW^Q, K=XW^K, V=XW^V$且$X\in\mathbb{R}^{B\times H\times d_{\text{model}}}, W^Q\in\mathbb{R}^{H\times d_\text{model}\times d_Q}, W^K\in\mathbb{R}^{H\times d_\text{model}\times d_K}, W^V\in\mathbb{R}^{H\times d_\text{model}\times d_V}$。在这里我们先令$H=1$。$B$为Batch Size即句子数，$T$为一句话中的单词数量，$d_{\text{model}}$为编码得到的一个词的向量长度。一般$d_Q=d_K$。除$\sqrt{d_K}$是因为防止点积的方差随着维度增加。

注意self- attention有排序不变性，即他本身不关心输入的顺序。把输入sequence打乱后它内部计算得到的注意力结果结构上没有变化的机制。

带有Mask的需要防止看到未来，具体是$S=\frac{QK^\top}{\sqrt{d_K}}+M,M_{ij}=\begin{cases}0&, i\ge j\\-\infty&, i<j\end{cases}$

8. Positional Encoding

9. Multihead Self-Attention

一般满足$H=\frac{d_{\text{model}}}{H}$

10. Cross-Attention

$Q$（来自decoder输出）来源不同于$K,V$（来自encoder输出），注意最后的输出$Z=\alpha\cdot V\in\mathbb{R}^{T_Q\times d_V}$，可见output长度由$Q$的$T_Q$决定。

11. 基于Transformer的图像处理

不再需要CNN处理图像，直接拆开生成向量后送入encoder，文字送入decoder。设计时，每送入一次encoder就需要编码一次，每次attn和MLP都需要残差连接，并跟随LN；decoder中是2个attn（self+cross）后才跟一次MLP