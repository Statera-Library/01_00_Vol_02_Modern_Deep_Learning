**Volume 00.02. Modern Deep Learning**

# 12. CNN Architectures

## 12.00 Convolution Operations

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱(Convolution)은 합성곱 신경망(Convolutional Neural Networks, CNNs)의 기반이 되는 핵심적인 수학적 연산으로, 기계가 공간적 및 시간적 구조를 가진 데이터에서 의미 있는 특징을 추출할 수 있도록 한다. 완전 연결 신경망(Fully Connected Neural Networks)과 달리 합성곱 계층(Convolutional Layers)은 인접한 입력 요소 사이의 지역적 관계(Local Relationships)를 활용한다. 이러한 아키텍처 원리는 합성곱이 이미지, 오디오 신호, 비디오 시퀀스 및 다차원 센서 측정 데이터를 처리하는 데 특히 효과적이도록 한다.

합성곱 연산(Convolution Operation)은 커널(Kernel) 또는 필터(Filter)라고 불리는 학습 가능한 매개변수로 구성된 작은 행렬을 입력 표현(Input Representation) 위에서 이동시키는 과정으로 이루어진다. 각 위치에서 대응하는 입력값과 커널 가중치(Kernel Weights)를 곱하고, 그 결과를 합산하여 출력값을 생성한다. 이러한 연산을 입력 전체에 걸쳐 반복하면 특정 학습 패턴의 공간적 분포와 강도를 나타내는 특징 맵(Feature Map)이 생성된다.

수학적 신호 처리(Mathematical Signal Processing)에서 합성곱은 커널을 반전시킨 후 입력 신호에 적용하는 연산을 의미한다. 그러나 대부분의 현대 딥러닝 프레임워크(Deep Learning Frameworks)는 커널을 명시적으로 반전시키지 않는 상호상관(Cross-Correlation) 연산을 구현한다. 커널 매개변수는 학습 과정에서 학습되므로 이러한 차이는 일반적으로 합성곱 신경망의 표현 능력(Representational Capabilities)을 제한하지 않는다. 딥러닝에서는 이러한 연산을 관례적으로 합성곱이라고 부른다.

지역 연결성(Local Connectivity)은 합성곱 연산의 가장 중요한 특성 중 하나이다. 각각의 출력 뉴런(Output Neuron)은 모든 입력 요소가 아니라 입력의 제한된 영역으로부터 정보를 전달받는다. 이러한 영역을 수용 영역(Receptive Field)이라고 한다. 지역 연결성은 의미 있는 공간적 관계(Spatial Relationships)를 유지하면서 계산 복잡도(Computational Complexity)를 감소시키며, 신경망이 경계선(Edges), 모서리(Corners), 질감(Textures), 기하학적 구조(Geometric Structures)와 같은 지역적 패턴을 인식할 수 있도록 한다.

매개변수 공유(Parameter Sharing)는 합성곱 계층을 기존의 완전 연결 아키텍처와 구분하는 또 다른 핵심 특성이다. 동일한 커널 가중치가 서로 다른 공간적 위치에 반복적으로 적용되므로 신경망은 특징의 위치와 관계없이 유사한 특징을 검출할 수 있다. 이러한 메커니즘은 학습 가능한 매개변수의 수를 크게 감소시키며, 적절한 조건에서 평행 이동 등변성(Translation Equivariance)을 제공한다. 다만 경계 효과(Boundary Effects)와 공간적 서브샘플링(Spatial Subsampling)은 이러한 특성을 제한할 수 있다.

커널 크기(Kernel Size)는 각 합성곱 연산의 공간적 범위를 결정한다. 일반적인 커널 크기에는 1×1, 3×3, 5×5 및 7×7이 포함된다. 작은 커널은 높은 계산 효율성(Computational Efficiency)을 제공하고 세밀한 지역적 구조를 포착하는 반면, 큰 커널은 더 넓은 공간적 정보를 직접 통합한다. 여러 개의 작은 합성곱 계층을 적층(Stacking)하면 수용 영역을 점진적으로 확장하는 동시에 연속적인 연산 사이에 추가적인 비선형 변환(Nonlinear Transformations)을 도입할 수 있다.

스트라이드(Stride)는 합성곱 커널이 입력 표현 위에서 이동하는 간격을 정의한다. 스트라이드가 1이면 연속적인 공간 위치에서 연산을 수행하지만, 더 큰 스트라이드 값은 생성되는 특징 맵의 공간 해상도(Spatial Resolution)를 감소시킨다. 스트라이드 합성곱(Strided Convolution)은 계산 요구량을 감소시키는 학습 가능한 다운샘플링(Downsampling) 메커니즘을 제공한다. 그러나 과도한 다운샘플링은 중요한 공간적 세부 정보를 손실시키고 앨리어싱 왜곡(Aliasing Artifacts)을 발생시킬 수 있다.

패딩(Padding)은 합성곱 연산이 입력 데이터의 경계를 처리하는 방식을 제어한다. 패딩을 사용하지 않으면 커널이 여러 입력 위치에 걸쳐 적용될 때 출력 특징 맵의 크기가 일반적으로 감소한다. 제로 패딩(Zero Padding)은 입력 경계 주변에 인위적인 값을 추가하여 적절한 설정에서 합성곱 계층이 공간적 차원을 유지할 수 있도록 한다. 반사 패딩(Reflection Padding)과 복제 패딩(Replication Padding)을 포함한 대안적인 패딩 전략은 이미지 처리 응용 분야에서 특정 경계 왜곡(Boundary Artifacts)을 감소시킬 수 있다.

합성곱 계층의 출력 차원(Output Dimensions)은 입력 크기(Input Size), 커널 크기(Kernel Size), 스트라이드(Stride), 패딩(Padding), 팽창률(Dilation)에 의해 결정된다. 각각의 공간 차원에서 유효 커널 크기(Effective Kernel Size)는 커널 크기에서 1을 뺀 값에 팽창률을 곱한 후 1을 더하여 계산한다. 출력 크기는 패딩이 적용된 입력 크기에서 유효 커널 크기를 빼고, 그 결과를 스트라이드로 나눈 다음 내림 연산(Floor Operation)을 수행하고 1을 더하여 계산한다.

현대의 합성곱 계층은 일반적으로 여러 입력 채널(Input Channels)을 포함하는 다차원 텐서(Multidimensional Tensors)에 대해 연산을 수행한다. 예를 들어 RGB 이미지는 적색(Red), 녹색(Green), 청색(Blue) 채널로 구성된다. 표준 합성곱 필터(Standard Convolutional Filter)는 모든 입력 채널을 처리하고 각각의 응답을 결합하여 하나의 출력 특징 맵을 생성한다. 여러 개의 독립적인 필터를 적용하면 다수의 출력 채널(Output Channels)이 생성되어 신경망이 다양한 시각적 특성을 동시에 표현할 수 있다.

합성곱 매개변수(Convolutional Parameters)의 수는 커널의 차원과 입력 및 출력 채널의 수에 의해 결정된다. 예를 들어 3×3 커널, 64개의 입력 채널, 128개의 출력 채널을 사용하는 표준 2차원 합성곱(Two-Dimensional Convolution)은 선택적으로 사용되는 편향 매개변수(Bias Parameters)를 제외하면 총 73,728개의 커널 가중치를 포함한다. 완전 연결 계층과 달리 이러한 매개변수의 수는 입력의 공간 해상도에 직접적으로 의존하지 않으므로 대규모 이미지를 효율적으로 처리할 수 있다.

합성곱 자체는 편향(Bias)이 포함되지 않으면 선형 변환(Linear Transformation)이며, 편향이 추가되면 아핀 변환(Affine Transformation)이 된다. ReLU, GELU, SiLU와 같은 비선형 활성화 함수(Nonlinear Activation Functions)는 합성곱 신경망이 선형 특징 추출을 넘어 복잡한 관계를 학습할 수 있도록 한다. 정규화 계층(Normalization Layers)은 학습 안정성(Training Stability)을 더욱 향상시킬 수 있다. 반복적인 합성곱과 비선형 변환을 통해 신경망은 점차 추상화된 계층적 표현(Hierarchical Representations)을 구축한다.

팽창 합성곱(Dilated Convolution)은 커널 요소 사이에 간격을 도입하여 커널 매개변수의 수를 증가시키지 않고 수용 영역을 확장한다. 이러한 기법은 적절한 패딩 조건에서 공간 해상도를 유지하면서 신경망이 더욱 광범위한 문맥 정보(Contextual Information)를 통합할 수 있도록 한다. 팽창 합성곱은 의미론적 분할(Semantic Segmentation), 밀집 예측(Dense Prediction), 시계열 신호 처리(Temporal Signal Processing) 및 넓은 영역에 걸친 문맥 인식(Contextual Awareness)이 필요한 응용 분야에서 특히 유용하다.

그룹 합성곱(Grouped Convolution)은 입력 채널과 출력 채널을 별도의 그룹으로 분할하여 채널 부분집합 사이의 연결성을 제한한다. 깊이별 합성곱(Depthwise Convolution)은 각각의 입력 채널에 대해 공간적 필터링(Spatial Filtering)을 독립적으로 수행하는 특수한 형태의 합성곱이다. 깊이별 합성곱과 점별 합성곱(Pointwise Convolution)을 결합하면 공간적 특징과 채널 간 특징을 효율적으로 추출할 수 있으며, 기존의 밀집 합성곱(Dense Convolution)과 비교하여 산술 연산량(Arithmetic Operations)을 크게 감소시킬 수 있다.

합성곱 연산은 2차원 이미지 처리 영역을 넘어 다양한 데이터 처리 영역으로 확장된다. 1차원 합성곱(One-Dimensional Convolution)은 오디오 신호, 진동 측정값 및 순차적 센서 데이터에서 시간적 패턴(Temporal Patterns)을 추출한다. 반면 3차원 합성곱(Three-Dimensional Convolution)은 체적 표현(Volumetric Representations) 또는 시공간적 표현(Spatiotemporal Representations)에 걸친 관계를 포착한다. 학습 과정에서 역전파(Backpropagation)는 커널이 적용된 각 위치의 기울기 기여분(Gradient Contributions)을 누적하여 공유 커널 매개변수를 갱신한다.

효율적인 합성곱 구현(Convolution Implementation)은 최적화된 행렬 곱셈(Matrix Multiplication), 특수화된 GPU 커널(GPU Kernels), 위노그라드 합성곱(Winograd Convolution)과 같은 알고리즘을 활용한다. 실제 실행 성능(Execution Performance)은 텐서 차원(Tensor Dimensions), 수치 정밀도(Numerical Precision), 메모리 대역폭(Memory Bandwidth), 하드웨어 아키텍처(Hardware Architecture)에 따라 달라진다. 이러한 수학적 및 계산적 원리에 대한 이해는 고전적 합성곱 신경망(Classical CNNs), 잔차 신경망(Residual Networks), 효율적 아키텍처(Efficient Architectures), 현대적 합성곱 신경망 설계(Modern Convolutional Network Designs)를 학습하기 위한 기반을 제공한다.

## 12.01 Classic CNNs

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

고전적 합성곱 신경망(Classical Convolutional Neural Networks, CNNs)은 시각 인식(Visual Recognition)과 공간 정보 처리(Spatial Information Processing)를 위한 현대 딥러닝의 아키텍처 기반을 확립하였다. 이러한 신경망은 합성곱 연산(Convolutional Operations), 비선형 활성화 함수(Nonlinear Activation Functions), 풀링 계층(Pooling Layers), 완전 연결 계층(Fully Connected Layers)을 결합하여 계층적 특징 학습(Hierarchical Feature Learning)을 위한 체계적인 접근 방식을 도입하였다. 이러한 발전은 컴퓨터 비전(Computer Vision)을 수작업 특징 공학(Handcrafted Feature Engineering)에서 데이터 기반 표현 학습(Data-Driven Representation Learning)으로 전환시켰다.

고전적 합성곱 신경망의 개념적 기원은 생물학적 시각 시스템(Biological Visual Systems), 특히 시각 피질(Visual Cortex)의 수용 영역(Receptive Field)에 관한 연구에서 찾을 수 있다. 생물학적 뉴런(Biological Neurons)은 경계선(Edges), 방향성(Orientations), 공간적 패턴(Spatial Patterns)을 포함한 지역적 시각 자극에 선택적으로 반응한다. 초기 합성곱 아키텍처는 지역 연결성(Local Connectivity)과 매개변수 공유(Parameter Sharing)를 통해 유사한 계산 원리를 적용하여 인공 신경망이 구조화된 시각 정보를 효율적으로 처리할 수 있도록 하였다.

1980년 후쿠시마 구니히코(Kunihiko Fukushima)가 발표한 네오코그니트론(Neocognitron)은 현대 합성곱 신경망의 중요한 선행 모델이었다. 이 아키텍처는 특징 검출(Feature Detection)을 담당하는 계층과 공간적 위치 변화(Spatial Displacement)에 대한 허용성을 제공하는 계층을 결합하였다. 현대적인 종단 간 역전파(End-to-End Backpropagation)를 사용하지는 않았지만, 네오코그니트론은 계층적 처리(Hierarchical Processing)를 통해 위치 변화에 대한 민감도를 감소시키면서 시각적 패턴 인식(Visual Pattern Recognition)을 수행할 수 있음을 입증하였다.

1998년 얀 르쿤(Yann LeCun)과 그의 동료들이 발표한 LeNet-5는 실제 응용 분야에서 성공을 거둔 초기 합성곱 신경망 아키텍처 중 하나이다. 주로 손글씨 숫자 인식(Handwritten Digit Recognition)을 위해 설계된 LeNet-5는 합성곱 계층(Convolutional Layers), 서브샘플링 계층(Subsampling Layers), 분류 구성 요소(Classification Components)를 결합하였다. 상대적으로 간결한 아키텍처를 통해 복잡한 시각적 기술자(Visual Descriptors)를 수작업으로 설계하지 않고도 학습 가능한 특징 추출(Trainable Feature Extraction)이 신뢰성 높은 인식 성능을 달성할 수 있음을 입증하였다.

LeNet-5는 회색조 입력 이미지(Grayscale Input Images)를 점진적으로 더욱 추상적인 특징 표현(Feature Representations)으로 변환하였다. 초기 합성곱 계층은 단순한 시각적 구조를 검출하고, 이후 계층은 이러한 구조를 결합하여 더욱 복잡한 패턴을 형성하였다. 서브샘플링(Subsampling)은 공간적 차원과 계산 요구량을 감소시켰다. 최종 분류 구성 요소는 학습된 표현을 해석함으로써 특징 추출(Feature Extraction)과 분류(Classification)를 하나의 통합된 학습 가능 아키텍처에 결합하는 방식의 효과를 입증하였다.

AlexNet은 2012년 이미지넷 대규모 시각 인식 대회(ImageNet Large Scale Visual Recognition Challenge, ILSVRC)에서 뛰어난 성능을 달성함으로써 합성곱 신경망 발전의 중요한 돌파구를 마련하였다. 알렉스 크리제프스키(Alex Krizhevsky), 일리야 수츠케버(Ilya Sutskever), 제프리 힌턴(Geoffrey Hinton)이 개발한 AlexNet은 5개의 합성곱 계층과 3개의 완전 연결 계층으로 구성되었다. 이러한 성공은 그래픽 처리 장치(Graphics Processing Units, GPUs)를 활용하여 대규모 데이터세트로 학습된 대형 신경망이 기존의 인식 기법보다 월등한 성능을 달성할 수 있음을 입증하였다.

AlexNet의 성공에는 여러 아키텍처 및 학습 혁신(Architectural and Training Innovations)이 기여하였다. 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수는 당시 일반적으로 사용되던 포화형 활성화 함수(Saturating Activation Functions)와 비교하여 학습 효율성을 향상시켰다. 드롭아웃(Dropout)은 완전 연결 계층의 과적합(Overfitting)을 감소시켰으며, 데이터 증강(Data Augmentation)은 학습 데이터의 다양성을 증가시켰다. GPU 기반 병렬 연산(GPU-Based Parallel Computation)은 대규모 이미지 데이터세트를 사용하여 약 6천만 개의 학습 가능한 매개변수를 최적화할 수 있도록 하였다.

매튜 자일러(Matthew Zeiler)와 롭 퍼거스(Rob Fergus)가 발표한 ZFNet 아키텍처는 AlexNet이 확립한 아키텍처 원리를 개선하였다. 합성곱 커널 크기(Convolutional Kernel Sizes)와 스트라이드 설정(Stride Configurations)을 조정함으로써 ZFNet은 초기 특징 추출 과정에서 공간 정보(Spatial Information)의 보존 능력을 향상시켰다. 또한 시각화 방법론(Visualization Methodology)을 통해 내부 특징 표현(Internal Feature Representations)에 대한 통찰을 제공하였으며, 합성곱 계층이 단순한 경계선에서 복잡한 객체 구성 요소에 이르는 구조를 점진적으로 학습하는 방식을 입증하였다.

옥스퍼드 대학교(University of Oxford)의 시각 기하학 그룹(Visual Geometry Group, VGG)이 개발한 VGGNet은 합성곱 신경망의 깊이(Network Depth)를 증가시키기 위한 체계적인 접근 방식을 도입하였다. 이 아키텍처는 주로 순차적 블록(Sequential Blocks)으로 구성된 작은 3×3 합성곱 커널을 사용하였다. VGG-16과 VGG-19는 상대적으로 단순한 합성곱 연산을 적층(Stacking)함으로써 강력한 계층적 표현(Hierarchical Representations)을 생성할 수 있음을 입증하였으며, 아키텍처의 깊이가 시각 인식 성능을 결정하는 중요한 요소임을 확립하였다.

VGGNet에서 작은 합성곱 커널을 반복적으로 사용하는 방식은 중요한 아키텍처상의 이점을 제공하였다. 적절한 조건에서 두 개의 연속적인 3×3 합성곱 계층은 하나의 5×5 합성곱 계층과 동일한 이론적 수용 영역(Theoretical Receptive Field)을 확보할 수 있다. 유사한 채널 차원(Channel Dimensions)을 사용하는 경우 이러한 구성은 커널 매개변수의 수를 감소시키면서 추가적인 비선형 변환(Nonlinear Transformations)을 도입할 수 있다. 그러나 VGGNet은 특히 대규모 완전 연결 계층으로 인해 여전히 높은 계산 비용(Computational Cost)을 요구한다.

GoogLeNet은 인셉션 모듈(Inception Module)을 통해 아키텍처 효율성(Architectural Efficiency)에 대한 새로운 접근 방식을 도입하였다. 인셉션 모듈은 순차적인 합성곱 계층에만 의존하는 대신, 서로 다른 합성곱 커널 크기와 풀링 연산(Pooling Operations)을 포함하는 병렬 분기(Parallel Branches)를 통해 입력 특징을 처리하였다. 생성된 특징 맵(Feature Maps)은 채널 차원(Channel Dimension)을 따라 연결(Concatenation)되었으며, 이를 통해 신경망은 단일 계산 단계에서 다양한 규모의 공간적 패턴(Multi-Scale Spatial Patterns)을 포착할 수 있었다.

인셉션 아키텍처(Inception Architecture)는 계산 비용이 높은 공간적 필터링(Spatial Filtering)을 수행하기 전에 채널 차원을 축소하기 위해 1×1 합성곱(1×1 Convolution)을 광범위하게 활용하였다. 이러한 연산은 매개변수의 수와 산술 복잡도(Arithmetic Complexity)를 제어하면서 채널 간 특징 통합(Cross-Channel Feature Integration)을 가능하게 하였다. 또한 GoogLeNet은 대규모 완전 연결 계층에 대한 의존도를 감소시키기 위해 전역 평균 풀링(Global Average Pooling, GAP)을 사용하였으며, 신중하게 설계된 연결 구조(Connectivity)가 인식 성능을 저하시키지 않으면서 계산 효율성을 향상시킬 수 있음을 입증하였다.

풀링 연산(Pooling Operations)은 특징 맵의 차원을 점진적으로 감소시킴으로써 고전적 합성곱 신경망 아키텍처 전반에서 중요한 역할을 수행하였다. 최대 풀링(Max Pooling)은 각 지역 영역에서 가장 강한 활성화 값(Activation Value)을 유지하는 반면, 평균 풀링(Average Pooling)은 지역적 응답(Regional Responses)을 요약한다. 이러한 연산은 계산 요구량을 감소시키고 공간적 변화(Spatial Variations)에 대한 제한적인 허용성을 제공하였다. 그러나 과도한 풀링은 정밀한 위치 추정(Precise Localization)과 밀집 예측(Dense Prediction)에 필요한 세밀한 정보(Fine-Grained Information)를 제거할 수 있다.

고전적 합성곱 신경망은 초기 계층이 일반적으로 기본적인 시각적 패턴을 검출하고, 심층 계층이 이를 결합하여 점차 특정 작업에 특화된 표현(Task-Specific Representations)을 형성하는 계층적 표현 학습(Hierarchical Representation Learning)의 원리를 확립하였다. 계산 비용(Computational Cost), 고정된 공간 처리(Fixed Spatial Processing), 매우 깊은 신경망의 최적화 어려움(Optimization Difficulties)을 포함한 이러한 아키텍처의 한계는 이후의 기술적 혁신을 촉진하였다. 잔차 연결(Residual Connections), 밀집 연결성(Dense Connectivity), 효율적인 합성곱 연산(Efficient Convolutional Operations), 현대적 아키텍처 설계(Modern Architectural Designs)는 이러한 기초적인 발전을 바탕으로 등장하였다.

## 12.02 Residual Networks

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

잔차 신경망(Residual Networks, ResNets)은 점점 더 깊어지는 신경망을 학습하는 과정에서 발생하는 근본적인 어려움을 해결한 합성곱 신경망(Convolutional Neural Networks) 아키텍처의 주요 발전을 나타낸다. 2015년 카이밍 허(Kaiming He)와 그의 동료들이 발표한 잔차 학습(Residual Learning)은 신경망 계층이 완전히 새로운 변환을 학습하는 대신 기존 표현에 대한 수정 사항을 학습하는 아키텍처 프레임워크(Architectural Framework)를 확립하였다. 이러한 접근 방식은 심층 신경망의 학습 가능성(Trainability)을 크게 향상시켰다.

잔차 신경망이 도입되기 이전에는 신경망의 깊이(Network Depth)를 증가시키는 것이 종종 최적화의 어려움(Optimization Difficulties)과 학습 정확도(Training Accuracy)의 저하로 이어졌다. 이론적으로 더 깊은 신경망은 더 높은 표현 능력(Representational Capacity)을 가지지만, 기존 아키텍처는 이러한 잠재력을 충분히 활용하는 데 어려움을 겪었다. 성능 저하 문제(Degradation Problem)는 과적합(Overfitting)이 주요 원인이 아닌 경우에도 더 많은 계층을 추가하는 것이 성능을 향상시키는 대신 학습 오차(Training Error)를 증가시킬 수 있음을 보여주었다.

잔차 학습(Residual Learning)은 신경망 계층에서 수행되는 변환을 재정의함으로써 이러한 성능 저하 문제를 해결한다. 원하는 매핑(Mapping) H(x)를 직접 학습하는 대신, 잔차 블록(Residual Block)은 H(x)와 입력 x 사이의 차이로 정의되는 잔차 함수(Residual Function) F(x)를 학습한다. 최종 출력은 H(x) = F(x) + x로 표현된다. 이러한 수식화(Formulation)는 신경망이 기존 정보를 보존하면서 점진적 변환(Incremental Transformations)을 학습할 수 있도록 한다.

ResNet의 기본적인 아키텍처 구성 요소는 일련의 학습 가능한 계층(Trainable Layers)과 단축 연결(Shortcut Connection)을 결합하는 잔차 블록(Residual Block)이다. 학습 가능한 계층은 일반적으로 합성곱 연산(Convolutional Operations), 정규화 계층(Normalization Layers), 비선형 활성화 함수(Nonlinear Activation Functions)를 포함한다. 단축 연결은 이러한 변환을 우회하여 입력을 덧셈 연산(Addition Operation)으로 직접 전달하며, 해당 위치에서 잔차 분기(Residual Branch)의 출력과 결합한다.

항등 단축 연결(Identity Shortcut Connections)은 추가적인 학습 가능 매개변수를 도입하지 않고 직접적인 정보 전달 경로(Information Pathway)를 제공한다. 입력과 출력의 차원이 동일한 경우 원래의 입력을 잔차 변환(Residual Transformation)에 직접 더할 수 있다. 이러한 메커니즘은 잔차 블록이 0에 가까운 잔차 함수를 학습함으로써 항등 매핑(Identity Mapping)을 근사할 수 있도록 하며, 불필요한 변환으로 인해 발생하는 최적화의 어려움을 감소시킨다.

입력과 출력 사이의 공간 해상도(Spatial Resolution) 또는 채널 차원(Channel Dimensions)이 서로 다른 경우 직접적인 요소별 덧셈(Element-Wise Addition)을 수행할 수 없다. 투영 단축 연결(Projection Shortcuts)은 일반적으로 1×1 합성곱(1×1 Convolution)으로 구현되는 학습 가능한 변환(Learnable Transformation)을 적용하여 이러한 차원 불일치(Dimensional Mismatch)를 해결한다. 적절한 스트라이드 설정(Stride Configurations)을 통해 공간적 다운샘플링(Spatial Downsampling)도 수행할 수 있으며, 단축 분기(Shortcut Branch)와 잔차 분기가 서로 호환되는 텐서 차원(Tensor Dimensions)을 생성하도록 보장한다.

잔차 연결(Residual Connections)은 심층 신경망 계층과 초기 신경망 계층 사이에 더 짧은 계산 경로(Computational Pathways)를 제공함으로써 역전파(Backpropagation) 과정에서 기울기 전파(Gradient Propagation)를 향상시킨다. 항등 구성 요소(Identity Component)는 잔차 블록의 미분값(Derivative)에 직접적으로 기여하여 비선형 변환을 통한 반복적인 곱셈에 대한 의존도를 감소시킨다. 잔차 연결이 기울기 소실(Vanishing Gradients) 또는 기울기 폭주(Exploding Gradients) 문제를 완전히 제거하지는 못하지만, 최적화 조건(Optimization Conditions)을 크게 개선한다.

초기의 ResNet 아키텍처는 두 가지 주요 잔차 블록 구성(Residual Block Configurations)을 도입하였다. 기본 잔차 블록(Basic Residual Block)은 일반적으로 두 개의 3×3 합성곱 계층으로 구성되며, ResNet-18과 ResNet-34에서 주로 사용된다. 이러한 상대적으로 간결한 아키텍처는 적절한 수준의 계산 요구량(Computational Requirements)으로 효과적인 특징 추출(Feature Extraction)을 제공하므로 처리 속도(Processing Speed)와 자원 효율성(Resource Efficiency)이 중요한 응용 분야에 적합하다.

ResNet-50, ResNet-101, ResNet-152를 포함하는 더욱 깊은 잔차 아키텍처(Residual Architectures)는 병목 잔차 블록(Bottleneck Residual Blocks)을 사용한다. 병목 블록(Bottleneck Block)은 일반적으로 채널 축소(Channel Reduction)를 위한 1×1 합성곱, 공간적 특징 추출(Spatial Feature Extraction)을 위한 3×3 합성곱, 채널 확장(Channel Expansion)을 위한 또 다른 1×1 합성곱으로 구성된다. 이러한 구성은 확장된 채널 차원에서 모든 공간적 합성곱(Spatial Convolutions)을 수행하는 방식과 비교하여 계산 복잡도(Computational Complexity)를 감소시킨다.

잔차 신경망은 일반적으로 합성곱 블록(Convolutional Blocks)을 여러 아키텍처 단계(Architectural Stages)로 구성한다. 초기 단계는 상대적으로 높은 해상도의 특징 맵(High-Resolution Feature Maps)에 대해 연산을 수행하고 기본적인 시각적 패턴(Visual Patterns)을 추출한다. 반면 후기 단계는 공간 해상도를 점진적으로 감소시키면서 채널 용량(Channel Capacity)을 증가시킨다. 이러한 계층적 구성(Hierarchical Organization)은 계산 및 메모리 요구량(Memory Requirements)을 제어하면서 신경망이 점차 추상화된 의미론적 표현(Semantic Representations)을 형성할 수 있도록 한다.

배치 정규화(Batch Normalization)는 중간 활성화 값(Intermediate Activations)을 정규화하고 학습 가능한 스케일링(Scaling) 및 이동(Shifting) 매개변수를 도입함으로써 기존 잔차 신경망 아키텍처에서 중요한 역할을 수행한다. 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수와 결합된 배치 정규화는 안정적인 최적화(Stable Optimization)를 지원한다. 후속 연구에서는 항등 정보 전달 경로(Identity Information Pathways)를 개선하기 위해 정규화와 활성화 연산을 합성곱 연산 이전에 배치하는 사전 활성화 잔차 블록(Pre-Activation Residual Blocks)을 도입하였다.

사후 활성화 잔차 블록(Post-Activation Residual Blocks)과 사전 활성화 잔차 블록(Pre-Activation Residual Blocks) 사이의 차이는 심층 아키텍처 내부의 정보 전파(Information Propagation)에 영향을 미친다. 초기의 사후 활성화 설계(Post-Activation Design)에서는 단축 분기와 잔차 분기를 결합한 이후에 비선형 활성화(Nonlinear Activation)를 적용한다. 반면 사전 활성화 아키텍처(Pre-Activation Architectures)는 연속적인 블록 사이에서 더욱 직접적인 항등 경로(Identity Pathway)를 유지하여 기울기 전달(Gradient Transmission)을 원활하게 하고 훨씬 더 깊은 신경망의 최적화를 지원한다.

잔차 학습은 특징 정제(Feature Refinement)에 대한 중요한 관점도 제공한다. 잔차 블록은 각 단계에서 이전에 학습된 표현을 완전히 대체하는 대신 기존 특징을 점진적으로 조정하고 풍부하게 만든다. 이러한 점진적 변환 메커니즘(Incremental Transformation Mechanism)은 서로 다른 신경망 깊이의 계층들이 상호 보완적인 정보(Complementary Information)를 제공할 수 있도록 한다. 이를 통해 모든 계층이 전체 입력 표현(Input Representation)을 재구성할 필요 없이 계층적 표현(Hierarchical Representations)을 형성할 수 있다.

잔차 신경망의 성공은 이미지 분류(Image Classification) 영역을 훨씬 넘어 다양한 분야로 확장되었다. ResNet 아키텍처는 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 인스턴스 분할(Instance Segmentation), 자세 추정(Pose Estimation), 의료 영상 분석(Medical Image Analysis)을 위한 특징 추출 백본(Feature Extraction Backbone)으로 널리 채택되었다. 중간 특징 맵(Intermediate Feature Maps)은 서로 다른 해상도에서 공간적 및 의미론적 정보를 제공하므로 잔차 아키텍처는 다중 스케일 특징 통합(Multiscale Feature Integration)과 전이 학습(Transfer Learning)에 특히 적합하다.

잔차 신경망은 다양한 장점에도 불구하고 신경망 깊이(Network Depth), 계산 복잡도(Computational Complexity), 메모리 소비량(Memory Consumption), 추론 지연 시간(Inference Latency) 사이의 실질적인 상충 관계(Trade-Offs)를 수반한다. 신경망의 깊이를 증가시키는 것이 반드시 더 높은 일반화 성능(Generalization Performance)이나 배포 성능(Deployment Performance)을 보장하는 것은 아니다. 따라서 실제 시스템에 적용할 잔차 아키텍처를 선택할 때는 병목 구성(Bottleneck Configurations), 채널 차원, 입력 해상도(Input Resolution), 수치 정밀도(Numerical Precision), 하드웨어 특화 최적화(Hardware-Specific Optimization)를 신중하게 고려해야 한다.

잔차 학습은 합성곱 신경망을 넘어 트랜스포머(Transformers), 생성 모델(Generative Models), 강화 학습 시스템(Reinforcement Learning Systems), 멀티모달 기반 모델(Multimodal Foundation Models)로 확장되는 범용적인 아키텍처 원리(General Architectural Principle)가 되었다. 잔차 학습의 핵심적인 기여는 점진적인 표현 정제(Progressive Representation Refinement)를 가능하게 하면서 정보 전달 경로(Information Pathways)와 기울기 전달 경로(Gradient Pathways)를 보존하는 것이다. 이러한 원리는 밀집 연결성(Dense Connectivity), 효율적인 신경망 아키텍처(Efficient Neural Architectures), 현대 딥러닝 시스템(Modern Deep Learning Systems)의 후속 혁신을 위한 기반을 확립하였다.

## 12.03 Dense and Efficient Networks

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

밀집 및 효율적 신경망(Dense and Efficient Neural Networks)은 합성곱 신경망(Convolutional Neural Networks, CNNs)의 특징 전파(Feature Propagation), 매개변수 활용(Parameter Utilization), 계산 효율성(Computational Efficiency)을 향상시키기 위한 노력에서 등장하였다. 잔차 신경망(Residual Networks)이 단축 연결(Shortcut Connections)의 장점을 입증한 이후, 후속 아키텍처는 대안적인 연결 패턴(Connectivity Patterns)과 경량 계산 연산(Lightweight Computational Operations)을 탐구하였다. 이러한 발전은 불필요한 계산 오버헤드(Computational Overhead)를 감소시키면서 강력한 시각적 표현(Visual Representations)을 형성할 수 있도록 하였다.

2017년 가오 황(Gao Huang)과 그의 동료들이 발표한 밀집 연결 합성곱 신경망(Densely Connected Convolutional Networks, DenseNets)은 밀집 블록(Dense Block) 내부의 각 계층이 모든 이전 계층으로부터 특징 맵(Feature Maps)을 전달받는 연결 패턴을 확립하였다. 기존의 순차적 아키텍처(Sequential Architectures)와 달리 DenseNet은 여러 신경망 깊이에 걸친 특징 재사용(Feature Reuse)을 명시적으로 장려하여 이후의 특징 추출(Feature Extraction) 과정에서 이전에 생성된 표현에 직접 접근할 수 있도록 한다.

잔차 연결성(Residual Connectivity)과 밀집 연결성(Dense Connectivity)의 근본적인 차이는 특징 통합 메커니즘(Feature Integration Mechanisms)에 있다. 잔차 신경망은 요소별 덧셈(Element-Wise Addition)을 통해 입력 특징과 학습된 변환을 결합하는 반면, 밀집 신경망(Dense Networks)은 채널 차원(Channel Dimension)을 따라 특징 맵을 연결(Concatenation)한다. 연결 연산은 개별 특징 표현(Feature Representations)을 보존하므로 이후 계층이 유사한 특징을 반복적으로 재구성하지 않고도 이전에 추출된 정보를 선택적으로 활용할 수 있도록 한다.

밀집 블록(Dense Block)은 직접적인 특징 연결(Feature Concatenation)을 통해 상호 연결된 여러 합성곱 계층(Convolutional Layers)으로 구성된다. 각 계층은 일반적으로 누적된 특징 맵에 배치 정규화(Batch Normalization), 비선형 활성화(Nonlinear Activation), 합성곱 변환(Convolutional Transformations)을 적용한다. 모든 계층이 블록 내부의 이전 계층 전체로부터 정보를 전달받기 때문에 밀집 연결성은 학습 과정에서 정보 전파(Information Propagation)와 기울기 전달(Gradient Transmission)을 원활하게 하는 다수의 짧은 계산 경로(Computational Pathways)를 형성한다.

성장률(Growth Rate)은 각 계층에서 생성되는 새로운 특징 채널(Feature Channels)의 수를 결정하는 DenseNet의 핵심 아키텍처 매개변수(Architectural Parameter)이다. 각 단계에서 대규모의 독립적인 특징 표현을 생성하는 대신, 개별 계층은 상대적으로 적은 수의 새로운 특징을 누적 표현(Accumulated Representation)에 추가한다. 이러한 설계는 상당한 표현 능력(Representational Capacity)을 유지하면서 매개변수 효율성(Parameter Efficiency)을 향상시키고 중복된 특징 추출(Redundant Feature Extraction)을 감소시킨다.

전이 계층(Transition Layers)은 연속적인 밀집 블록을 연결하고 특징 맵 차원의 증가를 제어한다. 이러한 계층은 일반적으로 채널 차원을 압축하기 위한 1×1 합성곱(1×1 Convolution)과 공간 해상도(Spatial Resolution)를 감소시키기 위한 평균 풀링(Average Pooling)을 사용한다. 밀집 연결성은 매개변수 효율성을 향상시킬 수 있지만, 특징 맵의 지속적인 누적은 활성화 메모리 소비량(Activation Memory Consumption)을 증가시킬 수 있으므로 학습 과정에서 신중한 구현과 메모리 관리(Memory Management)가 필요하다.

효율적 합성곱 아키텍처(Efficient Convolutional Architectures)는 인식 정확도(Recognition Accuracy), 계산 복잡도(Computational Complexity), 메모리 요구량(Memory Requirements), 추론 지연 시간(Inference Latency) 사이의 관계와 관련된 더욱 광범위한 문제를 해결한다. 기존의 합성곱 연산은 다수의 입력 및 출력 채널을 포함하는 고해상도 특징 맵(High-Resolution Feature Maps)을 처리할 때 높은 계산 비용을 요구할 수 있다. 따라서 경량 아키텍처(Lightweight Architectures)는 유용한 표현 능력을 유지하면서 산술 연산량(Arithmetic Operations)을 감소시키는 특수한 계산 구조(Computational Structures)를 도입한다.

MobileNet은 효율적인 특징 추출을 위한 핵심 메커니즘으로 깊이별 분리 합성곱(Depthwise Separable Convolution)을 도입하였다. 표준 합성곱(Standard Convolution)은 공간적 필터링(Spatial Filtering)과 채널 간 통합(Cross-Channel Integration)을 동시에 수행하는 반면, 깊이별 분리 합성곱은 이러한 연산을 별도의 단계로 분리한다. 깊이별 합성곱(Depthwise Convolution)은 각 입력 채널 내부의 공간 정보를 독립적으로 처리하며, 이후 점별 합성곱(Pointwise Convolution)이 여러 채널에 걸친 정보를 결합한다.

MobileNetV2는 역잔차 블록(Inverted Residual Blocks)과 선형 병목 구조(Linear Bottlenecks)를 통해 이러한 원리를 확장하였다. 축소된 채널 차원에서 공간적 처리를 수행하는 기존의 잔차 병목 구조(Residual Bottlenecks)와 달리, 역잔차 블록은 깊이별 합성곱을 적용하기 전에 먼저 채널 차원을 확장한다. 이후 선형 투영(Linear Projection)을 통해 확장된 표현을 압축함으로써 저차원 특징 공간(Low-Dimensional Feature Spaces)에서 비선형 활성화로 인해 손실될 수 있는 정보를 보존하는 데 도움을 준다.

MobileNetV3는 하드웨어 인식 신경망 아키텍처 탐색(Hardware-Aware Neural Architecture Search), 채널 어텐션 메커니즘(Channel Attention Mechanisms), 계산 효율적인 활성화 함수(Computationally Efficient Activation Functions)를 통합하였다. 압축 및 여기 모듈(Squeeze-and-Excitation Modules)은 전역 특징 정보(Global Feature Information)에 따라 채널 응답(Channel Responses)을 적응적으로 재조정하며, 하드 스위시(Hard-Swish)는 스위시 활성화 함수(Swish Activation Function)의 효율적인 근사 연산을 제공한다. 이러한 아키텍처 개선은 자원이 제한된 장치(Resource-Constrained Devices)에서 인식 정확도와 추론 지연 시간 사이의 균형을 향상시킨다.

ShuffleNet은 그룹 점별 합성곱(Grouped Pointwise Convolutions)과 채널 셔플링(Channel Shuffling)을 통해 효율적인 합성곱 처리를 수행하는 또 다른 접근 방식을 도입하였다. 그룹 합성곱(Grouped Convolution)은 채널 부분집합 사이의 연결성을 제한하여 계산 요구량을 감소시킨다. 채널 셔플링은 연속적인 계층 사이에서 특징 채널을 재구성함으로써 그룹 간 정보 교환(Information Exchange)을 가능하게 하고, 제한된 채널 연결성(Channel Connectivity)으로 인해 발생하는 표현상의 한계(Representational Limitations)를 완화한다.

EfficientNet은 신경망 깊이(Network Depth), 채널 너비(Channel Width), 입력 이미지 해상도(Input Image Resolution) 사이의 균형을 유지하기 위한 체계적인 접근 방식으로 복합 스케일링(Compound Scaling)을 도입하였다. 단일 아키텍처 차원을 독립적으로 증가시키는 대신, 복합 스케일링은 사전에 결정된 스케일링 계수(Scaling Coefficients)를 사용하여 각 차원의 확장을 조정한다. 이러한 방법론은 균형 잡힌 아키텍처 구조를 유지하면서 서로 다른 정확도 및 계산 비용 목표(Computational Cost Targets)를 달성하는 모델 제품군(Model Families)을 구축할 수 있도록 한다.

초기의 EfficientNet 아키텍처는 모바일 역병목 합성곱 블록(Mobile Inverted Bottleneck Convolutional Blocks, MBConv), 깊이별 분리 합성곱(Depthwise Separable Convolution), 압축 및 여기 메커니즘(Squeeze-and-Excitation Mechanisms)을 사용하였다. 이후 EfficientNetV2는 융합형 모바일 역병목 블록(Fused Mobile Inverted Bottleneck Blocks, Fused-MBConv)과 학습 인식 아키텍처 최적화(Training-Aware Architectural Optimization)를 도입하였다. 이러한 발전은 효율적인 신경망 설계가 매개변수의 수와 이론적 산술 복잡도(Theoretical Arithmetic Complexity)뿐만 아니라 학습 속도(Training Speed)와 하드웨어 활용률(Hardware Utilization)도 고려해야 함을 입증하였다.

효율적 신경망을 평가하기 위해서는 학습 가능한 매개변수(Trainable Parameters), 부동소수점 연산량(Floating-Point Operations, FLOPs), 곱셈 누산 연산량(Multiply-Accumulate Operations, MACs), 활성화 메모리(Activation Memory), 추론 지연 시간(Inference Latency), 처리량(Throughput), 에너지 소비량(Energy Consumption)을 포함한 다양한 성능 지표(Performance Indicators)를 고려해야 한다. 메모리 접근 패턴(Memory Access Patterns), 연산자 지원(Operator Support), 하드웨어 병렬성(Hardware Parallelism)이 실제 성능에 영향을 미치므로 이론적인 계산 복잡도의 감소가 반드시 실행 속도의 비례적인 향상으로 이어지는 것은 아니다.

밀집 및 효율적 신경망은 모바일 컴퓨터 비전(Mobile Computer Vision), 자율 로봇공학(Autonomous Robotics), 임베디드 인지(Embedded Perception), 산업 검사 시스템(Industrial Inspection Systems)을 위한 중요한 아키텍처 기반이 되었다. 밀집 연결성은 특징 재사용(Feature Reuse)과 기울기 전파(Gradient Propagation)를 강조하는 반면, 경량 합성곱 설계(Lightweight Convolutional Designs)는 계산 효율성과 배포 실용성(Deployment Practicality)을 우선적으로 고려한다. 이러한 상호 보완적인 원리는 현대적 합성곱 신경망 설계(Modern CNN Designs), 하드웨어 인식 최적화(Hardware-Aware Optimization), 자원 효율적 딥러닝 시스템(Resource-Efficient Deep Learning Systems)의 발전에 지속적으로 영향을 미치고 있다.

## 12.04 Modern CNN Designs

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

현대적 합성곱 신경망 설계(Modern Convolutional Neural Network Designs)는 고전적 합성곱 신경망(Classical CNNs), 잔차 신경망(Residual Networks), 효율적 합성곱 아키텍처(Efficient Convolutional Architectures)가 확립한 아키텍처 원리를 확장한다. 현대적 설계는 표현 능력(Representational Capacity), 계산 효율성(Computational Efficiency), 학습 안정성(Training Stability), 배포 성능(Deployment Performance)의 통합적 최적화를 강조한다. 단순히 신경망의 깊이를 증가시키는 대신 현대적 아키텍처는 특수화된 연산(Specialized Operations)과 개선된 구조적 구성(Structural Configurations)을 통합한다.

현대적 합성곱 신경망의 발전은 수작업으로 설계된 순차적 아키텍처(Sequential Architectures)에서 체계적으로 최적화된 계산 블록(Computational Blocks)으로의 전환을 반영한다. 신경망 설계자는 커널 차원(Kernel Dimensions), 채널 확장 비율(Channel Expansion Ratios), 정규화 전략(Normalization Strategies), 활성화 함수(Activation Functions), 연결 패턴(Connectivity Patterns)을 상호 의존적인 아키텍처 변수(Architectural Variables)로 고려한다. 이러한 구성 요소는 계산 및 메모리 요구량을 제어하면서 정보 전파(Information Propagation)와 특징 추출(Feature Extraction)을 향상시키도록 선택된다.

ConvNeXt는 비전 트랜스포머(Vision Transformers)에서 얻은 통찰을 활용하여 기존 합성곱 아키텍처를 현대화한 중요한 사례이다. 2022년에 발표된 ConvNeXt는 단계 구성(Stage Configurations), 합성곱 커널 크기(Convolutional Kernel Sizes), 정규화 방법(Normalization Methods), 활성화 함수(Activation Functions)의 변경을 통해 기존 잔차 신경망을 재설계하였다. 이러한 성능은 순수 합성곱 아키텍처(Purely Convolutional Architectures)가 트랜스포머 기반 시각 인식 시스템(Transformer-Based Visual Recognition Systems)과 비교하여 여전히 경쟁력을 유지할 수 있음을 입증하였다.

ConvNeXt의 중요한 특성은 일반적으로 7×7 크기의 대형 깊이별 합성곱 커널(Large Depthwise Convolutional Kernels)을 사용한다는 것이다. 더 큰 커널은 공간적 수용 영역(Spatial Receptive Field)을 확장하여 개별 계층이 더욱 광범위한 문맥 정보(Contextual Information)를 통합할 수 있도록 한다. 깊이별 합성곱(Depthwise Convolution)은 커널 크기의 증가에 따른 계산 오버헤드(Computational Overhead)를 제한하며, 점별 변환(Pointwise Transformations)은 특징 채널(Feature Channels) 전반에 걸쳐 효과적인 정보 통합(Information Integration)을 제공한다.

현대적 합성곱 블록(Modern Convolutional Blocks)은 비선형 특징 변환(Nonlinear Feature Transformations)을 적용하기 전에 채널 차원(Channel Dimensions)을 확장하고, 이후 해당 표현을 저차원 공간(Lower-Dimensional Space)으로 투영하는 역병목 구조(Inverted Bottleneck Structures)를 자주 채택한다. 이러한 설계는 공간 정보 처리(Spatial Information Processing)와 채널별 특징 변환(Channel-Wise Feature Transformation)을 분리한다. 이러한 아키텍처상의 분리(Architectural Separation)는 유연성을 향상시키고 서로 다른 신경망 단계에서 계산 자원(Computational Resources)을 더욱 효과적으로 활용할 수 있도록 한다.

정규화 및 활성화 전략(Normalization and Activation Strategies)도 현대적 합성곱 신경망 아키텍처에서 크게 발전하였다. 일부 합성곱 설계에서는 기존 배치 정규화(Batch Normalization)의 대안으로 계층 정규화(Layer Normalization)를 채택하여 배치 수준 통계(Batch-Level Statistics)에 대한 의존도를 감소시킨다. GELU와 SiLU 같은 활성화 함수는 부드러운 비선형 변환(Smooth Nonlinear Transformations)을 제공하며, 신중하게 배치된 정규화 계층(Normalization Layers)은 안정적인 최적화(Stable Optimization)와 효과적인 기울기 전파(Gradient Propagation)를 지원한다.

대형 커널 합성곱(Large-Kernel Convolution)은 장거리 공간적 관계(Long-Range Spatial Relationships)를 포착하기 위한 중요한 아키텍처 전략으로 다시 등장하였다. RepLKNet과 같은 아키텍처는 고전적 합성곱 신경망에서 전통적으로 사용되었던 커널보다 훨씬 큰 합성곱 커널을 사용한다. 이러한 설계는 심층 계층 적층(Deep Layer Stacking)이나 계산 비용이 높은 전역 어텐션 메커니즘(Global Attention Mechanisms)에만 의존하지 않고 확장된 수용 영역(Expanded Receptive Fields)을 통해 문맥 이해(Contextual Understanding)를 향상시키는 방법을 탐구한다.

구조적 재매개변수화(Structural Reparameterization)는 현대적 합성곱 신경망 최적화를 위한 또 다른 중요한 접근 방식이다. RepVGG와 같은 아키텍처는 최적화와 표현 유연성(Representational Flexibility)을 향상시키기 위해 학습 과정에서 여러 계산 분기(Computational Branches)를 사용한다. 학습이 완료된 이후에는 서로 호환되는 합성곱 및 정규화 분기(Convolutional and Normalization Branches)를 수학적으로 더욱 단순한 합성곱 연산으로 통합한다. 이를 통해 의도된 추론 함수(Inference Function)를 변경하지 않으면서 아키텍처 복잡도(Architectural Complexity)를 감소시키고 배포 효율성(Deployment Efficiency)을 향상시킨다.

어텐션 메커니즘(Attention Mechanisms)은 적응형 특징 선택(Adaptive Feature Selection)을 향상시키기 위해 합성곱 아키텍처에 점차 통합되고 있다. 채널 어텐션(Channel Attention)은 상대적 중요도에 따라 특징 채널을 재조정하며, 공간 어텐션(Spatial Attention)은 특징 맵(Feature Maps) 내부에서 유용한 정보를 포함하는 영역을 강조한다. 압축 및 여기(Squeeze-and-Excitation)와 같은 경량 메커니즘(Lightweight Mechanisms)은 전역 자기 어텐션(Global Self-Attention)의 전체적인 계산 복잡도를 도입하지 않고도 합성곱 신경망이 전역 문맥 정보(Global Contextual Information)를 통합할 수 있도록 한다.

하이브리드 합성곱 아키텍처(Hybrid Convolutional Architectures)는 상호 보완적인 표현 특성(Complementary Representational Properties)을 활용하기 위해 합성곱 연산과 트랜스포머 기반 어텐션 메커니즘(Transformer-Based Attention Mechanisms)을 결합한다. 합성곱은 지역 연결성(Local Connectivity)과 매개변수 공유(Parameter Sharing)에 관련된 강력한 귀납적 편향(Inductive Biases)을 제공하는 반면, 어텐션은 서로 멀리 떨어진 입력 영역 사이의 유연한 상호작용(Flexible Interactions)을 가능하게 한다. CoAtNet과 MaxViT와 같은 아키텍처는 지역적 특징 추출(Local Feature Extraction)과 더욱 광범위한 문맥 모델링(Contextual Modeling)을 통합하는 다양한 접근 방식을 보여준다.

다중 스케일 표현 학습(Multiscale Representation Learning)은 현대적 합성곱 신경망 설계에서 여전히 핵심적인 고려 사항이다. 계층적 아키텍처(Hierarchical Architectures)는 단계적으로 서로 다른 공간 해상도(Spatial Resolutions)를 가지는 특징 맵을 생성하여 세밀한 구조적 정보(Fine-Grained Structural Information)와 고수준 의미론적 표현(High-Level Semantic Representations)을 모두 추출할 수 있도록 한다. 특징 피라미드 메커니즘(Feature Pyramid Mechanisms)은 이러한 해상도 전반에 걸친 정보를 통합하여 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 정밀한 공간 이해(Spatial Understanding)가 필요한 기타 작업을 지원한다.

현대적 학습 방법론(Modern Training Methodologies)은 합성곱 아키텍처의 효과적인 성능에 상당한 기여를 한다. 고급 데이터 증강(Advanced Data Augmentation), 확률적 깊이(Stochastic Depth), 레이블 평활화(Label Smoothing), 적응형 최적화(Adaptive Optimization), 학습률 스케줄링(Learning Rate Scheduling)은 일반화 성능(Generalization Performance)과 학습 안정성을 향상시킬 수 있다. 자기지도 사전학습(Self-Supervised Pretraining)과 지식 증류(Knowledge Distillation)는 합성곱 신경망이 대규모 데이터세트와 더욱 강력한 교사 모델(Teacher Models)로부터 전이 가능한 표현(Transferable Representations)을 획득할 수 있도록 한다.

합성곱 신경망이 다양한 계산 플랫폼(Computational Platforms)에 배포됨에 따라 하드웨어 인식 아키텍처 설계(Hardware-Aware Architectural Design)의 중요성이 더욱 증가하고 있다. 그래픽 처리 장치(Graphics Processing Units, GPUs), 신경망 처리 장치(Neural Processing Units, NPUs), 임베디드 가속기(Embedded Accelerators)는 메모리 대역폭(Memory Bandwidth), 연산자 지원(Operator Support), 병렬 실행(Parallel Execution) 측면에서 서로 다른 특성을 나타낸다. 따라서 아키텍처 효율성(Architectural Efficiency)은 이론적 연산량(Theoretical Operation Counts)뿐만 아니라 실제 측정된 지연 시간(Latency), 처리량(Throughput), 메모리 소비량(Memory Consumption), 에너지 효율성(Energy Efficiency)을 통해 평가되어야 한다.

현대적 합성곱 아키텍처는 양자화(Quantization), 구조적 가지치기(Structured Pruning), 연산자 융합(Operator Fusion), 혼합 정밀도 연산(Mixed-Precision Computation)과 같은 배포 지향 최적화 기법(Deployment-Oriented Optimization Techniques)도 통합한다. 이러한 기법은 예측 정확도(Predictive Accuracy)를 최대한 유지하면서 모델 저장 공간 요구량(Model Storage Requirements), 계산 오버헤드(Computational Overhead), 메모리 트래픽(Memory Traffic)을 감소시킨다. 이러한 기법의 효과는 아키텍처 호환성(Architectural Compatibility), 수치적 민감도(Numerical Sensitivity), 대상 하드웨어의 성능 및 기능(Target Hardware Capabilities), 목표 응용 분야의 특성에 따라 달라진다.

현대적 합성곱 신경망의 지속적인 발전은 트랜스포머 아키텍처(Transformer Architectures)의 급속한 확장에도 불구하고 합성곱이 여전히 강력한 계산 기반(Computational Foundation)임을 보여준다. 지역적 특징 추출(Local Feature Extraction), 계층적 표현 학습(Hierarchical Representation Learning), 대규모 수용 영역(Large Receptive Fields), 적응형 어텐션(Adaptive Attention), 하드웨어 인식 최적화(Hardware-Aware Optimization)는 상호 보완적인 설계 원리(Complementary Design Principles)를 제공한다. 이러한 원리의 통합은 컴퓨터 비전(Computer Vision), 자율 로봇공학(Autonomous Robotics), 산업 검사(Industrial Inspection), 새롭게 부상하는 물리적 인공지능(Physical AI) 응용 분야 전반에서 확장 가능하고 효율적인 인지 시스템(Scalable and Efficient Perception Systems)의 구축을 지원한다.

## 12.05 CNN Applications

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

합성곱 신경망(Convolutional Neural Networks, CNNs)은 공간적 및 시간적 구조를 가진 정보를 처리하는 인공지능 시스템(Artificial Intelligence Systems)의 핵심 구성 요소가 되었다. 계층적 특징(Hierarchical Features)을 자동으로 추출하는 능력은 시각 인식(Visual Recognition), 신호 분석(Signal Analysis), 환경 인지(Environmental Perception)에서 특히 효과적이다. 합성곱 신경망의 응용 분야는 소비자 가전(Consumer Electronics), 의료(Healthcare), 제조(Manufacturing), 교통(Transportation), 자율 로봇공학(Autonomous Robotics), 과학 연구(Scientific Research) 전반에 걸쳐 확장되고 있다.

이미지 분류(Image Classification)는 합성곱 신경망의 가장 대표적인 응용 분야 중 하나이다. 분류 모델(Classification Model)은 입력 이미지를 처리하고 해당 이미지가 사전에 정의된 범주(Predefined Categories)에 속할 확률을 추정한다. 합성곱 계층(Convolutional Layers)은 시각적 특성(Visual Characteristics)을 점진적으로 추출하며, 분류 계층(Classification Layers)은 생성된 표현을 해석한다. 주요 응용 분야에는 제품 분류(Product Categorization), 생물 종 식별(Species Identification), 문서 분류(Document Classification), 자동화된 콘텐츠 구성(Automated Content Organization)이 포함된다.

객체 검출(Object Detection)은 이미지 내부에 존재하는 객체의 범주와 공간적 위치(Spatial Locations)를 모두 식별함으로써 이미지 분류의 기능을 확장한다. Faster R-CNN, SSD 및 초기 YOLO 모델과 같은 합성곱 신경망 기반 검출 아키텍처(Detection Architectures)는 합성곱 특징 추출(Convolutional Feature Extraction)을 분류(Classification) 및 경계 상자 회귀(Bounding Box Regression)와 결합한다. 이러한 시스템은 실시간 환경 인지(Real-Time Environmental Perception), 교통 모니터링(Traffic Monitoring), 물류창고 자동화(Warehouse Automation), 산업 안전(Industrial Safety) 응용 분야를 지원한다.

의미론적 분할(Semantic Segmentation)은 입력 이미지의 각 픽셀에 의미론적 범주(Semantic Category)를 할당하여 공간적 구조(Spatial Structures)에 대한 세밀한 이해를 제공한다. 합성곱 인코더-디코더 아키텍처(Convolutional Encoder-Decoder Architectures)는 문맥 정보(Contextual Information)를 점진적으로 추출하고 공간적으로 세밀한 예측 결과를 복원한다. U-Net과 DeepLab 같은 신경망은 의료 영상(Medical Imaging), 자율주행(Autonomous Driving), 농업 모니터링(Agricultural Monitoring), 로봇 인지(Robotic Perception)에서 합성곱 신경망 기반 분할의 효과를 입증하였다.

인스턴스 분할(Instance Segmentation)은 동일한 의미론적 범주에 속하는 개별 객체를 구분함으로써 의미론적 분할의 기능을 더욱 확장한다. Mask R-CNN과 같은 합성곱 신경망 기반 아키텍처는 분류 및 위치 추정 예측(Localization Predictions)과 함께 객체별 분할 마스크(Object-Specific Segmentation Masks)를 생성한다. 이러한 능력은 로봇 조작(Robotic Manipulation), 자동화된 재고 관리(Automated Inventory Management), 생물학적 세포 분석(Biological Cell Analysis), 객체가 서로 중첩되는 환경에서 특히 중요하다.

의료 영상 분석(Medical Image Analysis)은 합성곱 신경망의 중요한 응용 분야이다. 합성곱 신경망은 방사선 영상(Radiographic Images), 컴퓨터 단층촬영 영상(Computed Tomography Scans, CT), 자기공명영상(Magnetic Resonance Images, MRI), 현미경 조직 표본(Microscopic Tissue Samples)을 처리하여 잠재적으로 비정상적인 구조를 식별한다. 주요 응용 분야에는 병변 검출(Lesion Detection), 해부학적 분할(Anatomical Segmentation), 질병 분류(Disease Classification), 정량적 영상 분석(Quantitative Image Analysis)이 포함된다. 신뢰성 높은 의료 의사결정 지원(Medical Decision Support)을 보장하기 위해서는 임상적 검증(Clinical Validation)이 필수적이다.

산업 검사 시스템(Industrial Inspection Systems)은 제조 결함(Manufacturing Defects), 표면 이상(Surface Abnormalities), 치수 불일치(Dimensional Inconsistencies), 조립 오류(Assembly Errors)를 검출하기 위해 합성곱 신경망을 활용한다. 합성곱 신경망 기반 특징 추출은 기존의 영상 처리 알고리즘(Conventional Image Processing Algorithms)으로 특성을 정의하기 어려운 미세한 시각적 패턴(Subtle Visual Patterns)을 식별할 수 있다. 이상 탐지(Anomaly Detection) 및 분할 기법(Segmentation Methods)과 결합된 이러한 시스템은 자동화된 품질 관리(Automated Quality Control)와 일관된 제조 검사(Manufacturing Inspection)를 지원한다.

자율주행 차량(Autonomous Vehicles)은 환경 인지 시스템(Environmental Perception Systems)의 중요한 구성 요소로 합성곱 신경망을 활용한다. 합성곱 신경망은 차량(Vehicles), 보행자(Pedestrians), 교통 표지판(Traffic Signs), 차선 표시(Lane Markings), 도로 경계(Road Boundaries)와 관련된 시각 정보를 추출한다. 다중 스케일 특징 표현(Multiscale Feature Representations)은 서로 다른 거리에 위치한 객체의 검출을 지원한다. 레이더(Radar), 라이다(LiDAR), 시간적 처리(Temporal Processing), 센서 융합(Sensor Fusion)과의 통합은 개별 카메라 관측을 넘어 더욱 향상된 환경 이해(Environmental Understanding)를 가능하게 한다.

자율 이동 로봇(Autonomous Mobile Robots, AMRs)은 장애물 검출(Obstacle Detection), 지형 분류(Terrain Classification), 의미론적 매핑(Semantic Mapping), 시각적 위치 추정(Visual Localization), 주행 가능성 추정(Traversability Estimation)을 위해 합성곱 아키텍처를 활용한다. 합성곱 신경망 기반 인지 모듈(Perception Modules)은 원시 카메라 측정값(Raw Camera Measurements)을 구조화된 환경 표현(Structured Environmental Representations)으로 변환하여 항법(Navigation)과 의사결정(Decision-Making)을 지원한다. 효율적 아키텍처(Efficient Architectures)는 임베디드 컴퓨팅(Embedded Computing) 및 에너지 제약(Energy Constraints) 조건에서 신속한 인지 성능을 유지하는 데 특히 중요하다.

로봇 조작 시스템(Robotic Manipulation Systems)은 객체의 위치(Object Positions), 방향(Orientations), 파지 구성(Grasping Configurations), 상호작용 영역(Interaction Regions)을 추정하기 위해 합성곱 신경망을 활용한다. 시각적 특징 맵(Visual Feature Maps)은 적절한 조작 행동(Manipulation Actions)을 선택하는 데 필요한 공간 정보를 제공한다. 합성곱 신경망 기반 표현은 깊이 측정(Depth Measurements), 촉각 센싱(Tactile Sensing), 강화 학습(Reinforcement Learning)과 통합되어 복잡하고 불확실한 환경에서 조작 성능(Manipulation Performance)을 향상시킬 수 있다.

합성곱 신경망은 1차원 합성곱(One-Dimensional Convolution)을 통해 시계열 신호 처리(Temporal Signal Processing)에도 널리 적용된다. 오디오 인식(Audio Recognition), 진동 분석(Vibration Analysis), 생리학적 신호 모니터링(Physiological Signal Monitoring), 산업 설비 진단(Industrial Equipment Diagnostics)은 지역적 시간 패턴(Localized Temporal Patterns)의 추출을 통해 성능을 향상시킬 수 있다. 측정 데이터로부터 특징적인 신호 구조(Characteristic Signal Structures)를 직접 학습함으로써 합성곱 신경망은 이벤트 인식(Event Recognition), 고장 분류(Fault Classification), 예지 정비(Predictive Maintenance) 응용 분야를 지원할 수 있다.

3차원 합성곱 신경망(Three-Dimensional Convolutional Neural Networks, 3D CNNs)은 기존의 공간적 처리를 체적 영역(Volumetric Domains)과 시공간적 영역(Spatiotemporal Domains)으로 확장한다. 이러한 아키텍처는 비디오 프레임(Video Frames), 의료 영상 볼륨(Medical Image Volumes), 복셀화된 3차원 환경(Voxelized Three-Dimensional Environments) 전반에 걸친 관계를 포착한다. 주요 응용 분야에는 인간 행동 인식(Human Action Recognition), 체적 분할(Volumetric Segmentation), 3차원 장면 이해(Three-Dimensional Scene Understanding)가 포함된다. 증가하는 계산 및 메모리 요구량은 특수화된 아키텍처 최적화(Specialized Architectural Optimization)의 필요성을 높인다.

원격 탐사(Remote Sensing)와 농업 지능(Agricultural Intelligence)은 위성 영상(Satellite Imagery), 항공 사진(Aerial Photographs), 다중 분광 센서 측정값(Multispectral Sensor Measurements)에 대한 합성곱 신경망 기반 분석을 통해 발전하고 있다. 합성곱 모델(Convolutional Models)은 토지 피복 범주(Land Cover Categories), 식생 상태(Vegetation Conditions), 기반 시설 변화(Infrastructure Changes), 환경 이상(Environmental Abnormalities)을 식별한다. 다중 스케일 특징 추출(Multiscale Feature Extraction)은 개별 식물과 건물에서부터 광범위한 농업 및 도시 지역에 이르는 다양한 지리적 구조(Geographic Structures)를 처리할 수 있도록 한다.

엣지 인공지능(Edge AI) 응용 분야에서는 임베디드 장치(Embedded Devices)에서 직접 추론(Inference)을 수행하기 위해 경량 합성곱 아키텍처(Lightweight Convolutional Architectures)를 점차 확대하여 활용하고 있다. MobileNet, ShuffleNet, EfficientNet은 높은 계산 비용을 요구하는 기존 신경망의 대안을 제공한다. 양자화(Quantization), 연산자 융합(Operator Fusion), 하드웨어 특화 가속(Hardware-Specific Acceleration)은 배포 효율성(Deployment Efficiency)을 더욱 향상시킨다. 실제 구현에서는 예측 정확도(Predictive Accuracy), 추론 지연 시간(Inference Latency), 메모리 소비량(Memory Consumption), 에너지 사용량(Energy Usage) 사이의 균형을 유지해야 한다.

전이 학습(Transfer Learning)은 특정 도메인에 특화된 학습 데이터(Domain-Specific Training Data)가 제한적인 상황에서 합성곱 신경망 응용의 실용성을 크게 향상시킨다. 사전학습된 합성곱 백본(Pretrained Convolutional Backbones)은 미세 조정(Fine-Tuning) 또는 특징 추출(Feature Extraction)을 통해 새로운 작업에 적응할 수 있는 재사용 가능한 특징 표현(Reusable Feature Representations)을 제공한다. 그러나 사전학습 데이터와 실제 배포 환경 사이의 차이는 도메인 변화(Domain Shift)를 발생시킬 수 있으므로 대표성 있는 검증 데이터세트(Representative Validation Datasets)와 적절한 적응 전략(Adaptation Strategies)이 필요하다.

합성곱 신경망 응용의 신뢰성(Reliability)은 데이터 품질(Data Quality), 환경적 변동성(Environmental Variability), 모델 강건성(Model Robustness), 운영 모니터링(Operational Monitoring)에 따라 달라진다. 조명(Illumination), 센서 특성(Sensor Characteristics), 객체 외형(Object Appearance), 환경 조건(Environmental Conditions)의 변화는 예측 성능(Predictive Performance)을 저하시킬 수 있다. 따라서 현대의 합성곱 신경망 기반 시스템은 불확실성 추정(Uncertainty Estimation), 지속적 평가(Continuous Evaluation), 멀티모달 인지(Multimodal Perception), 배포 최적화(Deployment Optimization)를 통합하며, 확장 가능한 물리적 인공지능 시스템(Scalable Physical AI Systems)을 위한 중요한 계산 기반(Computational Foundation)을 확립하고 있다.
