**Volume 00.02. Modern Deep Learning**

# 09. Optimization

## 09.00 Gradient Descent

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

경사 하강법(Gradient Descent)은 반복적인 매개변수 조정(Parameter Adjustment)을 통해 기계학습(Machine Learning) 및 심층학습(Deep Learning) 모델의 성능을 향상시키는 기본적인 최적화 알고리즘(Optimization Algorithm)이다. 주요 목적은 모델의 예측 결과와 목표 결과 사이의 차이를 측정하는 손실 함수(Loss Function)를 최소화하는 것이다. 손실이 가장 빠르게 증가하는 방향을 계산하고 그 반대 방향으로 이동함으로써 경사 하강법은 점진적으로 더 나은 매개변수 구성(Parameter Configuration)을 탐색한다.

경사 하강법의 수학적 기반은 미분학(Differential Calculus)과 수치 최적화(Numerical Optimization)에 있다. 기울기(Gradient)는 함수가 각각의 매개변수에 대해 어떻게 변화하는지를 나타내는 편미분(Partial Derivative)의 벡터(Vector)이다. 신경망(Neural Network)에서 이러한 매개변수는 일반적으로 가중치(Weight)와 편향(Bias)을 포함한다. 음의 기울기(Negative Gradient)는 표준 유클리드 기하학(Euclidean Geometry)에서 손실 함수가 국소적으로 가장 빠르게 감소하는 방향을 제공한다.

최적화 과정(Optimization Process)은 무작위로 초기화되거나 사전 학습 모델(Pretrained Model)에서 획득한 초기 매개변수 집합으로부터 시작된다. 각 반복(Iteration)에서 모델은 순전파(Forward Pass)를 수행하여 예측 결과를 생성하고 이에 해당하는 손실을 계산한다. 이후 역전파(Backpropagation)는 학습 가능한 매개변수(Trainable Parameter)에 대한 손실의 기울기를 계산하여 다음 최적화 단계(Optimization Step)를 수행하는 데 필요한 수학적 정보를 제공한다.

경사 하강법의 기본 갱신 규칙(Update Rule)은 현재 매개변수 값에서 기울기와 학습률(Learning Rate)을 곱한 값을 빼는 것이다. 학습률은 각 최적화 단계의 이동 크기를 결정하며 학습 안정성(Training Stability)과 수렴 속도(Convergence Speed)에 직접적인 영향을 미친다. 충분히 작은 학습률은 매개변수가 최솟값을 향해 점진적으로 이동하도록 하지만, 지나치게 큰 학습률은 진동(Oscillation), 초과 이동(Overshooting) 또는 수치적 발산(Numerical Divergence)을 발생시킬 수 있다.

손실 지형(Loss Landscape)은 경사 하강법에 대한 기하학적 해석(Geometric Interpretation)을 제공한다. 가능한 각각의 매개변수 구성은 다차원 공간(Multidimensional Space) 내의 특정 위치에 대응하며, 손실 함수는 해당 위치의 높이를 정의한다. 경사 하강법은 더 낮은 높이를 향해 반복적으로 이동하면서 이러한 지형을 탐색한다. 이러한 해석은 2차원 또는 3차원 공간에서 직관적이지만, 현대의 신경망은 매우 높은 차원의 매개변수 공간(High-Dimensional Parameter Space)에서 동작한다.

경사 하강법의 수렴 특성(Convergence Behavior)은 목적 함수(Objective Function)의 수학적 특성에 따라 달라진다. 미분 가능한 볼록 함수(Differentiable Convex Function)의 경우 적절한 학습률을 사용하면 특정 조건에서 전역 최솟값(Global Minimum)으로 수렴할 수 있다. 강한 볼록성(Strong Convexity)과 평활성(Smoothness)을 갖는 함수는 더욱 강력한 수렴 보장(Convergence Guarantee)을 제공한다. 그러나 심층 신경망(Deep Neural Network)은 일반적으로 매개변수 간의 복잡한 상호작용과 수많은 정지점(Stationary Point)을 포함하는 비볼록 목적 함수(Nonconvex Objective Function)를 가진다.

지역 최솟값(Local Minimum), 안장점(Saddle Point), 평탄 영역(Flat Region)은 비볼록 최적화 지형(Nonconvex Optimization Landscape)의 중요한 특성을 나타낸다. 지역 최솟값에서는 인접한 매개변수 구성이 동일하거나 더 높은 손실 값을 생성한다. 안장점은 방향에 따라 서로 다른 곡률(Curvature) 특성을 나타내며, 평탄 영역은 상대적으로 작은 기울기를 가진다. 이러한 구조는 최적화 속도를 저하시킬 수 있으므로 기울기의 크기(Gradient Magnitude)만으로 모델이 바람직한 해에 도달했는지를 판단하기는 어렵다.

배치 경사 하강법(Batch Gradient Descent)은 매개변수를 갱신하기 전에 전체 학습 데이터셋(Training Dataset)을 사용하여 기울기를 계산한다. 이러한 접근법은 추가적인 무작위성(Randomness)이 없다고 가정할 때 고정된 목적 함수와 매개변수 구성에 대해 결정론적 기울기(Deterministic Gradient)를 제공한다. 전체 배치 최적화(Full-Batch Optimization)는 상대적으로 작은 데이터셋에서 효과적일 수 있지만, 학습 데이터셋이 수백만 또는 수십억 개의 개별 관측값을 포함하는 경우 계산 비용(Computational Cost)이 크게 증가한다.

확률적 경사 하강법(Stochastic Gradient Descent)은 개별 학습 샘플을 기반으로 기울기를 추정함으로써 이러한 계산상의 한계를 해결하며, 미니배치 경사 하강법(Mini-Batch Gradient Descent)은 소규모 샘플 집합을 사용한다. 미니배치 처리(Mini-Batch Processing)는 계산 효율성(Computational Efficiency)과 기울기 추정 정확도(Gradient Estimation Accuracy) 사이에서 실용적인 균형을 제공한다. 또한 그래픽 처리 장치(Graphics Processing Unit, GPU)와 기타 인공지능 가속기(AI Accelerator)에서 병렬 실행(Parallel Execution)을 가능하게 하여 현대 심층학습에서 기울기 기반 최적화(Gradient-Based Optimization)를 실용적으로 구현할 수 있도록 한다.

손실 지형의 곡률(Curvature)은 경사 하강법의 성능에 상당한 영향을 미친다. 매개변수 차원에 따라 곡률이 크게 달라지는 경우 최적화는 완만한 방향에서 느리게 진행되는 동시에 가파른 방향에서 진동할 수 있다. 이러한 상태는 불량한 수치적 조건(Numerical Conditioning)과 관련된다. 적절한 특성 스케일링(Feature Scaling), 정규화(Normalization), 매개변수 초기화(Parameter Initialization), 전처리 조건화(Preconditioning)는 최적화의 기하학적 특성을 개선하고 수렴 속도를 향상시킬 수 있다.

경사 하강법은 신경망 아키텍처(Neural Network Architecture) 전반의 기울기 흐름(Gradient Flow)과도 밀접하게 상호작용한다. 매우 깊은 신경망에서는 기울기가 연속적인 계층을 통해 역방향으로 전파되는 과정에서 지나치게 작아지거나 커질 수 있다. 기울기 소실(Vanishing Gradient)은 매개변수 갱신을 제한하는 반면, 기울기 폭주(Exploding Gradient)는 학습을 불안정하게 만들 수 있다. 잔차 연결(Residual Connection), 적절한 활성화 함수(Activation Function), 정규화 기법(Normalization Technique), 기울기 절단(Gradient Clipping)은 더욱 안정적인 최적화 특성을 유지하는 데 도움을 준다.

최적화(Optimization)와 일반화(Generalization) 사이의 관계는 심층학습에서 특히 중요하다. 학습 손실(Training Loss)을 최소화한다고 해서 이전에 관측하지 않은 데이터에 대한 정확한 예측이 반드시 보장되는 것은 아니다. 경사 하강법과 그 확률적 변형 알고리즘은 가능한 수많은 매개변수 구성 중 특정한 해를 선호함으로써 암묵적 정칙화(Implicit Regularization) 특성을 나타낼 수 있다. 그러나 이러한 효과는 모델 아키텍처(Model Architecture), 데이터 분포(Data Distribution), 초기화(Initialization), 최적화 과정의 특성에 따라 달라진다.

경사 하강법의 실질적인 구현은 파이토치(PyTorch), 텐서플로(TensorFlow), JAX와 같은 자동 미분 프레임워크(Automatic Differentiation Framework)에 의존한다. 이러한 프레임워크는 계산 그래프(Computational Graph)를 통해 기울기를 계산하고 학습 가능한 매개변수를 효율적으로 갱신하는 메커니즘을 제공한다. 엔지니어는 학습 손실, 검증 성능(Validation Performance), 기울기 노름(Gradient Norm), 매개변수 갱신 크기(Parameter Update Magnitude), 수치적 안정성(Numerical Stability)을 모니터링하여 최적화 문제를 식별하고 적절한 종료 조건(Stopping Condition)을 결정한다.

경사 하강법은 모멘텀 기반 방법(Momentum-Based Method), AdaGrad, RMSProp, Adam, AdamW를 포함하는 더욱 발전된 최적화 알고리즘의 개념적 기반(Conceptual Foundation)을 제공한다. 이러한 알고리즘은 과거 기울기(Historical Gradient), 매개변수별 적응형 학습률(Adaptive Parameter-Specific Learning Rate) 또는 추가적인 정칙화 전략(Regularization Strategy)을 통합하여 기본적인 갱신 메커니즘을 수정한다. 이러한 알고리즘의 발전은 특히 복잡하고 수치적 조건이 불량한 최적화 지형에서 기존 경사 하강법이 가지는 한계를 해결한다.

현대 인공지능 시스템(Artificial Intelligence System)에서 경사 하강법은 합성곱 신경망(Convolutional Neural Network, CNN), 트랜스포머(Transformer), 기반 모델(Foundation Model), 다중모달 아키텍처(Multimodal Architecture), 미분 가능한 로봇 학습 시스템(Differentiable Robotic Learning System)의 학습에 필수적인 역할을 수행한다. 그 기본 원리는 수학적 최적화(Mathematical Optimization)와 실질적인 표현 학습(Representation Learning)을 연결한다. 따라서 경사 하강법에 대한 이해는 확률적 최적화(Stochastic Optimization), 적응형 방법(Adaptive Method), 학습률 스케줄(Learning Rate Schedule), 대규모 학습(Large-Scale Training), 고급 최적화 과제(Advanced Optimization Challenge)를 학습하기 위한 이론적 기반을 확립한다.

## 09.01 SGD

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

확률적 경사 하강법(Stochastic Gradient Descent, SGD)은 기계학습(Machine Learning) 및 심층학습(Deep Learning) 모델이 대규모 데이터셋(Large-Scale Dataset)으로부터 효율적으로 학습할 수 있도록 하는 기본적인 최적화 알고리즘(Optimization Algorithm)이다. 전체 학습 데이터셋을 사용하여 기울기를 계산하는 기존의 경사 하강법(Gradient Descent)과 달리, SGD는 무작위로 선택된 학습 샘플(Training Sample)을 사용하여 기울기를 추정한다. 이러한 확률적 접근법(Stochastic Approach)은 개별 매개변수 갱신(Parameter Update)의 계산 비용(Computational Cost)을 크게 감소시키면서 지속적인 학습을 가능하게 한다.

SGD의 수학적 원리(Mathematical Principle)는 표본 추출된 관측값(Sampled Observation)을 통해 목적 함수(Objective Function)의 기울기를 근사하는 데 기반한다. 모든 반복(Iteration)에서 전체 경험적 손실 함수(Empirical Loss Function)를 평가하는 대신, SGD는 개별 학습 샘플 또는 소규모 샘플 부분집합(Subset)에 해당하는 기울기를 계산한다. 적절한 표본 추출 조건(Sampling Condition)에서 이렇게 추정된 기울기는 전체 데이터셋 기울기에 대한 비편향 근사(Unbiased Approximation)를 나타낸다.

최적화 과정(Optimization Process)은 초기 매개변수 구성(Initial Parameter Configuration)으로부터 시작하여 표본 추출(Sampling), 예측(Prediction), 손실 계산(Loss Calculation), 기울기 계산(Gradient Computation), 매개변수 조정(Parameter Adjustment)을 반복적으로 수행한다. 각 반복에서 선택된 학습 샘플은 신경망(Neural Network)을 통해 처리된다. 역전파(Backpropagation)는 해당 기울기를 계산하며, 최적화 알고리즘(Optimizer)은 추정된 기울기와 학습률(Learning Rate)을 곱한 값을 현재 매개변수에서 빼는 방식으로 모델 매개변수를 갱신한다.

SGD의 확률적 특성(Stochastic Nature)은 최적화 궤적(Optimization Trajectory)에 변동성(Variability)을 발생시킨다. 개별 학습 샘플은 서로 다른 특성을 포함하기 때문에 각각의 기울기는 서로 다른 방향과 크기를 나타낼 수 있다. 따라서 모든 반복에서 손실 함수(Loss Function)가 반드시 감소하는 것은 아니다. 그러나 대표성을 가진 샘플(Representative Sample)을 기반으로 반복적인 갱신을 수행하면 모델을 전체 학습 손실(Training Loss)이 더 낮은 영역으로 점진적으로 유도할 수 있다.

미니배치 확률적 경사 하강법(Mini-Batch Stochastic Gradient Descent)은 현대 심층학습에서 가장 널리 채택되는 SGD 구현 방식이다. 미니배치 SGD는 단일 관측값(Observation)을 처리하는 대신 여러 학습 샘플로 구성된 집합을 사용하여 기울기를 계산한다. 이러한 기울기의 평균을 계산하면 계산 효율성(Computational Efficiency)을 유지하면서 추정 분산(Estimation Variance)을 감소시킬 수 있다. 또한 이러한 접근법은 그래픽 처리 장치(Graphics Processing Unit, GPU)와 특수 인공지능 가속기(AI Accelerator)를 포함하는 병렬 컴퓨팅 자원(Parallel Computing Resource)의 효율적인 활용을 가능하게 한다.

배치 크기(Batch Size)는 SGD의 통계적 특성(Statistical Characteristic)과 계산적 특성(Computational Characteristic)에 영향을 미치는 중요한 초매개변수(Hyperparameter)이다. 작은 배치는 일반적으로 잡음이 더 많은 기울기 추정값(Gradient Estimate)을 생성하고 매개변수를 더욱 빈번하게 갱신하는 반면, 큰 배치는 더욱 안정적인 기울기 추정값을 제공하지만 추가적인 메모리(Memory)를 요구한다. 적절한 배치 크기를 선택하려면 하드웨어 활용률(Hardware Utilization), 수렴 특성(Convergence Behavior), 기울기 분산(Gradient Variance), 모델 일반화 성능(Generalization Performance) 사이의 균형을 고려해야 한다.

학습률(Learning Rate)은 확률적 최적화(Stochastic Optimization) 과정에서 매개변수 조정의 크기를 결정한다. 지나치게 큰 학습률은 불안정한 갱신을 발생시키고 수렴(Convergence)을 방해할 수 있으며, 지나치게 작은 학습률은 비효율적인 학습을 초래할 수 있다. 확률적 기울기(Stochastic Gradient)는 본질적인 추정 잡음(Estimation Noise)을 포함하기 때문에 학습률을 선택할 때 목적 함수의 기하학적 특성(Geometry)과 학습 샘플의 통계적 변동성(Statistical Variability)을 모두 고려해야 한다.

SGD의 수렴 특성(Convergence Property)은 결정론적 경사 하강법(Deterministic Gradient Descent)의 수렴 특성과 다르다. 목적 함수의 평활성(Objective Smoothness), 기울기 분산, 학습률 스케줄(Learning Rate Schedule)에 관한 적절한 가정이 충족되면 SGD는 볼록 최적화 문제(Convex Optimization Problem)의 최적해(Optimal Solution)를 향해 수렴할 수 있다. 비볼록 신경망 목적 함수(Nonconvex Neural Network Objective)의 경우 이론적 보장(Theoretical Guarantee)은 일반적으로 전역 최솟값(Global Minimum)의 탐색보다는 정지점(Stationary Point)으로의 수렴과 관련된다.

기울기 잡음(Gradient Noise)은 확률적 최적화에서 반드시 바람직하지 않은 특성만을 의미하는 것은 아니다. 기울기 추정값의 무작위 변동(Random Fluctuation)은 최적화 과정이 특정 안장점(Saddle Point)과 손실 지형(Loss Landscape)의 불리한 영역으로부터 벗어나는 데 도움을 줄 수 있다. 과매개변수화 신경망(Overparameterized Neural Network)에서 확률적 최적화는 어떤 해(Solution)가 선택되는지에도 영향을 미칠 수 있으며, 암묵적 정칙화 메커니즘(Implicit Regularization Mechanism)을 통해 일반화 성능의 향상에 기여할 가능성이 있다.

모멘텀(Momentum)은 이전 기울기의 정보를 통합하여 최적화 성능을 향상시키는 널리 사용되는 SGD 확장 기법(Extension)이다. 현재 기울기 추정값에만 의존하는 대신, 모멘텀은 과거 갱신 방향(Historical Update Direction)의 누적 정보를 지속적으로 유지한다. 이러한 메커니즘은 일관된 하강 방향(Descent Direction)으로의 이동을 가속하는 동시에 높은 곡률(High Curvature)을 가진 차원에서 발생하는 진동(Oscillation)을 감소시킬 수 있으며, 특히 수치적 조건이 불량한 최적화 지형(Poorly Conditioned Optimization Landscape)에서 효과적이다.

네스테로프 가속 기울기(Nesterov Accelerated Gradient, NAG)는 모멘텀 기반 확률적 최적화(Momentum-Based Stochastic Optimization)에 추가적인 개선을 제공한다. 이 방법은 누적된 모멘텀에 의해 결정되는 예상 매개변수 위치(Anticipated Parameter Position)에서 기울기를 평가한다. 이러한 예측 메커니즘(Anticipatory Mechanism)은 매개변수 이동을 완료하기 전에 최적화 알고리즘이 갱신 방향을 조정할 수 있도록 한다. 적절한 조건에서 네스테로프 모멘텀(Nesterov Momentum)은 수렴 특성을 개선하고 바람직한 영역을 넘어서는 과도한 이동을 감소시킬 수 있다.

데이터 표본 추출(Data Sampling)과 무작위 섞기(Shuffling)는 SGD의 실질적인 효과를 결정하는 데 중요한 역할을 수행한다. 고정되거나 높은 상관관계(High Correlation)를 가진 순서로 학습 샘플을 처리하면 기울기 추정값에 체계적인 패턴(Systematic Pattern)이 발생하여 최적화에 부정적인 영향을 미칠 수 있다. 학습 에포크(Training Epoch) 사이에 데이터셋을 무작위로 섞으면 데이터 순서 효과(Ordering Effect)를 감소시킬 수 있으며, 대표성을 갖는 미니배치 구성(Mini-Batch Construction)은 개별 매개변수 갱신의 통계적 신뢰성(Statistical Reliability)을 향상시킨다.

현대의 분산 학습 시스템(Distributed Training System)은 데이터 병렬화(Data Parallelism)를 통해 SGD를 여러 컴퓨팅 장치(Computing Device)로 확장한다. 각 장치는 서로 다른 학습 샘플 부분집합을 처리하고 지역 기울기(Local Gradient)를 계산한다. 이러한 기울기는 집계(Gradient Aggregation)되어 동기화된 모델 복제본(Synchronized Model Replica)을 위한 공통 갱신값(Shared Update)을 구성한다. 분산 확률적 경사 하강법(Distributed SGD)은 계산 처리량(Computational Throughput)을 증가시키지만, 통신 오버헤드(Communication Overhead), 동기화 요구사항(Synchronization Requirement), 유효 배치 크기(Effective Batch Size)를 신중하게 관리해야 한다.

SGD는 단순성과 효과성에도 불구하고 여러 실질적인 한계(Practical Limitation)를 가진다. SGD의 성능은 학습률 선택(Learning Rate Selection), 매개변수 초기화(Parameter Initialization), 배치 크기, 목적 함수의 수치적 조건(Objective Conditioning)에 민감할 수 있다. 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)과 달리 기존 SGD는 별도로 설정하지 않는 한 학습 가능한 매개변수(Trainable Parameter)에 공통 학습률(Shared Learning Rate)을 적용한다. 따라서 기울기 스케일(Gradient Scale)이 크게 다른 매개변수들은 서로 다른 속도로 최적화될 수 있다.

SGD는 합성곱 신경망(Convolutional Neural Network, CNN), 컴퓨터 비전 시스템(Computer Vision System), 산업 검사 모델(Industrial Inspection Model), 다양한 로봇 학습 응용 분야(Robotic Learning Application)에서 여전히 중요한 최적화 방법으로 활용된다. 트랜스포머 아키텍처(Transformer Architecture)와 기반 모델(Foundation Model)에서는 적응형 최적화 알고리즘이 널리 채택되고 있지만, SGD는 계산적으로 효율적이며 이론적으로 중요한 기준선(Baseline)을 제공한다. 따라서 SGD의 확률적 동작 특성(Stochastic Behavior)에 대한 이해는 적응형 최적화(Adaptive Optimization), 학습률 스케줄링(Learning Rate Scheduling), 대규모 신경망 학습(Large-Scale Neural Network Training)을 학습하기 위한 기반을 확립한다.

## 09.02 Adam and Adaptive Methods

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

적응형 최적화 방법(Adaptive Optimization Method)은 신경망 학습(Neural Network Training)의 효율성(Efficiency), 안정성(Stability), 수렴 특성(Convergence Behavior)을 향상시키기 위해 설계된 고급 기울기 기반 알고리즘(Gradient-Based Algorithm)이다. 일반적으로 모델 매개변수에 공통 학습률(Common Learning Rate)을 적용하는 기존의 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 달리, 적응형 방법은 과거 기울기 정보(Historical Gradient Information)와 통계적 특성(Statistical Characteristic)에 따라 개별 매개변수의 갱신 크기를 동적으로 조정한다.

적응형 최적화의 필요성은 현대 신경망의 복잡한 손실 지형(Loss Landscape)의 기하학적 특성에서 비롯된다. 서로 다른 매개변수는 상당히 다른 기울기 크기(Gradient Magnitude), 곡률 특성(Curvature Characteristic), 최적화 요구사항(Optimization Requirement)을 나타낼 수 있다. 모든 매개변수에 동일한 학습률(Uniform Learning Rate)을 적용하면 비효율적인 수렴이나 불안정한 갱신이 발생할 수 있다. 적응형 방법은 매개변수별 스케일링 메커니즘(Parameter-Specific Scaling Mechanism)을 도입하여 이러한 한계를 해결한다.

일반적으로 AdaGrad라고 알려진 적응형 기울기 알고리즘(Adaptive Gradient Algorithm)은 적응형 최적화 분야의 초기 발전을 대표한다. AdaGrad는 최적화 과정(Optimization Process) 전반에 걸쳐 각각의 학습 가능한 매개변수(Trainable Parameter)에 해당하는 기울기의 제곱값(Squared Gradient)을 누적한다. 빈번하거나 큰 기울기를 전달받는 매개변수는 점진적으로 더 작은 유효 학습률(Effective Learning Rate)을 가지는 반면, 기울기가 드물게 발생하는 매개변수는 상대적으로 큰 갱신 크기(Update Magnitude)를 유지한다.

AdaGrad는 특정 특성(Feature)이나 매개변수가 다른 요소보다 상대적으로 적은 빈도로 기울기 갱신을 받는 희소 학습 문제(Sparse Learning Problem)에서 특히 효과적이다. 그러나 기울기 제곱값의 지속적인 누적은 중요한 한계를 발생시킨다. 학습이 진행됨에 따라 누적값(Accumulated Value)은 단조 증가(Monotonic Increase)하며, 이로 인해 유효 학습률이 지나치게 감소하여 만족스러운 해(Solution)에 도달하기 전에 최적화 속도가 저하될 수 있다.

일반적으로 RMSProp이라고 알려진 제곱평균제곱근 전파(Root Mean Square Propagation)는 누적 기울기 제곱값을 지수 가중 이동 평균(Exponentially Weighted Moving Average)으로 대체함으로써 AdaGrad의 한계를 해결한다. 이러한 메커니즘은 최근 기울기 정보에 더 높은 중요도를 부여하면서 과거 관측값(Observation)의 영향력을 점진적으로 감소시킨다. 결과적으로 RMSProp은 학습 과정 전반에서 매개변수 갱신 크기를 지속적으로 축소하지 않으면서 적응형 학습률(Adaptive Learning Rate)을 유지한다.

RMSProp은 기울기 특성이 시간에 따라 변화하는 환경에서 최적화 안정성(Optimization Stability)을 향상시킨다. 최근 기울기 제곱 크기의 추정값을 사용하여 현재 기울기를 정규화(Normalization)함으로써 RMSProp은 지나치게 큰 갱신을 감소시키고 상대적으로 작은 기울기를 가진 차원에서 지속적인 이동을 지원한다. 이러한 특성은 비정상적 목적 함수(Nonstationary Objective Function), 순환 신경망(Recurrent Neural Network, RNN), 강화학습 응용 분야(Reinforcement Learning Application)에서 해당 알고리즘을 유용하게 만든다.

일반적으로 Adam이라고 알려진 적응형 모멘트 추정(Adaptive Moment Estimation)은 모멘텀 기반 최적화(Momentum-Based Optimization)와 적응형 기울기 스케일링(Adaptive Gradient Scaling)을 결합한다. Adam은 기울기와 기울기 제곱값 모두에 대한 지수 가중 이동 평균을 유지한다. 이러한 통계적 추정값(Statistical Estimate)은 기울기 분포(Gradient Distribution)의 1차 모멘트(First Moment)와 비중심 2차 모멘트(Uncentered Second Moment)를 나타내며, 최적화 알고리즘이 과거 방향 정보와 매개변수별 스케일링을 동시에 통합할 수 있도록 한다.

Adam의 1차 모멘트 추정값(First-Moment Estimate)은 최근 기울기의 평균 방향을 포착하며 기존 모멘텀(Momentum)과 유사하게 동작한다. 이러한 추정값은 개별적인 기울기 변동(Gradient Fluctuation)의 영향을 감소시키고 지속적인 하강 방향(Descent Direction)으로 일관된 이동을 촉진한다. 2차 모멘트 추정값(Second-Moment Estimate)은 최근 기울기 제곱값의 크기를 포착하여 개별 매개변수의 통계적 동작 특성(Statistical Behavior)에 따라 갱신 크기를 조정하는 메커니즘을 제공한다.

Adam은 모멘트 추정값(Moment Estimate)이 0으로 초기화되는 현상을 보상하기 위해 편향 보정 메커니즘(Bias Correction Mechanism)을 통합한다. 학습 초기 단계에서는 충분한 과거 정보가 누적되지 않았기 때문에 이동 평균(Moving Average)이 해당 기울기 모멘트(Gradient Moment)를 실제보다 작게 추정할 수 있다. 편향 보정은 반복 횟수(Iteration Count)와 지수 감쇠 계수(Exponential Decay Coefficient)에 따라 이러한 추정값을 조정함으로써 초기 매개변수 갱신의 신뢰성(Reliability)을 향상시킨다.

Adam의 갱신 메커니즘(Update Mechanism)은 편향이 보정된 1차 모멘트 추정값을 편향이 보정된 2차 모멘트 추정값의 제곱근(Square Root)과 결합한다. 0으로 나누는 현상(Division by Zero)을 방지하고 수치적 불안정성(Numerical Instability)을 감소시키기 위해 분모에 작은 수치적 안정성 상수(Numerical Stability Constant)를 추가한다. 이렇게 정규화된 갱신값에 전역 학습률(Global Learning Rate)을 곱함으로써 최적화 과정 전반에 걸쳐 매개변수별 유효 갱신 크기(Parameter-Specific Effective Update Magnitude)를 생성한다.

Adam은 일반적으로 1차 모멘트에 대해 0.9, 2차 모멘트에 대해 0.999의 지수 감쇠 계수를 사용하며, 수치적 안정성 상수로 0.00000001을 사용한다. 이러한 일반적인 기본값(Default Value)은 다양한 응용 분야에서 실용적인 시작점을 제공한다. 그러나 적절한 초매개변수 구성(Hyperparameter Configuration)은 모델 아키텍처(Model Architecture), 배치 크기(Batch Size), 기울기 분포(Gradient Distribution), 수치 정밀도(Numerical Precision), 학습 목적 함수(Training Objective Function)의 특성에 따라 달라진다.

AdamW는 가중치 감쇠(Weight Decay)를 기울기 기반 매개변수 갱신(Gradient-Based Parameter Update)으로부터 분리함으로써 Adam에 중요한 개선을 도입한다. 적응형 기울기에 직접 통합되는 기존의 L2 정칙화(L2 Regularization)는 일반적으로 독립적인 가중치 감쇠와 동일한 동작을 나타내지 않는다. AdamW는 이러한 연산을 분리하여 매개변수 축소(Parameter Shrinkage)를 더욱 직접적으로 제어할 수 있도록 하며, 다양한 현대 심층학습 아키텍처(Deep Learning Architecture)에서 정칙화 특성(Regularization Behavior)을 향상시킨다.

적응형 최적화 방법은 추가적인 계산 및 메모리 요구사항(Computational and Memory Requirement)을 발생시킨다. Adam은 일반적으로 모든 학습 가능한 매개변수에 대해 두 개의 보조 통계값(Auxiliary Statistical Value)을 유지하므로 기존 확률적 경사 하강법과 비교하여 최적화 알고리즘 상태 메모리(Optimizer State Memory)가 증가한다. 수십억 개의 매개변수를 포함하는 기반 모델(Foundation Model)에서는 이러한 추가 요구사항으로 인해 최적화 상태 분할(Optimizer State Partitioning), 저정밀도 표현(Reduced-Precision Representation), 메모리 효율적 적응형 최적화 알고리즘(Memory-Efficient Adaptive Optimization Algorithm)의 필요성이 증가한다.

특정 최적화 한계를 해결하기 위해 다양한 Adam 확장 알고리즘(Adam Extension)이 개발되었다. AMSGrad는 특정 수학적 가정(Mathematical Assumption)에서 수렴 보장(Convergence Guarantee)을 향상시키기 위해 2차 모멘트 추정 방식을 수정한다. AdaFactor는 인수분해된 2차 모멘트 추정값(Factored Second-Moment Estimate)을 통해 최적화 알고리즘의 메모리 요구사항을 감소시키며, Lion은 모멘텀 정보(Momentum Information)와 부호 기반 매개변수 갱신(Sign-Based Parameter Update)을 사용하여 메모리 효율적 최적화(Memory-Efficient Optimization)를 위한 대안적인 접근법을 제공한다.

적응형 최적화 방법은 실질적인 효과에도 불구하고 항상 우수한 일반화(Generalization) 또는 수렴(Convergence)을 보장하지는 않는다. 모멘텀을 적용한 확률적 경사 하강법(Stochastic Gradient Descent with Momentum)은 특정 응용 분야에서 경쟁력 있거나 더욱 우수한 결과를 달성할 수 있으며, 특히 학습률 스케줄(Learning Rate Schedule)과 정칙화 전략(Regularization Strategy)이 신중하게 구성된 경우 더욱 효과적일 수 있다. 따라서 최적화 알고리즘 선택(Optimizer Selection)은 학습 효율성(Training Efficiency), 검증 성능(Validation Performance), 안정성, 자원 소비량(Resource Consumption)에 대한 실증적 평가(Empirical Evaluation)를 필요로 한다.

Adam과 AdamW는 트랜스포머(Transformer), 대규모 언어 모델(Large Language Model, LLM), 다중모달 기반 모델(Multimodal Foundation Model), 생성형 아키텍처(Generative Architecture), 미분 가능한 로봇 학습 시스템(Differentiable Robotic Learning System)의 학습에 널리 채택되고 있다. 서로 다른 기울기 스케일(Heterogeneous Gradient Scale)을 수용할 수 있는 능력은 복잡한 신경망에서 이러한 알고리즘을 특히 유용하게 만든다. 따라서 적응형 최적화(Adaptive Optimization)에 대한 이해는 학습률 스케줄링(Learning Rate Scheduling), 분산 최적화(Distributed Optimization), 효율적인 대규모 모델 학습(Large-Scale Model Training)을 위한 기반을 확립한다.

## 09.03 Learning Rate Schedules

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

학습률 스케줄(Learning Rate Schedule)은 신경망 학습 과정(Neural Network Training Process) 전반에 걸쳐 학습률(Learning Rate)을 동적으로 조정하는 최적화 전략(Optimization Strategy)이다. 학습률은 기울기 기반 최적화 알고리즘(Gradient-Based Optimization Algorithm)에 의해 수행되는 매개변수 갱신(Parameter Update)의 크기를 결정한다. 학습 과정에서 일정한 학습률을 유지하는 대신, 스케줄링 메커니즘(Scheduling Mechanism)은 이러한 값을 변경하여 수렴 효율성(Convergence Efficiency), 수치적 안정성(Numerical Stability), 최종 모델 성능(Final Model Performance)을 향상시킨다.

학습률 스케줄링(Learning Rate Scheduling)의 근본적인 필요성은 서로 다른 학습 단계(Training Stage)에서 요구사항이 변화한다는 점에서 비롯된다. 학습 초기에는 상대적으로 높은 학습률을 사용하여 매개변수 공간(Parameter Space)을 신속하게 탐색하고 손실 감소(Loss Reduction)를 가속할 수 있다. 최적화가 진행됨에 따라 더 작은 학습률은 더욱 정밀한 매개변수 조정(Parameter Adjustment)을 가능하게 하고, 진동(Oscillation)을 감소시키며, 손실 지형(Loss Landscape) 내의 바람직한 영역으로 수렴(Convergence)하도록 지원한다.

고정 학습률(Constant Learning Rate)은 매개변수 갱신을 제어하는 가장 단순한 접근법이다. 이러한 전략은 상대적으로 단순한 최적화 문제(Optimization Problem)에서는 효과적일 수 있지만, 복잡한 신경망에서는 여러 한계를 발생시키는 경우가 많다. 학습 초기 단계에 적합한 학습률은 수렴에 가까워질수록 지나치게 커질 수 있으며, 최종 미세 조정(Final Refinement)에 적합한 학습률은 초기 학습 과정에서 불필요하게 느린 최적화 진행을 초래할 수 있다.

계단형 감쇠(Step Decay)는 사전에 정의된 학습 간격(Training Interval)에 따라 학습률을 감소시키는 널리 사용되는 학습률 스케줄링 방법이다. 지정된 에포크(Epoch) 또는 최적화 단계(Optimization Step)가 경과하면 학습률에 감쇠 계수(Decay Factor)를 곱한다. 이러한 접근법은 초기 단계에서 신속한 학습을 가능하게 하고 후기 단계에서는 점진적으로 더욱 보수적인 매개변수 갱신을 수행하도록 한다. 그 효과는 적절한 감쇠 간격(Decay Interval)과 감소 계수(Reduction Factor)의 선택에 따라 달라진다.

지수 감쇠(Exponential Decay)는 지수 함수(Exponential Function)에 따라 학습률을 지속적으로 감소시킴으로써 계단형 스케줄링(Step-Based Scheduling)보다 부드러운 대안을 제공한다. 연속되는 각각의 학습 간격에서는 현재 학습률에 일정한 감소 비율을 곱한다. 이러한 점진적인 조정(Gradual Adjustment)은 최적화 단계 사이에서 발생하는 급격한 전환(Abrupt Transition)을 방지하고 학습 안정성(Training Stability)을 향상시킬 수 있다. 그러나 지나치게 빠른 감쇠는 만족스러운 수렴에 도달하기 전에 조기 정체(Premature Stagnation)를 발생시킬 수 있다.

다항식 감쇠(Polynomial Decay)는 학습 진행도(Training Progress)에 대한 다항 함수(Polynomial Function)에 따라 학습률을 감소시킨다. 감쇠 특성(Decay Behavior)은 학습률이 사전에 정의된 최솟값(Minimum Value)을 향해 얼마나 빠르게 감소하는지를 결정하는 지수(Exponent)에 의해 제어된다. 선형 감쇠(Linear Decay)는 지수가 1인 다항식 감쇠의 특수한 경우를 나타낸다. 이러한 스케줄링 방법은 전체 학습 반복 횟수(Total Number of Training Iterations)가 사전에 알려진 경우 특히 유용하다.

코사인 어닐링(Cosine Annealing)은 코사인 함수(Cosine Function)에 따라 학습률을 조정하는 학습률 스케줄링 기법이다. 학습률은 초기 최댓값(Initial Maximum Value)에서 지정된 최솟값을 향해 점진적으로 감소하며, 학습 과정 전반에서 상대적으로 부드러운 전환(Smooth Transition)을 생성한다. 코사인 어닐링은 감쇠 시점(Decay Milestone)을 수동으로 지정하지 않고도 초기 탐색(Early Exploration)과 후기 미세 조정(Later Refinement) 사이의 유연한 균형을 제공하기 때문에 현대 심층학습(Deep Learning)에서 널리 채택되고 있다.

웜 재시작을 적용한 코사인 어닐링(Cosine Annealing with Warm Restarts)은 하나의 감쇠 주기(Decay Cycle)가 완료된 후 학습률을 주기적으로 증가시킨다. 각각의 재시작(Restart)은 학습된 모델 매개변수(Model Parameter)를 초기화하지 않고도 최적화 알고리즘(Optimizer)이 매개변수 공간의 추가적인 영역을 탐색할 수 있도록 한다. 연속되는 주기의 지속 시간(Cycle Duration)은 일정하게 유지되거나 점진적으로 증가할 수 있다. 이러한 전략은 최적화 유연성(Optimization Flexibility)을 향상시키고 복잡한 비볼록 지형(Nonconvex Landscape) 내에서 대안적인 해(Alternative Solution)를 발견하도록 지원할 수 있다.

학습률 웜업(Learning Rate Warmup)은 학습 초기 단계에서 상대적으로 작은 초기 학습률을 사전에 정의된 목표값(Target Value)까지 점진적으로 증가시키는 방법이다. 이러한 메커니즘은 기울기 통계(Gradient Statistics)와 내부 모델 표현(Internal Model Representation)이 충분히 형성되기 전에 지나치게 큰 매개변수 갱신이 발생하는 것을 방지하는 데 도움을 준다. 웜업(Warmup)은 대규모 트랜스포머 아키텍처(Large Transformer Architecture), 분산 학습 시스템(Distributed Training System), 대규모 배치 최적화 환경(Large-Batch Optimization Environment)에서 특히 중요하다.

선형 웜업(Linear Warmup) 이후 코사인 감쇠(Cosine Decay) 또는 선형 감쇠를 적용하는 방식은 기반 모델(Foundation Model)에서 일반적으로 채택되는 스케줄링 구성(Scheduling Configuration)이다. 웜업 단계(Warmup Phase)는 안정적인 초기 최적화 동역학(Initial Optimization Dynamics)을 확립하며, 이후의 감쇠 단계(Decay Phase)는 매개변수 갱신 크기를 점진적으로 감소시킨다. 웜업 지속 시간(Warmup Duration)과 전체 감쇠 궤적(Decay Trajectory)은 총 학습 예산(Total Training Budget), 유효 배치 크기(Effective Batch Size), 최적화 알고리즘 특성(Optimizer Characteristic), 모델 아키텍처(Model Architecture)와 연계하여 구성해야 한다.

순환 학습률 스케줄링(Cyclical Learning Rate Scheduling)은 사전에 정의된 하한값(Lower Boundary)과 상한값(Upper Boundary) 사이에서 학습률을 주기적으로 변화시키는 방법이다. 학습 과정 전반에 걸쳐 학습률을 지속적으로 감소시키는 대신, 선택된 파형(Waveform)에 따라 학습률을 반복적으로 증가시키고 감소시킨다. 높은 학습률은 손실 지형에 대한 더욱 광범위한 탐색을 촉진하며, 낮은 학습률은 국소적 미세 조정(Local Refinement)을 지원한다. 이러한 전략의 효과는 적절한 주기 길이(Cycle Length)와 경계값(Boundary Value)의 설정에 따라 달라진다.

원사이클 정책(One-Cycle Policy)은 하나의 주요 학습률 주기(Learning Rate Cycle)를 중심으로 학습 과정을 구성함으로써 순환 학습률 스케줄링을 확장한다. 학습률은 초기 단계에서 최댓값을 향해 증가한 후 매우 작은 최종값(Final Value)을 향해 감소한다. 모멘텀(Momentum) 역시 학습률과 반대 방향으로 조정될 수 있다. 적절한 조건에서 이러한 연계 스케줄링 전략(Coordinated Scheduling Strategy)은 학습 속도를 가속하고 제한된 계산 예산(Computational Budget) 내에서 경쟁력 있는 일반화 성능(Generalization Performance)을 달성할 수 있다.

성능 기반 스케줄링(Performance-Based Scheduling)은 사전에 정의된 간격이 아니라 모니터링되는 학습 또는 검증 지표(Validation Metric)에 따라 학습률을 조정한다. 일반적인 접근법은 검증 손실(Validation Loss) 또는 기타 성능 지표(Performance Metric)가 지정된 대기 기간(Patience Period) 동안 개선되지 않을 경우 학습률을 감소시키는 것이다. 이러한 적응형 스케줄링 메커니즘(Adaptive Scheduling Mechanism)은 관측된 학습 진행 상황에 대응하지만, 잡음이 포함된 검증 측정값(Noisy Validation Measurement)과 부적절한 임계값(Threshold)은 조기 학습률 감소(Premature Learning Rate Reduction)를 발생시킬 수 있다.

학습률 스케줄은 최적화 알고리즘 선택(Optimizer Selection) 및 유효 배치 크기와 밀접하게 상호작용한다. Adam과 AdamW 같은 적응형 최적화 알고리즘(Adaptive Optimizer)은 내부적으로 매개변수별 갱신 크기(Parameter-Specific Update Magnitude)를 조정하는 반면, 외부 스케줄(External Schedule)은 전역 학습률(Global Learning Rate)을 제어한다. 배치 크기(Batch Size)가 증가하면 기울기 추정 분산(Gradient Estimation Variance)과 에포크당 갱신 횟수(Number of Updates per Epoch)가 변화한다. 따라서 학습률 스케일링(Learning Rate Scaling), 웜업 지속 시간, 감쇠 특성은 독립적으로 구성하기보다 함께 평가해야 한다.

실질적인 스케줄링 구현(Scheduling Implementation)에서는 최적화 단계, 기울기 누적(Gradient Accumulation), 분산 학습 연산(Distributed Training Operation) 사이의 신중한 조정이 필요하다. 최적화 알고리즘이 매개변수를 갱신할 때마다 진행하도록 구성된 스케줄러(Scheduler)는 각 에포크가 완료될 때마다 진행하는 스케줄러와 서로 다른 동작 특성을 나타낸다. 잘못된 스케줄링 빈도(Scheduling Frequency)는 의도된 학습률 궤적(Learning Rate Trajectory)을 크게 변화시킬 수 있다. 체크포인트 복구(Checkpoint Recovery) 과정에서 스케줄러 상태(Scheduler State)를 보존하는 것 역시 일관된 학습 특성을 유지하는 데 필수적이다.

학습률 스케줄링은 현대 심층학습 최적화(Deep Learning Optimization)의 핵심 구성 요소로서 합성곱 신경망(Convolutional Neural Network, CNN), 트랜스포머(Transformer), 생성형 모델(Generative Model), 다중모달 기반 모델(Multimodal Foundation Model), 로봇 학습 시스템(Robotic Learning System)을 지원한다. 모든 응용 분야에서 최적의 수렴이나 일반화를 보장하는 보편적인 스케줄(Universal Schedule)은 존재하지 않는다. 효과적인 스케줄링을 위해서는 손실 궤적(Loss Trajectory), 검증 지표(Validation Metric), 기울기 안정성(Gradient Stability), 계산 효율성(Computational Efficiency), 가용 학습 자원(Available Training Resource)에 대한 실증적 평가(Empirical Evaluation)가 필요하다.

## 09.04 Large Scale Optimization

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 최적화(Large-Scale Optimization)는 방대한 수의 매개변수(Parameter)를 포함하는 기계학습 모델(Machine Learning Model)을 대규모 데이터셋(Large-Scale Dataset)으로 학습시키기 위해 사용되는 방법과 계산 전략(Computational Strategy)을 의미한다. 신경망(Neural Network)이 수백만 개에서 수십억 개 또는 수조 개의 매개변수 규모로 확장됨에 따라 기존의 최적화 접근법은 상당한 계산, 메모리 및 통신상의 한계에 직면한다. 따라서 효과적인 최적화를 위해서는 알고리즘과 시스템 수준 설계(System-Level Design)의 유기적인 통합이 필요하다.

대규모 최적화의 근본적인 목적은 반복적인 매개변수 갱신(Parameter Update)을 통해 학습 손실 함수(Training Loss Function)를 최소화하는 것이다. 그러나 기울기(Gradient)를 평가하고 최적화 알고리즘 상태(Optimizer State)를 유지하는 데 필요한 계산 자원(Computational Resource)은 모델 복잡도(Model Complexity)에 따라 크게 증가한다. 대규모 최적화는 제한된 학습 예산(Training Budget) 내에서 수렴 효율성(Convergence Efficiency), 수치적 안정성(Numerical Stability), 하드웨어 활용률(Hardware Utilization), 메모리 소비량(Memory Consumption), 통신 오버헤드(Communication Overhead) 사이의 균형을 유지해야 한다.

분산 최적화(Distributed Optimization)는 여러 컴퓨팅 장치(Computing Device)가 공통 학습 과정에 참여할 수 있도록 한다. 모든 계산을 단일 프로세서(Processor)에서 실행하는 대신, 분산 시스템(Distributed System)은 그래픽 처리 장치(Graphics Processing Unit, GPU), 텐서 처리 장치(Tensor Processing Unit, TPU), 기타 인공지능 가속기(AI Accelerator)에 작업 부하(Workload)를 분배한다. 각 장치는 기울기 계산(Gradient Computation) 또는 매개변수 처리(Parameter Processing)에 기여함으로써 개별 하드웨어의 처리 능력을 초과하는 모델과 데이터셋을 효율적으로 학습할 수 있도록 한다.

데이터 병렬화(Data Parallelism)는 분산 최적화에서 가장 널리 채택되는 접근법 중 하나이다. 여러 장치는 모델 복제본(Model Replica)을 유지하며 서로 다른 학습 데이터 부분집합(Training Data Subset)을 독립적으로 처리한다. 각 장치에서 계산된 지역 기울기(Local Gradient)는 동기화된 매개변수 갱신(Synchronized Parameter Update)이 수행되기 전에 참여 장치 전체에서 집계된다. 이러한 접근법은 더 큰 미니배치(Mini-Batch)를 사용하는 것과 유사한 최적화 동작 특성을 유지하면서 계산 처리량(Computational Throughput)을 증가시킨다.

기울기 집계(Gradient Aggregation)는 분산 학습 환경(Distributed Training Environment)에서 심각한 병목 현상(Bottleneck)이 될 수 있는 통신 요구사항(Communication Requirement)을 발생시킨다. 올리듀스(All-Reduce)와 같은 집단 통신 연산(Collective Communication Operation)은 참여 장치들이 기울기 정보를 효율적으로 교환하고 집계할 수 있도록 한다. 고속 상호연결망(High-Speed Interconnect), 통신 스케줄링(Communication Scheduling), 통신과 계산의 중첩(Overlapping Communication with Computation)은 동기화 오버헤드(Synchronization Overhead)를 감소시키고 전체 학습 효율성(Training Efficiency)을 향상시키는 데 도움을 준다.

대규모 배치 최적화(Large-Batch Optimization)는 각각의 매개변수 갱신 과정에서 처리되는 학습 샘플(Training Sample)의 수를 증가시킨다. 더 큰 유효 배치 크기(Effective Batch Size)는 일반적으로 기울기 추정 분산(Gradient Estimation Variance)을 감소시키고 하드웨어 활용률을 향상시킨다. 그러나 배치 크기(Batch Size)가 증가하면 에포크(Epoch)당 수행되는 최적화 단계(Optimization Step)의 수가 감소하며, 수렴(Convergence)과 일반화(Generalization)에 영향을 미칠 수 있다. 따라서 배치 크기는 학습률(Learning Rate) 및 학습 지속 시간(Training Duration)과 연계하여 구성해야 한다.

학습률 스케일링 전략(Learning Rate Scaling Strategy)은 배치 크기 증가에 따른 최적화 동역학(Optimization Dynamics)의 변화를 보상한다. 선형 스케일링(Linear Scaling)은 배치 크기에 비례하여 학습률을 증가시키는 반면, 제곱근 스케일링(Square-Root Scaling)은 더욱 보수적인 조정 방식을 제공한다. 두 접근법 모두 모든 아키텍처(Architecture)에서 최적의 성능을 보장하지는 않는다. 안정적인 학습을 유지하기 위해서는 학습률 웜업(Learning Rate Warmup)과 실증적 초매개변수 평가(Empirical Hyperparameter Evaluation)가 필요한 경우가 많다.

기울기 누적(Gradient Accumulation)은 모든 학습 샘플을 동시에 처리하지 않고도 유효 배치 크기를 증가시킬 수 있는 대안적인 메커니즘(Mechanism)을 제공한다. 여러 개의 작은 미니배치에서 계산된 기울기를 누적한 후 단일 최적화 알고리즘 갱신(Optimizer Update)을 수행한다. 적절한 기울기 정규화(Gradient Normalization)는 의도된 갱신 크기(Update Magnitude)를 유지하며, 메모리 제약이 있는 컴퓨팅 장치(Memory-Constrained Computing Device)에서도 더 큰 유효 학습 배치(Effective Training Batch)를 지원할 수 있도록 한다.

계층별 적응형 최적화 방법(Layer-Wise Adaptive Optimization Method)은 대규모 배치 학습(Large-Batch Training) 과정에서 서로 다른 기울기 스케일(Heterogeneous Gradient Scale)로 인해 발생하는 어려움을 해결한다. LARS라고 알려진 계층별 적응형 학습률 스케일링(Layer-Wise Adaptive Rate Scaling)은 계층별 매개변수 노름(Parameter Norm)과 기울기 노름(Gradient Norm)에 따라 갱신 크기를 조정한다. LAMB라고 알려진 계층별 적응형 모멘트(Layer-Wise Adaptive Moments)는 적응형 모멘트 추정(Adaptive Moment Estimation)과 계층별 스케일링(Layer-Wise Scaling)을 결합하여 대규모 배치 환경에서 안정적인 최적화를 지원한다.

혼합 정밀도 학습(Mixed-Precision Training)은 FP16 및 BF16과 같은 저정밀도 수치 형식(Reduced-Precision Numerical Format)을 사용하여 일부 연산을 수행함으로써 계산 효율성(Computational Efficiency)을 향상시킨다. 이러한 형식은 메모리 소비량을 감소시키고 호환되는 인공지능 가속기의 계산 처리량을 증가시킨다. 고정밀도 누적 연산(Higher-Precision Accumulation), 고정밀도 매개변수 표현(Parameter Representation), 필요한 경우 적용되는 손실 스케일링(Loss Scaling)은 최적화 과정에서 수치적 안정성을 유지하고 정보 손실(Information Loss)을 방지하는 데 도움을 준다.

최적화 알고리즘 상태 메모리(Optimizer State Memory)는 수십억 개의 매개변수를 포함하는 모델을 학습할 때 주요 자원 제약(Resource Constraint)이 된다. Adam과 AdamW 같은 적응형 알고리즘(Adaptive Algorithm)은 각각의 학습 가능한 매개변수(Trainable Parameter)에 대한 추가적인 통계 정보(Statistical Information)를 유지한다. 메모리 효율적 최적화 기법(Memory-Efficient Optimization Technique)은 최적화 알고리즘 상태 분할(Optimizer State Partitioning), 저정밀도 표현(Reduced-Precision Representation), 매개변수 오프로딩(Parameter Offloading), 대안적인 최적화 알고리즘 아키텍처(Alternative Optimizer Architecture)를 통해 이러한 문제를 해결한다.

일반적으로 ZeRO라고 알려진 무중복 최적화 알고리즘(Zero Redundancy Optimizer)은 분산 컴퓨팅 장치(Distributed Computing Device) 사이의 메모리 중복성(Memory Redundancy)을 감소시킨다. ZeRO는 구성 방식에 따라 최적화 알고리즘 상태, 기울기 및 모델 매개변수(Model Parameter)를 참여 장치 사이에 분할한다. 완전 샤딩 데이터 병렬 학습(Fully Sharded Data Parallel Training, FSDP)은 이와 관련된 샤딩 원리(Sharding Principle)를 적용하여 모델 저장 공간(Model Storage)과 계산 작업을 분산시키며, 가용 가속기 메모리(Available Accelerator Memory) 내에서 더욱 큰 신경망을 학습할 수 있도록 한다.

모델 병렬화(Model Parallelism)는 전체 모델 복제본을 개별 장치의 메모리에 수용할 수 없는 경우 분산 최적화를 보완한다. 텐서 병렬화(Tensor Parallelism)는 개별 수학적 연산(Mathematical Operation)을 여러 장치에 분산시키는 반면, 파이프라인 병렬화(Pipeline Parallelism)는 연속적인 신경망 계층(Network Layer)을 여러 컴퓨팅 장치에 분할한다. 이러한 접근법을 데이터 병렬화와 결합하면 대규모 학습(Large-Scale Training)이 가능해지지만, 통신 패턴(Communication Pattern)과 기울기 동기화(Gradient Synchronization)를 신중하게 조정해야 한다.

기울기 절단(Gradient Clipping)과 수치적 모니터링(Numerical Monitoring)은 대규모 환경에서 최적화 안정성(Optimization Stability)을 유지하는 데 필수적이다. 예상하지 못한 기울기 급증(Gradient Spike), 수치적 오버플로(Numerical Overflow), 비유한 값(Nonfinite Value)은 막대한 비용이 소요되는 학습 작업을 중단시킬 수 있다. 기울기 노름, 매개변수 갱신 크기, 손실 궤적(Loss Trajectory), 최적화 알고리즘 통계(Optimizer Statistics)를 모니터링하면 불안정성(Instability)을 조기에 감지할 수 있다. 기울기 절단은 과도한 갱신을 제한하지만 유용한 학습 신호(Learning Signal)를 억제하지 않도록 신중하게 구성해야 한다.

체크포인팅(Checkpointing)과 결함 허용 최적화(Fault-Tolerant Optimization)는 대규모 학습이 수많은 컴퓨팅 장치에서 장시간 실행되어야 할 수 있기 때문에 특히 중요하다. 포괄적인 체크포인트(Comprehensive Checkpoint)는 모델 매개변수, 최적화 알고리즘 상태, 학습률 스케줄러 상태(Learning Rate Scheduler State), 학습 진행 상태(Training Progress)를 보존한다. 하드웨어 장애(Hardware Failure) 또는 소프트웨어 중단(Software Interruption) 이후 이러한 구성 요소를 일관되게 복원하면 계산 자원의 낭비(Computational Waste)를 감소시키고 최적화 궤적(Optimization Trajectory)의 연속성을 유지할 수 있다.

대규모 최적화의 효과성(Effectiveness)은 통계적 성능 지표(Statistical Performance Metric)와 계산적 성능 지표(Computational Performance Metric)를 모두 사용하여 평가해야 한다. 학습 손실(Training Loss), 검증 정확도(Validation Accuracy), 수렴 속도(Convergence Speed), 가속기 활용률(Accelerator Utilization), 통신 효율성(Communication Efficiency), 에너지 소비량(Energy Consumption)은 상호 보완적인 평가 관점을 제공한다. 처리량(Throughput)을 최대화하는 것만으로는 더욱 빠른 수렴이나 우수한 일반화가 보장되지 않으므로, 목표 품질 도달 시간(Time-to-Quality)은 전체 학습 효율성을 평가하는 중요한 척도가 된다.

대규모 최적화는 트랜스포머(Transformer), 대규모 언어 모델(Large Language Model, LLM), 다중모달 기반 모델(Multimodal Foundation Model), 생성형 아키텍처(Generative Architecture), 로봇 학습 시스템(Robotic Learning System)을 학습하기 위한 계산적 기반(Computational Foundation)을 확립한다. 그 효과성은 최적화 알고리즘(Optimization Algorithm), 수치 정밀도(Numerical Precision), 분산 컴퓨팅(Distributed Computing), 메모리 관리(Memory Management), 하드웨어 인프라(Hardware Infrastructure)의 통합에 따라 달라진다. 이러한 요소들의 상호작용(Interaction)을 이해하는 것은 점차 복잡해지는 인공지능 시스템(Artificial Intelligence System)의 최적화 과제(Optimization Challenge)를 해결하는 데 필수적이다.

## 09.05 Optimization Challenges

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

심층학습(Deep Learning)의 최적화 과제(Optimization Challenge)는 현대 신경망(Neural Network)의 수학적 복잡성(Mathematical Complexity), 계산 요구사항(Computational Requirement), 통계적 특성(Statistical Characteristic)에서 비롯된다. 기울기 기반 알고리즘(Gradient-Based Algorithm)은 학습 목적 함수(Training Objective Function)를 최소화하기 위한 효과적인 메커니즘을 제공하지만, 성공적인 최적화(Optimization)가 반드시 보장되는 것은 아니다. 모델 아키텍처(Model Architecture)와 데이터셋(Dataset)이 점차 복잡해짐에 따라 최적화를 위해서는 알고리즘 및 공학적 의사결정(Engineering Decision)의 신중한 조정이 필요하다.

비볼록성(Nonconvexity)은 신경망 최적화(Neural Network Optimization)의 근본적인 과제를 나타낸다. 볼록 최적화 문제(Convex Optimization Problem)와 달리 심층학습의 목적 함수(Objective Function)는 일반적으로 매개변수(Parameter) 사이의 복잡한 상호작용(Interaction)을 포함하며, 매우 불규칙한 손실 지형(Loss Landscape)을 형성한다. 이러한 지형에는 수많은 지역 최솟값(Local Minimum), 안장점(Saddle Point), 평탄 영역(Flat Region)이 존재할 수 있다. 따라서 기울기 기반 최적화 알고리즘(Gradient-Based Optimization Algorithm)은 일반적으로 전역 최솟값(Global Minimum)으로의 수렴(Convergence)을 보장할 수 없다.

안장점(Saddle Point)은 고차원 최적화 환경(High-Dimensional Optimization Environment)에서 특히 중요하다. 안장점에서는 주변 손실 지형에 증가 방향과 감소 방향이 모두 존재함에도 불구하고 기울기(Gradient)가 0에 가까워질 수 있다. 따라서 더 나은 해(Solution)가 존재하더라도 최적화 알고리즘은 장시간의 정체(Prolonged Stagnation)를 경험할 수 있다. 확률적 기울기 잡음(Stochastic Gradient Noise)과 모멘텀 기반 방법(Momentum-Based Method)은 특정 안장 영역(Saddle Region)에서 벗어나는 데 도움을 줄 수 있다.

불량한 수치적 조건(Poor Numerical Conditioning)은 손실 함수(Loss Function)의 곡률(Curvature)이 서로 다른 매개변수 차원(Parameter Dimension)에 걸쳐 크게 달라질 때 발생한다. 최적화 알고리즘은 곡률이 큰 방향에서 진동(Oscillation)하는 동시에 상대적으로 평탄한 방향에서는 느리게 진행될 수 있다. 이러한 불균형(Imbalance)은 수렴 효율성(Convergence Efficiency)을 감소시키고 학습률 선택(Learning Rate Selection)을 복잡하게 만든다. 적응형 최적화(Adaptive Optimization), 정규화(Normalization), 사전 조건화(Preconditioning)는 이러한 어려움을 부분적으로 해결할 수 있다.

기울기 소실(Vanishing Gradient)과 기울기 폭주(Exploding Gradient)는 심층 신경망(Deep Neural Network)에서의 기울기 전파(Gradient Propagation)와 관련된 중요한 과제를 나타낸다. 기울기 소실은 초기 계층(Early Layer)이 충분히 강한 학습 신호(Learning Signal)를 전달받지 못하게 하는 반면, 기울기 폭주는 지나치게 큰 매개변수 갱신(Parameter Update)과 수치적 불안정성(Numerical Instability)을 발생시킨다. 적절한 초기화(Initialization), 잔차 연결(Residual Connection), 정규화 기법(Normalization Technique), 기울기 절단(Gradient Clipping)은 이러한 문제를 완화하는 데 도움을 준다.

학습률 민감도(Learning Rate Sensitivity)는 심층학습 최적화에서 가장 중요한 실질적 과제 중 하나이다. 지나치게 큰 학습률(Learning Rate)은 진동, 발산(Divergence) 또는 불안정한 매개변수 갱신을 발생시킬 수 있는 반면, 지나치게 작은 학습률은 매우 느린 수렴을 초래할 수 있다. 학습률 스케줄(Learning Rate Schedule), 웜업 전략(Warmup Strategy), 적응형 최적화 방법(Adaptive Optimization Method)은 학습 과정 전반에서 이러한 상충하는 요구사항(Competing Requirement)을 관리하기 위한 메커니즘을 제공한다.

기울기 추정 잡음(Gradient Estimation Noise)은 확률적 최적화(Stochastic Optimization)에 추가적인 복잡성을 발생시킨다. 미니배치 기울기(Mini-Batch Gradient)는 전체 데이터셋 기울기(Full Dataset Gradient)를 근사하기 때문에 개별 매개변수 갱신이 전체 목적 함수의 값을 항상 감소시키는 것은 아니다. 적절한 수준의 기울기 잡음은 탐색(Exploration)과 암묵적 정칙화(Implicit Regularization)를 지원할 수 있지만, 과도한 잡음은 학습을 불안정하게 만들 수 있다. 배치 크기(Batch Size), 표본 추출 전략(Sampling Strategy), 모멘텀(Momentum)은 기울기 추정값(Gradient Estimate)의 통계적 특성에 영향을 미친다.

최적화(Optimization)와 일반화(Generalization) 사이의 관계는 또 다른 근본적인 과제를 나타낸다. 낮은 학습 손실(Training Loss)을 달성했다고 해서 모델이 이전에 관측하지 않은 데이터(Unseen Data)에서 효과적으로 동작한다는 것을 반드시 의미하지는 않는다. 서로 다른 최적화 알고리즘은 유사한 학습 성능(Training Performance)을 나타내면서도 상당히 다른 일반화 특성(Generalization Characteristic)을 가진 해로 수렴할 수 있다. 따라서 검증 지표(Validation Metric)와 정칙화 전략(Regularization Strategy)은 최적화 결과(Optimization Outcome)를 평가하는 데 필수적이다.

초매개변수 민감도(Hyperparameter Sensitivity)는 신뢰할 수 있는 최적화 파이프라인(Optimization Pipeline)을 개발하는 과정의 복잡성을 증가시킨다. 학습률, 모멘텀 계수(Momentum Coefficient), 가중치 감쇠(Weight Decay), 배치 크기, 적응형 최적화 알고리즘 매개변수(Adaptive Optimizer Parameter)는 비선형적인 방식(Nonlinear Manner)으로 상호작용한다. 특정 아키텍처 또는 데이터셋에서 효과적으로 동작하는 구성(Configuration)이 다른 환경에서는 만족스럽지 못한 결과를 생성할 수 있다. 체계적인 실험(Systematic Experimentation)과 자동화된 초매개변수 최적화(Automated Hyperparameter Optimization)는 적절한 구성을 식별하는 데 도움을 준다.

수치 정밀도(Numerical Precision)는 저정밀도 산술 연산(Reduced-Precision Arithmetic)을 사용하여 신경망을 학습할 때 중요한 과제를 발생시킨다. 작은 기울기 값은 수치적 언더플로(Numerical Underflow)로 인해 소실될 수 있으며, 지나치게 큰 값은 오버플로(Overflow) 또는 비유한 결과(Nonfinite Result)를 발생시킬 수 있다. 혼합 정밀도 학습(Mixed-Precision Training)은 계산 효율성(Computational Efficiency)에 대한 요구사항을 해결하지만, 신뢰할 수 있는 최적화를 유지하기 위해서는 적절한 누적 연산 정밀도(Accumulation Precision), 손실 스케일링(Loss Scaling), 수치적 모니터링(Numerical Monitoring)이 필요하다.

대규모 분산 최적화(Large-Scale Distributed Optimization)는 컴퓨팅 장치(Computing Device)의 수가 증가함에 따라 더욱 중요해지는 통신 및 동기화 과제(Communication and Synchronization Challenge)를 발생시킨다. 기울기 집계(Gradient Aggregation), 매개변수 동기화(Parameter Synchronization), 네트워크 통신(Network Communication)은 계산 처리량(Computational Throughput)을 제한할 수 있다. 불균등한 작업 부하 분배(Uneven Workload Distribution)와 처리 속도가 느린 컴퓨팅 장치는 학습 효율성(Training Efficiency)을 더욱 감소시킬 수 있으므로, 체계적인 통신 스케줄링(Communication Scheduling)과 자원 관리(Resource Management)가 필요하다.

메모리 제약(Memory Limitation)은 수십억 개 또는 수조 개의 매개변수를 포함하는 신경망의 최적화를 제한한다. 모델 가중치(Model Weight), 기울기, 중간 활성화값(Intermediate Activation), 최적화 알고리즘 상태(Optimizer State)는 제한된 가속기 메모리(Accelerator Memory)를 경쟁적으로 사용한다. 기울기 체크포인팅(Gradient Checkpointing), 최적화 알고리즘 상태 샤딩(Optimizer State Sharding), 매개변수 오프로딩(Parameter Offloading), 저정밀도 표현(Reduced-Precision Representation)과 같은 기법은 이러한 제약을 완화하지만, 추가적인 계산 오버헤드(Computational Overhead) 또는 통신 오버헤드(Communication Overhead)를 발생시킬 수 있다.

비정상적 최적화 목적 함수(Nonstationary Optimization Objective)는 강화학습(Reinforcement Learning), 지속 학습(Continual Learning), 적응형 인공지능 시스템(Adaptive Artificial Intelligence System)에서 추가적인 과제를 발생시킨다. 상대적으로 고정된 데이터셋을 사용하는 기존 지도학습(Supervised Learning)과 달리 이러한 환경은 변화하는 데이터 분포(Changing Data Distribution), 지속적으로 발전하는 정책(Evolving Policy), 동적인 학습 목표(Dynamic Learning Target)를 포함할 수 있다. 최적화 알고리즘은 안정성(Stability)을 유지하고 이전에 획득한 능력(Previously Acquired Capability)을 보존하면서 이러한 변화에 적응해야 한다.

다목적 최적화(Multi-Objective Optimization)는 인공지능 시스템이 서로 상충하는 여러 요구사항을 동시에 충족해야 하는 경우 점차 중요해진다. 예측 정확도(Prediction Accuracy), 계산 효율성, 안전성(Safety), 강건성(Robustness), 작업별 성능(Task-Specific Performance)이 반드시 동시에 향상되는 것은 아니다. 서로 다른 목적 함수와 관련된 상충 기울기(Conflicting Gradient)는 매개변수 갱신을 복잡하게 만들 수 있으므로, 적절한 손실 가중치 설정(Loss Weighting), 제약조건 처리(Constraint Handling), 기울기 조정 전략(Gradient Coordination Strategy)이 필요하다.

최적화 재현성(Optimization Reproducibility)은 현대 심층학습 공학(Deep Learning Engineering)에서 또 다른 중요한 고려사항이다. 무작위 초기화(Random Initialization), 데이터 표본 추출(Data Sampling), 비결정론적 하드웨어 연산(Nondeterministic Hardware Operation), 분산 실행(Distributed Execution)은 외견상 동일한 구성에서도 서로 다른 학습 결과(Training Outcome)를 생성할 수 있다. 실험 설정(Experimental Setting), 난수 시드(Random Seed), 소프트웨어 버전(Software Version), 최적화 알고리즘 상태, 체크포인트 정보(Checkpoint Information)를 기록하면 재현성(Reproducibility)과 진단 신뢰성(Diagnostic Reliability)을 향상시키는 데 도움이 된다.

효과적인 최적화를 위해서는 수렴 특성(Convergence Behavior), 검증 성능(Validation Performance), 기울기 통계(Gradient Statistics), 수치적 안정성(Numerical Stability), 계산 자원 소비량(Computational Resource Consumption)에 대한 지속적인 평가(Continuous Evaluation)가 필요하다. 모든 신경망 아키텍처와 학습 환경(Learning Environment)에서 최적의 결과를 보장하는 보편적인 최적화 알고리즘(Universal Optimizer)이나 구성은 존재하지 않는다. 이러한 과제를 해결하기 위해서는 수학적 최적화(Mathematical Optimization), 통계적 학습(Statistical Learning), 수치 컴퓨팅(Numerical Computing), 시스템 공학 원리(System Engineering Principle)를 통합해야 한다.
