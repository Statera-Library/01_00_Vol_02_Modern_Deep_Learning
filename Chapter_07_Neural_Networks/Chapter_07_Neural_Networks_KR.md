**Volume 00.02. Modern Deep Learning**

# 07. Neural Networks

## 07.00 Perceptrons

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

퍼셉트론(Perceptron)은 인공지능(Artificial Intelligence)과 신경망(Neural Network) 연구에서 가장 초기이자 기본적인 계산 모델(Computational Model) 중 하나이다. 1957년 프랭크 로젠블랫(Frank Rosenblatt)에 의해 소개된 퍼셉트론은 기계가 경험을 통해 패턴을 인식하는 방법을 학습할 수 있음을 입증하기 위해 설계되었다. 퍼셉트론은 수치 입력을 처리하고, 내부 매개변수를 조정하며, 학습된 관계를 기반으로 의사결정을 수행하는 인공 뉴런(Artificial Neuron)의 기본 개념을 확립하였다.

퍼셉트론의 개념적 기반은 생물학적 뉴런(Biological Neuron)을 단순화한 수학적 해석에서 비롯된다. 생물학적 뉴런은 수상돌기(Dendrite)를 통해 신호를 수신하고, 입력 정보를 통합하며, 특정 조건이 충족되면 전기적 신호를 전달한다. 이와 유사하게 인공 퍼셉트론(Artificial Perceptron)은 여러 입력값을 수신하고, 조정 가능한 가중치(Weight)를 사용하여 입력값을 결합하며, 사전에 정의된 활성화 메커니즘(Activation Mechanism)에 따라 출력값을 생성한다.

퍼셉트론은 입력 특성(Input Feature), 연결 가중치(Connection Weight), 편향 항(Bias Term), 합산 연산(Summation Operation), 활성화 함수(Activation Function)로 구성된다. 각각의 입력은 해결하고자 하는 문제의 측정 가능한 특성을 나타내며, 해당 가중치는 최종 의사결정에 대한 입력의 기여도를 결정한다. 가중치가 적용된 입력들은 하나의 수치로 결합되며, 활성화 함수는 이 값을 특정 클래스(Class)를 나타내는 이산적인 예측값(Discrete Prediction)으로 변환한다.

퍼셉트론의 수학적 연산은 입력 벡터(Input Vector)에 대한 아핀 변환(Affine Transformation)에서 시작된다. 각각의 입력값에 해당 가중치를 곱하고, 그 결과를 편향 항과 함께 합산한다. 이러한 연산은 일반적으로 활성화 이전 값(Pre-activation Value)이라고 불리는 중간값을 생성한다. 이후 임계값 기반 활성화 함수(Threshold-based Activation Function)는 퍼셉트론이 양성 또는 음성 분류 결과(Positive or Negative Classification Result)를 생성할지를 결정한다.

가중치(Weight)는 퍼셉트론의 동작을 결정하는 학습 가능한 매개변수(Trainable Parameter)를 나타낸다. 양의 가중치(Positive Weight)는 해당 입력 특성이 양의 활성화에 기여하는 정도를 증가시키는 반면, 음의 가중치(Negative Weight)는 그 기여도를 감소시킨다. 각 가중치의 크기는 입력 특성의 척도(Scale)에 대한 상대적인 영향력을 나타낸다. 학습(Training)을 통해 이러한 매개변수는 분류 성능(Classification Performance)을 향상시키기 위해 점진적으로 조정된다.

편향 항(Bias Term)은 입력값과 독립적으로 결정 경계(Decision Boundary)를 이동시킬 수 있도록 하여 추가적인 유연성을 제공한다. 편향 항이 없으면 결정 경계는 반드시 특성 공간(Feature Space)의 원점(Origin)을 통과해야 하므로 표현 가능한 분류 문제(Classification Problem)의 범위가 제한된다. 학습 가능한 편향(Trainable Bias)을 포함함으로써 퍼셉트론은 다양한 학습 데이터 분포(Training Data Distribution)에 대해 더욱 적절한 분류 경계(Classification Boundary)를 설정할 수 있다.

고전적인 퍼셉트론(Classical Perceptron)은 활성화 메커니즘으로 이진 계단 함수(Binary Step Function)를 사용한다. 가중합(Weighted Sum)이 지정된 임계값 조건(Threshold Condition)을 충족하면 퍼셉트론은 하나의 출력값을 생성하고, 그렇지 않으면 다른 출력값을 생성한다. 이러한 이산적 의사결정 메커니즘(Discrete Decision Mechanism)은 퍼셉트론을 이진 분류(Binary Classification)에 적합하게 만든다. 그러나 활성화 함수의 불연속적 특성(Discontinuous Behavior)으로 인해 기존의 경사 기반 최적화(Gradient-based Optimization)를 활성화 함수에 직접 적용하기 어렵다.

퍼셉트론 학습 알고리즘(Perceptron Learning Algorithm)은 학습 예제가 입력 특성과 이에 대응하는 목표 레이블(Target Label)을 포함하는 지도학습(Supervised Learning) 체계 내에서 동작한다. 학습 과정에서 퍼셉트론은 개별 학습 예제를 처리하고, 예측 출력값(Predicted Output)을 기대 출력값(Expected Output)과 비교한다. 분류 오류(Classification Error)가 발생하면 학습 알고리즘은 이후의 예측에서 유사한 오류가 발생할 가능성을 줄이기 위해 가중치와 편향을 수정한다.

매개변수 갱신 규칙(Parameter Update Rule)은 기대 출력값과 예측 출력값의 차이에 해당 입력값과 학습률(Learning Rate)을 곱하는 방식에 기반한다. 올바르게 분류된 학습 예제는 일반적으로 매개변수 조정을 필요로 하지 않는다. 잘못 분류된 학습 예제(Misclassified Example)는 결정 경계를 더욱 적절한 형태로 이동시키는 매개변수 갱신을 유발한다. 학습 예제에 반복적으로 노출됨으로써 모델의 분류 능력(Classification Capability)은 점진적으로 향상된다.

학습률(Learning Rate)은 학습 과정에서 매개변수가 조정되는 크기를 제어한다. 높은 학습률은 가중치와 편향에 더 큰 변화를 발생시키는 반면, 낮은 학습률은 더욱 점진적인 조정을 유도한다. 고전적인 퍼셉트론 알고리즘(Classical Perceptron Algorithm)에서는 적절한 수렴 조건(Convergence Condition)이 충족될 경우 일정한 양의 학습률만으로도 충분하다. 그럼에도 학습률은 현대 신경망 최적화(Neural Network Optimization)에서 더욱 중요해지는 핵심 개념을 제시한다.

기하학적 관점(Geometric Perspective)에서 퍼셉트론은 다차원 특성 공간(Multidimensional Feature Space) 내에 선형 결정 경계(Linear Decision Boundary)를 구성한다. 2차원 공간에서는 이러한 경계가 직선(Straight Line)에 해당하며, 3차원 공간에서는 평면(Plane)에 해당한다. 더 높은 차원의 공간에서는 결정 경계가 초평면(Hyperplane)으로 표현된다. 분류는 입력 특성 벡터(Input Feature Vector)가 결정 경계의 어느 쪽에 위치하는지를 판단함으로써 수행된다.

퍼셉트론 수렴 정리(Perceptron Convergence Theorem)는 학습 데이터가 선형 분리 가능(Linearly Separable)할 경우 고전적인 학습 알고리즘이 유한한 횟수의 매개변수 갱신을 통해 분리 초평면(Separating Hyperplane)을 식별할 수 있음을 확립한다. 이러한 이론적 특성은 학습 알고리즘(Learning Algorithm)과 데이터 기하학(Data Geometry) 사이의 관계를 이해하는 데 중요한 기반을 제공한다. 그러나 수렴(Convergence)이 이루어졌다고 해서 결과적으로 생성된 분류기(Classifier)가 이전에 관측하지 못한 학습 외 예제에 대해 최적의 일반화 성능(Generalization Performance)을 보장하는 것은 아니다.

단층 퍼셉트론(Single-layer Perceptron)의 근본적인 한계는 선형 분리가 불가능한 분류 문제를 해결할 수 없다는 점이다. 논리곱(AND)과 논리합(OR) 같은 논리 연산(Logical Operation)은 개별 퍼셉트론을 사용하여 표현할 수 있지만, 일반적으로 XOR이라고 알려진 배타적 논리합(Exclusive OR)은 단일 퍼셉트론으로 직접 표현할 수 없다. 이러한 한계는 비선형 변환(Nonlinear Transformation)을 수행할 수 있는 신경망 아키텍처(Neural Network Architecture)를 개발해야 할 필요성을 보여주었다.

상호 연결된 다중 계층(Multiple Interconnected Layers)의 도입은 개별 퍼셉트론의 표현 한계(Representational Limitation)를 극복할 수 있는 경로를 제공하였다. 중간 계산 유닛(Intermediate Computational Unit)과 비선형 활성화 함수(Nonlinear Activation Function)를 결합함으로써 신경망은 점차 복잡한 결정 경계를 구성할 수 있다. 이러한 아키텍처 확장(Architectural Extension)은 다층 퍼셉트론(Multilayer Perceptron, MLP)의 개발로 이어졌으며, 현대 딥러닝 시스템(Modern Deep Learning System)의 구조적 기반을 확립하였다.

고전적인 퍼셉트론은 고도화된 인공지능 응용 분야에서 독립적인 모델(Standalone Model)로 사용되는 경우가 드물지만, 그 계산 원리(Computational Principle)는 현대 신경망 아키텍처의 핵심 기반으로 유지되고 있다. 완전 연결 계층(Fully Connected Layer), 합성곱 신경망(Convolutional Neural Network), 트랜스포머 순방향 신경망(Transformer Feedforward Network)은 모두 유사한 수학적 원리에서 파생된 가중 변환(Weighted Transformation)을 포함한다. 따라서 퍼셉트론에 대한 이해는 활성화 함수(Activation Function), 가중치 초기화(Weight Initialization), 기울기 흐름(Gradient Flow), 신경망 학습 동역학(Neural Network Training Dynamics)을 학습하기 위한 필수적인 출발점을 제공한다.

## 07.01 MLPs

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

다층 퍼셉트론(Multilayer Perceptron, MLP)은 상호 연결된 여러 계층의 인공 뉴런(Artificial Neuron)을 도입함으로써 고전적인 퍼셉트론(Classical Perceptron)의 계산 능력(Computational Capability)을 확장한 기본적인 인공 신경망 아키텍처(Artificial Neural Network Architecture)이다. 선형 분류(Linear Classification)로 제한되는 단일 퍼셉트론(Single Perceptron)과 달리, 다층 퍼셉트론은 정보의 연속적인 변환(Successive Transformation)을 통해 입력 특성(Input Feature)과 목표 출력(Target Output) 사이의 복잡한 비선형 관계(Nonlinear Relationship)를 학습할 수 있다.

다층 퍼셉트론의 아키텍처(Architecture)는 일반적으로 입력 계층(Input Layer), 하나 이상의 은닉 계층(Hidden Layer), 출력 계층(Output Layer)으로 구성된다. 입력 계층은 원본 데이터의 수치적 표현(Numerical Representation)을 수신하며, 은닉 계층은 중간 계산 변환(Intermediate Computational Transformation)을 수행한다. 출력 계층은 학습 목표(Learning Objective)에 적합한 예측값(Prediction)을 생성한다. 정보는 일반적으로 순환 연결(Recurrent Connection)을 형성하지 않고 입력 계층에서 출력 계층 방향으로 전파된다.

일반적인 다층 퍼셉트론 내부의 각 뉴런은 학습 가능한 연결 가중치(Trainable Connection Weight)를 통해 이전 계층의 모든 뉴런과 연결된다. 이러한 연결 패턴(Connectivity Pattern)은 일반적으로 완전 연결 아키텍처(Fully Connected Architecture) 또는 밀집 연결 아키텍처(Dense Architecture)라고 불린다. 개별 뉴런은 입력 신호의 가중 결합(Weighted Combination)을 계산하고, 편향 항(Bias Term)을 추가하며, 활성화 함수(Activation Function)를 적용한다. 이러한 연산들은 종합적으로 입력 표현(Input Representation)을 점진적으로 서로 다른 특성 공간(Feature Space)으로 변환한다.

다층 퍼셉트론의 수학적 기반(Mathematical Foundation)은 일련의 아핀 변환(Affine Transformation)과 그 뒤에 적용되는 비선형 활성화 함수(Nonlinear Activation Function)로 구성된다. 각 계층은 입력 벡터(Input Vector)에 가중치 행렬(Weight Matrix)을 곱하고, 편향 벡터(Bias Vector)를 더한 후, 결과값에 활성화 함수를 적용한다. 한 계층의 출력은 다음 계층의 입력이 되며, 이를 통해 복잡한 수학적 함수(Mathematical Function)를 표현할 수 있는 계층적 계산 구조(Hierarchical Computational Structure)가 형성된다.

비선형 활성화 함수(Nonlinear Activation Function)는 다층 퍼셉트론의 표현 능력(Representational Capability)에 필수적인 요소이다. 비선형 변환(Nonlinear Transformation)이 없다면 신경망의 깊이(Network Depth)와 관계없이 여러 완전 연결 계층(Fully Connected Layer)은 수학적으로 단일 아핀 변환과 동일하게 된다. 시그모이드(Sigmoid), 쌍곡 탄젠트(Hyperbolic Tangent, Tanh), 정류 선형 유닛(Rectified Linear Unit, ReLU)과 같은 활성화 함수는 다층 퍼셉트론이 비선형 관계를 근사하고 복잡한 결정 경계(Decision Boundary)를 구성할 수 있도록 한다.

은닉 계층(Hidden Layer)은 입력 데이터의 중간 표현(Intermediate Representation)을 발견하는 데 필요한 계산 능력을 제공한다. 학습 과정에서 이러한 계층 내부의 뉴런은 예측 목표(Prediction Objective)에 기여하는 입력 특성의 조합을 학습한다. 초기 계층(Early Layer)은 상대적으로 단순한 관계를 포착할 수 있으며, 이후 계층(Subsequent Layer)은 이러한 표현을 결합하여 더욱 복잡한 추상적 표현(Abstraction)을 형성할 수 있다. 다만 이러한 계층적 구성(Hierarchical Organization)이 항상 보장되는 것은 아니다.

복잡한 함수를 표현할 수 있는 다층 퍼셉트론의 능력은 보편 근사 정리(Universal Approximation Theorem)에 의해 뒷받침된다. 적절한 수학적 조건(Mathematical Condition)에서 충분히 넓은 은닉 계층과 적합한 비선형 활성화 함수를 포함하는 순방향 신경망(Feedforward Neural Network)은 콤팩트 정의역(Compact Domain)에서 연속 함수(Continuous Function)를 임의의 정확도로 근사할 수 있다. 그러나 이러한 정리가 효율적인 학습(Efficient Training)이나 성공적인 일반화(Generalization)를 보장하는 것은 아니다.

신경망의 깊이(Network Depth)와 너비(Network Width)는 다층 퍼셉트론의 계산 능력에 영향을 미치는 중요한 아키텍처 특성(Architectural Characteristic)이다. 깊이는 연속적으로 구성된 계산 계층(Computational Layer)의 수를 의미하며, 너비는 개별 계층에 포함된 뉴런의 수를 나타낸다. 깊은 아키텍처(Deep Architecture)는 특정 복잡한 함수를 얕은 신경망(Shallow Network)보다 효율적으로 표현할 수 있으며, 넓은 아키텍처(Wide Architecture)는 다양한 특성 조합(Feature Combination)을 학습하기 위한 추가적인 표현 용량(Capacity)을 제공한다.

순전파(Forward Propagation) 과정은 예측을 수행하는 동안 정보가 다층 퍼셉트론의 여러 계층을 통해 전달되는 방식을 설명한다. 입력 특성은 출력 계층이 최종 결과를 생성할 때까지 가중 연산(Weighted Operation)과 활성화 함수를 통해 순차적으로 변환된다. 학습 과정에서는 이러한 예측값을 기대 목표값(Expected Target)과 비교하며, 손실 함수(Loss Function)를 사용하여 예측 출력(Predicted Output)과 목표 출력(Desired Output) 사이의 차이를 정량화한다.

적절한 출력 계층(Output Layer)의 선택은 학습 문제(Learning Problem)의 특성에 따라 달라진다. 회귀 작업(Regression Task)은 일반적으로 연속적인 수치 예측값(Continuous Numerical Prediction)을 생성하기 위해 선형 출력 유닛(Linear Output Unit)을 사용한다. 이진 분류(Binary Classification)는 클래스 확률(Class Probability)을 추정하기 위해 시그모이드 출력(Sigmoid Output)을 자주 사용하며, 다중 클래스 분류(Multiclass Classification)는 여러 목표 범주(Target Category)에 대한 정규화된 확률 분포(Normalized Probability Distribution)를 생성하기 위해 일반적으로 소프트맥스 함수(Softmax Function)를 사용한다.

다층 퍼셉트론의 학습(Training)은 사전에 정의된 손실 함수를 최소화하기 위해 가중치(Weight)와 편향(Bias)을 조정하는 과정이다. 역전파 알고리즘(Backpropagation Algorithm)은 예측 오류(Prediction Error)에 관한 정보를 신경망의 역방향으로 전파함으로써 기울기(Gradient)를 계산한다. 이후 최적화 알고리즘(Optimization Algorithm)은 이러한 기울기를 사용하여 학습 가능한 매개변수(Trainable Parameter)를 갱신한다. 순전파와 역전파를 반복적으로 수행함으로써 신경망은 대표적인 학습 예제(Training Example)에 대한 성능을 향상시킬 수 있다.

다층 퍼셉트론 학습의 효과는 매개변수 초기화(Parameter Initialization), 활성화 함수 선택(Activation Function Selection), 학습률 설정(Learning Rate Configuration), 최적화 전략(Optimization Strategy)에 크게 의존한다. 부적절하게 초기화된 매개변수는 기울기가 연속적인 계층을 통해 전파되는 과정에서 지나치게 작아지거나 커지는 현상을 발생시킬 수 있다. 적절한 초기화 기법(Initialization Technique)과 신중하게 선택된 최적화 방법(Optimization Method)은 안정적인 정보 전파(Information Propagation)를 유지하고 학습 효율성(Training Efficiency)을 향상시키는 데 기여한다.

다층 퍼셉트론은 사용 가능한 학습 데이터의 양과 다양성에 비해 표현 용량(Representational Capacity)이 지나치게 커질 경우 과적합(Overfitting)에 취약해질 수 있다. 신경망은 이전에 관측하지 못한 데이터에 일반화할 수 있는 관계를 발견하는 대신 특정 학습 예제를 암기(Memorization)할 수 있다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 조기 종료(Early Stopping)를 포함한 정규화 기법(Regularization Technique)은 과도한 모델 복잡도(Model Complexity)를 제어하고 예측 신뢰성(Predictive Reliability)을 향상시키는 데 도움을 줄 수 있다.

다층 퍼셉트론의 계산 요구사항(Computational Requirement)은 계층과 뉴런의 수가 증가함에 따라 함께 증가한다. 완전 연결 계층은 모든 뉴런이 이전 계층의 모든 뉴런과 연결되기 때문에 상당히 많은 학습 가능한 매개변수를 포함할 수 있다. 이러한 연산은 행렬 곱셈(Matrix Multiplication)과 병렬 컴퓨팅 하드웨어(Parallel Computing Hardware)를 사용하여 효율적으로 구현할 수 있지만, 대규모 아키텍처(Large-scale Architecture)는 상당한 메모리(Memory)와 계산 자원(Computational Resource)을 필요로 한다.

다층 퍼셉트론은 정형 데이터 분석(Structured Data Analysis), 산업 진단(Industrial Diagnostics), 예지 보전(Predictive Maintenance), 센서 정보 처리(Sensor Information Processing), 비선형 시스템 모델링(Nonlinear System Modeling) 등 다양한 분야에 적용할 수 있다. 그러나 일반적인 완전 연결 아키텍처는 공간적 지역성(Spatial Locality), 시간적 의존성(Temporal Dependency), 관계적 구조(Relational Structure)를 명시적으로 활용하지 않는다. 합성곱 신경망(Convolutional Neural Network, CNN), 순환 신경망(Recurrent Neural Network, RNN), 트랜스포머(Transformer)와 같은 특화된 아키텍처(Specialized Architecture)는 이러한 구조적 특성을 더욱 직접적으로 처리한다.

현대 딥러닝 아키텍처(Modern Deep Learning Architecture)는 다층 퍼셉트론을 필수적인 계산 구성 요소(Computational Component)로 지속적으로 활용하고 있다. 트랜스포머 순방향 신경망(Transformer Feedforward Network), 분류 헤드(Classification Head), 특성 투영 모듈(Feature Projection Module), 멀티모달 표현 시스템(Multimodal Representation System)은 다층 퍼셉트론 기반 변환(MLP-based Transformation)을 빈번하게 사용한다. 따라서 다층 퍼셉트론의 아키텍처 원리(Architectural Principle)를 이해하는 것은 활성화 함수(Activation Function), 가중치 초기화(Weight Initialization), 기울기 흐름(Gradient Flow), 신경망 학습 동역학(Neural Network Training Dynamics)을 학습하기 위한 중요한 기반을 확립한다.

## 07.02 Activation Functions

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

활성화 함수(Activation Function)는 개별 뉴런(Neuron)이 입력 신호(Input Signal)를 출력 표현(Output Representation)으로 변환하는 방식을 결정하는 인공 신경망(Artificial Neural Network)의 기본적인 계산 구성 요소(Computational Component)이다. 뉴런이 입력값의 가중 결합(Weighted Combination)을 계산하고 편향 항(Bias Term)을 추가하면, 활성화 함수는 그 결과값을 처리한다. 이러한 변환을 통해 신경망은 기존의 선형 수학 연산(Linear Mathematical Operation)을 넘어서는 복잡한 관계를 모델링할 수 있다.

활성화 함수의 주요 목적은 신경망 아키텍처(Neural Network Architecture)에 비선형성(Nonlinearity)을 도입하는 것이다. 비선형 활성화 함수(Nonlinear Activation Function)가 없다면 신경망의 깊이(Network Depth)와 관계없이 연속적인 완전 연결 계층(Fully Connected Layer)은 수학적으로 단일 아핀 변환(Affine Transformation)으로 축소된다. 비선형성은 신경망이 복잡한 결정 경계(Decision Boundary)를 구성하고, 정교한 수학적 함수(Mathematical Function)를 근사하며, 고차원 데이터(High-dimensional Data)로부터 의미 있는 표현(Representation)을 발견할 수 있도록 한다.

이진 계단 함수(Binary Step Function)는 고전적인 퍼셉트론(Classical Perceptron)에서 사용된 가장 초기의 활성화 메커니즘(Activation Mechanism) 중 하나이다. 이 함수는 입력값이 사전에 정의된 임계값 조건(Threshold Condition)을 충족하는지에 따라 이산적인 출력값(Discrete Output)을 생성한다. 이러한 메커니즘은 기본적인 이진 분류(Binary Classification)에 적합하지만, 임계점에서의 불연속성(Discontinuity)과 그 외 영역에서 미분값(Derivative)이 0이라는 특성으로 인해 다층 신경망(Multilayer Neural Network)의 일반적인 경사 기반 학습(Gradient-based Training)에는 적합하지 않다.

시그모이드 활성화 함수(Sigmoid Activation Function)는 임의의 실수 입력값(Real-valued Input)을 0과 1 사이의 연속적인 출력값(Continuous Output)으로 변환한다. 부드럽고 미분 가능한 수학적 구조(Differentiable Mathematical Structure)는 역사적으로 시그모이드 함수를 초기 신경망의 중요한 구성 요소로 만들었다. 시그모이드 함수는 여전히 이진 분류 출력 계층(Binary Classification Output Layer)과 게이팅 메커니즘(Gating Mechanism)에서 유용하게 사용된다. 그러나 입력값이 큰 양수 또는 음수의 크기에 도달하면 미분값이 극도로 작아진다.

일반적으로 Tanh로 약칭되는 쌍곡 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function)는 입력값을 -1과 1 사이의 출력값으로 변환한다. 시그모이드 함수와 달리 쌍곡 탄젠트 함수는 영점 중심 출력(Zero-centered Output)을 생성하므로 최적화(Optimization)의 특정 측면을 개선할 수 있다. 그럼에도 두 함수 모두 입력값의 절댓값이 충분히 커지면 포화 현상(Saturation)을 나타내며, 이는 심층 신경망(Deep Neural Network)의 학습 과정에서 기울기 소실(Vanishing Gradient)을 유발하는 요인이 될 수 있다.

정류 선형 유닛(Rectified Linear Unit, ReLU)은 현대 딥러닝(Modern Deep Learning)에서 가장 영향력 있는 활성화 함수 중 하나가 되었다. ReLU는 입력값이 양수이면 해당 입력값을 그대로 반환하고, 그렇지 않으면 0을 반환한다. 계산의 단순성(Computational Simplicity)과 양수 영역에서 일정한 미분값을 유지하는 특성은 포화형 활성화 함수(Saturating Activation Function)와 비교하여 기울기 감쇠(Gradient Attenuation)를 감소시키는 데 기여한다. 이러한 특성으로 인해 ReLU는 다양한 심층 순방향 아키텍처(Deep Feedforward Architecture)와 합성곱 아키텍처(Convolutional Architecture)에서 특히 효과적이다.

이러한 장점에도 불구하고 ReLU에서는 일반적으로 죽은 ReLU 문제(Dying ReLU Problem)라고 불리는 현상이 발생할 수 있다. 뉴런의 활성화 이전 값(Pre-activation Value)이 학습 예제 전반에 걸쳐 음수로 유지되면 해당 뉴런의 출력값과 국소 기울기(Local Gradient)는 0이 된다. 결과적으로 관련 매개변수(Parameter)는 의미 있는 갱신(Update)을 더 이상 받지 못할 수 있다. 부적절한 가중치 초기화(Weight Initialization), 지나치게 높은 학습률(Learning Rate), 불리한 입력 분포(Input Distribution)는 이러한 현상이 발생할 가능성을 증가시킬 수 있다.

누설 정류 선형 유닛(Leaky ReLU)은 음수 입력 영역(Negative Input Region)에 작은 양의 기울기(Positive Slope)를 도입함으로써 기존 ReLU의 한계를 해결한다. 이러한 수정은 음수 입력값이 0이 아닌 출력값을 생성하도록 하며, 그렇지 않으면 비활성화될 뉴런을 통해 기울기가 전파될 수 있도록 한다. 매개변수화 정류 선형 유닛(Parametric ReLU, PReLU)은 음수 입력 영역의 기울기를 학습 가능한 매개변수(Trainable Parameter)로 설정하여 학습 목표(Learning Objective)에 따라 적응할 수 있도록 함으로써 이러한 개념을 확장한다.

지수 선형 유닛(Exponential Linear Unit, ELU)과 스케일링된 지수 선형 유닛(Scaled Exponential Linear Unit, SELU)은 음수 입력 영역에 지수 변환(Exponential Transformation)을 도입하면서 양수 입력에 대해서는 스케일링을 고려한 선형 동작(Linear Behavior)을 유지한다. 이러한 활성화 함수는 적절한 조건에서 활성화 값의 분포(Activation Distribution)를 개선할 수 있다. 특히 SELU는 자기 정규화 신경망(Self-normalizing Neural Network)과 밀접하게 관련되어 있지만, 그 이론적 특성(Theoretical Property)은 특정 초기화 조건(Initialization Condition)과 아키텍처 가정(Architectural Assumption)에 의존한다.

소프트플러스 활성화 함수(Softplus Activation Function)는 지수 표현식(Exponential Expression)에 로그 변환(Logarithmic Transformation)을 적용함으로써 ReLU의 부드러운 근사(Smooth Approximation)를 제공한다. ReLU와 달리 소프트플러스는 전체 입력 정의역(Input Domain)에서 미분 가능하다. 이러한 특성은 부드러운 수학적 변환(Smooth Mathematical Transformation)이나 양의 출력값(Positive-valued Output)을 요구하는 응용 분야에서 유리할 수 있다. 그러나 지수 연산(Exponential Operation)과 로그 연산(Logarithmic Operation)은 기존 ReLU와 비교하여 추가적인 계산 비용(Computational Cost)을 발생시킨다.

가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)은 트랜스포머 아키텍처(Transformer Architecture)와 파운데이션 모델(Foundation Model)에서 중요한 활성화 함수가 되었다. GELU는 엄격한 임계값(Strict Threshold)을 적용하는 대신 표준 가우시안 분포(Standard Gaussian Distribution)의 누적 분포 함수(Cumulative Distribution Function, CDF)에 따라 입력값의 크기를 조정한다. 이러한 부드러운 변환(Smooth Transformation)은 음수 입력값이 선택적으로 기여할 수 있도록 하며, 다양한 대규모 신경망(Large-scale Neural Network)에서 기존 정류 방식(Conventional Rectification)을 대체할 수 있는 효과적인 방법을 제공한다.

일반적으로 스위시(Swish)라고도 알려진 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)은 입력값에 해당 입력값의 시그모이드 변환(Sigmoid Transformation) 결과를 곱하여 출력값을 계산한다. 부드럽고 비단조적인 특성(Nonmonotonic Behavior)은 비선형 특성 처리(Nonlinear Feature Processing)를 위한 대안적인 접근 방식을 제공한다. 현대 신경망 아키텍처는 SwiGLU와 GEGLU 같은 게이트 기반 활성화 메커니즘(Gated Activation Mechanism)도 사용하며, 학습된 투영(Learned Projection)과 비선형 게이팅(Nonlinear Gating)을 결합하여 순방향 신경망 구성 요소(Feedforward Network Component)의 표현 능력(Expressive Capability)을 향상시킨다.

활성화 함수는 역전파(Backpropagation) 과정에서 기울기 전파(Gradient Propagation)에 직접적인 영향을 미친다. 활성화 함수의 미분값은 국소 기울기 정보(Local Gradient Information)가 연속적인 계산 계층(Computational Layer)을 통해 전달되는 방식을 결정한다. 포화형 활성화 함수는 기울기 소실을 유발하는 요인이 될 수 있으며, 활성화 함수와 가중치 분포(Weight Distribution)의 부적절한 조합은 학습의 불안정성(Training Instability)을 초래할 수 있다. 따라서 적절한 활성화 함수의 선택(Activation Selection)은 가중치 초기화(Weight Initialization) 및 정규화 전략(Normalization Strategy)과 연계하여 이루어져야 한다.

출력 활성화 함수(Output Activation Function)의 선택은 학습 목표의 수학적 요구사항(Mathematical Requirement)에 따라 달라진다. 선형 출력(Linear Output)은 일반적으로 제약이 없는 회귀(Unconstrained Regression)에 사용되며, 시그모이드 출력(Sigmoid Output)은 이진 분류(Binary Classification)와 다중 레이블 분류(Multilabel Classification)를 지원한다. 소프트맥스(Softmax)는 여러 로짓(Logit)을 상호 배타적인 클래스(Mutually Exclusive Class)에 대한 정규화된 확률 분포(Normalized Probability Distribution)로 변환한다. 학습 과정에서는 수치적으로 안정적인 손실 함수 구현(Numerically Stable Loss Implementation)이 로짓을 직접 처리하는 경우가 많다.

실제 신경망 엔지니어링(Neural Network Engineering)에서 활성화 함수의 선택은 표현 용량(Representational Capacity), 기울기 안정성(Gradient Stability), 계산 효율성(Computational Efficiency), 배포 요구사항(Deployment Requirement) 사이의 균형을 고려하는 과정이다. ReLU는 자원이 제한된 추론(Resource-constrained Inference) 환경에서 여전히 매력적인 선택이며, GELU와 게이트 기반 변형(Gated Variant)은 트랜스포머 기반 시스템(Transformer-based System)에서 널리 사용된다. 이러한 비선형 변환(Nonlinear Transformation)에 대한 이해는 가중치 초기화(Weight Initialization), 기울기 흐름(Gradient Flow), 신경망 학습 동역학(Neural Network Training Dynamics)을 학습하기 위한 필수적인 기반을 제공한다.

## 07.03 Weight Initialization

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

가중치 초기화(Weight Initialization)는 최적화(Optimization)가 시작되기 전에 학습 가능한 연결 가중치(Trainable Connection Weight)의 초기값을 결정하는 신경망 학습(Neural Network Training)의 기본적인 과정이다. 이러한 초기 매개변수(Initial Parameter)는 순방향 계산(Forward Computation) 과정에서 정보가 신경망을 통해 전파되는 방식과 역전파(Backpropagation) 과정에서 기울기(Gradient)가 전파되는 방식에 영향을 미친다. 적절한 초기화는 학습에 유리한 초기 조건(Initial Condition)을 확립하고 안정적이고 효율적인 수렴(Convergence)에 기여한다.

신경망이 더욱 깊고 복잡해짐에 따라 가중치 초기화의 중요성은 더욱 명확해진다. 각 계산 계층(Computational Layer)은 가중 연산(Weighted Operation)과 활성화 함수(Activation Function)를 통해 입력값을 변환한다. 초기 가중치가 지나치게 크거나 작으면 연속적인 변환(Successive Transformation)이 수치적 신호(Numerical Signal)를 증폭하거나 억제할 수 있다. 이러한 영향은 여러 계층에 걸쳐 누적될 수 있으며, 심층 신경망(Deep Neural Network)을 효과적으로 학습시키는 것을 어렵게 만든다.

모든 가중치를 0으로 초기화하는 영점 초기화(Zero Initialization)는 일반적으로 은닉 계층(Hidden Layer)에 적합하지 않다. 이는 뉴런(Neuron)이 서로 다른 계산 동작(Computational Behavior)을 형성하는 것을 방해하기 때문이다. 동일한 입력값을 수신하고 동일한 매개변수를 가진 같은 계층의 뉴런들은 동일한 출력값을 생성하고 동일한 기울기 갱신(Gradient Update)을 받을 수 있다. 대칭성 문제(Symmetry Problem)라고 알려진 이러한 현상은 신경망이 다양한 특성 표현(Feature Representation)을 학습하는 능력을 제한한다.

무작위 가중치 초기화(Random Weight Initialization)는 개별 연결 가중치에 서로 다른 초기값을 할당함으로써 대칭성 문제를 해결한다. 이러한 값들은 일반적으로 균등 분포(Uniform Distribution) 또는 가우시안 분포(Gaussian Distribution)와 같은 확률 분포(Probability Distribution)에서 표본 추출(Sampling)을 통해 생성된다. 무작위 초기화는 학습 과정에서 뉴런들이 서로 다른 반응을 형성할 수 있도록 한다. 그러나 선택된 분포의 통계적 특성(Statistical Property)이 학습 안정성(Training Stability)에 큰 영향을 미치므로 단순한 무작위성(Randomness)만으로는 충분하지 않다.

초기화된 가중치의 분산(Variance)은 신경망 활성화 값(Neural Activation)의 크기를 제어하는 데 특히 중요한 역할을 한다. 가중치 분산(Weight Variance)이 지나치게 작으면 정보가 연속적인 계층을 통해 전파됨에 따라 활성화 값이 점진적으로 0에 가까워질 수 있다. 반대로 분산이 지나치게 크면 활성화 값의 크기가 불안정해질 수 있다. 효과적인 초기화 방법(Initialization Method)은 신경망 전체에서 적절한 신호 통계 특성(Signal Statistics)을 유지하는 것을 목표로 한다.

글로럿 초기화(Glorot Initialization)라고도 알려진 자비에 초기화(Xavier Initialization)는 시그모이드(Sigmoid)와 쌍곡 탄젠트(Hyperbolic Tangent, Tanh) 같은 활성화 함수를 사용하는 신경망에서 신호 전파(Signal Propagation)를 개선하기 위해 개발되었다. 이 방법은 각 계층과 관련된 입력 연결(Input Connection) 및 출력 연결(Output Connection)의 수를 사용하여 초기 가중치 분산을 결정한다. 주요 목적은 연속적인 계산 계층에 걸쳐 순방향 활성화(Forward Activation)와 역방향 기울기(Backward Gradient)의 통계적 특성 사이에서 균형을 유지하는 것이다.

입력 연결 수(Fan-in)와 출력 연결 수(Fan-out)의 개념은 다양한 초기화 전략(Initialization Strategy)의 핵심을 구성한다. 입력 연결 수는 하나의 계산 유닛(Computational Unit)에 기여하는 입력 연결의 수를 나타내며, 출력 연결 수는 해당 계산 유닛의 기여를 전달받는 출력 연결의 수를 나타낸다. 자비에 초기화는 일반적으로 입력 연결 수와 출력 연결 수의 합으로 2를 나눈 값을 분산으로 사용하며, 임의적인 무작위 매개변수 할당(Random Parameter Assignment)을 대체하는 이론적 근거가 있는 방법을 제공한다.

카이밍 초기화(Kaiming Initialization)라고도 불리는 헤 초기화(He Initialization)는 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수를 사용하는 신경망을 위해 특별히 개발되었다. ReLU는 음수 입력값을 억제하므로 기존 초기화 방식의 가정(Initialization Assumption)을 수정할 필요가 있다. 헤 초기화는 일반적으로 입력 연결 수로 2를 나눈 값을 분산으로 갖는 가중치를 할당함으로써 정류 연산(Rectification)과 관련된 신호 크기(Signal Magnitude)의 감소를 보상한다.

르쿤 초기화(LeCun Initialization)는 일반적으로 입력 연결 수의 역수(Reciprocal)를 분산으로 갖는 초기 가중치를 할당하는 또 다른 분산 기반 접근 방식(Variance-based Approach)을 제공한다. 이러한 전략은 스케일링된 지수 선형 유닛(Scaled Exponential Linear Unit, SELU) 활성화 함수를 사용하는 신경망과 특히 밀접하게 관련된다. 적절한 아키텍처 조건(Architectural Condition)과 결합될 경우 르쿤 초기화는 자기 정규화 동작(Self-normalizing Behavior)을 지원하고 여러 계층에 걸쳐 안정적인 활성화 통계 특성(Activation Statistics)을 유지하는 데 기여한다.

직교 초기화(Orthogonal Initialization)는 가중치 행렬(Weight Matrix)의 차원에 따라 행(Row) 또는 열(Column)이 정규 직교 집합(Orthonormal Set)을 형성하도록 가중치 행렬을 구성한다. 이러한 접근 방식은 선형 변환(Linear Transformation) 과정에서 적절한 방향을 따라 신호의 크기를 보존하는 데 도움을 줄 수 있다. 직교 초기화는 반복적인 행렬 연산(Matrix Operation)이 기울기 소실(Vanishing Gradient) 또는 기울기 폭주(Exploding Gradient)를 유발할 수 있는 순환 신경망(Recurrent Neural Network, RNN)과 심층 아키텍처(Deep Architecture)에서 특히 중요하다.

편향 초기화(Bias Initialization)는 가중치 초기화와 다른 원리를 따른다. 가중치가 독립적으로 초기화되는 경우 일반적으로 편향(Bias)은 대칭성을 깨뜨리는 역할을 수행할 필요가 없기 때문이다. 따라서 편향 매개변수(Bias Parameter)는 흔히 0으로 초기화된다. 특정 아키텍처에서는 바람직한 초기 동작(Initial Behavior)을 유도하기 위해 특수한 편향값을 사용하기도 한다. 대표적인 예로 장단기 기억 신경망(Long Short-Term Memory, LSTM)의 양의 망각 게이트 편향(Positive Forget-gate Bias)이나 클래스 빈도(Class Frequency)를 반영하는 출력 편향(Output Bias)이 있다.

가중치 초기화는 잔차 연결(Residual Connection), 정규화 계층(Normalization Layer), 어텐션 메커니즘(Attention Mechanism), 신경망 깊이(Network Depth)와 같은 아키텍처 특성(Architectural Characteristic)도 고려해야 한다. 현대 트랜스포머 아키텍처(Modern Transformer Architecture)는 잔차 경로(Residual Pathway)를 따라 신호가 누적되는 현상을 제어하기 위해 특수한 매개변수 스케일링(Parameter Scaling) 기법을 자주 사용한다. 이러한 전략은 초기화가 전체 신경망 아키텍처와 독립적인 개별 연산(Isolated Operation)으로 항상 취급될 수 있는 것은 아님을 보여준다.

가중치 초기화와 기울기 흐름(Gradient Flow) 사이의 관계는 신경망 최적화(Neural Network Optimization)를 이해하는 데 필수적이다. 역전파 과정에서 기울기는 가중치 행렬과 활성화 함수의 미분값(Activation Derivative)에 의해 반복적으로 변환된다. 부적절한 초기화는 이러한 변환이 기울기 크기(Gradient Magnitude)를 지나치게 증폭하거나 감소시키도록 만들 수 있다. 적절한 초기화는 이러한 위험을 줄이고 초기 계산 계층(Early Computational Layer)이 의미 있는 학습 신호(Learning Signal)를 수신할 수 있도록 한다.

실제 딥러닝 엔지니어링(Deep Learning Engineering)에서는 활성화 분포(Activation Distribution), 기울기 노름(Gradient Norm), 매개변수 갱신 크기(Parameter Update Magnitude), 초기 학습 손실(Early Training Loss)을 모니터링함으로써 초기화 품질(Initialization Quality)을 평가할 수 있다. 초기 학습 단계에서 나타나는 비정상적인 통계적 동작(Abnormal Statistical Behavior)은 부적절한 초기화 또는 다른 학습 설정(Training Configuration)과의 비호환성(Incompatibility)을 나타낼 수 있다. 또한 난수 시드(Random Seed)는 재현 가능한 실험(Reproducible Experiment)과 다양한 초기화 전략 사이의 비교를 지원한다.

사전 학습된 신경망(Pretrained Neural Network)은 기존에 학습된 매개변수(Learned Parameter)가 무작위로 생성된 초기값을 대체하는 새로운 초기화 패러다임(Initialization Paradigm)을 도입한다. 전이 학습(Transfer Learning)과 파운데이션 모델 적응(Foundation Model Adaptation)은 이러한 접근 방식을 활용하여 이전에 획득한 표현(Representation)을 보존하고 학습 요구사항(Training Requirement)을 줄인다. 매개변수가 무작위로 초기화되든 사전 학습된 모델(Pretrained Model)로부터 상속되든, 초기 매개변수 구성(Initial Parameter Configuration)은 기울기 흐름과 이후의 학습 동역학(Training Dynamics)을 결정하는 핵심 요소로 유지된다.

## 07.04 Gradient Flow

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

기울기 흐름(Gradient Flow)은 학습 과정에서 신경망(Neural Network)의 계산 계층(Computational Layer)을 통해 기울기 정보(Gradient Information)가 전파되는 과정을 의미한다. 이는 손실 함수(Loss Function)의 영향이 개별 학습 가능한 매개변수(Trainable Parameter), 특히 초기 계층(Early Layer)에 위치한 매개변수에 얼마나 효과적으로 전달되는지를 결정한다. 적절한 기울기 흐름을 유지하는 것은 심층 신경망(Deep Neural Network)의 안정적인 최적화(Stable Optimization), 효율적인 매개변수 갱신(Parameter Update), 성공적인 학습을 위해 필수적이다.

순전파(Forward Propagation) 과정에서 입력 정보는 가중 변환(Weighted Transformation), 편향 추가(Bias Addition), 활성화 함수(Activation Function)로 구성된 연속적인 계층을 통과한다. 신경망이 예측값(Prediction)을 생성하면 손실 함수는 예측 출력(Predicted Output)과 기대 출력(Expected Output) 사이의 차이를 측정한다. 이후 역전파(Backpropagation)는 계산 구조(Computational Structure)를 역방향으로 탐색함으로써 학습 가능한 매개변수에 대한 손실 함수의 기울기를 계산한다.

기울기 흐름의 수학적 기반(Mathematical Foundation)은 미분학(Differential Calculus)의 연쇄 법칙(Chain Rule)이다. 여러 계산 함수(Computational Function)가 순차적으로 합성되면 각각의 미분값(Derivative)은 반복적인 곱셈을 통해 결합된다. 신경망에서 이러한 과정은 가중치 행렬(Weight Matrix), 활성화 함수의 미분값(Activation Derivative), 중간 계산 상태(Intermediate Computational State)를 포함한다. 결과적으로 초기 계층에 도달하는 기울기는 이후 계층(Subsequent Layer)에서 수행되는 변환에 의존한다.

기울기 소실 문제(Vanishing Gradient Problem)는 기울기의 크기(Gradient Magnitude)가 심층 신경망을 통해 역방향으로 전파되는 과정에서 점진적으로 감소할 때 발생한다. 작은 유효 스케일링 계수(Effective Scaling Factor)를 갖는 미분값이나 행렬 변환(Matrix Transformation)이 반복적으로 곱해지면 기울기가 0에 가까워질 수 있다. 결과적으로 초기 계층은 충분하지 않은 학습 신호(Learning Signal)를 수신하게 되며, 이는 극도로 느린 매개변수 갱신과 제한적인 표현 학습(Representation Learning)으로 이어진다.

시그모이드(Sigmoid)와 쌍곡 탄젠트(Hyperbolic Tangent, Tanh) 같은 포화형 활성화 함수(Saturating Activation Function)는 기울기 소실에 상당한 영향을 미칠 수 있다. 입력값이 포화 영역(Saturated Region)에 진입하면 이러한 함수의 미분값은 매우 작아진다. 이러한 미분값이 수많은 계산 계층에 걸쳐 반복적으로 곱해지면 기울기 정보가 심각하게 감쇠(Attenuation)될 수 있다. 이러한 현상은 역사적으로 기존 신경망(Conventional Neural Network)의 실질적인 학습 가능 깊이(Training Depth)를 제한하였다.

기울기 폭주 문제(Exploding Gradient Problem)는 역방향 전파 과정에서 기울기의 크기가 지나치게 증가하는 반대 상황을 나타낸다. 큰 유효 스케일링 계수를 갖는 반복적인 변환은 극도로 큰 매개변수 기울기(Parameter Gradient)를 생성할 수 있다. 이러한 동작은 불안정한 최적화(Unstable Optimization), 과도한 매개변수 갱신(Excessive Parameter Update), 수치적 오버플로(Numerical Overflow), 학습 손실(Training Loss)의 급격한 증가를 유발할 수 있으며, 궁극적으로 신경망의 성공적인 수렴(Convergence)을 방해할 수 있다.

가중치 초기화(Weight Initialization)는 매개변수 행렬(Parameter Matrix)의 초기 통계적 특성(Initial Statistical Property)을 결정함으로써 기울기 흐름에 직접적인 영향을 미친다. 자비에 초기화(Xavier Initialization)는 순방향 활성화 분산(Forward Activation Variance)과 역방향 기울기 분산(Backward Gradient Variance) 사이의 균형을 유지하는 것을 목표로 하며, 헤 초기화(He Initialization)는 정류 선형 활성화 함수(Rectified Linear Activation Function)의 영향을 보상한다. 적절한 초기화는 초기 학습 과정에서 심각한 신호 감쇠(Signal Attenuation) 또는 신호 증폭(Signal Amplification)이 발생할 가능성을 감소시킨다.

활성화 함수 선택(Activation Function Selection)은 기울기 전파(Gradient Propagation)에 영향을 미치는 또 다른 중요한 요소이다. 정류 선형 유닛(Rectified Linear Unit, ReLU)은 양수 입력 영역(Positive Input Region)에서 1의 미분값을 유지함으로써 포화형 활성화 함수와 관련된 기울기 감쇠(Gradient Attenuation)를 감소시킨다. 누설 정류 선형 유닛(Leaky ReLU), 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU), 시그모이드 선형 유닛(Sigmoid Linear Unit, SiLU)과 같은 대안은 서로 다른 기울기 특성(Gradient Characteristic)을 제공하며, 적절한 아키텍처 및 통계적 조건에서 최적화 동작(Optimization Behavior)을 개선할 수 있다.

정규화 기법(Normalization Technique)은 중간 표현(Intermediate Representation)의 통계적 특성을 제어함으로써 안정적인 기울기 흐름에 기여한다. 배치 정규화(Batch Normalization), 계층 정규화(Layer Normalization), 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)는 서로 다른 수학적 메커니즘(Mathematical Mechanism)을 통해 활성화 값의 척도(Activation Scale)를 조절하는 데 도움을 준다. 정규화가 모든 기울기 관련 문제를 제거하는 것은 아니지만, 최적화 안정성(Optimization Stability)을 향상시키고 매개변수 구성(Parameter Configuration)에 대한 민감도(Sensitivity)를 감소시킬 수 있다.

잔차 연결(Residual Connection)은 심층 신경망에서 기울기 전파를 개선하기 위한 가장 영향력 있는 아키텍처 기반 해결책(Architectural Solution) 중 하나이다. 계산 블록(Computational Block)의 입력값을 변환된 출력값에 직접 더함으로써 잔차 아키텍처(Residual Architecture)는 정보 전달(Information Transmission)을 위한 대체 경로(Alternative Pathway)를 형성한다. 이러한 항등 경로(Identity Pathway)는 기울기가 연속적인 비선형 변환(Nonlinear Transformation)에 전적으로 의존하지 않고 더욱 직접적으로 전파될 수 있도록 한다.

기울기 클리핑(Gradient Clipping)은 최적화 과정에서 지나치게 큰 기울기를 제어하기 위한 실용적인 기법이다. 기울기 노름 클리핑(Gradient Norm Clipping)은 기울기 벡터(Gradient Vector)의 노름(Norm)이 사전에 정의된 임계값(Threshold)을 초과할 경우 해당 벡터의 크기를 재조정한다. 반면 기울기 값 클리핑(Gradient Value Clipping)은 개별 기울기 성분(Gradient Component)의 값을 제한한다. 이러한 메커니즘은 파괴적인 매개변수 갱신(Destructive Parameter Update)의 위험을 감소시키지만, 불안정한 기울기 전파의 근본적인 원인(Underlying Cause)을 직접적으로 해결하는 것은 아니다.

순환 신경망(Recurrent Neural Network, RNN)에서는 동일한 계산 변환(Computational Transformation)이 시간적 시퀀스(Temporal Sequence)에 걸쳐 반복적으로 적용되기 때문에 기울기 흐름을 유지하는 것이 특히 어렵다. 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 장시간에 걸친 정보 유지(Information Retention)와 기울기 전파를 촉진하는 특수한 게이팅 메커니즘(Gating Mechanism)을 도입한다. 이러한 아키텍처는 장기 의존성(Long-term Dependency)의 학습 능력을 향상시키지만, 무제한적인 시간적 기억(Temporal Memory)을 보장하는 것은 아니다.

현대 트랜스포머 아키텍처(Modern Transformer Architecture)는 잔차 경로(Residual Pathway), 정규화 메커니즘(Normalization Mechanism), 신중하게 설계된 초기화 전략(Initialization Strategy), 어텐션 기반 정보 교환(Attention-based Information Exchange)을 통해 기울기 전파 문제를 해결한다. 잔차 연결에 대한 정규화 계층(Normalization Layer)의 상대적인 배치 위치는 학습 안정성(Training Stability)에 상당한 영향을 미친다. 사전 정규화 아키텍처(Pre-normalization Architecture)는 매우 깊은 트랜스포머 신경망을 학습할 때 더욱 유리한 기울기 전파 조건을 제공하는 경우가 많다.

수학적 관점(Mathematical Perspective)에서 계층 야코비안 행렬(Layer Jacobian Matrix)의 특잇값(Singular Value)은 기울기 동작(Gradient Behavior)에 대한 유용한 통찰을 제공한다. 반복적인 야코비안 변환(Jacobian Transformation)은 특정 방향의 기울기를 증폭시키는 동시에 다른 방향의 기울기를 억제할 수 있다. 특잇값을 적절한 범위 내에서 유지하는 것은 더욱 균형 잡힌 정보 전파(Information Propagation)를 지원하며, 이러한 특성은 동적 등거리성(Dynamical Isometry) 및 양호한 조건수의 신경망 최적화(Well-conditioned Neural Network Optimization)와 관련된다.

실제 기울기 흐름 분석(Gradient Flow Analysis)은 개별 계층에 걸쳐 기울기 노름(Gradient Norm), 활성화 분포(Activation Distribution), 매개변수 갱신 크기(Parameter Update Magnitude), 수치적 안정성(Numerical Stability)을 모니터링하는 과정을 포함한다. 전체 학습 과정에서 이러한 측정값을 비교하면 비활성 뉴런(Inactive Neuron), 불안정한 계산 블록(Unstable Computational Block), 불량한 조건수의 매개변수 구성(Poorly Conditioned Parameter Configuration)을 식별하는 데 도움이 된다. 이러한 진단 절차(Diagnostic Procedure)는 심층 아키텍처(Deep Architecture)를 개발하거나 대규모 파운데이션 모델(Large-scale Foundation Model)을 학습할 때 특히 중요하다.

궁극적으로 기울기 흐름은 신경망 아키텍처(Neural Network Architecture), 활성화 함수(Activation Function), 매개변수 초기화(Parameter Initialization), 정규화(Normalization), 수치 정밀도(Numerical Precision), 최적화 알고리즘(Optimization Algorithm) 사이의 상호작용으로부터 형성되는 시스템 수준의 특성(System-level Property)으로 이해해야 한다. 안정적인 기울기 전파(Stable Gradient Propagation)가 그 자체만으로 성공적인 학습을 보장하는 것은 아니지만, 효과적인 매개변수 적응(Parameter Adaptation), 표현 학습(Representation Learning), 신뢰성 있는 신경망 학습 동역학(Neural Network Training Dynamics)을 위한 필수적인 조건을 확립한다.

## 07.05 Training Dynamics

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

학습 동역학(Training Dynamics)은 학습 과정에서 신경망(Neural Network)의 학습 가능한 매개변수(Trainable Parameter)가 점진적으로 조정됨에 따라 변화하는 신경망의 동작을 설명한다. 이는 손실 함수(Loss Function), 기울기 전파(Gradient Propagation), 최적화 알고리즘(Optimization Algorithm), 매개변수 초기화(Parameter Initialization), 데이터 분포(Data Distribution), 아키텍처 특성(Architectural Characteristic) 사이의 상호작용을 포괄한다. 이러한 상호작용을 이해하는 것은 안정적이고 효율적이며 일반화 능력(Generalization Capability)을 갖춘 딥러닝 시스템(Deep Learning System)을 개발하는 데 필수적이다.

신경망 학습(Neural Network Training)은 무작위 초기화(Random Initialization) 또는 사전 학습된 가중치(Pretrained Weight)를 통해 설정된 초기 매개변수 구성(Initial Parameter Configuration)에서 시작된다. 각 학습 반복(Training Iteration) 과정에서 입력 데이터는 신경망을 통해 전파되고, 예측값(Prediction)이 생성되며, 손실 함수는 예측 오류(Prediction Error)를 평가한다. 역전파(Backpropagation)는 매개변수 기울기(Parameter Gradient)를 계산하며, 최적화 알고리즘은 이러한 기울기가 이후의 매개변수 갱신(Parameter Update)에 어떻게 영향을 미칠지를 결정한다.

손실 지형(Loss Landscape)은 신경망 매개변수(Neural Network Parameter)와 이에 대응하는 목적 함수(Objective Function)의 값 사이의 수학적 관계(Mathematical Relationship)를 나타낸다. 현대 신경망은 일반적으로 서로 다른 곡률(Curvature)을 갖는 영역, 안장점(Saddle Point), 상대적으로 평탄한 방향(Flat Direction)을 포함하는 매우 높은 차원의 비볼록 매개변수 공간(Nonconvex Parameter Space)에서 동작한다. 학습 동역학은 이러한 복잡한 손실 지형을 통해 최적화 알고리즘이 이동하는 최적화 궤적(Optimization Trajectory)을 반영한다.

경사 하강법(Gradient Descent)은 손실이 감소하는 방향으로 매개변수를 조정함으로써 손실 지형을 탐색하는 기본적인 메커니즘을 제공한다. 그러나 이러한 조정의 효과는 기울기 크기(Gradient Magnitude), 국소 곡률(Local Curvature), 학습률 설정(Learning Rate Configuration)에 의존한다. 지나치게 큰 갱신은 진동(Oscillation)이나 발산(Divergence)을 발생시킬 수 있는 반면, 지나치게 작은 갱신은 느린 수렴(Slow Convergence)과 비효율적인 계산 자원 활용(Computational Resource Utilization)을 초래할 수 있다.

확률적 경사 하강법(Stochastic Gradient Descent, SGD)은 전체 데이터셋(Dataset)이 아닌 무작위로 선택된 학습 데이터의 부분집합(Subset)을 사용하여 기울기를 추정함으로써 학습 과정에 변동성(Variability)을 도입한다. 이러한 확률적 동작(Stochastic Behavior)은 매개변수 갱신과 학습 손실(Training Loss)에 변동(Fluctuation)을 발생시킨다. 적절한 조건에서 기울기 잡음(Gradient Noise)은 최적화 과정이 손실 지형의 특정 불리한 영역에서 벗어나도록 도울 수 있으며, 일반화 성능(Generalization Performance)의 향상에도 기여할 수 있다.

배치 크기(Batch Size)는 각각의 기울기를 추정하는 데 사용되는 학습 예제의 수를 결정함으로써 학습 동역학에 상당한 영향을 미친다. 작은 배치는 일반적으로 잡음이 더 많은 기울기 추정값(Gradient Estimate)을 생성하는 반면, 큰 배치는 더욱 안정적인 추정값을 제공하고 높은 수준의 계산 병렬성(Computational Parallelism)을 가능하게 한다. 대규모 신경망 학습 전략(Large-scale Neural Network Training Strategy)을 설계할 때는 배치 크기, 학습률(Learning Rate), 기울기 잡음, 일반화 사이의 관계를 신중하게 고려해야 한다.

모멘텀 기반 최적화(Momentum-based Optimization)는 이전 기울기(Previous Gradient)의 정보를 통합함으로써 매개변수 갱신을 개선한다. 모멘텀(Momentum)은 현재 기울기에만 반응하는 대신 이전 최적화 방향(Optimization Direction)에 대한 이동 추정값(Moving Estimate)을 누적한다. 이러한 메커니즘은 일관된 하강 방향(Descent Direction)을 따라 이동하는 속도를 높이고, 불균일한 곡률(Uneven Curvature)을 갖는 영역에서 발생하는 진동을 감소시켜 복잡한 손실 지형을 더욱 효율적으로 탐색하는 데 기여할 수 있다.

Adam과 AdamW 같은 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)은 기울기 동작(Gradient Behavior)에 대한 통계적 추정값(Statistical Estimate)을 사용하여 매개변수 갱신 크기(Parameter Update Magnitude)를 조정한다. 이러한 알고리즘은 매개변수별 스케일링(Parameter-specific Scaling)을 제공함으로써 서로 다른 특성을 갖는 계산 계층(Computational Layer) 전반의 최적화를 개선할 수 있다. 또한 AdamW는 가중치 감쇠(Weight Decay)를 적응형 기울기 갱신(Adaptive Gradient Update)으로부터 분리하여 현대 신경망 학습 과정에서 매개변수 정규화(Parameter Regularization)를 더욱 직접적으로 제어할 수 있도록 한다.

학습률 스케줄링(Learning Rate Scheduling)은 전체 학습 과정에서 최적화 단계 크기(Optimization Step Size)에 제어된 변화를 도입한다. 워밍업 전략(Warmup Strategy)은 초기 학습 반복 과정에서 학습률을 점진적으로 증가시키는 반면, 감쇠 전략(Decay Strategy)은 이후 학습 단계에서 학습률을 점진적으로 감소시킨다. 코사인 어닐링(Cosine Annealing)과 기타 스케줄링 메커니즘(Scheduling Mechanism)은 빠른 초기 탐색(Initial Exploration)과 점차 정밀해지는 매개변수 조정(Parameter Refinement) 사이의 균형을 유지할 수 있지만, 그 효과는 학습 설정(Training Configuration)에 의존한다.

기울기 흐름(Gradient Flow)은 서로 다른 계산 계층이 효과적으로 학습할 수 있는 능력에 큰 영향을 미친다. 기울기 소실(Vanishing Gradient)은 초기 계층이 충분한 학습 신호(Learning Signal)를 수신하지 못하게 할 수 있으며, 기울기 폭주(Exploding Gradient)는 매개변수 갱신을 불안정하게 만들 수 있다. 적절한 가중치 초기화(Weight Initialization), 비선형 활성화 함수(Nonlinear Activation Function), 잔차 연결(Residual Connection), 정규화 메커니즘(Normalization Mechanism), 기울기 클리핑(Gradient Clipping)은 학습 과정에서 기울기의 크기를 관리 가능한 수준으로 유지하는 데 종합적으로 기여한다.

신경망은 연속적인 학습 단계(Training Stage)에 걸쳐 서로 다른 학습 동작(Learning Behavior)을 나타내는 경우가 많다. 초기 학습 반복에서는 지배적인 통계적 관계(Dominant Statistical Relationship)를 포착할 수 있으며, 이후 학습 반복에서는 표현(Representation)을 정교화하고 더욱 미묘한 패턴(Subtle Pattern)을 학습한다. 또한 신경망은 특정 실험 조건에서 그로킹(Grokking)과 같은 현상을 포함하는 지연된 일반화(Delayed Generalization)를 나타낼 수 있다. 이러한 관찰 결과는 학습 손실의 감소가 항상 일반화 성능의 향상과 직접적으로 일치하는 것은 아님을 보여준다.

최적화(Optimization)와 일반화(Generalization) 사이의 관계는 학습 동역학에서 핵심적으로 고려해야 할 사항이다. 신경망은 학습 손실을 지속적으로 감소시키는 동시에 검증 데이터(Validation Data)에 대한 성능이 저하될 수 있다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 데이터 증강(Data Augmentation), 조기 종료(Early Stopping)와 같은 정규화 메커니즘(Regularization Mechanism)은 최적화 궤적에 영향을 미치고 학습 데이터에 특화된 패턴(Training-specific Pattern)에 대한 과도한 의존성을 억제할 수 있다. 그러나 이러한 기법이 모든 상황에서 성능 향상을 보장하는 것은 아니다.

수치 정밀도(Numerical Precision)와 계산 인프라(Computational Infrastructure) 역시 학습 동작에 영향을 미치며, 특히 대규모 신경망(Large-scale Neural Network)에서 그 중요성이 더욱 커진다. 혼합 정밀도 학습(Mixed-precision Training)은 낮은 정밀도의 연산(Lower-precision Operation)과 필요한 경우 높은 정밀도의 계산(Higher-precision Computation)을 결합함으로써 메모리 요구사항(Memory Requirement)과 계산 비용(Computational Cost)을 감소시킨다. 손실 스케일링(Loss Scaling)은 16비트 부동소수점(FP16) 학습에서 기울기 언더플로(Gradient Underflow)를 방지하는 데 도움을 줄 수 있으며, 분산 기울기 동기화(Distributed Gradient Synchronization)와 수치적 반올림(Numerical Rounding)은 추가적인 변동성의 원인이 될 수 있다.

실제 학습 진단(Training Diagnostics)은 학습 손실(Training Loss), 검증 손실(Validation Loss), 기울기 노름(Gradient Norm), 활성화 분포(Activation Distribution), 학습률, 매개변수 갱신 크기를 지속적으로 모니터링하는 과정을 포함한다. 갑작스러운 손실 급증(Loss Spike), 지속적인 진동(Persistent Oscillation), 성능 정체(Stagnant Performance), 비유한 수치값(Nonfinite Numerical Value)은 불안정한 최적화(Unstable Optimization) 또는 부적절한 설정을 나타낼 수 있다. 계층별 측정(Layer-specific Measurement)과 통제된 실험(Controlled Experiment)은 아키텍처 문제(Architectural Problem)를 데이터 관련 문제(Data-related Problem) 또는 최적화 관련 문제(Optimization-related Problem)와 구분하는 데 도움을 준다.

궁극적으로 학습 동역학은 개별 알고리즘의 독립적인 동작(Isolated Behavior)이 아니라 여러 구성 요소의 상호작용으로부터 발현되는 시스템 수준의 특성(Emergent System-level Property)으로 이해해야 한다. 신경망 아키텍처(Neural Network Architecture), 초기화(Initialization), 활성화 함수(Activation Function), 기울기 흐름(Gradient Flow), 최적화(Optimization), 정규화(Regularization), 계산 정밀도(Computational Precision)는 학습이 진행되는 방식을 공동으로 결정한다. 이러한 관계를 이해하는 것은 계산 그래프(Computational Graph), 연쇄 법칙(Chain Rule), 역전파(Backpropagation), 현대 최적화 방법(Modern Optimization Method)을 학습하기 위한 개념적 기반(Conceptual Foundation)을 확립한다.
