**Volume 00.02. Modern Deep Learning**

# Chapter 00. Introduction

## 00.00 What is Deep Learning

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

딥러닝(Deep Learning)은 다수의 처리 계층(Processing Layer)으로 구성된 인공신경망(Artificial Neural Network)을 통해 계산 시스템(Computational System)이 데이터로부터 복잡한 패턴(Pattern)과 표현(Representation)을 학습할 수 있도록 하는 기계학습(Machine Learning)의 전문 분야이다. 개발자가 규칙과 의사결정 절차를 명시적으로 정의하는 전통적인 프로그래밍(Conventional Programming)과 달리, 딥러닝은 모델이 훈련(Training)을 통해 유용한 관계를 발견하도록 한다. 이렇게 학습된 관계는 예측(Prediction), 인식(Recognition), 생성(Generation), 의사결정(Decision-Making)을 지원한다.

딥(Deep)이라는 용어는 주로 신경망(Neural Network) 내부에 다수의 계산 계층(Computational Layer)이 존재한다는 것을 의미한다. 각 계층은 입력을 중간 표현(Intermediate Representation)으로 변환하며, 이러한 표현은 후속 계층의 입력으로 사용된다. 연속적인 변환(Transformation)을 통해 신경망은 점차 추상화된 정보 표현을 구성할 수 있다. 이러한 계층적 구조(Hierarchical Structure)는 기존 알고리즘으로 분석하기 어려운 복잡한 데이터를 딥러닝 시스템이 처리할 수 있도록 한다.

인공지능(Artificial Intelligence), 기계학습(Machine Learning), 딥러닝(Deep Learning)은 밀접하게 연관되어 있지만 서로 구별되는 기술 영역이다. 인공지능은 지능과 관련된 작업을 수행하도록 설계된 계산적 접근법(Computational Approach)을 포괄한다. 기계학습은 데이터와 경험을 통해 능력을 획득하는 데 중점을 두며, 딥러닝은 학습 신호(Training Signal)로부터 표현과 계산적 관계를 직접 학습하는 다층 신경망 구조(Multilayer Neural Architecture)에 중점을 둔다.

딥러닝의 근본적인 특징 중 하나는 표현 학습(Representation Learning)이다. 전통적인 기계학습(Traditional Machine Learning)은 분야별 전문가(Domain Expert)가 선택한 수동으로 설계된 특징(Manually Engineered Feature)에 의존하는 경우가 많다. 심층신경망(Deep Neural Network)은 훈련 과정에서 유용한 특징을 자동으로 발견할 수 있다. 예를 들어 영상 인식(Image Recognition)에서 초기 계층은 경계선(Edge)과 질감(Texture)을 식별하고, 심층 계층은 이러한 패턴을 결합하여 형태(Shape), 객체(Object), 의미적 관계(Semantic Relationship)에 대한 표현을 구성할 수 있다.

신경망의 기본적인 계산 구성요소는 인공 뉴런(Artificial Neuron)이다. 인공 뉴런은 수치적 입력(Numerical Input)을 받아 조정 가능한 가중치(Weight)와 편향(Bias)을 사용하여 결합하고, 일반적으로 비선형 활성화 함수(Nonlinear Activation Function)를 적용한다. 신경망은 이러한 계산 연산을 상호 연결된 계층으로 구성한다. 인공신경망은 생물학적 신경계(Biological Nervous System)에서 개념적 영감을 얻었지만, 인간 두뇌를 정확하게 모사한 시스템이라기보다는 수학적 추상화(Mathematical Abstraction)에 해당한다.

비선형 활성화 함수(Nonlinear Activation Function)는 신경망이 단순한 선형 변환(Linear Transformation)을 넘어 복잡한 관계를 표현할 수 있도록 하므로 필수적이다. 비선형 연산(Nonlinear Operation)이 없다면 연속적으로 연결된 선형 계층은 단일 선형 변환과 동일하게 유지된다. ReLU, 시그모이드(Sigmoid), GELU와 같은 활성화 함수는 서로 다른 계산적 특성(Computational Property)을 제공하여 신경망이 복잡한 함수를 근사하고 데이터 내부의 비선형 구조(Nonlinear Structure)를 발견할 수 있도록 한다.

딥러닝 모델은 훈련(Training)이라고 하는 과정을 통해 자신의 능력을 획득한다. 훈련 과정에서 입력 데이터(Input Data)는 신경망을 통과하여 예측값 또는 기타 출력값을 생성한다. 손실 함수(Loss Function)는 정의된 학습 목표(Learning Objective)를 기준으로 이러한 출력값을 평가한다. 이후 훈련 알고리즘(Training Algorithm)은 손실을 감소시키기 위해 모델 매개변수(Model Parameter)를 조정한다. 반복적인 최적화(Iterative Optimization)는 신경망이 의도된 계산 작업을 수행하는 능력을 점진적으로 향상시킨다.

역전파(Backpropagation)는 심층신경망을 훈련하기 위한 근본적인 메커니즘(Mechanism)을 제공한다. 역전파는 개별 매개변수의 변화가 손실 함수에 어떠한 영향을 미치는지를 나타내는 기울기(Gradient)를 계산한다. 확률적 경사하강법(Stochastic Gradient Descent, SGD)과 Adam 같은 최적화 알고리즘(Optimization Algorithm)은 이러한 기울기를 사용하여 모델 매개변수를 갱신한다. 역전파와 수치 최적화(Numerical Optimization)는 반복적인 계산을 통해 대규모 신경망이 방대한 데이터세트(Dataset)로부터 학습할 수 있도록 한다.

딥러닝은 다양한 학습 패러다임(Learning Paradigm)을 지원한다. 지도학습(Supervised Learning)은 레이블이 지정된 예제(Labeled Example)를 사용하여 예측 능력을 획득하는 반면, 비지도학습(Unsupervised Learning)은 명시적인 목표 레이블 없이 데이터 내부의 구조를 발견한다. 준지도학습(Semi-Supervised Learning)은 레이블이 지정된 정보와 지정되지 않은 정보를 결합하며, 자기지도학습(Self-Supervised Learning)은 데이터 자체로부터 학습 목표를 구성한다. 강화학습(Reinforcement Learning)은 보상 기반 상호작용(Reward-Based Interaction)을 통해 의사결정 정책(Decision-Making Policy)을 개발한다.

딥러닝 모델의 아키텍처(Architecture)는 정보가 처리되고 변환되는 방식을 결정한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 영상 내부의 공간적 관계(Spatial Relationship)를 활용하며, 순환 신경망(Recurrent Neural Network, RNN)은 순환 상태(Recurrent State)를 통해 순차적 정보(Sequential Information)를 처리한다. 트랜스포머(Transformer)는 어텐션 메커니즘(Attention Mechanism)을 사용하여 입력 요소 간의 관계를 모델링하며, 그래프 신경망(Graph Neural Network, GNN)은 노드(Node)와 간선(Edge)으로 표현되는 상호 연결된 개체를 처리한다.

어텐션 메커니즘(Attention Mechanism)은 현대 딥러닝의 능력을 크게 확장하였다. 어텐션은 모든 정보를 고정된 계산적 관계를 통해 처리하는 대신, 모델이 서로 다른 입력 요소에 문맥 의존적 중요도(Context-Dependent Importance)를 할당할 수 있도록 한다. 자기 어텐션(Self-Attention)은 시퀀스(Sequence) 내부의 상호작용을 가능하게 하며, 교차 어텐션(Cross-Attention)은 서로 다른 출처의 정보를 연결한다. 이러한 메커니즘은 언어 처리(Language Processing)와 다중모달 표현 학습(Multimodal Representation Learning)을 지원한다.

데이터(Data)는 훈련 예제가 모델이 발견할 수 있는 통계적 관계(Statistical Relationship)를 결정하기 때문에 딥러닝의 핵심 자원이다. 데이터의 품질(Quality), 다양성(Diversity), 정확성(Accuracy), 분포(Distribution)는 학습 결과에 직접적인 영향을 미친다. 대규모 데이터세트(Large-Scale Dataset)는 더욱 우수한 능력을 갖춘 모델의 개발을 지원할 수 있지만, 단순히 데이터의 양을 증가시키는 것만으로 신뢰할 수 있는 성능이 보장되지는 않는다. 효과적인 학습을 위해서는 적절한 데이터 준비(Data Preparation), 표본 추출(Sampling), 평가 절차(Evaluation Procedure)가 필요하다.

컴퓨팅 인프라(Computing Infrastructure)는 딥러닝의 또 다른 필수 구성요소이다. 대규모 신경망을 훈련하는 과정에는 방대한 행렬 연산(Matrix Operation), 기울기 계산(Gradient Computation), 매개변수 갱신(Parameter Update)이 포함된다. 그래픽 처리 장치(Graphics Processing Unit, GPU), 텐서 처리 장치(Tensor Processing Unit, TPU), 특수 인공지능 가속기(AI Accelerator)는 이러한 작업 부하(Workload)에 필요한 병렬 계산(Parallel Computation) 능력을 제공한다. 분산 훈련(Distributed Training)은 모델과 데이터세트가 개별 컴퓨팅 장치의 처리 용량을 넘어 확장될 수 있도록 한다.

딥러닝의 주요 목표 중 하나는 일반화(Generalization)이며, 이는 훈련된 모델이 이전에 접하지 않은 데이터(Unseen Data)에 대해서도 효과적으로 작동하는 능력을 의미한다. 전이 가능한 관계(Transferable Relationship)를 발견하지 못하고 훈련 예제만 암기하는 신경망은 과적합(Overfitting) 문제를 겪을 수 있다. 정규화(Regularization), 데이터 증강(Data Augmentation), 드롭아웃(Dropout), 조기 종료(Early Stopping)는 이러한 문제를 완화하는 데 도움을 준다. 일반화 능력을 신뢰성 있게 평가하기 위해서는 독립적인 검증(Validation)과 시험(Testing)이 필요하다.

현대 딥러닝(Modern Deep Learning)은 사전 훈련 모델(Pretrained Model)과 전이학습(Transfer Learning)에 점차 더 많이 의존하고 있다. 개발자는 모든 신경망을 처음부터 훈련하는 대신 이전 훈련 과정에서 획득한 표현을 재사용할 수 있다. 미세조정(Fine-Tuning)과 도메인 적응(Domain Adaptation)은 사전 훈련 모델이 감소된 훈련 요구사항으로 특화된 작업을 수행할 수 있도록 한다. 이러한 접근법은 재사용 가능한 인공지능 모델(Reusable AI Model)과 대규모 기반 모델 생태계(Foundation Model Ecosystem)를 위한 기술적 토대를 제공한다.

딥러닝은 예측(Prediction)과 분류(Classification)를 넘어 생성 모델링(Generative Modeling)으로도 확장된다. 생성 신경망(Generative Neural Network)은 텍스트(Text), 영상(Image), 음성(Audio), 동영상(Video), 계산적 표현(Computational Representation)을 포함하는 새로운 콘텐츠를 생성할 수 있도록 통계적 구조(Statistical Structure)를 학습한다. 자기회귀 모델(Autoregressive Model), 변분 오토인코더(Variational Autoencoder, VAE), 생성적 적대 신경망(Generative Adversarial Network, GAN), 확산 모델(Diffusion Model)은 복잡한 데이터 분포(Data Distribution)를 학습하고 생성하기 위한 서로 다른 접근법을 구현한다.

다중모달 딥러닝(Multimodal Deep Learning)은 서로 다른 감각적 영역과 정보 영역의 데이터를 통합된 계산 프레임워크(Unified Computational Framework) 내부에서 결합한다. 모델은 언어(Language), 영상(Image), 음성(Audio), 동영상(Video), 물리적 센서 측정값(Physical Sensor Measurement) 사이의 관계를 학습할 수 있다. 공유 표현 공간(Shared Representation Space)은 교차 모달 검색(Cross-Modal Retrieval), 해석(Interpretation), 생성(Generation)을 가능하게 한다. 이러한 능력은 자율 시스템(Autonomous System), 로보틱스(Robotics), 새롭게 등장하는 물리 인공지능(Physical AI) 응용 분야에서 특히 중요하다.

딥러닝의 실질적인 배포(Deployment)를 위해서는 모델 정확도(Model Accuracy), 계산 지연시간(Computational Latency), 메모리 사용량(Memory Consumption), 에너지 효율성(Energy Efficiency), 운영 신뢰성(Operational Reliability) 사이의 균형을 유지해야 한다. 가지치기(Pruning), 양자화(Quantization), 지식 증류(Knowledge Distillation), 저랭크 근사(Low-Rank Approximation)와 같은 모델 압축(Model Compression) 기술은 계산 요구사항을 감소시킬 수 있다. 이러한 기술은 클라우드 인프라(Cloud Infrastructure), 임베디드 컴퓨팅 플랫폼(Embedded Computing Platform), 자원이 제한된 엣지 장치(Edge Device)에서의 모델 배포를 지원한다.

딥러닝은 다양한 능력에도 불구하고 중요한 한계(Limitation)를 가지고 있다. 신경망은 의도하지 않은 상관관계(Unintended Correlation)를 학습하거나 훈련 데이터에 포함된 편향(Bias)을 재현할 수 있으며, 익숙하지 않은 조건에서 신뢰하기 어려운 출력값을 생성할 수 있다. 또한 내부 표현(Internal Representation)을 해석하기 어려울 수 있다. 높은 예측 정확도(Predictive Accuracy)가 반드시 인과적 이해(Causal Understanding), 논리적 추론(Logical Reasoning), 진정한 이해(Genuine Comprehension)를 입증하는 것은 아니다. 따라서 책임 있는 배포(Responsible Deployment)를 위해서는 체계적인 평가(Systematic Evaluation)와 모니터링(Monitoring)이 필요하다.

딥러닝은 현대 인공지능(Modern Artificial Intelligence)의 기반을 구성하는 근본적인 계산 패러다임(Computational Paradigm)이다. 그 중요성은 통계적 학습(Statistical Learning)과 신경망 최적화(Neural Network Optimization)에서부터 기반 모델(Foundation Model), 생성형 인공지능(Generative AI), 자율 에이전트(Autonomous Agent), 체화 지능(Embodied Intelligence)에 이르기까지 광범위하게 확장된다. 딥러닝의 원리(Principle), 아키텍처(Architecture), 훈련 메커니즘(Training Mechanism), 한계(Limitation)를 이해하는 것은 고급 학습 방법론(Advanced Learning Methodology)과 차세대 지능형 시스템(Next-Generation Intelligent System)을 탐구하기 위한 기술적 토대를 확립한다.

## 00.01 The Deep Learning Revolution

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

딥러닝 혁명(Deep Learning Revolution)은 인공지능(Artificial Intelligence)의 근본적인 변화를 의미하며, 계산 시스템(Computational System)이 수동으로 설계된 규칙과 특징에서 자동으로 학습된 표현(Automatically Learned Representation)으로 전환되는 과정을 나타낸다. 인공신경망(Artificial Neural Network)은 수십 년 전부터 존재했지만, 계산 하드웨어(Computational Hardware), 데이터 가용성(Data Availability), 학습 알고리즘(Learning Algorithm)의 발전이 융합되어 대규모 신경망 훈련(Large-Scale Neural Network Training)이 가능해지기 전까지는 실질적인 능력이 제한적이었다.

초기 인공지능 연구는 명시적 규칙(Explicit Rule), 논리적 추론(Logical Reasoning), 구조화된 지식(Structured Knowledge)을 통해 지능을 표현하려는 기호주의적 접근법(Symbolic Approach)이 지배적이었다. 이러한 시스템은 특화된 환경에서 유용한 능력을 보여주었지만, 불확실성(Uncertainty), 인식(Perception), 복잡한 현실 세계의 정보(Real-World Information)를 처리하는 데 어려움을 겪었다. 인간의 지식을 수동으로 부호화하는 작업의 어려움은 연구자들이 대안적인 학습 기반 접근법(Learning-Based Approach)을 탐구하도록 유도하였다.

인공신경망(Artificial Neural Network)은 생물학적 정보 처리(Biological Information Processing)에서 영감을 얻은 대안적인 계산 패러다임(Computational Paradigm)으로 등장하였다. 퍼셉트론(Perceptron)을 포함한 초기 모델은 기계가 조정 가능한 매개변수(Adjustable Parameter)를 통해 단순한 분류 능력(Classification Capability)을 획득할 수 있음을 입증하였다. 그러나 제한된 계산 자원(Computational Resource), 부족한 훈련 데이터세트(Training Dataset), 불충분한 최적화 방법(Optimization Method)으로 인해 초기 신경망은 복잡한 비선형 문제(Nonlinear Problem)를 해결하는 데 한계가 있었다.

1980년대 역전파(Backpropagation)의 발전과 대중화는 다층 신경망(Multilayer Neural Network)을 훈련하기 위한 중요한 토대를 확립하였다. 역전파는 상호 연결된 계산 계층(Computational Layer) 전반에 걸쳐 기울기(Gradient)를 효율적으로 계산함으로써 연구자들이 신경망 내부의 매개변수(Parameter)를 최적화할 수 있도록 하였다. 그럼에도 불구하고 수치적 불안정성(Numerical Instability), 계산 능력의 한계(Computational Limitation), 불충분한 훈련 데이터(Training Data)로 인해 심층 아키텍처(Deep Architecture)를 훈련하는 작업은 여전히 어려웠다.

1990년대와 2000년대 초반에는 전통적인 기계학습 방법(Conventional Machine Learning Method)이 심층신경망보다 더 우수한 실질적 결과를 달성하는 경우가 많았다. 서포트 벡터 머신(Support Vector Machine, SVM), 의사결정 트리(Decision Tree), 확률적 모델(Probabilistic Model), 앙상블 학습(Ensemble Learning)은 산업 및 과학 응용 분야 전반에서 널리 채택되었다. 이러한 접근법은 정교하게 설계된 특징(Engineered Feature)에 의존하는 경우가 많았으며, 복잡한 정보를 효과적으로 표현하기 위해 상당한 수준의 도메인 전문지식(Domain Expertise)이 필요하였다.

2000년대 중반에는 표현 학습(Representation Learning)과 계층별 사전 훈련(Layer-Wise Pretraining)의 발전을 통해 심층신경망에 대한 관심이 다시 증가하였다. 심층 신뢰 신경망(Deep Belief Network, DBN), 오토인코더(Autoencoder), 관련 아키텍처는 다층 시스템(Multilayer System)이 의미 있는 내부 표현(Internal Representation)을 획득할 수 있음을 입증하였다. 이러한 발전은 기존의 훈련 과정에서 발생하던 일부 어려움을 극복하는 데 기여하였으며, 더욱 깊은 계산 아키텍처(Computational Architecture)에 대한 추가적인 연구를 촉진하였다.

2012년 이미지넷 경진대회(ImageNet Competition)는 딥러닝 혁명의 결정적인 이정표(Milestone)가 되었다. 그래픽 처리 장치(Graphics Processing Unit, GPU)를 사용하여 훈련된 심층 합성곱 신경망(Deep Convolutional Neural Network)인 알렉스넷(AlexNet)은 경쟁 관계에 있던 영상 분류 방법(Image Classification Method)보다 상당한 성능 향상을 달성하였다. 이러한 성공은 신경망이 대규모 데이터세트(Large-Scale Dataset)로부터 강력한 시각적 표현(Visual Representation)을 직접 학습할 수 있으며, 수동으로 설계된 특징에 대한 의존성을 감소시킬 수 있음을 입증하였다.

그래픽 처리 장치(Graphics Processing Unit, GPU)는 딥러닝의 발전을 가속화하는 데 혁신적인 역할을 수행하였다. 본래 그래픽 렌더링(Graphics Rendering)을 위해 설계된 GPU는 행렬 곱셈(Matrix Multiplication)과 텐서 연산(Tensor Operation)에 적합한 고도의 병렬 계산 아키텍처(Parallel Computational Architecture)를 제공하였다. GPU의 도입은 신경망 훈련 시간(Neural Network Training Time)을 크게 단축하였으며, 연구자들이 더욱 큰 모델, 더욱 깊은 아키텍처, 점차 복잡해지는 학습 목표(Learning Objective)를 대상으로 실험할 수 있도록 하였다.

디지털 정보(Digital Information)의 확장 역시 딥러닝 혁명에 기여하였다. 인터넷 플랫폼(Internet Platform), 디지털 카메라(Digital Camera), 모바일 장치(Mobile Device), 과학 계측 장비(Scientific Instrument), 연결형 시스템(Connected System)은 이전에는 볼 수 없었던 방대한 양의 훈련 데이터를 생성하였다. 대규모 데이터세트는 신경망이 다양한 예제에 걸쳐 통계적 관계(Statistical Relationship)를 발견할 수 있도록 하였으며, 인식(Perception), 언어 처리(Language Processing), 예측 모델링(Predictive Modeling) 분야에서 점차 정교한 능력을 확보할 수 있도록 지원하였다.

신경망 최적화(Neural Network Optimization)의 발전은 딥러닝의 실용성을 더욱 향상시켰다. 정류 선형 활성화 함수(Rectified Linear Activation Function, ReLU), 개선된 가중치 초기화(Weight Initialization), 적응형 최적화 알고리즘(Adaptive Optimization Algorithm), 정규화 기법(Normalization Technique), 잔차 연결(Residual Connection)은 주요 훈련 문제를 해결하는 데 기여하였다. 이러한 혁신은 기울기 전파(Gradient Propagation)와 계산 안정성(Computational Stability)을 향상시켜 연구자들이 훨씬 더 깊고 높은 표현 능력을 갖춘 신경망을 구축할 수 있도록 하였다.

합성곱 신경망(Convolutional Neural Network, CNN)은 영상으로부터 공간적 표현(Spatial Representation)을 직접 학습함으로써 컴퓨터 비전(Computer Vision) 분야를 혁신하였다. 알렉스넷(AlexNet), VGG, 구글넷(GoogLeNet), 레즈넷(ResNet)과 같은 아키텍처는 시각 인식(Visual Recognition) 성능의 지속적인 향상을 입증하였다. 이러한 성공은 영상 분류(Image Classification)를 넘어 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 의료 영상(Medical Imaging), 산업 검사(Industrial Inspection), 자율주행(Autonomous Driving), 로봇 인식(Robotic Perception) 분야로 확장되었다.

딥러닝은 순차적 정보 처리(Sequential Information Processing) 분야에서도 혁신을 일으켰다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 기억 신경망(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 계산 시스템이 순차적 데이터(Sequential Data)에 존재하는 시간적 의존성(Temporal Dependency)을 모델링할 수 있도록 하였다. 이러한 아키텍처는 음성 인식(Speech Recognition), 기계 번역(Machine Translation), 필기 인식(Handwriting Recognition), 시계열 분석(Time-Series Analysis)의 성능을 향상시켰으며, 학습된 표현이 시간에 걸쳐 확장되는 관계를 포착할 수 있음을 입증하였다.

2017년 트랜스포머 아키텍처(Transformer Architecture)의 등장은 딥러닝 분야에서 또 다른 중요한 변화를 시작하였다. 트랜스포머는 시퀀스 모델링(Sequence Modeling)에서 순환 구조(Recurrence)를 어텐션 기반 처리(Attention-Based Processing)로 대체함으로써 효율적인 병렬 훈련(Parallel Training)과 유연한 문맥적 표현(Contextual Representation)을 가능하게 하였다. 트랜스포머의 확장성(Scalability)은 대규모 언어 모델(Large Language Model, LLM), 다중모달 시스템(Multimodal System), 다양한 현대적 기반 모델 아키텍처(Foundation Model Architecture)를 위한 기술적 토대를 확립하였다.

기반 모델(Foundation Model)의 등장은 딥러닝을 특화된 작업 중심 시스템(Task-Oriented System)에서 재사용 가능한 계산 지능(Reusable Computational Intelligence)으로 확장하였다. 대규모 사전 훈련(Large-Scale Pretraining)은 모델이 다양한 후속 작업(Downstream Task)에 적용할 수 있는 표현을 획득하도록 하였다. 전이학습(Transfer Learning), 미세조정(Fine-Tuning), 자기지도학습(Self-Supervised Learning)은 작업별 레이블 데이터세트(Task-Specific Labeled Dataset)에 대한 의존성을 감소시켰으며, 인공지능 시스템이 개발되는 방식을 근본적으로 변화시켰다.

이러한 혁명은 이후 생성형 인공지능(Generative AI), 자율 에이전트(Autonomous Agent), 로보틱스(Robotics), 과학적 발견(Scientific Discovery) 분야로 확장되었다. 심층신경망은 복잡한 디지털 콘텐츠(Digital Content)를 생성하고, 순차적 의사결정(Sequential Decision-Making)을 지원하며, 다중모달 감각 정보(Multimodal Sensory Information)를 해석할 수 있게 되었다. 그러나 이러한 능력의 증가는 계산 비용(Computational Cost), 해석 가능성(Interpretability), 신뢰성(Reliability), 데이터 거버넌스(Data Governance), 책임 있는 배포(Responsible Deployment)와 관련된 새로운 과제도 발생시켰다.

따라서 딥러닝 혁명(Deep Learning Revolution)은 단일 알고리즘의 발견이라기보다는 수학적 혁신(Mathematical Innovation), 컴퓨팅 인프라(Computational Infrastructure), 대규모 데이터(Large-Scale Data), 아키텍처 발전(Architectural Development)이 융합된 결과로 이해해야 한다. 이러한 혁명은 현대 인공지능(Modern Artificial Intelligence)을 위한 새로운 기술적 기반을 확립하였으며, 표현 학습(Representation Learning), 적응형 지능(Adaptive Intelligence), 자율 계산 시스템(Autonomous Computational System)의 추가적인 발전을 위한 기회를 창출하였다.

## 00.02 Why Deep Learning Works

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

딥러닝(Deep Learning)이 효과적으로 작동하는 이유는 다층 신경망(Multilayer Neural Network)이 데이터에 반복적으로 노출되는 과정을 통해 입력과 출력 사이의 복잡한 수학적 관계(Mathematical Relationship)를 발견할 수 있기 때문이다. 이러한 신경망은 발생 가능한 모든 상황에 대한 명시적인 명령(Explicit Instruction)을 요구하는 대신, 유용한 통계적 구조(Statistical Structure)를 포착하는 계산적 표현(Computational Representation)을 획득한다. 딥러닝의 효과는 아키텍처 설계(Architectural Design), 비선형 변환(Nonlinear Transformation), 최적화(Optimization), 일반화(Generalization) 사이의 상호작용에서 비롯된다.

딥러닝이 효과적으로 작동하는 근본적인 이유 중 하나는 복잡한 함수를 근사(Function Approximation)할 수 있는 능력이다. 보편 근사 정리(Universal Approximation Theorem)는 적절한 활성화 함수(Activation Function)와 충분한 모델 용량(Model Capacity)을 갖춘 신경망이 광범위한 연속 함수(Continuous Function)를 근사할 수 있음을 입증한다. 이러한 이론적 특성(Theoretical Property)이 성공적인 훈련이나 일반화를 보장하는 것은 아니지만, 신경망의 표현 능력(Neural Network Expressiveness)을 설명하는 수학적 토대를 제공한다.

깊이(Depth)는 얕은 계산 아키텍처(Shallow Computational Architecture)에 비해 중요한 이점을 제공한다. 많은 복잡한 함수는 여러 계층에 분산된 단순한 함수들의 합성(Composition)을 통해 더욱 효율적으로 표현될 수 있다. 심층신경망(Deep Neural Network)은 정보를 점진적으로 변환하여 중간 계산(Intermediate Computation)이 재사용될 수 있도록 한다. 이러한 합성적 구조(Compositional Structure)는 특정한 복잡한 관계를 표현하는 데 필요한 매개변수(Parameter)의 수를 감소시킬 수 있다.

계층적 표현 학습(Hierarchical Representation Learning)은 신경망이 원시 정보(Raw Information)로부터 점차 추상화된 특징(Abstract Feature)을 발견할 수 있도록 한다. 시각 처리(Visual Processing)에서 초기 계층은 경계선(Edge), 색상(Color), 질감(Texture)에 반응할 수 있으며, 후속 계층은 이러한 특징을 결합하여 형태(Shape)와 객체 표현(Object Representation)을 구성한다. 이와 유사한 계층적 변환(Hierarchical Transformation)은 언어(Language), 음성(Speech), 센서 처리(Sensor Processing)에서도 발생하지만, 학습된 표현이 항상 명확하게 식별할 수 있는 의미적 수준(Semantic Level)을 따르는 것은 아니다.

비선형 활성화 함수(Nonlinear Activation Function)는 신경망이 선형 변환(Linear Transformation)만으로는 포착할 수 없는 관계를 표현하도록 한다. ReLU, GELU, 시그모이드(Sigmoid)와 같은 함수는 신경망 아키텍처(Neural Network Architecture)에 비선형 계산 동작(Nonlinear Computational Behavior)을 도입한다. 심층신경망은 다수의 비선형 변환을 결합함으로써 정교한 결정 경계(Decision Boundary)를 구성하고, 고차원 입력(High-Dimensional Input)과 출력(Output) 사이의 복잡한 매핑(Complex Mapping)을 근사할 수 있다.

딥러닝의 효과는 미분 가능한 계산(Differentiable Computation)에도 의존한다. 대부분의 신경망 연산(Neural Network Operation)은 미분 가능하거나 거의 모든 곳에서 미분 가능(Differentiable Almost Everywhere)하므로 모델 매개변수(Model Parameter)에 대한 기울기(Gradient)를 계산할 수 있다. 이러한 기울기는 매개변수 조정(Parameter Adjustment)이 학습 목표(Learning Objective)에 어떠한 영향을 미치는지에 대한 정보를 제공한다. 따라서 미분 가능성(Differentiability)은 수학적 표현(Mathematical Representation)과 체계적인 수치 최적화(Numerical Optimization)를 연결한다.

역전파(Backpropagation)는 다층 신경망의 최적화를 계산적으로 실현 가능하게 만드는 핵심 기술이다. 미적분학(Calculus)의 연쇄 법칙(Chain Rule)을 상호 연결된 연산에 적용함으로써 출력 계층에서 이전 계층으로 기울기 정보(Gradient Information)를 효율적으로 전파한다. 이러한 과정은 각각의 계산 구성요소(Computational Component)에 대해 독립적인 훈련 절차(Training Procedure)를 요구하는 대신, 내부 표현(Internal Representation)과 출력 예측(Output Prediction)을 공동으로 최적화(Joint Optimization)할 수 있도록 한다.

기울기 기반 최적화(Gradient-Based Optimization)는 신경망이 반복적인 매개변수 갱신(Parameter Update)을 통해 성능을 향상시킬 수 있도록 한다. 확률적 경사하강법(Stochastic Gradient Descent, SGD)과 Adam 같은 알고리즘은 기울기 정보를 사용하여 고차원 매개변수 공간(High-Dimensional Parameter Space)을 탐색한다. 신경망의 손실 지형(Loss Landscape)은 일반적으로 비볼록(Nonconvex) 특성을 가지지만, 실용적인 최적화 방법(Optimization Method)은 유용한 예측 능력(Predictive Capability)과 표현 능력(Representational Capability)을 제공하는 매개변수 구성을 발견하는 경우가 많다.

과매개변수화(Overparameterization)는 현대 딥러닝의 또 다른 중요한 특징이다. 신경망은 훈련 예제(Training Example)에 적합하도록 만드는 데 필요해 보이는 수보다 더 많은 조정 가능한 매개변수(Adjustable Parameter)를 포함하는 경우가 많다. 적절한 조건에서 이러한 추가적인 모델 용량(Additional Model Capacity)은 최적화를 더욱 용이하게 만들고 여러 효과적인 해(Solution)에 접근할 수 있도록 한다. 그러나 과매개변수화 자체가 일반화(Generalization), 강건성(Robustness), 신뢰할 수 있는 학습 결과(Reliable Learning Outcome)를 보장하는 것은 아니다.

일반화(Generalization)는 부분적으로 신경망 아키텍처와 훈련 절차에 내재된 귀납적 편향(Inductive Bias)에 의존한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 지역성(Spatial Locality)과 매개변수 공유(Parameter Sharing)를 활용하는 반면, 그래프 신경망(Graph Neural Network, GNN)은 상호 연결된 개체 사이의 관계를 반영한다. 트랜스포머(Transformer)는 어텐션(Attention)을 사용하여 문맥적 상호작용(Contextual Interaction)을 모델링한다. 이러한 아키텍처적 가정(Architectural Assumption)은 특정 데이터 구조(Data Structure)에 적합한 표현을 학습하도록 학습 과정에 제약을 부여한다.

암묵적 정규화(Implicit Regularization)는 일부 과매개변수화된 신경망이 훈련 데이터를 암기할 수 있는 충분한 용량을 가지고 있음에도 불구하고 일반화할 수 있는 이유를 설명하는 데 도움을 준다. 최적화 알고리즘(Optimization Algorithm), 초기화 전략(Initialization Strategy), 훈련 동역학(Training Dynamics)은 전통적인 정규화 제약조건(Regularization Constraint)을 명시적으로 부과하지 않고도 특정 유형의 해를 선호하도록 만들 수 있다. 가중치 감쇠(Weight Decay), 드롭아웃(Dropout), 데이터 증강(Data Augmentation)과 같은 명시적 정규화(Explicit Regularization) 기법은 일반화를 향상시키기 위한 추가적인 메커니즘을 제공한다.

딥러닝은 현실 세계 정보(Real-World Information)의 통계적 구조(Statistical Structure)로부터 이점을 얻는다. 영상(Image), 언어(Language), 음성(Audio), 물리적 센서 측정값(Physical Sensor Measurement)은 고차원 관측값(High-Dimensional Observation) 내부에 내재된 의존성(Dependency), 반복적인 패턴(Recurring Pattern), 저차원 구조(Lower-Dimensional Structure)를 포함하는 경우가 많다. 신경망은 이러한 규칙성(Regularity)을 활용하여 간결하고 유용한 내부 표현(Internal Representation)을 구성할 수 있으며, 발생 가능한 모든 입력 구성을 독립적으로 모델링해야 하는 필요성을 감소시킨다.

자기지도학습(Self-Supervised Learning)은 가용한 데이터로부터 직접 학습 신호(Training Signal)를 도출함으로써 표현 품질(Representation Quality)을 더욱 향상시킨다. 누락된 정보 예측(Missing Information Prediction), 손상된 입력 복원(Corrupted Input Reconstruction), 서로 다른 관측값 사이의 관계 식별(Relationship Identification)은 신경망이 의미 있는 통계적 구조를 발견하도록 유도한다. 이러한 접근법은 모든 훈련 예제에 대해 광범위한 수동 주석(Manual Annotation)을 요구하지 않고도 모델이 전이 가능한 표현(Transferable Representation)을 획득할 수 있도록 한다.

딥러닝의 확장성(Scalability)은 신경망 계산(Neural Network Computation)과 병렬 처리 하드웨어(Parallel Processing Hardware) 사이의 높은 적합성에서 비롯된다. 행렬 곱셈(Matrix Multiplication), 텐서 연산(Tensor Operation), 기울기 계산(Gradient Computation)은 특수 가속기(Specialized Accelerator) 전반에 걸쳐 분산 처리될 수 있다. 적절한 확장 범위(Scaling Regime) 내에서 모델 용량(Model Capacity), 훈련 데이터(Training Data), 계산 자원(Computational Resource)을 증가시키면 성능이 향상되는 경우가 많지만, 이러한 성능 향상 역시 수확 체감(Diminishing Returns)과 실질적인 제약조건(Practical Constraint)의 영향을 받는다.

딥러닝은 경험적 성공(Empirical Success)에도 불구하고 그 작동 원리에 대한 완전한 이론적 설명(Theoretical Explanation)이 여전히 활발한 연구 과제(Research Challenge)로 남아 있다. 함수 근사(Function Approximation), 표현 학습(Representation Learning), 최적화 동역학(Optimization Dynamics), 귀납적 편향(Inductive Bias), 통계적 일반화(Statistical Generalization)는 각각 딥러닝의 효과에 대한 중요한 측면을 설명한다. 이러한 요소들의 상호작용(Interaction)은 현대 신경망이 정교한 능력을 획득하도록 하지만, 신뢰할 수 있는 성능(Reliable Performance)은 여전히 적절한 학습 목표(Appropriate Learning Objective), 대표성 있는 데이터(Representative Data), 엄격한 평가(Rigorous Evaluation)에 의존한다.

## 00.03 Data and Compute

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터(Data)와 계산 자원(Computational Resource)은 현대 딥러닝(Modern Deep Learning)을 구성하는 두 가지 근본적인 핵심 요소이다. 신경망(Neural Network)은 반복적인 계산 연산(Computational Operation)을 통해 훈련 데이터(Training Data)로부터 통계적 관계(Statistical Relationship)를 추출함으로써 자신의 능력을 획득한다. 데이터는 학습에 사용할 수 있는 정보를 결정하는 반면, 계산 자원은 학습 과정의 규모(Scale)와 복잡성(Complexity)을 결정한다. 이들의 상호작용(Interaction)은 모델 성능(Model Performance), 효율성(Efficiency), 일반화(Generalization)에 직접적인 영향을 미친다.

데이터(Data)는 딥러닝 시스템(Deep Learning System)의 주요 경험 원천(Source of Experience)으로 작용한다. 명시적으로 프로그래밍된 명령(Explicitly Programmed Instruction)에 따라 작동하는 전통적인 소프트웨어(Conventional Software)와 달리, 신경망은 다양한 예제에 노출되는 과정을 통해 내부 표현(Internal Representation)을 개발한다. 영상(Image), 텍스트(Text), 음성(Audio), 동영상(Video), 수치 측정값(Numerical Measurement), 센서 관측값(Sensor Observation)은 서로 다른 형태의 훈련 정보(Training Information)를 제공한다. 이러한 데이터 원천(Data Source)의 특성은 모델이 획득할 수 있는 능력에 영향을 미친다.

데이터의 양(Data Quantity)은 신경망의 학습 잠재력(Learning Potential)을 결정하는 중요한 요소이다. 대규모 데이터세트(Large-Scale Dataset)는 모델을 더욱 광범위한 패턴(Pattern), 환경 조건(Environmental Condition), 통계적 관계(Statistical Relationship)에 노출할 수 있다. 이러한 다양성(Diversity)은 개별 훈련 예제(Training Example)에 대한 의존성을 감소시키고 일반화를 지원한다. 그러나 데이터의 관련성(Relevance), 품질(Quality), 분포(Distribution)를 고려하지 않고 데이터세트의 크기만 증가시키는 것이 반드시 더 나은 학습 결과(Learning Outcome)를 생성하는 것은 아니다.

데이터 품질(Data Quality) 역시 중요하다. 신경망은 부정확하거나 일관성이 부족하거나 편향된 정보(Biased Information)로부터 바람직하지 않은 패턴(Undesirable Pattern)을 학습할 수 있기 때문이다. 결측값(Missing Value), 잘못된 주석(Incorrect Annotation), 중복 샘플(Duplicated Sample), 측정 오차(Measurement Error), 관련성이 부족한 콘텐츠(Irrelevant Content)는 훈련 과정에 부정적인 영향을 미칠 수 있다. 따라서 데이터 정제(Data Cleaning), 중복 제거(Deduplication), 정규화(Normalization), 필터링(Filtering), 품질 평가(Quality Assessment)는 신뢰할 수 있는 딥러닝 데이터세트를 구축하기 위한 필수적인 과정이다.

훈련 데이터의 분포(Training Data Distribution)는 모델이 서로 다른 조건에서 얼마나 효과적으로 작동할 수 있는지를 결정한다. 현실 세계의 환경(Real-World Environment)을 충분히 대표하지 못하는 데이터세트는 평가(Evaluation) 과정에서는 우수한 성능을 보이지만 실제 배포(Deployment) 과정에서는 실패하는 모델을 생성할 수 있다. 대표성 있는 표본 추출(Representative Sampling), 클래스 균형 조정(Class Balancing), 도메인 특화 데이터 수집(Domain-Specific Data Collection)은 이러한 한계를 해결하는 데 도움을 준다. 또한 전체 운영 수명주기(Operational Lifecycle)에 걸쳐 데이터 분포 변화(Distribution Shift)를 고려해야 한다.

데이터 주석(Data Annotation)은 지도 딥러닝(Supervised Deep Learning)을 위한 명시적인 학습 신호(Explicit Learning Signal)를 제공한다. 인간 전문가(Human Expert) 또는 자동화 시스템(Automated System)은 훈련 예제에 레이블(Label), 범주(Category), 경계 상자(Bounding Box), 분할 마스크(Segmentation Mask), 수치적 목표값(Numerical Target)을 할당한다. 주석이 지정된 데이터세트(Annotated Dataset)는 효과적인 작업 특화 학습(Task-Specific Learning)을 지원하지만, 주석 작업에는 많은 비용과 시간이 소요될 수 있다. 준지도학습(Semi-Supervised Learning)과 자기지도학습(Self-Supervised Learning)은 레이블이 지정되지 않은 데이터(Unlabeled Data)에 포함된 정보를 활용함으로써 이러한 의존성을 감소시킨다.

데이터 증강(Data Augmentation)은 제어된 변환(Controlled Transformation)을 통해 훈련 데이터세트의 실질적인 다양성(Effective Diversity)을 확장한다. 영상에는 회전(Rotation), 자르기(Cropping), 크기 조정(Resizing), 밝기 조정(Brightness Adjustment)을 적용할 수 있으며, 음성과 텍스트 데이터에도 해당 도메인에 적합한 변환(Domain-Specific Transformation)을 적용할 수 있다. 이러한 연산은 모델이 관련된 변화 조건에서도 안정적으로 유지되는 표현(Stable Representation)을 학습하도록 유도한다. 그러나 데이터 증강은 학습 목표(Learning Objective)에서 요구하는 의미적 특성(Semantic Property)을 보존해야 한다.

계산 자원(Computational Resource)은 훈련 데이터를 학습된 모델 매개변수(Learned Model Parameter)로 변환하는 데 필요한 처리 능력(Processing Capacity)을 제공한다. 딥러닝은 반복적인 순전파(Forward Propagation), 손실 평가(Loss Evaluation), 기울기 계산(Gradient Computation), 매개변수 최적화(Parameter Optimization)를 포함한다. 이러한 연산은 상당한 수준의 수치 계산(Numerical Computation)을 요구하며, 특히 신경망이 수백만 개 또는 수십억 개의 매개변수를 포함하는 경우 계산 요구량이 크게 증가한다. 따라서 계산 효율성(Computational Efficiency)은 대규모 신경망 아키텍처(Large-Scale Neural Architecture)의 훈련 가능성(Training Feasibility)을 결정한다.

그래픽 처리 장치(Graphics Processing Unit, GPU)는 고도의 병렬 계산 능력(Parallel Computational Capability)으로 인해 딥러닝 인프라(Deep Learning Infrastructure)의 필수 구성요소가 되었다. 범용 명령 실행(General-Purpose Execution)에 최적화된 전통적인 중앙 처리 장치(Central Processing Unit, CPU)와 달리, GPU는 다수의 수학적 연산(Mathematical Operation)을 동시에 수행할 수 있다. GPU의 아키텍처는 행렬 곱셈(Matrix Multiplication), 합성곱(Convolution), 텐서 처리(Tensor Processing)를 비롯하여 신경망에서 일반적으로 사용되는 다양한 연산에 특히 적합하다.

특수 인공지능 가속기(Specialized AI Accelerator)는 기계학습 작업 부하(Machine Learning Workload)에 최적화된 하드웨어 아키텍처(Hardware Architecture)를 구현함으로써 계산 효율성을 더욱 향상시킨다. 텐서 처리 장치(Tensor Processing Unit, TPU), 신경망 처리 장치(Neural Processing Unit, NPU), 전용 텐서 코어(Dedicated Tensor Core)는 빈번하게 사용되는 수학적 연산을 가속화한다. FP16, BF16, FP8 형식을 포함하는 저정밀도 계산(Reduced-Precision Computation)은 수치적 안정성(Numerical Stability)이 충분히 유지되는 조건에서 처리량(Throughput)을 증가시키고 메모리 요구량(Memory Requirement)을 감소시킬 수 있다.

메모리 용량(Memory Capacity)과 메모리 대역폭(Memory Bandwidth)은 딥러닝 계산에서 중요한 제약조건(Constraint)이다. 훈련 과정에서는 모델 매개변수(Model Parameter), 중간 활성화값(Intermediate Activation), 기울기(Gradient), 최적화 알고리즘 상태(Optimizer State)를 저장하기 위한 메모리가 필요하다. 대규모 모델(Large-Scale Model)은 충분한 계산 처리량(Computational Throughput)이 확보된 경우에도 개별 가속기의 메모리 용량을 초과할 수 있다. 기울기 체크포인팅(Gradient Checkpointing), 혼합 정밀도 훈련(Mixed-Precision Training), 메모리 효율적 최적화 기법(Memory-Efficient Optimization Technique)은 이러한 자원 제약(Resource Limitation)을 해결하는 데 도움을 준다.

분산 훈련(Distributed Training)은 딥러닝 작업 부하가 여러 컴퓨팅 장치(Computing Device)에 걸쳐 실행될 수 있도록 한다. 데이터 병렬화(Data Parallelism)는 복제된 모델(Replicated Model) 전반에 훈련 예제를 분산하는 반면, 모델 병렬화(Model Parallelism)는 모델 구성요소(Model Component)를 여러 장치에 분할한다. 텐서 병렬화(Tensor Parallelism)와 파이프라인 병렬화(Pipeline Parallelism)는 계산 연산을 분산하기 위한 추가적인 메커니즘을 제공한다. 분산 인프라(Distributed Infrastructure) 전반에서 효과적인 성능 향상(Performance Improvement)을 달성하기 위해서는 효율적인 통신(Communication)과 동기화(Synchronization)가 필수적이다.

고속 상호연결망(High-Speed Interconnect)과 저장 시스템(Storage System)은 대규모 훈련 성능(Large-Scale Training Performance)에 상당한 영향을 미친다. 계산 가속기(Computing Accelerator)는 훈련 데이터를 지속적으로 공급받고 중간 정보(Intermediate Information)를 효율적으로 교환해야 한다. 불충분한 저장장치 처리량(Storage Throughput), 네트워크 대역폭(Network Bandwidth), 통신 효율성(Communication Efficiency)은 고가의 계산 자원이 충분히 활용되지 못하는 상황을 초래할 수 있다. 따라서 효과적인 인프라 설계(Infrastructure Design)를 위해서는 처리 장치(Processing Unit), 메모리(Memory), 네트워킹(Networking), 데이터 저장장치(Data Storage) 구성요소 사이의 조화로운 연계가 필요하다.

스케일링 법칙(Scaling Law)은 모델 크기(Model Size), 훈련 데이터세트 크기(Training Dataset Size), 계산 자원 투입량(Computational Expenditure), 예측 성능(Predictive Performance) 사이의 경험적 관계(Empirical Relationship)를 설명한다. 연구 결과에 따르면 적절한 확장 범위(Scaling Regime) 내에서 이러한 자원을 증가시키면 훈련 손실(Training Loss)이 비교적 예측 가능한 방식으로 개선될 수 있다. 그러나 계산 효율적인 확장(Compute-Efficient Scaling)을 위해서는 각 자원의 상호작용을 고려하지 않고 개별 자원을 독립적으로 증가시키는 것이 아니라, 모델 용량(Model Capacity)과 데이터 가용성(Data Availability) 사이의 균형을 유지해야 한다.

데이터와 계산 자원 사이의 관계는 기반 모델 개발(Foundation Model Development) 과정에서 특히 중요해진다. 대규모 사전 훈련(Large-Scale Pretraining)은 방대한 데이터세트와 상당한 규모의 계산 인프라(Computational Infrastructure)를 요구하는 반면, 이후의 모델 적응(Model Adaptation)에는 상대적으로 적은 자원이 필요할 수 있다. 전이학습(Transfer Learning), 매개변수 효율적 미세조정(Parameter-Efficient Fine-Tuning, PEFT), 지식 증류(Knowledge Distillation)는 개발자가 이전에 획득한 표현을 재사용할 수 있도록 하며, 특화된 응용 분야(Specialized Application)에 필요한 계산 자원과 데이터 요구량을 감소시킨다.

훈련(Training)과 추론(Inference)은 딥러닝 수명주기(Deep Learning Lifecycle)에서 서로 다른 계산 요구사항(Computational Requirement)을 나타낸다. 훈련은 모델 매개변수를 최적화하기 위한 순방향 계산(Forward Computation)과 역방향 계산(Backward Computation)을 포함하는 반면, 추론은 주로 훈련된 매개변수(Trained Parameter)를 사용하여 출력값을 생성한다. 추론 효율성(Inference Efficiency)은 실시간 응용 분야(Real-Time Application), 임베디드 시스템(Embedded System), 자율 로봇(Autonomous Robot)에서 특히 중요하다. 이러한 환경에서는 지연시간(Latency), 에너지 소비량(Energy Consumption), 메모리 용량(Memory Capacity), 열적 제약조건(Thermal Constraint)이 운영 성능(Operational Performance)에 영향을 미친다.

데이터 거버넌스(Data Governance)와 계산 지속가능성(Computational Sustainability)은 현대 딥러닝에서 점차 중요해지는 고려사항이다. 책임 있는 데이터 관리(Responsible Data Management)를 위해서는 개인정보 보호(Privacy), 지식재산권(Intellectual Property), 데이터 출처 및 이력(Provenance), 보안(Security), 잠재적 편향(Potential Bias)에 대한 고려가 필요하다. 계산 지속가능성을 확보하기 위해서는 효율적인 하드웨어 활용(Hardware Utilization), 에너지 인식형 훈련 전략(Energy-Aware Training Strategy), 적절한 모델 선택(Model Selection)이 요구된다. 따라서 더욱 큰 데이터세트와 더욱 강력한 인프라의 도입은 측정 가능한 학습 결과의 개선(Measurable Improvement in Learning Outcome)을 통해 정당화되어야 한다.

딥러닝의 미래 발전(Future Development)은 데이터 엔지니어링(Data Engineering), 계산 아키텍처(Computational Architecture), 학습 알고리즘(Learning Algorithm), 자원 최적화(Resource Optimization)의 유기적인 발전에 의존한다. 고품질 데이터세트(High-Quality Dataset)는 의미 있는 학습 기회(Learning Opportunity)를 제공하는 반면, 효율적인 계산 인프라는 신경망이 이러한 기회를 충분히 활용할 수 있도록 한다. 데이터 품질(Data Quality), 모델 용량(Model Capacity), 계산 자원 투입량(Computational Expenditure), 운영 요구사항(Operational Requirement) 사이의 균형을 유지하는 것은 확장 가능하고(Scalable), 신뢰할 수 있으며(Reliable), 지속 가능한(Sustainable) 인공지능 시스템(Artificial Intelligence System)을 구축하기 위한 필수적인 조건이다.

## 00.04 Modern AI Stack

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

현대 인공지능 스택(Modern AI Stack)은 데이터(Data), 컴퓨팅 인프라(Computational Infrastructure), 학습 알고리즘(Learning Algorithm), 신경망 아키텍처(Neural Network Architecture), 응용 프로그램 배포(Application Deployment)를 연결하는 통합 기술 프레임워크(Integrated Technological Framework)를 의미한다. 현대 인공지능 시스템(Artificial Intelligence System)은 독립적인 알고리즘으로 작동하는 것이 아니라 상호 연결된 여러 계층(Multiple Interconnected Layer)을 통해 작동한다. 각 계층은 지능형 시스템(Intelligent System)의 개발(Development), 훈련(Training), 평가(Evaluation), 운영(Operation)을 지원하는 기능을 제공한다.

데이터 계층(Data Layer)은 현대 인공지능 스택의 기반을 형성한다. 이 계층은 데이터 획득(Data Acquisition), 저장(Storage), 전처리(Preprocessing), 주석(Annotation), 변환(Transformation), 품질 관리(Quality Management)를 포괄한다. 데이터베이스(Database), 디지털 플랫폼(Digital Platform), 센서(Sensor), 물리적 환경(Physical Environment)으로부터 수집된 정보는 적절한 훈련 표현(Training Representation)으로 변환되어야 한다. 신뢰할 수 있는 데이터 파이프라인(Data Pipeline)은 학습 시스템(Learning System)이 일관되고 관련성이 높으며 적절하게 구조화된 정보를 제공받을 수 있도록 한다.

컴퓨팅 인프라 계층(Computational Infrastructure Layer)은 신경망 훈련(Neural Network Training)과 추론(Inference)에 필요한 하드웨어 자원(Hardware Resource)을 제공한다. 중앙 처리 장치(Central Processing Unit, CPU), 그래픽 처리 장치(Graphics Processing Unit, GPU), 텐서 처리 장치(Tensor Processing Unit, TPU), 특수 인공지능 가속기(Specialized AI Accelerator)는 수치 연산(Numerical Operation)을 실행한다. 메모리 시스템(Memory System), 저장 장치(Storage Device), 고속 상호연결망(High-Speed Interconnect)은 이러한 프로세서를 보완하여 계산 집약적인 딥러닝 작업 부하(Computationally Intensive Deep Learning Workload)를 효율적으로 실행할 수 있도록 한다.

하드웨어 추상화 계층(Hardware Abstraction Layer)은 물리적 컴퓨팅 자원(Physical Computing Resource)과 상위 수준의 소프트웨어 프레임워크(Higher-Level Software Framework)를 연결한다. CUDA, ROCm, 특수 가속기 런타임(Specialized Accelerator Runtime)과 같은 기술은 병렬 계산(Parallel Computation)과 하드웨어 특화 최적화(Hardware-Specific Optimization)를 위한 인터페이스(Interface)를 제공한다. 수학 연산 라이브러리(Mathematical Library)는 행렬 곱셈(Matrix Multiplication), 합성곱(Convolution), 텐서 연산(Tensor Operation)을 가속화하여 개발자가 저수준 하드웨어 명령(Low-Level Hardware Instruction)을 직접 구현하지 않고도 정교한 신경망을 구축할 수 있도록 한다.

딥러닝 프레임워크 계층(Deep Learning Framework Layer)은 신경망을 설계(Design), 훈련(Training), 평가(Evaluation)하기 위한 프로그래밍 환경(Programming Environment)을 제공한다. 파이토치(PyTorch), 텐서플로(TensorFlow), JAX와 같은 프레임워크는 텐서 조작(Tensor Manipulation), 자동 미분(Automatic Differentiation), 계산 그래프 실행(Computational Graph Execution), 수치 최적화(Numerical Optimization)를 지원한다. 이러한 환경은 복잡한 아키텍처의 구현을 단순화하는 동시에 하드웨어 가속(Hardware Acceleration), 분산 계산(Distributed Computation), 실험적 연구(Experimental Research)를 위한 메커니즘을 제공한다.

학습 알고리즘 계층(Learning Algorithm Layer)은 인공지능 시스템이 가용한 정보(Available Information)로부터 능력을 획득하는 방식을 정의한다. 지도학습(Supervised Learning), 비지도학습(Unsupervised Learning), 준지도학습(Semi-Supervised Learning), 자기지도학습(Self-Supervised Learning), 강화학습(Reinforcement Learning)은 데이터와 학습 목표(Learning Objective) 사이에 서로 다른 관계를 설정한다. 역전파(Backpropagation), 기울기 기반 최적화(Gradient-Based Optimization), 정규화(Regularization)는 신경망 매개변수(Neural Network Parameter)를 조정하고 일반화(Generalization) 능력을 향상시키기 위한 근본적인 메커니즘을 제공한다.

모델 아키텍처 계층(Model Architecture Layer)은 신경망 계산 구조(Neural Computational Structure) 내부에서 정보가 흐르는 방식을 결정한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 처리(Spatial Processing)에 특화되어 있으며, 순환 신경망(Recurrent Neural Network, RNN)은 순차적 의존성(Sequential Dependency)을 처리하고, 트랜스포머(Transformer)는 어텐션 기반 계산(Attention-Based Computation)을 활용한다. 그래프 신경망(Graph Neural Network, GNN)은 관계적 구조(Relational Structure)를 처리하는 반면, 다중모달 아키텍처(Multimodal Architecture)는 이질적인 정보 원천(Heterogeneous Information Source)을 통합적으로 조정된 계산적 표현(Computational Representation)으로 결합한다.

표현 학습 계층(Representation Learning Layer)은 모델이 원시 정보(Raw Information)를 의미 있는 내부 구조(Meaningful Internal Structure)로 변환할 수 있도록 한다. 특징 추출(Feature Extraction), 임베딩 생성(Embedding Generation), 잠재 공간 모델링(Latent Space Modeling)은 신경망이 복잡한 데이터세트(Dataset) 전반에 존재하는 통계적 관계(Statistical Relationship)를 포착할 수 있도록 한다. 이러한 표현은 분류(Classification), 예측(Prediction), 검색(Retrieval), 생성(Generation), 의사결정(Decision-Making)을 포함한 다양한 후속 작업(Downstream Task)을 지원하는 동시에 수동으로 설계된 특징(Manually Engineered Feature)에 대한 의존성을 감소시킨다.

기반 모델 계층(Foundation Model Layer)은 대규모 사전 훈련(Large-Scale Pretraining)을 통해 획득한 재사용 가능한 계산 능력(Reusable Computational Capability)을 도입한다. 언어 모델(Language Model), 비전 모델(Vision Model), 다중모달 모델(Multimodal Model), 기타 사전 훈련 아키텍처(Pretrained Architecture)는 특화된 응용 분야(Specialized Application)에 적응할 수 있는 범용 표현(General-Purpose Representation)을 제공한다. 전이학습(Transfer Learning), 미세조정(Fine-Tuning), 매개변수 효율적 적응(Parameter-Efficient Adaptation)은 작업 특화 인공지능 시스템(Task-Specific AI System)을 개발하는 데 필요한 자원을 감소시킨다.

훈련 오케스트레이션 계층(Training Orchestration Layer)은 컴퓨팅 인프라 전반에서 복잡한 학습 작업 부하(Learning Workload)의 실행을 조정한다. 분산 훈련(Distributed Training), 데이터 병렬화(Data Parallelism), 모델 병렬화(Model Parallelism), 체크포인트 관리(Checkpoint Management), 실험 추적(Experiment Tracking)은 체계적인 모델 개발(Systematic Model Development)을 가능하게 한다. 자원 스케줄링(Resource Scheduling)과 자동화된 구성 관리(Automated Configuration Management)는 연구자가 재현성(Reproducibility)을 유지하고, 계산 과정에서 발생하는 장애(Computational Failure)로부터 복구하며, 가용한 하드웨어를 효율적으로 활용할 수 있도록 지원한다.

모델 최적화 계층(Model Optimization Layer)은 훈련된 신경망을 실제 운영 환경(Practical Operational Environment)에 적합하도록 준비한다. 양자화(Quantization), 가지치기(Pruning), 지식 증류(Knowledge Distillation), 저랭크 근사(Low-Rank Approximation), 계산 그래프 최적화(Computational Graph Optimization)는 메모리 사용량(Memory Consumption)과 처리 요구사항(Processing Requirement)을 감소시킬 수 있다. 추론 런타임(Inference Runtime)과 모델 컴파일러(Model Compiler)는 실행 효율성(Execution Efficiency)을 더욱 향상시켜 클라우드 서버(Cloud Server), 개인용 컴퓨터(Personal Computer), 임베디드 플랫폼(Embedded Platform), 자원이 제한된 엣지 장치(Resource-Constrained Edge Device) 전반에서 모델을 배포할 수 있도록 한다.

배포 계층(Deployment Layer)은 표준화된 소프트웨어 인터페이스(Standardized Software Interface)를 통해 훈련된 모델을 실제 운영 응용 프로그램(Operational Application)과 연결한다. 모델 서빙 플랫폼(Model Serving Platform), 응용 프로그래밍 인터페이스(Application Programming Interface, API), 컨테이너화된 환경(Containerized Environment), 오케스트레이션 시스템(Orchestration System)은 확장 가능한 추론 서비스(Scalable Inference Service)를 지원한다. 배포 전략(Deployment Strategy)은 실험 성능(Experimental Performance)과 실제 운영 동작(Production Behavior) 사이의 일관성을 유지하면서 응답 지연시간(Response Latency), 처리량(Throughput), 가용성(Availability), 계산 비용(Computational Cost), 보안(Security)을 고려해야 한다.

응용 및 통합 계층(Application and Integration Layer)은 모델의 능력을 외부 정보(External Information), 소프트웨어 도구(Software Tool), 도메인 특화 운영 로직(Domain-Specific Operational Logic)과 결합한다. 검색 시스템(Retrieval System), 벡터 데이터베이스(Vector Database), 에이전트 프레임워크(Agent Framework), 워크플로 엔진(Workflow Engine)은 사전 훈련 모델(Pretrained Model)의 기능을 확장한다. 로보틱스(Robotics)와 자율 시스템(Autonomous System)에서는 이 계층이 학습된 인식(Learned Perception) 및 의사결정 능력(Decision-Making Capability)을 센서 인터페이스(Sensor Interface), 계획 모듈(Planning Module), 물리적 제어 시스템(Physical Control System)과 연결하는 역할도 수행한다.

운영 관리 계층(Operational Management Layer)은 전체 운영 수명주기(Production Lifecycle)에 걸쳐 인공지능 시스템을 유지하고 관리한다. 기계학습 운영(Machine Learning Operations, MLOps)과 대규모 언어 모델 운영(Large Language Model Operations, LLMOps)은 모델 버전 관리(Model Versioning), 자동화된 시험(Automated Testing), 성능 모니터링(Performance Monitoring), 제어된 업데이트(Controlled Update)를 통합한다. 지속적인 평가(Continuous Evaluation)는 데이터 분포 변화(Data Distribution Shift), 모델 성능 저하(Model Degradation), 예상하지 못한 동작(Unexpected Behavior), 인프라 장애(Infrastructure Failure)가 운영 신뢰성(Operational Reliability)에 중대한 영향을 미치기 전에 이를 식별할 수 있도록 지원한다.

보안(Security), 거버넌스(Governance), 안전성(Safety) 요구사항은 현대 인공지능 스택의 모든 계층에 걸쳐 적용된다. 데이터 보호(Data Protection), 접근 제어(Access Control), 모델 무결성(Model Integrity), 개인정보 보호(Privacy Preservation), 취약점 관리(Vulnerability Management)는 신뢰할 수 있는 운영(Trustworthy Operation)을 위해 필수적이다. 평가 절차(Evaluation Procedure)는 예측 정확도(Predictive Accuracy), 강건성(Robustness), 공정성(Fairness), 의도하지 않은 동작(Unintended Behavior)을 다루어야 한다. 안전 필수 응용 분야(Safety-Critical Application)에서는 추가적으로 독립적인 안전 보호 장치(Independent Safeguard), 추적 가능성(Traceability), 체계적인 검증(Systematic Validation)이 요구된다.

궁극적으로 현대 인공지능 스택(Modern AI Stack)은 독립적인 기술의 집합이 아니라 상호 조정된 시스템 엔지니어링 아키텍처(Coordinated Systems Engineering Architecture)로 이해해야 한다. 데이터 품질(Data Quality), 계산 효율성(Computational Efficiency), 학습 방법론(Learning Methodology), 모델 설계(Model Design), 운영 관리(Operational Management)의 개선은 서로를 강화한다. 이러한 상호 연결된 계층(Interconnected Layer)을 이해하는 것은 확장 가능하고(Scalable), 적응 가능하며(Adaptable), 효율적이고(Efficient), 신뢰할 수 있는(Reliable) 인공지능 시스템(Artificial Intelligence System)을 개발하기 위한 기술적 토대(Technical Foundation)를 제공한다.

## 00.05 Roadmap of This Volume

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

본 권(This Volume)은 현대 딥러닝(Modern Deep Learning)을 이해하기 위한 체계적인 로드맵(Structured Roadmap)을 제공하며, 기계학습의 기본 원리(Fundamental Machine Learning Principle)에서 시작하여 고급 신경망 아키텍처(Advanced Neural Architecture), 대규모 훈련(Large-Scale Training), 새롭게 등장하는 인공지능 패러다임(Emerging AI Paradigm)으로 발전한다. 본 권의 구성은 수학적 기초(Mathematical Foundation), 학습 방법론(Learning Methodology), 아키텍처 혁신(Architectural Innovation), 실질적인 엔지니어링 고려사항(Practical Engineering Consideration)을 통합된 교육 프레임워크(Unified Educational Framework) 내부에서 연결한다.

서론 장(Introduction Chapter)은 딥러닝의 본질(Nature of Deep Learning), 역사적 변화(Historical Transformation), 딥러닝의 효과를 뒷받침하는 기본 원리(Underlying Principle)를 설명함으로써 본 권 전체의 개념적 토대(Conceptual Foundation)를 확립한다. 또한 데이터(Data)와 계산 자원(Computational Resource) 사이의 관계를 검토하고 현대 인공지능 스택(Modern AI Stack)을 소개한다. 이러한 주제는 이후에 전개되는 이론적 및 기술적 장(Theoretical and Technical Chapter)을 이해하는 데 필요한 배경지식(Context)을 제공한다.

제01장(Chapter 01)은 통계적 학습(Statistical Learning), 편향과 분산(Bias and Variance), 훈련 및 시험 방법론(Training and Testing Methodology), 최적화(Optimization), 일반화(Generalization), 평가(Evaluation)를 통해 기계학습의 기초(Machine Learning Foundation)를 소개한다. 이러한 개념은 학습 시스템(Learning System)을 이해하는 데 필요한 수학적 원리(Mathematical Principle)와 실험적 원리(Experimental Principle)를 확립한다. 특히 성공적인 훈련 성능(Training Performance)과 이전에 접하지 않은 데이터(Unseen Data)에 대한 신뢰할 수 있는 성능(Reliable Performance)을 구별하는 데 중점을 둔다.

제02장과 제03장(Chapters 02 and 03)은 계산 능력(Computational Capability)을 획득하기 위한 두 가지 근본적인 접근법인 지도학습(Supervised Learning)과 비지도학습(Unsupervised Learning)을 검토한다. 지도학습은 분류(Classification), 회귀(Regression), 의사결정 트리(Decision Tree), 앙상블 방법(Ensemble Method), 서포트 벡터 머신(Support Vector Machine, SVM)을 다룬다. 비지도학습은 군집화(Clustering), 차원 축소(Dimensionality Reduction), 표현 학습(Representation Learning), 이상 탐지(Anomaly Detection), 생성 모델링(Generative Modeling), 통합 학습 파이프라인(Integrated Learning Pipeline)을 탐구한다.

제04장과 제05장(Chapters 04 and 05)은 이러한 기초를 준지도학습(Semi-Supervised Learning)과 자기지도학습(Self-Supervised Learning)으로 확장한다. 준지도학습 방법은 의사 레이블링(Pseudo-Labeling)과 일관성 정규화(Consistency Regularization)를 통해 제한된 레이블 정보(Labeled Information)와 더욱 방대한 레이블 미지정 데이터(Unlabeled Data)를 결합한다. 자기지도학습 접근법은 사전 과제(Pretext Task), 대조 학습(Contrastive Learning), 오토인코딩(Autoencoding), 자기 증류(Self-Distillation) 기법을 통해 데이터 자체로부터 학습 목표(Learning Objective)를 도출한다.

제06장(Chapter 06)은 환경(Environment)과의 상호작용(Interaction)을 통해 의사결정 능력(Decision-Making Capability)을 획득하기 위한 프레임워크로서 강화학습(Reinforcement Learning)을 소개한다. 마르코프 의사결정 과정(Markov Decision Process, MDP)은 순차적 의사결정 문제(Sequential Decision Problem)를 위한 수학적 토대를 확립한다. Q-학습(Q-Learning), 정책 기울기 방법(Policy Gradient Method), 액터-크리틱 아키텍처(Actor-Critic Architecture), 모델 기반 학습(Model-Based Learning)은 에이전트(Agent)가 보상 신호(Reward Signal)와 장기적 목표(Long-Term Objective)에 따라 행동(Behavior)을 최적화하는 방식을 설명한다.

제07장과 제08장(Chapters 07 and 08)은 신경망(Neural Network)의 내부 계산 메커니즘(Internal Computational Mechanism)을 검토한다. 퍼셉트론(Perceptron), 다층 퍼셉트론(Multilayer Perceptron, MLP), 활성화 함수(Activation Function), 가중치 초기화(Weight Initialization), 기울기 흐름(Gradient Flow)은 신경망의 아키텍처적 기초(Architectural Foundation)를 확립한다. 계산 그래프(Computational Graph), 연쇄 법칙(Chain Rule), 자동 미분(Automatic Differentiation), 역전파(Backpropagation)는 상호 연결된 신경망 구성요소(Interconnected Neural Component)의 최적화를 지원하기 위해 기울기(Gradient)가 계산되고 전파되는 방식을 설명한다.

제09장과 제10장(Chapters 09 and 10)은 효과적인 신경망 훈련(Effective Neural Network Training)의 필수 구성요소인 최적화(Optimization)와 정규화(Regularization)를 탐구한다. 경사하강법(Gradient Descent), 확률적 경사하강법(Stochastic Gradient Descent, SGD), Adam, 적응형 최적화(Adaptive Optimization), 학습률 스케줄(Learning Rate Schedule)은 매개변수 조정(Parameter Adjustment)을 다룬다. 가중치 페널티(Weight Penalty), 드롭아웃(Dropout), 데이터 증강(Data Augmentation), 조기 종료(Early Stopping)를 포함하는 정규화 기법(Regularization Technique)은 과적합(Overfitting)을 제어하고 일반화 능력을 향상시키는 데 도움을 준다.

제11장(Chapter 11)은 딥러닝을 많은 전통적인 기계학습 접근법(Conventional Machine Learning Approach)과 구별하는 표현 학습(Representation Learning)에 중점을 둔다. 특징 학습(Feature Learning), 잠재 공간 모델링(Latent Space Modeling), 임베딩 방법(Embedding Method), 분리된 표현(Disentangled Representation)은 신경망이 원시 정보(Raw Information)를 유용한 계산 구조(Computational Structure)로 변환하는 방식을 설명한다. 표현 평가(Representation Evaluation)와 기반 표현(Foundation Representation)은 재사용 가능한 사전 훈련 모델(Reusable Pretrained Model)과의 연관성을 확립한다.

제12장과 제13장(Chapters 12 and 13)은 공간적 정보 처리(Spatial Information Processing)와 순차적 정보 처리(Sequential Information Processing)를 위해 설계된 아키텍처를 소개한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 합성곱 연산(Convolution Operation), 잔차 연결(Residual Connection), 효율적인 아키텍처 설계(Efficient Architectural Design)를 통해 공간적 관계(Spatial Relationship)를 활용한다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 기억 신경망(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU), 시퀀스-투-시퀀스 아키텍처(Sequence-to-Sequence Architecture)를 포함하는 시퀀스 모델(Sequence Model)은 시간적 의존성(Temporal Dependency)과 순차적 변환(Sequential Transformation)을 다룬다.

제14장과 제15장(Chapters 14 and 15)은 현대 딥러닝의 핵심 기술인 어텐션 메커니즘(Attention Mechanism)과 트랜스포머(Transformer)를 검토한다. 자기 어텐션(Self-Attention), 다중 헤드 어텐션(Multi-Head Attention), 교차 어텐션(Cross-Attention), 효율적 어텐션(Efficient Attention)은 문맥적 정보 처리(Contextual Information Processing)의 기본 원리를 확립한다. 인코더(Encoder), 디코더(Decoder), 인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 트랜스포머가 언어(Language), 비전(Vision), 기타 정보 영역(Informational Domain) 전반에서 확장 가능한 학습(Scalable Learning)을 지원하는 방식을 보여준다.

제16장부터 제18장까지(Chapters 16 through 18)는 학습 효율성(Learning Efficiency), 예측 신뢰성(Predictive Reliability), 적응성(Adaptability)을 향상시키기 위한 방법을 탐구한다. 전이학습(Transfer Learning)은 사전 훈련 모델(Pretrained Model), 미세조정(Fine-Tuning), 도메인 적응(Domain Adaptation), 소수 예제 전이(Few-Shot Transfer)를 검토한다. 앙상블 학습(Ensemble Learning)은 배깅(Bagging), 부스팅(Boosting), 스태킹(Stacking), 심층 앙상블(Deep Ensemble)을 탐구하며, 메타학습(Meta-Learning)은 모델이 학습 전략(Learning Strategy)을 획득하고 익숙하지 않은 작업(Unfamiliar Task)에 적응할 수 있도록 하는 접근법을 소개한다.

제19장과 제20장(Chapters 19 and 20)은 딥러닝을 관계적 구조(Relational Structure)와 고급 의사결정 환경(Advanced Decision-Making Environment)으로 확장한다. 그래프 딥러닝(Graph Deep Learning)은 그래프 표현(Graph Representation), 그래프 신경망(Graph Neural Network, GNN), 그래프 합성곱(Graph Convolution), 그래프 어텐션(Graph Attention)을 검토한다. 심층 강화학습(Deep Reinforcement Learning, DRL)은 신경망 가치 함수(Neural Value Function), 심층 Q-네트워크(Deep Q-Network, DQN), 정책 최적화(Policy Optimization), 고급 액터-크리틱 방법(Advanced Actor-Critic Method), 다중 에이전트 학습(Multi-Agent Learning), 기반 모델 지향 강화학습(Foundation-Oriented Reinforcement Learning)을 탐구한다.

제21장과 제22장(Chapters 21 and 22)은 자동화된 아키텍처 개발(Automated Architecture Development)과 계산 효율성(Computational Efficiency)을 다룬다. 신경망 아키텍처 탐색(Neural Architecture Search, NAS)은 탐색 공간(Search Space), 진화적 전략(Evolutionary Strategy), 미분 가능한 최적화(Differentiable Optimization), 자동화된 기계학습(Automated Machine Learning, AutoML)을 검토한다. 모델 압축(Model Compression)은 자원 요구량(Resource Requirement)을 감소시키고 효율적인 엣지 인공지능 배포(Edge AI Deployment)를 지원하기 위한 기술로서 가지치기(Pruning), 양자화(Quantization), 지식 증류(Knowledge Distillation), 저랭크 근사(Low-Rank Approximation)를 소개한다.

제23장(Chapter 23)은 서로 다른 감각적 영역과 계산적 영역(Sensory and Computational Domain) 전반의 정보 통합(Information Integration)에 중점을 두고 다중모달 표현 학습(Multimodal Representation Learning)을 탐구한다. 비전-언어 정렬(Vision-Language Alignment), 음성-언어 정렬(Audio-Language Alignment), 교차 모달 임베딩(Cross-Modal Embedding), 다중모달 추론(Multimodal Reasoning)은 모델이 이질적인 정보 원천(Heterogeneous Information Source) 사이의 관계를 확립하는 방식을 설명한다. 다중모달 기반 모델(Multimodal Foundation Model)은 이러한 원리를 통합 표현 및 학습 시스템(Unified Representation and Learning System)으로 확장한다.

제24장(Chapter 24)은 대규모 신경망 훈련(Training at Scale)과 관련된 엔지니어링 과제(Engineering Challenge)를 검토한다. 스케일링 법칙(Scaling Law)은 모델 용량(Model Capacity), 데이터 가용성(Data Availability), 계산 자원 투입량(Computational Expenditure) 사이의 관계를 설명한다. 분산 훈련(Distributed Training), 데이터 병렬화(Data Parallelism), 모델 병렬화(Model Parallelism), 대규모 인프라(Large-Scale Infrastructure)는 1조 개의 매개변수를 갖는 모델(Trillion-Parameter Model)을 지원하는 시스템을 포함하여 다수의 가속기(Accelerator) 전반에서 계산 작업 부하(Computational Workload)를 조정하는 방식을 설명한다.

제25장(Chapter 25)은 기반 모델(Foundation Model), 생성형 인공지능(Generative AI), 대규모 언어 모델(Large Language Model, LLM), 에이전트형 인공지능(Agentic AI), 세계 모델(World Model)을 포함하는 현대 딥러닝 동향(Modern Deep Learning Trend)을 검토함으로써 본 권을 마무리한다. 이러한 발전은 표현 학습(Representation Learning), 최적화(Optimization), 컴퓨팅 인프라(Computational Infrastructure)의 발전이 점차 더욱 높은 능력을 갖춘 시스템의 개발에 어떻게 기여하는지를 보여주는 동시에, 범용 인공지능(Artificial General Intelligence, AGI)과 관련하여 아직 해결되지 않은 연구 과제(Open Research Question)를 제시한다.

본 권의 전체적인 전개 과정(Overall Progression)은 학습의 기초 원리(Foundational Learning Principle)를 점차 정교해지는 계산 아키텍처(Computational Architecture) 및 실질적인 엔지니어링 방법론(Practical Engineering Methodology)과 연결한다. 본 권의 장 구성(Chapter Sequence)은 확립된 기술(Established Technology)과 새롭게 등장하는 연구 방향(Emerging Research Direction)을 명확하게 구별하는 동시에, 생성형 인공지능(Generative AI), 체화 지능(Embodied Intelligence), 자율 로보틱스(Autonomous Robotics), 인공지능 인프라(AI Infrastructure)에 대한 후속 학습(Subsequent Study)에 필요한 지식 기반(Knowledge Foundation)을 확립하도록 설계되었다.
