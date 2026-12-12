**Volume 00.02. Modern Deep Learning**

# 21. Neural Architecture Search

## 21.00 NAS Fundamentals

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망 구조 탐색(Neural Architecture Search, NAS)은 계산적 최적화(Computational Optimization)를 통해 신경망 구조(Neural Network Architecture)를 설계하는 자동화된 접근 방식이다. 인간의 전문 지식(Human Expertise)과 수동 실험(Manual Experimentation)에만 의존하는 대신, NAS는 사전에 정의된 성능 목표(Performance Objective)를 충족하는 구조를 식별하기 위해 후보 신경망 구조(Candidate Network Architecture)를 체계적으로 탐색한다. 이는 수동으로 설계된 딥러닝 모델(Deep Learning Model)에서 자동화된 데이터 기반 구조 발견(Data-Driven Architecture Discovery)으로 전환하는 중요한 과정이다.

전통적인 신경망 개발(Neural Network Development)에서는 연구자가 신경망 깊이(Network Depth), 계층 너비(Layer Width), 연결 패턴(Connectivity Pattern), 활성화 함수(Activation Function), 계산 연산(Computational Operation)을 결정해야 한다. 이러한 결정은 모델 정확도(Model Accuracy), 학습 안정성(Training Stability), 계산 효율성(Computational Efficiency), 일반화 능력(Generalization Capability)에 상당한 영향을 미친다. 신경망이 점차 복잡해짐에 따라 가능한 모든 구조적 조합(Architectural Combination)을 수동으로 조사하는 것은 현실적으로 불가능해진다.

NAS는 구조 설계(Architecture Design)를 최적화 문제(Optimization Problem)로 정식화함으로써 이러한 문제를 해결한다. 목표는 계산적 제약 조건(Computational Constraint)과 운영적 제약 조건(Operational Constraint)을 충족하면서 예측 성능(Predictive Performance)을 극대화하는 신경망 구조를 발견하는 것이다. 사전에 정의된 신경망의 가중치(Weight)를 조정하는 기존의 매개변수 최적화(Parameter Optimization)와 달리, NAS는 구성 요소(Component)와 구성 요소 간의 관계를 포함하는 신경망 자체의 구조적 구성(Structural Configuration)을 최적화한다.

NAS의 기본 프레임워크(Fundamental Framework)는 탐색 공간(Search Space), 탐색 전략(Search Strategy), 성능 추정 전략(Performance Estimation Strategy)이라는 세 가지 상호 연결된 구성 요소로 이루어진다. 탐색 공간은 잠재적으로 발견할 수 있는 신경망 구조를 정의하며, 탐색 전략은 후보 구조를 선택하고 탐색하는 방법을 결정한다. 성능 추정은 후보 구조의 적합성(Suitability)을 평가하고 이후의 구조적 의사결정(Architectural Decision)을 위한 피드백(Feedback)을 제공한다.

탐색 공간(Search Space)은 허용 가능한 연산(Operation), 연결 패턴(Connectivity Pattern), 구조적 구성(Structural Configuration)을 지정함으로써 구조 탐색(Architectural Exploration)의 범위를 설정한다. 여기에는 합성곱 계층(Convolutional Layer), 풀링 연산(Pooling Operation), 잔차 연결(Residual Connection), 어텐션 메커니즘(Attention Mechanism), 정규화 계층(Normalization Layer) 등이 포함될 수 있다. 신중하게 설계된 탐색 공간은 유용한 구조적 지식(Architectural Knowledge)을 반영하면서 이전에 탐색되지 않은 신경망 구조를 발견할 수 있는 충분한 유연성(Flexibility)을 유지한다.

탐색 전략(Search Strategy)은 NAS 시스템이 구조적 탐색 공간(Architectural Search Space)을 탐색하는 방식을 제어한다. 대표적인 접근 방식에는 무작위 탐색(Random Search), 강화학습(Reinforcement Learning), 진화 알고리즘(Evolutionary Algorithm), 베이지안 최적화(Bayesian Optimization), 미분 가능한 최적화(Differentiable Optimization)가 포함된다. 각 방법은 탐색(Exploration), 활용(Exploitation), 계산 복잡도(Computational Complexity), 수렴 특성(Convergence Behavior) 사이에서 서로 다른 균형을 제공한다. 모든 구조 설계 문제에서 보편적으로 최적인 단일 탐색 전략은 존재하지 않는다.

성능 추정(Performance Estimation)은 탐색 과정에서 후보 구조(Candidate Architecture)를 얼마나 효과적으로 평가할 수 있는지를 결정한다. 이상적으로는 모든 후보 구조를 수렴(Convergence)할 때까지 학습시키고 독립적인 검증 데이터(Validation Data)를 사용하여 평가해야 한다. 그러나 이러한 접근 방식은 상당한 계산 자원(Computational Resource)을 요구한다. 따라서 실제 NAS 시스템은 모든 후보 구조에 대해 완전한 학습(Complete Training)을 수행하지 않고도 구조적 품질(Architectural Quality)을 추정할 수 있는 근사 평가 기법(Approximate Evaluation Technique)을 활용한다.

초기의 NAS 프레임워크(NAS Framework)는 자동화된 구조 발견(Automated Architecture Discovery)의 가능성을 입증했지만, 상당한 규모의 계산 인프라(Computational Infrastructure)를 요구하는 경우가 많았다. 수천 개의 후보 구조를 생성하고 분산된 그래픽 처리 장치(Graphics Processing Unit, GPU)에서 평가할 수 있었다. 이러한 실험은 자동화 설계(Automated Design)의 효과를 입증했지만, 높은 계산 요구사항(Computational Requirement)은 더욱 효율적이고 접근성이 높은 탐색 방법론(Search Methodology)의 개발을 촉진하였다.

가중치 공유(Weight Sharing)는 NAS의 계산 비용(Computational Cost)을 줄이기 위한 중요한 기법으로 등장하였다. 모든 후보 구조를 독립적으로 학습시키는 대신, 여러 구조가 슈퍼네트워크(Supernetwork)라고 불리는 더 큰 신경망으로부터 매개변수(Parameter)를 상속받는다. 이러한 접근 방식은 중복 학습(Redundant Training)을 상당히 감소시키지만, 상속된 가중치(Inherited Weight)는 독립적으로 학습된 구조와 비교할 때 편향된 성능 추정(Biased Performance Estimation)과 부정확한 성능 순위(Inaccurate Ranking)를 발생시킬 수 있다.

현대적인 NAS 프레임워크는 예측 정확도(Predictive Accuracy)에만 집중하는 대신 여러 최적화 목표(Optimization Objective)를 점차 통합하고 있다. 후보 구조는 추론 지연시간(Inference Latency), 메모리 사용량(Memory Consumption), 에너지 효율성(Energy Efficiency), 매개변수 개수(Parameter Count), 계산 처리량(Computational Throughput) 등을 기준으로 평가될 수 있다. 다목적 최적화(Multi-Objective Optimization)는 단일 성능 지표(Performance Metric)를 극대화하는 대신 상충하는 요구사항(Competing Requirement) 사이에서 실용적인 절충점(Trade-off)을 제공하는 구조를 발견할 수 있도록 한다.

하드웨어 인식 신경망 구조 탐색(Hardware-Aware NAS)은 대상 컴퓨팅 플랫폼(Target Computing Platform)의 특성을 명시적으로 고려함으로써 자동화된 구조 설계의 범위를 확장한다. 고성능 그래픽 처리 장치(GPU)에 최적화된 구조는 임베디드 프로세서(Embedded Processor)나 모바일 가속기(Mobile Accelerator)에서 비효율적으로 동작할 수 있다. 하드웨어 인식 접근 방식(Hardware-Aware Approach)은 측정되거나 추정된 실행 특성(Execution Characteristic)을 반영하여 특정 배포 환경(Deployment Environment)에 적합한 구조를 식별할 수 있도록 한다.

NAS의 효과는 실험 방법론(Experimental Methodology)의 신뢰성(Reliability)에 크게 의존한다. 구조적 성능(Architectural Performance)은 동등한 데이터셋(Dataset), 최적화 설정(Optimization Setting), 데이터 증강 전략(Data Augmentation Strategy), 계산 자원 예산(Computational Budget)을 포함하는 일관된 학습 조건(Training Condition)에서 평가되어야 한다. 통제된 비교(Controlled Comparison)가 이루어지지 않으면 구조적 혁신(Architectural Innovation)에 의한 것으로 판단된 성능 향상이 실제로는 학습 절차(Training Procedure)나 자원 할당(Resource Allocation)의 차이에서 비롯될 수 있다.

NAS는 또한 구조 수준 과적합(Architecture-Level Overfitting)이라는 문제를 발생시킨다. 검증 성능(Validation Performance)을 기준으로 구조를 반복적으로 선택하면 구조 탐색 과정(Architecture Search Process)이 검증 데이터셋(Validation Dataset)에 간접적으로 과적합될 수 있다. 따라서 발견된 구조가 데이터셋에 특화된 이점(Dataset-Specific Advantage)이 아닌 실질적인 일반화 성능(Generalization Performance)의 향상을 제공하는지 판단하기 위해 독립적인 테스트 데이터셋(Test Dataset), 반복 실험(Repeated Experiment), 통계적 분석(Statistical Analysis)이 필요하다.

자동화된 구조 발견(Automated Architecture Discovery)은 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing), 음성 인식(Speech Recognition), 그래프 학습(Graph Learning), 로봇 지능(Robotic Intelligence) 등 다양한 분야에 적용된다. 컴퓨터 비전에서 NAS는 분류(Classification), 객체 검출(Object Detection), 분할(Segmentation)을 위한 특징 추출 신경망(Feature Extraction Network)을 최적화할 수 있다. 로보틱스(Robotics)와 엣지 인공지능(Edge AI)에서는 엄격한 실시간 처리(Real-Time Processing) 및 자원 제약 조건(Resource Constraint)을 충족하는 경량 인식 모델(Lightweight Perception Model)의 개발을 지원할 수 있다.

NAS는 보다 광범위한 머신러닝 개발 과정(Machine Learning Development Process)의 자동화를 추구하는 자동화 머신러닝(Automated Machine Learning, AutoML)의 중요한 구성 요소이다. NAS가 주로 신경망 구조(Neural Network Architecture)에 집중하는 반면, AutoML은 데이터 전처리(Data Preprocessing), 특징 공학(Feature Engineering), 하이퍼파라미터(Hyperparameter), 학습 절차(Training Procedure), 모델 선택(Model Selection)까지 추가적으로 최적화할 수 있다. 두 기술의 통합은 작업별 공학적 요구사항(Task-Specific Engineering Requirement)을 유지하면서 점차 자동화된 개발 파이프라인(Automated Development Pipeline)을 구현할 수 있도록 한다.

NAS의 장기적인 중요성(Long-Term Significance)은 신경망 설계(Neural Network Design)를 체계적인 계산적 학문 분야(Systematic Computational Discipline)로 전환할 수 있는 능력에 있다. 그럼에도 불구하고 탐색 공간(Search Space), 평가 기준(Evaluation Criterion), 배포 제약 조건(Deployment Constraint)은 여전히 신중하게 정의되어야 하므로 자동화된 탐색이 인간의 전문 지식(Human Expertise)에 대한 필요성을 제거하지는 않는다. 효과적인 NAS는 구조적 지식(Architectural Knowledge), 최적화 알고리즘(Optimization Algorithm), 계산 자원(Computational Resource), 엄격한 평가(Rigorous Evaluation)를 결합하여 효율적이고 신뢰성 높은 신경망(Neural Network)을 발견한다.

## 21.01 Search Spaces

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망 구조 탐색(Neural Architecture Search, NAS)에서 탐색 공간(Search Space)은 자동화된 탐색 알고리즘(Automated Search Algorithm)이 탐색할 수 있는 모든 후보 신경망 구조(Candidate Neural Network Architecture)의 집합을 정의한다. 이는 최적화(Optimization) 과정에서 사용할 수 있는 구조적 경계(Structural Boundary), 계산 연산(Computational Operation), 연결 패턴(Connectivity Pattern), 구조적 매개변수(Architectural Parameter)를 설정한다. 탐색 공간의 품질은 자동화된 구조 발견(Automated Architecture Discovery)의 효과성(Effectiveness), 효율성(Efficiency), 실질적인 적용 가능성(Practical Applicability)에 직접적인 영향을 미친다.

탐색 공간 설계(Search Space Design)는 구조적 유연성(Architectural Flexibility)과 계산적 실현 가능성(Computational Feasibility) 사이의 균형을 의미한다. 지나치게 제한적인 탐색 공간은 혁신적인 구조(Innovative Architecture)의 발견을 방해할 수 있으며, 지나치게 큰 탐색 공간은 최적화를 계산적으로 비현실적으로 만들 수 있다. 효과적인 탐색 공간 설계는 구조적 탐색(Structural Exploration)을 위한 충분한 가능성을 유지하면서 기존의 구조 설계 원칙(Architectural Principle)과 도메인 특화 지식(Domain-Specific Knowledge)을 통합한다.

구조적 탐색 공간(Architectural Search Space)은 방향성 비순환 그래프(Directed Acyclic Graph, DAG)로 표현될 수 있으며, 여기서 노드(Node)는 계산 연산(Computational Operation)이나 중간 특징 표현(Intermediate Feature Representation)을 나타내고, 간선(Edge)은 정보 흐름(Information Flow)을 정의한다. 이러한 표현 방식은 복잡한 신경망 구조를 체계적으로 표현할 수 있도록 한다. 그래프 기반 표현(Graph-Based Representation)은 대안적인 연결 패턴(Connectivity Pattern), 병렬 계산 분기(Parallel Computational Branch), 계층적 특징 변환 메커니즘(Hierarchical Feature Transformation Mechanism)의 탐색도 용이하게 한다.

전역 탐색 공간(Global Search Space)은 탐색 알고리즘이 신경망의 깊이(Depth), 너비(Width), 계층 순서(Layer Ordering), 연결성(Connectivity)을 포함하는 전체 구조(Overall Architecture)를 최적화할 수 있도록 한다. 각각의 후보 구조는 상당히 다른 구조적 구성(Structural Configuration)을 가질 수 있다. 전역 탐색(Global Search)은 높은 수준의 구조적 유연성을 제공하지만, 추가적인 계층(Layer), 연산(Operation), 연결 옵션(Connectivity Option)이 도입됨에 따라 가능한 구성의 수가 급격하게 증가한다.

셀 기반 탐색 공간(Cell-Based Search Space)은 신경망을 셀(Cell)이라고 불리는 재사용 가능한 소규모 계산 모듈(Computational Module)로 분해함으로써 구조적 복잡도(Architectural Complexity)를 감소시킨다. 모든 계층을 독립적으로 설계하는 대신, 탐색 알고리즘은 신경망 전체에서 반복적으로 사용할 수 있는 효과적인 셀 구조(Cell Structure)를 발견한다. 이러한 모듈형 접근 방식(Modular Approach)은 확장 가능하고 전이 가능한 구조 설계(Scalable and Transferable Architectural Design)를 지원하면서 탐색 문제(Search Problem)의 차원(Dimensionality)을 크게 감소시킨다.

셀 기반 구조(Cell-Based Architecture)는 일반적으로 일반 셀(Normal Cell)과 축소 셀(Reduction Cell)을 구분한다. 일반 셀은 일반적으로 특징 표현(Feature Representation)의 공간 해상도(Spatial Resolution)를 유지하는 반면, 축소 셀은 공간 차원(Spatial Dimension)을 감소시키고 채널 용량(Channel Capacity)을 증가시킬 수 있다. NAS 시스템은 이러한 계산 모듈을 서로 다른 신경망 단계(Network Stage)에서 결합함으로써 점차 추상적이고 의미론적으로 유의미한 특징(Semantically Meaningful Feature)을 추출할 수 있는 계층적 구조(Hierarchical Architecture)를 구성할 수 있다.

연산 수준 탐색 공간(Operation-Level Search Space)은 후보 구조에서 사용할 수 있는 기본 계산 연산(Computational Primitive)을 정의한다. 대표적인 연산에는 표준 합성곱(Standard Convolution), 깊이별 분리 합성곱(Depthwise Separable Convolution), 팽창 합성곱(Dilated Convolution), 풀링(Pooling), 항등 연결(Identity Connection), 어텐션 메커니즘(Attention Mechanism)이 포함된다. 후보 연산(Candidate Operation)의 선택은 결과 구조의 표현 능력(Expressive Capability)과 계산 특성(Computational Characteristic)을 결정하며, 예측 정확도(Predictive Accuracy)와 실행 효율성(Execution Efficiency) 모두에 영향을 미친다.

연결성 탐색 공간(Connectivity Search Space)은 신경망 전체에서 계산 구성 요소(Computational Component)가 정보를 교환하는 방식을 결정하는 데 집중한다. 후보 연결(Candidate Connection)에는 순차적 경로(Sequential Pathway), 잔차 연결(Residual Connection), 밀집 연결(Dense Connection), 병렬 분기(Parallel Branch), 특징 집계 메커니즘(Feature Aggregation Mechanism)이 포함될 수 있다. 연결성 최적화(Connectivity Optimization)는 기울기 전파(Gradient Propagation), 특징 재사용(Feature Reuse), 정보 보존(Information Preservation), 서로 다른 신경망 깊이에서 생성된 표현의 통합(Representation Integration)을 개선할 수 있다.

계층적 탐색 공간(Hierarchical Search Space)은 여러 구조적 수준(Structural Level)에 걸쳐 구조적 의사결정(Architectural Decision)을 조직한다. 하위 수준(Lower Level)은 개별 계산 연산을 정의하고, 중간 수준(Intermediate Level)은 셀 또는 블록 구성(Block Configuration)을 결정하며, 상위 수준(Higher Level)은 전체 신경망 토폴로지(Network Topology)를 설정할 수 있다. 이러한 조직화 방식은 전체 신경망을 제한 없이 탐색할 때 발생하는 복잡도를 감소시키면서 서로 다른 규모에서 조율된 구조적 최적화(Coordinated Architectural Optimization)를 가능하게 한다.

거시 수준 탐색 공간(Macro-Level Search Space)은 단계별 깊이(Stage Depth), 채널 너비(Channel Width), 특징 해상도(Feature Resolution), 블록 분포(Block Distribution)를 포함하는 신경망의 대규모 구조적 구성(Large-Scale Organization)을 최적화한다. 미시 수준 탐색 공간(Micro-Level Search Space)은 개별 블록(Block)이나 셀(Cell) 내부의 계산 구조(Internal Computational Structure)에 집중한다. 거시 수준 최적화(Macro-Level Optimization)와 미시 수준 최적화(Micro-Level Optimization)를 결합하면 NAS 시스템은 국소적 계산 효과성(Local Computational Effectiveness)과 전역 신경망 효율성(Global Network Efficiency) 사이에서 균형을 이루는 구조를 발견할 수 있다.

이산 탐색 공간(Discrete Search Space)은 합성곱 커널 크기(Convolution Kernel Size)를 선택하거나 계층의 개수를 결정하는 것과 같이 구조적 의사결정을 범주형 변수(Categorical Variable) 또는 정수형 변수(Integer-Valued Variable)로 표현한다. 연속 탐색 공간(Continuous Search Space)은 특정 이산적 구조 선택(Discrete Architectural Choice)을 미분 가능한 수치 표현(Differentiable Numerical Representation)으로 완화한다. 이러한 정식화(Formulation)는 서로 다른 최적화 방법론(Optimization Methodology)을 적용할 수 있도록 하지만, 연속 표현(Continuous Representation)은 일반적으로 이후 실행 가능한 이산 신경망 구조(Discrete Network Architecture)로 변환하는 과정이 필요하다.

하드웨어 인식 탐색 공간(Hardware-Aware Search Space)은 대상 컴퓨팅 플랫폼(Target Computing Platform)과 관련된 구조적 제약 조건(Architectural Restriction)을 통합한다. 후보 연산은 프로세서 호환성(Processor Compatibility), 메모리 대역폭(Memory Bandwidth), 병렬 실행 능력(Parallel Execution Capability), 가속기 활용률(Accelerator Utilization)에 따라 선택될 수 있다. 이러한 제약 조건은 이론적으로 효율적이지만 지원되지 않는 연산(Unsupported Operation)이나 비효율적인 메모리 접근 패턴(Memory Access Pattern)으로 인해 실제 하드웨어(Physical Hardware)에서 낮은 성능을 나타내는 구조가 발견되는 것을 방지하는 데 도움을 준다.

작업 특화 탐색 공간(Task-Specific Search Space)은 특정 머신러닝 응용 분야(Machine Learning Application)의 요구사항에 맞추어 구조적 탐색 가능성을 조정한다. 이미지 분류(Image Classification)는 계층적 공간 특징 추출(Hierarchical Spatial Feature Extraction)을 강조할 수 있으며, 객체 검출(Object Detection)은 효과적인 다중 스케일 표현(Multiscale Representation)을 요구한다. 자연어 처리(Natural Language Processing)는 어텐션 구조(Attention Structure)와 시퀀스 모델링 능력(Sequence Modeling Capability)을 우선적으로 고려할 수 있는 반면, 로봇 인식(Robotic Perception)은 실시간 실행(Real-Time Execution)과 제한된 계산 자원(Computational Resource)에 적합한 구조를 요구한다.

탐색 공간의 복잡도(Search Space Complexity)는 독립적인 구조 선택(Independent Architectural Choice)이 도입됨에 따라 조합적으로 증가한다. 비교적 적은 수의 후보 연산과 연결 패턴만으로도 막대한 수의 가능한 구조를 생성할 수 있다. 탐색 공간 축소 기법(Search Space Reduction Technique)은 매개변수 공유(Parameter Sharing), 구조적 제약 조건(Structural Constraint), 조건부 구조 선택(Conditional Architectural Choice), 유효하지 않거나 계산적으로 비효율적인 구성(Computationally Inefficient Configuration)의 제거를 통해 이러한 문제를 해결한다.

현대적인 탐색 공간(Modern Search Space)은 공유된 구조적 프레임워크(Shared Structural Framework) 내에서 신경망 깊이(Network Depth), 너비(Width), 커널 크기(Kernel Size), 입력 해상도(Input Resolution)를 변화시킬 수 있는 가변적 구조 차원(Elastic Architectural Dimension)을 점차 통합하고 있다. 이러한 유연한 표현(Flexible Representation)은 서로 다른 계산 자원 예산(Computational Budget)에 적합한 여러 하위 신경망(Subnetwork)의 발견을 지원한다. 이러한 접근 방식은 이질적인 처리 능력(Heterogeneous Processing Capability)을 가진 다양한 장치에 관련 신경망 모델을 배포할 때 특히 유용하다.

탐색 공간의 효과성(Effectiveness)은 궁극적으로 목표로 하는 성능 목표(Performance Objective)와 배포 목표(Deployment Objective)를 충족할 수 있는 구조가 탐색 공간에 포함되어 있는지에 따라 결정된다. 자동화된 최적화(Automated Optimization)는 사전에 정의된 탐색 공간에서 제외된 구조적 구성을 발견할 수 없다. 따라서 성공적인 NAS를 구현하기 위해서는 도메인 지식(Domain Knowledge), 계산적 제약 조건(Computational Constraint), 구조적 다양성(Structural Diversity), 신뢰성 높은 성능 평가(Reliable Performance Evaluation)를 통합하는 신중하게 설계된 구조적 표현(Architectural Representation)이 필요하다.

## 21.02 Search Strategies

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망 구조 탐색(Neural Architecture Search, NAS)에서 탐색 전략(Search Strategy)은 사전에 정의된 탐색 공간(Search Space) 내에서 후보 신경망 구조(Candidate Neural Network Architecture)를 선택하고 평가하며 개선하는 방법을 결정한다. 주요 목표는 가능한 모든 구조적 구성(Architectural Configuration)을 전수 평가하지 않고도 높은 성능을 제공하는 구조를 식별하는 것이다. 효과적인 탐색 전략은 구조적 탐색(Architectural Exploration), 최적화 효율성(Optimization Efficiency), 계산 비용(Computational Cost), 성능 추정의 신뢰성(Reliability of Performance Estimation) 사이에서 균형을 유지한다.

구조 탐색(Architectural Search)의 근본적인 문제는 신경망 설계(Neural Network Design)의 조합적 복잡도(Combinatorial Complexity)에서 발생한다. 적절하게 제한된 탐색 공간조차도 수백만 개 또는 수십억 개의 가능한 구조를 포함할 수 있다. 따라서 전수 탐색(Exhaustive Search)은 대부분의 현실적인 응용 분야에서 계산적으로 실현하기 어렵다. 탐색 전략은 계산 자원(Computational Resource)을 효율적으로 할당하면서 유망한 구조적 구성을 선택적으로 조사함으로써 이러한 문제를 해결한다.

무작위 탐색(Random Search)은 자동화된 구조 발견(Automated Architecture Discovery)을 위한 가장 단순한 접근 방식 중 하나이다. 후보 구조는 사전에 정의된 탐색 공간에서 독립적으로 표본 추출(Sampling)되며, 지정된 성능 평가 기준(Performance Criterion)에 따라 평가된다. 무작위 탐색은 이전 평가 결과로부터 명시적으로 학습하지 않지만, 중요한 실험적 기준선(Experimental Baseline)을 제공하며 탐색 공간에 우수한 구조 설계 원칙(Architectural Design Principle)이 반영되어 있을 경우 경쟁력 있는 결과를 달성할 수 있다.

격자 탐색(Grid Search)은 신경망 깊이(Network Depth), 채널 너비(Channel Width), 합성곱 커널 크기(Convolution Kernel Size)와 같이 사전에 정의된 구조적 매개변수(Architectural Parameter)의 조합을 체계적으로 평가한다. 이러한 접근 방식은 비교적 작고 구조화된 탐색 공간에 대한 포괄적인 탐색 범위(Comprehensive Coverage)를 제공한다. 그러나 추가적인 구조 차원(Architectural Dimension)이 도입됨에 따라 계산 요구사항(Computational Requirement)이 기하급수적으로 증가하므로 복잡한 딥러닝 시스템(Deep Learning System)에서 광범위한 구조 탐색을 수행하기에는 적합하지 않다.

강화학습 기반 탐색(Reinforcement Learning-Based Search)은 구조 생성(Architecture Generation)을 순차적 의사결정 문제(Sequential Decision-Making Problem)로 정식화한다. 제어기(Controller)는 구조적 구성 요소(Architectural Component)를 선택하고 생성된 신경망의 성능에 따라 보상(Reward)을 받는다. 반복적인 상호작용(Interaction)을 통해 제어기는 유망한 구조를 발견할 확률을 증가시키는 정책(Policy)을 학습한다. 그러나 제어기의 학습과 후보 신경망의 평가에는 상당한 계산 자원이 필요할 수 있다.

진화적 탐색 전략(Evolutionary Search Strategy)은 생물학적 진화(Biological Evolution)에서 영감을 얻은 원리를 구조 최적화(Architectural Optimization)에 적용한다. 후보 구조의 개체군(Population)을 유지하면서 선택(Selection), 돌연변이(Mutation), 필요한 경우 교차(Crossover)를 통해 점진적으로 개선한다. 높은 성능을 나타내는 구조는 이후 세대(Subsequent Generation)에 기여할 가능성이 더 높다. 이러한 방법은 이산적(Discrete), 비정형적(Irregular), 고도로 복잡한 구조적 탐색 공간(Architectural Search Space)을 탐색하기 위한 유연한 메커니즘(Flexible Mechanism)을 제공한다.

베이지안 최적화(Bayesian Optimization)는 구조적 구성과 기대 성능(Expected Performance) 사이의 관계를 추정하는 확률적 대리 모델(Probabilistic Surrogate Model)을 구축한다. 획득 함수(Acquisition Function)는 예측 성능(Predicted Performance)과 불확실성(Uncertainty) 사이의 균형을 고려하여 다음에 평가할 후보 구조를 결정한다. 이러한 접근 방식은 구조 평가(Architecture Evaluation)에 높은 비용이 발생하는 경우 특히 유용하지만, 복잡한 신경망 구조에 대한 신뢰성 높은 대리 모델(Surrogate Model)을 구축하는 것은 여전히 어려운 문제이다.

미분 가능한 탐색 전략(Differentiable Search Strategy)은 이산적 구조 선택(Discrete Architectural Decision)을 연속 최적화 변수(Continuous Optimization Variable)로 변환한다. 후보 연산(Candidate Operation)에는 학습 가능한 구조 가중치(Learnable Architectural Weight)가 할당되며, 이를 통해 기울기 기반 최적화(Gradient-Based Optimization)가 유망한 구조적 구성을 식별할 수 있다. 이러한 접근 방식은 수많은 후보 구조를 독립적으로 학습해야 하는 필요성을 크게 감소시키지만, 연속 완화(Continuous Relaxation)는 탐색 단계의 성능(Search-Time Performance)과 최종 모델 성능(Final Model Performance) 사이에 불일치(Discrepancy)를 발생시킬 수 있다.

몬테카를로 트리 탐색(Monte Carlo Tree Search, MCTS)은 구조적 의사결정을 계층적 트리 구조(Hierarchical Tree Structure)로 표현한다. 각 노드(Node)는 부분 구조(Partial Architecture)에 해당하며, 분기(Branch)는 대안적인 구조 선택(Alternative Structural Choice)을 나타낸다. 알고리즘은 시뮬레이션 기반 평가(Simulated Evaluation)와 누적된 성능 통계(Accumulated Performance Statistics)를 활용하여 탐색 트리(Search Tree)의 유망한 영역을 점진적으로 확장한다. 이러한 접근 방식은 순차적 및 조건부 설계 결정(Sequential and Conditional Design Decision)을 포함하는 구조 생성에 특히 적합하다.

다중 충실도 탐색 전략(Multi-Fidelity Search Strategy)은 서로 다른 학습 충실도(Training Fidelity) 수준에서 후보 구조를 평가함으로써 계산 효율성(Computational Efficiency)을 향상시킨다. 초기 평가(Initial Evaluation)에서는 더 적은 학습 에포크(Training Epoch), 더 작은 데이터셋(Dataset), 또는 축소된 입력 해상도(Reduced Input Resolution)를 사용할 수 있다. 유망한 후보 구조에는 점진적으로 더 많은 계산 자원 예산(Computational Budget)이 할당된다. 연속 절반 축소(Successive Halving)와 하이퍼밴드(Hyperband) 같은 방법은 초기 평가 단계에서 성능이 낮은 후보 구조를 제거하여 불필요한 계산(Unnecessary Computation)을 감소시킨다.

대리 모델 지원 탐색(Surrogate-Assisted Search)은 모든 후보 신경망을 완전히 학습시키지 않고도 구조적 성능(Architectural Performance)을 추정하기 위해 예측 모델(Predictive Model)을 활용한다. 이러한 예측 모델은 구조 기술자(Architectural Descriptor), 그래프 표현(Graph Representation), 학습 곡선(Learning Curve), 하드웨어 실행 특성(Hardware Execution Characteristic)을 활용할 수 있다. 정확한 대리 모델은 구조적 탐색을 가속화하지만, 신뢰성이 낮은 예측(Unreliable Prediction)은 탐색 과정을 잘못된 방향으로 유도하고 충분한 평가가 이루어지기 전에 잠재적으로 우수한 구조를 제외할 수 있다.

가중치 공유 탐색 전략(Weight-Sharing Search Strategy)은 여러 후보 구조를 포함하는 슈퍼네트워크(Supernetwork)를 학습함으로써 계산 요구사항을 감소시킨다. 개별 하위 신경망(Subnetwork)은 공유 매개변수(Shared Parameter)를 상속받으며, 처음부터 독립적으로 학습(Independent Training from Scratch)하지 않고도 평가될 수 있다. 이러한 접근 방식은 신속한 구조적 탐색을 가능하게 하지만, 최적화 동역학(Optimization Dynamics)의 차이와 매개변수 간섭(Parameter Interference)은 공유 가중치(Shared Weight)로부터 얻어진 성능 순위(Performance Ranking)의 신뢰성을 감소시킬 수 있다.

다목적 탐색 전략(Multi-Objective Search Strategy)은 예측 정확도(Predictive Accuracy), 추론 지연시간(Inference Latency), 메모리 사용량(Memory Consumption), 에너지 효율성(Energy Efficiency)을 포함하는 상충하는 성능 요구사항(Competing Performance Requirement)을 동시에 고려한다. 보편적으로 최적인 단일 구조를 식별하는 대신, 이러한 방법은 서로 다른 운영적 절충 관계(Operational Trade-off)를 나타내는 파레토 최적 구성(Pareto-Optimal Configuration)을 탐색한다. 이를 통해 개발자는 응용 분야별 요구사항(Application-Specific Requirement)과 배포 제약 조건(Deployment Constraint)에 따라 적합한 구조를 선택할 수 있다.

하드웨어 인식 탐색 전략(Hardware-Aware Search Strategy)은 대상 컴퓨팅 플랫폼(Target Computing Platform)에서 측정되거나 예측된 실행 성능(Execution Performance)을 구조 최적화에 통합한다. 후보 구조는 추론 속도(Inference Speed), 메모리 대역폭 활용률(Memory Bandwidth Utilization), 가속기 호환성(Accelerator Compatibility)과 같은 실질적인 특성(Practical Characteristic)에 따라 평가된다. 이러한 접근 방식은 이론적인 계산 복잡도(Theoretical Computational Complexity)가 실제 하드웨어(Physical Hardware)에서의 실행 효율성(Execution Efficiency)과 반드시 일치하지는 않는다는 사실을 반영한다.

탐색 전략의 효과성(Effectiveness)은 통제되고 재현 가능한 실험적 비교(Controlled and Reproducible Experimental Comparison)를 통해 평가되어야 한다. 탐색 알고리즘(Search Algorithm)은 동등한 탐색 공간, 계산 자원 예산, 학습 프로토콜(Training Protocol), 평가 기준(Evaluation Criterion)에서 동작해야 한다. 무작위 탐색(Random Search)은 정교한 최적화 메커니즘(Sophisticated Optimization Mechanism)이 유의미한 성능 향상을 제공하는지 판단하기 위한 필수적인 기준선(Baseline)을 제공한다. 선택된 구조는 독립적인 학습(Independent Training)과 최종 성능 검증(Final Performance Validation)도 거쳐야 한다.

현대적인 NAS는 제한된 계산 자원 예산 내에서 구조 발견(Architecture Discovery)을 개선하기 위해 상호 보완적인 탐색 메커니즘(Complementary Search Mechanism)을 점차 결합하고 있다. 하이브리드 탐색 전략(Hybrid Search Strategy)은 진화적 최적화(Evolutionary Optimization), 성능 예측(Performance Prediction), 가중치 공유(Weight Sharing), 다중 충실도 평가(Multi-Fidelity Evaluation)를 통합할 수 있다. 적절한 탐색 전략의 선택은 궁극적으로 탐색 공간의 복잡도(Search Space Complexity), 평가 비용(Evaluation Cost), 가용 인프라(Available Infrastructure), 대상 하드웨어(Target Hardware), 목표 딥러닝 응용 분야(Deep Learning Application)의 성능 요구사항(Performance Requirement)에 따라 결정된다.

## 21.03 Evolutionary NAS

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

진화적 신경망 구조 탐색(Evolutionary Neural Architecture Search, Evolutionary NAS)은 신경망 구조(Neural Network Architecture)의 자동화된 발견(Automated Discovery)과 최적화(Optimization)에 진화 연산(Evolutionary Computation)의 원리를 적용한다. 생물학적 진화(Biological Evolution)에서 영감을 얻은 이러한 접근 방식은 선택(Selection), 돌연변이(Mutation), 교차(Crossover)를 통해 점진적으로 진화하는 후보 구조(Candidate Architecture)의 개체군(Population)을 유지한다. 주요 목표는 예측 성능(Predictive Performance)과 계산 효율성(Computational Efficiency) 요구사항을 충족하는 신경망 구조를 발견하는 것이다.

기울기 기반 최적화(Gradient-Based Optimization)와 달리, 진화적 NAS는 구조적 의사결정(Architectural Decision)이 미분 가능(Differentiable)할 것을 요구하지 않는다. 따라서 신경망 구조는 이산 변수(Discrete Variable), 계산 그래프(Computational Graph), 계층적 모듈(Hierarchical Module), 구조적 매개변수(Structural Parameter)의 조합을 사용하여 표현될 수 있다. 이러한 유연성(Flexibility)은 진화적 방법(Evolutionary Method)이 비정형 연결 패턴(Irregular Connectivity Pattern)과 이질적인 계산 연산(Heterogeneous Computational Operation)을 포함하는 복잡한 탐색 공간(Search Space)에 특히 적합하도록 한다.

진화 과정(Evolutionary Process)은 후보 구조의 초기 개체군(Initial Population)을 생성하는 것에서 시작된다. 이러한 구조는 사전에 정의된 탐색 공간에서 무작위로 표본 추출(Random Sampling)되거나 기존 신경망 설계(Existing Network Design)를 사용하여 초기화(Initialization)될 수 있다. 불충분한 구조적 다양성(Architectural Diversity)은 탐색(Exploration)을 제한하고 전역적으로 경쟁력 있는 해(Global Competitive Solution)가 아닌 국소 최적 구성(Local Optimal Configuration)으로의 조기 수렴(Premature Convergence)을 발생시킬 수 있으므로 개체군 다양성(Population Diversity)은 중요한 역할을 한다.

각각의 후보 구조는 일반적으로 유전자형(Genotype)이라고 불리는 부호화 메커니즘(Encoding Mechanism)을 통해 표현된다. 이에 대응하는 실행 가능한 신경망(Executable Neural Network)은 표현형(Phenotype)을 나타낸다. 구조적 부호화(Architectural Encoding)는 계층 유형(Layer Type), 채널 차원(Channel Dimension), 커널 크기(Kernel Size), 연결 패턴(Connectivity Pattern), 활성화 함수(Activation Function), 계산 블록(Computational Block)을 지정할 수 있다. 효과적인 부호화 메커니즘은 구조적 유효성(Structural Validity)을 유지하면서 진화 연산자(Evolutionary Operator)가 구조적 특성(Architectural Characteristic)을 효율적으로 수정할 수 있도록 한다.

적합도 평가(Fitness Evaluation)는 사전에 정의된 최적화 목표(Optimization Objective)에 따라 개별 구조의 적합성(Suitability)을 결정한다. 예측 정확도(Predictive Accuracy)는 주요 적합도 기준(Fitness Criterion)으로 자주 사용되며, 추론 지연시간(Inference Latency), 메모리 사용량(Memory Consumption), 매개변수 개수(Parameter Count), 에너지 효율성(Energy Efficiency)이 추가적인 고려 요소가 될 수 있다. 부정확한 추정(Inaccurate Estimation)은 열등한 구조(Inferior Architecture)를 선호하도록 만들 수 있으므로 적합도 평가의 신뢰성(Reliability)은 진화적 발전(Evolutionary Progress)에 직접적인 영향을 미친다.

선택 메커니즘(Selection Mechanism)은 어떤 후보 구조가 이후 세대(Subsequent Generation)에 기여할 것인지를 결정한다. 토너먼트 선택(Tournament Selection)은 무작위로 표본 추출된 개체(Individual)를 비교하여 우수한 적합도(Superior Fitness)를 가진 개체를 선택하는 반면, 순위 기반 선택(Rank-Based Selection)은 상대적 성능(Relative Performance)에 따라 번식 기회(Reproductive Opportunity)를 할당한다. 효과적인 선택은 높은 성능을 나타내는 구조의 활용(Exploitation)과 지속적인 탐색을 위한 충분한 개체군 다양성(Population Diversity)의 보존 사이에서 적절한 균형을 유지한다.

돌연변이(Mutation)는 기존 신경망 구조에 구조적 변경(Structural Modification)을 도입한다. 대표적인 돌연변이에는 계층 추가 또는 제거(Layer Addition or Removal), 합성곱 커널 크기(Convolution Kernel Size) 변경, 채널 너비(Channel Width) 조정, 계산 연산(Computational Operation) 교체, 연결 패턴(Connectivity Pattern) 수정 등이 포함된다. 이러한 변환(Transformation)은 진화적 NAS가 부모 구조(Parent Architecture)로부터 상속된 잠재적으로 유익한 구조적 특성(Beneficial Structural Characteristic)을 유지하면서 인접 구조 구성(Neighboring Architectural Configuration)을 탐색할 수 있도록 한다.

교차(Crossover)는 새로운 후보 구조를 생성하기 위해 여러 부모 신경망(Parent Network)의 구조적 특성을 결합한다. 예를 들어, 서로 다른 부모 신경망의 계산 블록(Computational Block)이나 연결 패턴(Connectivity Pattern)을 하나의 자손 신경망(Offspring Network)으로 통합할 수 있다. 교차는 유용한 구조적 조합(Structural Combination)의 발견을 가속화할 수 있지만, 상속된 구성 요소(Inherited Component) 사이의 호환성(Compatibility)을 유지하기 위해서는 신중하게 설계된 부호화 체계(Encoding Scheme)와 구조적 검증 메커니즘(Structural Validation Mechanism)이 필요하다.

개체군 교체(Population Replacement)는 새롭게 생성된 구조가 진화적 개체군(Evolutionary Population)에 통합되는 방식을 결정한다. 전통적인 접근 방식은 상대적으로 낮은 적합도를 가진 개체를 제거할 수 있는 반면, 노화 기반 진화(Aging Evolution)는 현재 성능과 관계없이 오래된 개체를 제거한다. 노화 기반 교체(Aging-Based Replacement)는 특정 구조의 장기적인 지배(Long-Term Dominance)를 감소시키고 지속적인 탐색(Continued Exploration)을 촉진할 수 있지만, 그 효과성(Effectiveness)은 탐색 조건(Search Condition)에 따라 달라진다.

진화적 NAS는 후보 구조를 여러 상충하는 평가 기준(Competing Criterion)에 따라 평가할 수 있으므로 다목적 최적화(Multi-Objective Optimization)를 자연스럽게 지원한다. NSGA-II와 같은 알고리즘은 파레토 최적해(Pareto-Optimal Solution)를 식별하기 위해 비지배 정렬(Nondominated Sorting)과 다양성 보존(Diversity Preservation)을 활용한다. 결과적으로 생성된 개체군은 예측 정확도(Predictive Accuracy), 계산 복잡도(Computational Complexity), 추론 지연시간(Inference Latency), 자원 소비량(Resource Consumption) 사이에서 균형을 이루는 대안적인 구조적 구성(Alternative Architectural Configuration)을 나타낸다.

진화적 NAS는 여러 세대에 걸쳐 수많은 후보 신경망을 평가해야 할 수 있으므로 계산 비용(Computational Cost)은 여전히 주요 과제로 남아 있다. 모든 구조를 수렴(Convergence)할 때까지 독립적으로 학습시키는 것은 상당한 처리 자원(Processing Resource)을 소비할 수 있다. 따라서 실제 구현(Practical Implementation)에서는 진화적 탐색(Evolutionary Exploration)을 가속화하기 위해 조기 종료(Early Stopping), 축소된 학습 일정(Reduced Training Schedule), 소규모 대리 데이터셋(Proxy Dataset), 성능 예측기(Performance Predictor), 다중 충실도 평가(Multi-Fidelity Evaluation)를 통합한다.

신경망 형태 변환(Network Morphism)과 가중치 상속(Weight Inheritance)은 진화적 탐색 비용(Evolutionary Search Cost)을 감소시키기 위한 추가적인 메커니즘을 제공한다. 호환 가능한 구조적 변환(Compatible Structural Transformation)을 통해 자손 구조(Offspring Architecture)가 생성되면 부모 신경망에서 학습된 매개변수(Parameter)를 자손에게 전이(Transfer)할 수 있다. 함수 보존 변환(Function-Preserving Transformation)은 구조적 변경 과정에서 기존 신경망의 동작(Network Behavior)을 유지할 수 있지만, 상속된 학습 이력(Inherited Training History)은 적합도 비교(Fitness Comparison)에 편향(Bias)을 발생시킬 수 있다.

분산 진화적 NAS(Distributed Evolutionary NAS)는 후보 평가(Candidate Evaluation)의 독립성(Independence)을 활용하여 여러 컴퓨팅 장치(Computing Device)에서 구조 발견(Architecture Discovery)을 가속화한다. 서로 다른 구조는 분산 그래픽 처리 장치(Distributed Graphics Processing Unit, Distributed GPU) 또는 컴퓨팅 클러스터(Computing Cluster)를 사용하여 동시에 학습되고 평가될 수 있다. 비동기 진화 프레임워크(Asynchronous Evolutionary Framework)는 전체 세대의 평가가 완료될 때까지 기다리지 않고 완료된 평가 결과를 개체군에 반영할 수 있도록 함으로써 자원 활용률(Resource Utilization)을 더욱 향상시킨다.

대표적인 진화적 NAS 프레임워크(Evolutionary NAS Framework)에는 대규모 이미지 분류기 진화(Large-Scale Evolution of Image Classifiers), 아메바넷(AmoebaNet), NSGA-Net이 포함된다. 아메바넷은 경쟁력 있는 이미지 분류 구조(Image Classification Architecture)를 발견하기 위한 정규화 진화(Regularized Evolution)의 효과성을 입증했으며, NSGA-Net은 구조 발견에 다목적 진화 최적화(Multi-Objective Evolutionary Optimization)를 적용하였다. 이러한 접근 방식은 개체군 기반 탐색(Population-Based Search)이 다양한 구조적 구성(Architectural Structure)과 최적화 요구사항(Optimization Requirement)을 수용할 수 있는 방법을 보여준다.

하드웨어 인식 진화적 NAS(Hardware-Aware Evolutionary NAS)는 대상 컴퓨팅 플랫폼(Target Computing Platform)의 실제 실행 특성(Actual Execution Characteristic)을 반영하도록 적합도 평가를 확장한다. 후보 구조는 임베디드 프로세서(Embedded Processor), 모바일 가속기(Mobile Accelerator), 엣지 컴퓨팅 장치(Edge Computing Device), 로봇 시스템(Robotic System)에 최적화될 수 있다. 대표적인 하드웨어에서 추론 지연시간(Inference Latency)과 자원 소비량(Resource Consumption)을 측정하면 이론적 연산 횟수(Theoretical Operation Count)만으로는 정확하게 반영되지 않을 수 있는 실행 효율성(Execution Efficiency)을 갖춘 실용적인 구조(Practical Architecture)를 식별하는 데 도움이 된다.

진화적 NAS의 효과성은 궁극적으로 재현 가능한 실험(Reproducible Experiment), 동등한 계산 자원 예산(Equivalent Computational Budget), 선택된 구조의 독립적인 재학습(Independent Retraining)을 통해 입증되어야 한다. 개체군 기반 최적화(Population-Based Optimization)는 전역 최적해(Globally Optimal Solution)를 보장하지 않으며, 그 성능은 구조적 부호화(Architectural Encoding), 진화 연산자(Evolutionary Operator), 적합도 추정(Fitness Estimation)에 따라 달라진다. 그럼에도 불구하고 진화적 NAS는 복잡하고 제약이 존재하는 설계 환경(Constrained Design Environment)에서 자동화된 구조 발견(Automated Architecture Discovery)을 구현하기 위한 유연한 기반(Flexible Foundation)을 제공한다.

## 21.04 Differentiable NAS

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

미분 가능한 신경망 구조 탐색(Differentiable Neural Architecture Search, Differentiable NAS)은 이산적인 신경망 설계 결정(Discrete Neural Network Design Decision)을 연속적이고 미분 가능한 변수(Continuous and Differentiable Variable)로 변환하는 자동화된 구조 최적화 접근 방식(Automated Architecture Optimization Approach)이다. 독립적으로 생성된 구조를 평가하는 기존 탐색 방법(Conventional Search Method)과 달리, 미분 가능한 NAS는 구조적 구성(Architectural Configuration)에 대한 기울기 기반 최적화(Gradient-Based Optimization)를 가능하게 하여 구조 발견(Architecture Discovery)에 필요한 계산 비용(Computational Cost)을 상당히 감소시킨다.

미분 가능한 NAS의 기본 원리(Fundamental Principle)는 연속 완화(Continuous Relaxation)이다. 합성곱 연산(Convolution Operation)의 선택, 연결 패턴(Connectivity Pattern)의 결정, 계산 블록(Computational Block)의 선택과 같은 전통적인 구조적 의사결정(Architectural Decision)은 본질적으로 이산적(Discrete)이다. 연속 완화는 이러한 의사결정을 학습 가능한 수치 매개변수(Learnable Numerical Parameter)로 표현함으로써 기울기 하강법(Gradient Descent)과 자동 미분(Automatic Differentiation)을 사용하여 구조 최적화(Architectural Optimization)를 수행할 수 있도록 한다.

미분 가능한 구조 탐색(Differentiable Architecture Search, DARTS)은 미분 가능한 NAS의 실용적인 기반(Practical Foundation)을 확립한 대표적인 프레임워크(Framework)이다. DARTS는 후보 구조(Candidate Architecture)를 간선(Edge)을 따라 여러 계산 연산(Computational Operation)을 포함하는 방향성 비순환 그래프(Directed Acyclic Graph, DAG)로 표현한다. 각 연결(Connection)에 대해 단일 연산을 즉시 선택하는 대신, 프레임워크는 학습 과정(Training Process)에서 최적화할 수 있는 후보 연산(Candidate Operation)의 가중 조합(Weighted Combination)을 구성한다.

구조 매개변수(Architectural Parameter)는 연속적으로 완화된 신경망(Continuously Relaxed Network) 내에서 후보 연산의 상대적 기여도(Relative Contribution)를 결정한다. 소프트맥스 함수(Softmax Function)는 일반적으로 이러한 매개변수를 정규화된 연산 가중치(Normalized Operation Weight)로 변환한다. 더 큰 가중치를 가진 연산은 중간 특징 표현(Intermediate Feature Representation)에 더 강하게 기여한다. 최적화 과정에서 구조 매개변수는 향상된 검증 성능(Validation Performance)과 관련된 계산 연산 및 연결 패턴을 식별하도록 조정된다.

미분 가능한 NAS는 일반적으로 기존 신경망 가중치(Conventional Network Weight)와 구조 매개변수(Architectural Parameter)를 구분한다. 신경망 가중치는 개별 계산 연산이 입력 표현(Input Representation)을 변환하는 방식을 결정하는 반면, 구조 매개변수는 어떤 연산과 연결을 강조해야 하는지를 결정한다. 이러한 두 매개변수 그룹(Parameter Group)을 동시에 최적화함으로써 시스템은 예측 표현(Predictive Representation)과 구조적 구성(Structural Configuration)을 모두 학습할 수 있다.

이중 수준 최적화(Bilevel Optimization)는 신경망 가중치 최적화(Network Weight Optimization)와 구조 최적화(Architecture Optimization)를 조율하기 위한 수학적 기반(Mathematical Foundation)을 제공한다. 내부 최적화 문제(Inner Optimization Problem)는 신경망 가중치에 대한 학습 손실(Training Loss)을 최소화하는 반면, 외부 최적화 문제(Outer Optimization Problem)는 구조 매개변수에 대한 검증 손실(Validation Loss)을 최소화한다. 이러한 분리(Separation)는 단순히 학습 오차(Training Error)를 감소시키는 것이 아니라 일반화(Generalization)를 개선하는 구조적 의사결정을 촉진한다.

구조적 기울기(Architectural Gradient)는 최적화된 신경망 가중치에 의존하기 때문에 이중 수준 최적화 문제(Bilevel Optimization Problem)를 정확하게 해결하는 것은 계산적으로 높은 비용을 요구한다. 실제 미분 가능한 NAS 프레임워크는 이러한 계산 부담(Computational Burden)을 감소시키기 위해 근사 기울기 계산(Approximate Gradient Calculation)을 활용한다. 1차 근사(First-Order Approximation)는 신경망 가중치와 구조 매개변수 사이의 특정 의존 관계(Dependency)를 무시하는 반면, 2차 근사(Second-Order Approximation)는 이들 사이의 상호작용(Interaction)에 관한 추가적인 정보를 반영한다.

연속 최적화(Continuous Optimization)가 완료된 이후에는 일반적으로 완화된 구조(Relaxed Architecture)를 이산적이고 실행 가능한 신경망(Discrete and Executable Neural Network)으로 변환해야 한다. 이러한 이산화 과정(Discretization Process)은 학습된 구조 가중치(Learned Architectural Weight)에 따라 연산과 연결을 선택한다. 이후 선택된 구조는 목표 학습 조건(Training Condition)과 배포 조건(Deployment Condition)에서 실제 예측 성능(Predictive Performance), 계산 효율성(Computational Efficiency), 일반화 능력(Generalization Capability)을 평가하기 위해 독립적으로 학습된다.

미분 가능한 NAS의 중요한 한계(Limitation) 중 하나는 연속적으로 완화된 구조(Continuously Relaxed Architecture)와 이에 대응하는 이산 구조(Discrete Architecture) 사이의 불일치(Discrepancy)이다. 탐색 과정에서는 여러 연산이 특징 표현(Feature Representation)에 동시에 기여할 수 있지만, 최종 구조(Final Architecture)는 선택된 연산만을 유지한다. 결과적으로 연속 최적화 과정에서의 우수한 성능(Superior Performance)이 구조 이산화(Architectural Discretization) 이후에도 반드시 우수한 성능을 보장하는 것은 아니다.

미분 가능한 NAS는 구조 붕괴(Architectural Collapse) 현상을 경험할 수도 있으며, 이는 최적화 과정에서 항등 연결(Identity Connection)과 같이 계산적으로 단순한 연산(Computationally Simple Operation)이 불균형적으로 선호되는 현상이다. 이러한 연산은 기울기 전파(Gradient Propagation)를 개선하거나 학습 난이도(Training Difficulty)를 감소시킴으로써 즉각적인 최적화 이점(Optimization Advantage)을 제공할 수 있다. 그러나 단순한 연산에 대한 과도한 의존(Excessive Reliance)은 표현 용량(Representational Capacity)을 감소시키고 최종 예측 성능이 낮은 구조를 생성할 수 있다.

연속적으로 완화된 신경망은 수많은 후보 연산을 동시에 실행할 수 있으므로 메모리 사용량(Memory Consumption) 또한 중요한 과제를 나타낸다. 이는 구조 탐색 과정에서 활성화 저장 요구사항(Activation Storage Requirement)과 계산 오버헤드(Computational Overhead)를 증가시킨다. 메모리 효율적인 미분 가능한 NAS(Memory-Efficient Differentiable NAS) 방법은 경로 표본 추출(Path Sampling), 연산 가지치기(Operation Pruning), 부분 채널 연결(Partial Channel Connection), 후보 계산 경로(Candidate Computational Pathway)의 선택적 활성화(Selective Activation)를 통해 이러한 문제를 해결한다.

미분 가능한 구조 최적화(Differentiable Architecture Optimization)의 안정성(Stability)과 효율성(Efficiency)을 개선하기 위해 여러 확장 기법(Extension)이 개발되었다. ProxylessNAS는 메모리 요구사항(Memory Requirement)을 감소시키기 위해 경로 수준 이진화(Path-Level Binarization)를 통합하고 대상 작업(Target Task)에서 직접적인 구조 탐색(Direct Architecture Search)을 가능하게 한다. PC-DARTS는 중복 계산(Redundant Computation)을 감소시키기 위해 부분 채널 연결(Partial Channel Connection)을 사용하며, RobustDARTS는 최적화 불안정성(Optimization Instability)을 조사하고 일반화 성능이 낮은 구조(Poorly Generalizing Architecture)를 식별하기 위한 메커니즘을 도입한다.

하드웨어 인식 미분 가능한 NAS(Hardware-Aware Differentiable NAS)는 배포 관련 목표(Deployment-Related Objective)를 구조 최적화에 직접 통합한다. 추론 지연시간(Inference Latency), 계산 복잡도(Computational Complexity), 메모리 사용량(Memory Consumption), 에너지 요구사항(Energy Requirement)에 대한 미분 가능한 근사(Differentiable Approximation)를 최적화 목적 함수(Optimization Objective Function)에 통합할 수 있다. 이러한 메커니즘은 모바일 프로세서(Mobile Processor), 임베디드 가속기(Embedded Accelerator), 엣지 컴퓨팅 플랫폼(Edge Computing Platform)에서 예측 정확도(Predictive Accuracy)와 실질적인 실행 효율성(Practical Execution Efficiency) 사이의 균형을 이루는 구조 발견을 가능하게 한다.

미분 가능한 탐색 원리(Differentiable Search Principle)는 합성곱 신경망(Convolutional Neural Network, CNN)을 넘어 트랜스포머 구조(Transformer Architecture), 그래프 신경망(Graph Neural Network, GNN), 멀티모달 모델(Multimodal Model), 로봇 인식 시스템(Robotic Perception System)으로 확장될 수 있다. 구조 변수(Architectural Variable)는 어텐션 헤드 구성(Attention Head Configuration), 은닉 차원(Hidden Dimension), 순방향 신경망 확장 비율(Feedforward Expansion Ratio), 계산 블록 선택(Computational Block Selection)을 제어할 수 있다. 이러한 유연성(Flexibility)은 다양한 딥러닝 응용 분야(Deep Learning Application)와 배포 환경(Deployment Environment)에서 자동화된 구조 최적화(Automated Structural Optimization)를 지원한다.

미분 가능한 NAS의 신뢰성 높은 평가(Reliable Evaluation)를 위해서는 통제된 실험 조건(Controlled Experimental Condition), 독립적인 구조 재학습(Independent Architecture Retraining), 대안적인 탐색 전략(Alternative Search Strategy)과의 비교가 필요하다. 탐색 효율성(Search Efficiency)은 구조 최적화 시간(Architecture Optimization Time)뿐만 아니라 전체 계산 자원 소비량(Total Computational Expenditure)을 고려해야 한다. 여러 무작위 시드(Random Seed)와 독립적인 테스트 데이터셋(Independent Test Dataset)은 발견된 구조가 유리한 초기화(Favorable Initialization)나 평가 편향(Evaluation Bias)에 의존하는 것이 아니라 일관된 성능 향상(Consistent Performance Improvement)을 제공하는지 판단하는 데 도움이 된다.

미분 가능한 NAS의 장기적인 중요성(Long-Term Significance)은 구조 발견(Architecture Discovery)과 기울기 기반 학습(Gradient-Based Learning)을 통합하는 능력에 있다. 연속 완화(Continuous Relaxation)는 근사 오차(Approximation Error)와 최적화 문제(Optimization Challenge)를 발생시키지만, 계산 비용이 높은 이산 탐색(Discrete Search)에 대한 효율적인 대안(Efficient Alternative)을 제공한다. 향후 기술 발전(Future Development)은 미분 가능한 최적화(Differentiable Optimization), 하드웨어 인식 목표(Hardware-Aware Objective), 적응형 탐색 공간(Adaptive Search Space), 자동화된 모델 개발 파이프라인(Automated Model Development Pipeline)을 점차 결합하는 방향으로 이루어지고 있다.

## 21.05 AutoML and NAS

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

자동화 머신러닝(Automated Machine Learning, AutoML)은 머신러닝 모델(Machine Learning Model)의 개발(Development), 최적화(Optimization), 평가(Evaluation), 배포(Deployment)를 자동화하기 위한 체계적인 접근 방식이다. 신경망 구조 탐색(Neural Architecture Search, NAS)은 효과적인 신경망 구조(Neural Network Architecture)를 발견하는 데 집중하는 AutoML의 전문화된 구성 요소(Specialized Component)이다. 이러한 두 기술은 수동 실험(Manual Experimentation)을 감소시키고 머신러닝 설계 대안(Machine Learning Design Alternative)을 더욱 체계적으로 탐색할 수 있도록 한다.

전통적인 머신러닝 개발(Traditional Machine Learning Development)은 데이터 전처리(Data Preprocessing), 특징 공학(Feature Engineering), 알고리즘 선택(Algorithm Selection), 구조 설계(Architecture Design), 하이퍼파라미터 최적화(Hyperparameter Optimization)에서 광범위한 인간의 개입(Human Involvement)을 요구한다. 이러한 활동은 일반적으로 반복적인 실험(Repeated Experimentation)과 전문화된 도메인 지식(Specialized Domain Knowledge)을 필요로 한다. AutoML은 개발 의사결정(Development Decision)을 사전에 정의된 목표(Objective)와 제약 조건(Constraint)에 의해 제어되는 계산적 최적화 문제(Computational Optimization Problem)로 변환함으로써 이러한 복잡성을 해결한다.

AutoML과 NAS의 관계는 서로 다른 최적화 범위(Optimization Scope)에 의해 특징지어진다. AutoML은 보다 광범위한 머신러닝 개발 파이프라인(Machine Learning Development Pipeline)을 다루는 반면, NAS는 신경망의 구조적 구성(Structural Configuration)에 집중한다. 통합 AutoML 프레임워크(Integrated AutoML Framework) 내에서 NAS는 전체 시스템 성능(Overall System Performance)을 향상시키기 위해 데이터 변환(Data Transformation), 하이퍼파라미터 최적화(Hyperparameter Optimization), 학습 구성(Training Configuration), 모델 평가(Model Evaluation)와 함께 동작한다.

모델 성능(Model Performance)은 학습률(Learning Rate), 배치 크기(Batch Size), 정규화 계수(Regularization Coefficient), 최적화 알고리즘(Optimization Algorithm)에 크게 의존하므로 하이퍼파라미터 최적화(Hyperparameter Optimization)는 AutoML의 핵심 구성 요소(Fundamental Component)를 나타낸다. 구조적 의사결정(Architectural Decision) 역시 구조적 하이퍼파라미터(Structural Hyperparameter)로 취급될 수 있다. 구조 구성과 학습 구성의 공동 최적화(Joint Optimization)는 신경망 구조와 학습 절차(Learning Procedure)가 상호 보완적인 모델을 발견할 수 있도록 한다.

통합 AutoML 및 NAS 프레임워크는 구조적 구성(Architectural Configuration)과 학습 하이퍼파라미터(Training Hyperparameter) 사이의 의존 관계(Dependency)를 고려해야 한다. 특정 학습 구성에서 낮은 성능을 나타내는 구조가 다른 학습 구성에서는 우수한 결과를 달성할 수 있다. 따라서 고정된 학습 설정(Fixed Training Setting)을 사용하여 구조를 평가하면 체계적 편향(Systematic Bias)이 발생할 수 있다. 공동 최적화(Joint Optimization) 또는 교대 최적화(Alternating Optimization)는 신경망 구조와 학습 전략(Training Strategy)의 더욱 신뢰성 높은 조합을 식별하는 데 도움을 준다.

AutoML 시스템은 일반적으로 무작위 탐색(Random Search), 베이지안 최적화(Bayesian Optimization), 진화 알고리즘(Evolutionary Algorithm), 강화학습(Reinforcement Learning), 기울기 기반 최적화(Gradient-Based Optimization)를 활용한다. 이러한 방법은 복잡한 구성 공간(Configuration Space)을 탐색하기 위한 서로 다른 메커니즘(Mechanism)을 제공한다. 적절한 최적화 전략(Optimization Strategy)은 탐색 문제의 차원(Dimensionality of Search Problem), 계산 자원(Computational Resource), 평가 비용(Evaluation Cost), 구조적 변수(Architectural Variable)와 비구조적 변수(Nonarchitectural Variable) 사이의 관계에 따라 결정된다.

NAS를 AutoML에 통합하면 가능한 모델 구성(Model Configuration)의 수가 상당히 증가하므로 계산 효율성(Computational Efficiency)은 핵심적인 고려사항이다. 다중 충실도 최적화(Multi-Fidelity Optimization)는 점진적으로 증가하는 계산 자원 예산(Computational Budget)을 사용하여 후보 모델(Candidate Model)을 평가함으로써 이러한 문제를 해결한다. 조기 종료(Early Stopping), 성능 예측(Performance Prediction), 가중치 공유(Weight Sharing), 학습 곡선 외삽(Learning Curve Extrapolation)은 자동화된 모델 개발(Automated Model Development) 과정에서 불필요한 계산(Unnecessary Computation)을 더욱 감소시킨다.

메타 학습(Meta-Learning)은 이전 최적화 작업(Previous Optimization Task)에서 획득한 지식을 새로운 머신러닝 문제(Machine Learning Problem)로 전이(Transfer)함으로써 AutoML과 NAS의 성능을 향상시킨다. 성공적인 신경망 구조(Successful Architecture), 학습 구성(Training Configuration), 데이터셋 특성(Dataset Characteristic)에 관한 과거 정보(Historical Information)는 이후의 탐색 과정을 안내할 수 있다. 이러한 축적된 경험(Accumulated Experience)은 중복 실험(Redundant Experimentation)을 감소시키고 자동화 시스템(Automated System)이 더 적은 계산 자원으로 유망한 구성(Promising Configuration)을 식별할 수 있도록 한다.

전이 가능한 구조 탐색(Transferable Architecture Search)은 이전 데이터셋(Previous Dataset)이나 관련 작업(Related Task)에서 발견된 구조적 구성 요소(Architectural Component)를 재사용함으로써 이러한 원리를 확장한다. 모든 탐색을 비구조화된 구성 공간(Unstructured Configuration Space)에서 시작하는 대신, AutoML 시스템은 기존 신경망 구조(Existing Architecture)를 새로운 요구사항(New Requirement)에 맞추어 적응(Adaptation)시킬 수 있다. 그러나 비효율적인 구조 전이(Ineffective Architectural Transfer)를 방지하기 위해 데이터 분포(Data Distribution), 작업 복잡도(Task Complexity), 하드웨어 제약 조건(Hardware Constraint)의 차이를 고려해야 한다.

대표적인 AutoML 프레임워크(AutoML Framework)에는 Auto-sklearn, AutoGluon, AutoKeras, NNI가 포함된다. Auto-sklearn은 주로 전통적인 머신러닝 파이프라인(Conventional Machine Learning Pipeline)을 자동화하는 반면, AutoKeras는 신경망 구조 최적화(Neural Architecture Optimization)를 딥러닝 개발(Deep Learning Development)에 통합한다. NNI는 하이퍼파라미터 최적화(Hyperparameter Optimization)와 구조 탐색(Architecture Search)을 위한 도구를 제공하며, 이는 머신러닝 작업 흐름(Machine Learning Workflow)의 서로 다른 수준에서 자동화(Automation)가 통합될 수 있음을 보여준다.

하드웨어 인식 AutoML 및 NAS(Hardware-Aware AutoML and NAS)는 실질적인 배포 요구사항(Practical Deployment Requirement)을 통합함으로써 자동화된 최적화(Automated Optimization)의 범위를 예측 정확도(Predictive Accuracy) 이상으로 확장한다. 후보 모델은 추론 지연시간(Inference Latency), 메모리 활용률(Memory Utilization), 에너지 소비량(Energy Consumption), 하드웨어 호환성(Hardware Compatibility)에 따라 평가될 수 있다. 이러한 접근 방식은 클라우드 인프라(Cloud Infrastructure), 모바일 장치(Mobile Device), 임베디드 프로세서(Embedded Processor), 엣지 인공지능 시스템(Edge AI System)에 적합한 신경망 구조와 학습 구성을 발견할 수 있도록 한다.

산업용 AutoML 응용 분야(Industrial AutoML Application)는 운영 신뢰성(Operational Reliability), 유지보수성(Maintainability), 재현성(Reproducibility), 수명주기 비용(Lifecycle Cost)에 대한 추가적인 고려를 요구한다. 제조업(Manufacturing), 자율 로보틱스(Autonomous Robotics), 지능형 검사 시스템(Intelligent Inspection System)에서 가장 높은 정확도를 가진 모델이 반드시 가장 적합한 운영 솔루션(Operational Solution)은 아니다. 따라서 자동화된 최적화는 응용 분야별 제약 조건(Application-Specific Constraint), 실시간 처리 요구사항(Real-Time Processing Requirement), 측정 가능한 수용 기준(Measurable Acceptance Criterion)을 통합해야 한다.

AutoML 및 NAS와 머신러닝 운영(Machine Learning Operations, MLOps)의 통합은 체계적인 모델 개발(Systematic Model Development)과 수명주기 관리(Lifecycle Management)를 지원한다. 자동화된 파이프라인(Automated Pipeline)은 데이터 준비(Data Preparation), 구조 탐색(Architecture Search), 모델 학습(Model Training), 검증(Validation), 배포(Deployment), 성능 모니터링(Performance Monitoring)을 조율할 수 있다. 운영 요구사항(Operational Requirement)이나 데이터 분포(Data Distribution)가 변화하면 통제된 최적화 과정(Controlled Optimization Process)을 통해 이후의 검증과 배포를 위한 대안적인 구성(Alternative Configuration)을 식별할 수 있다.

기반 모델(Foundation Model)은 최적화의 중심을 완전한 구조 발견(Complete Architecture Discovery)에서 효율적인 모델 적응(Efficient Model Adaptation)으로 전환함으로써 AutoML과 NAS에 새로운 기회(New Opportunity)를 제공한다. 자동화 시스템은 사전 학습 모델 선택(Pretrained Model Selection), 어댑터 배치(Adapter Placement), 미세 조정 구성(Fine-Tuning Configuration), 어텐션 구조(Attention Structure), 계산 자원 할당(Computational Resource Allocation)을 최적화할 수 있다. 이러한 접근 방식은 대규모 사전 학습 모델(Large Pretrained Model)을 특화된 작업(Specialized Task)과 배포 환경(Deployment Environment)에 적응시키면서 개발 비용(Development Cost)을 감소시킨다.

이러한 장점에도 불구하고 AutoML과 NAS는 인간의 전문 지식(Human Expertise)에 대한 필요성을 제거할 수 없다. 탐색 공간(Search Space), 목적 함수(Objective Function), 데이터 품질 요구사항(Data Quality Requirement), 안전 제약 조건(Safety Constraint), 평가 프로토콜(Evaluation Protocol)은 여전히 신중하게 정의되어야 한다. 자동화 시스템은 평가 기준(Evaluation Criterion)의 취약점을 이용하거나 실험 환경(Experimental Environment)에서는 높은 성능을 나타내지만 실제 운영 조건(Operational Condition)에서는 낮은 성능을 나타내는 구성을 발견할 수 있다. 따라서 독립적인 검증(Independent Validation)은 여전히 필수적이다.

AutoML과 NAS의 미래 발전(Future Development)은 자원 효율적 최적화(Resource-Efficient Optimization), 전이 가능한 구조적 지식(Transferable Architectural Knowledge), 하드웨어-소프트웨어 공동 설계(Hardware-Software Co-Design), 점차 자율화되는 모델 개발 파이프라인(Autonomous Model Development Pipeline)을 강조하는 방향으로 이루어질 것으로 예상된다. 이러한 기술의 통합은 모델 구조(Model Structure), 학습 전략(Learning Strategy), 배포 구성(Deployment Configuration)을 측정 가능한 성능 목표(Measurable Performance Objective)와 운영 목표(Operational Objective)에 따라 종합적으로 최적화하는 체계적인 인공지능 공학(Systematic AI Engineering)의 기반을 제공한다.
