**Volume 00.02. Modern Deep Learning**

# 11. Representation Learning

## 11.00 Feature Learning

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

특징 학습(Feature Learning)은 현대 심층 학습(Modern Deep Learning)의 핵심 개념으로, 인공지능(Artificial Intelligence) 시스템이 원시 데이터(Raw Data)로부터 의미 있는 패턴(Pattern)과 표현(Representation)을 자동으로 발견할 수 있도록 한다. 신경망(Neural Network)은 수동으로 설계된 특징에만 의존하는 대신 예측(Prediction), 분류(Classification), 추론(Reasoning), 의사결정(Decision-Making)에 필요한 정보를 포착하는 내부 변환(Internal Transformation)을 학습한다. 이러한 능력은 표현 학습(Representation Learning)의 기반을 형성한다.

전통적인 기계 학습(Traditional Machine Learning) 시스템은 도메인 전문가(Domain Expert)가 입력 데이터(Input Data)로부터 유용한 특성을 수동으로 식별하고 추출하는 특징 공학(Feature Engineering)에 크게 의존한다. 수작업 특징(Handcrafted Feature)은 명확하게 정의된 환경에서 효과적인 성능을 제공할 수 있지만, 이를 개발하기 위해서는 상당한 전문 지식과 공학적 노력이 필요하다. 또한 수동으로 설계된 특징은 고차원 데이터(High-Dimensional Data)와 비정형 데이터(Unstructured Data)에 내재된 복잡한 관계를 충분히 포착하지 못할 수 있다.

심층 학습(Deep Learning)은 특징 추출(Feature Extraction)과 과제 학습(Task Learning)을 통합된 연산 아키텍처(Computational Architecture) 내부에서 결합함으로써 근본적으로 다른 접근 방식을 도입한다. 신경망은 여러 연산 계층(Computational Layer)을 통해 원시 입력(Raw Input)을 점진적으로 중간 표현(Intermediate Representation)으로 변환한다. 학습 과정에서 신경망 매개변수(Network Parameter)는 학습 목표(Learning Objective)를 지원하는 특징을 생성하도록 최적화되며, 이를 통해 사람이 명시적으로 정의한 특징 추출 규칙에 대한 의존성을 감소시킨다.

계층적 특징 학습(Hierarchical Feature Learning)은 심층 신경망(Deep Neural Network)을 정의하는 핵심 특성 중 하나이다. 초기 계층(Early Layer)은 일반적으로 비교적 단순한 패턴을 포착하며, 중간 계층(Intermediate Layer)은 이러한 패턴을 결합하여 점차 복잡한 구조를 형성한다. 심층 계층(Deeper Layer)은 추상적 개념(Abstract Concept)과 의미적 관계(Semantic Relationship)를 표현할 수 있다. 이러한 계층적 구성(Hierarchical Organization)은 신경망이 입력 정보의 연속적인 변환을 통해 정교한 표현을 구축할 수 있도록 한다.

컴퓨터 비전(Computer Vision)에서 합성곱 신경망(Convolutional Neural Network, CNN)은 계층적 특징 학습의 효과를 보여준다. 초기 합성곱 계층(Convolutional Layer)은 일반적으로 경계(Edge), 기울기(Gradient), 색상(Color), 질감(Texture)을 검출한다. 중간 계층은 기하학적 구조(Geometric Structure)와 객체 구성 요소(Object Component)를 인식하며, 심층 계층은 객체 수준(Object-Level)과 장면 수준(Scene-Level)의 정보를 포착한다. 이러한 학습된 시각적 특징(Visual Feature)은 이미지 분류(Image Classification), 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 자율 인지(Autonomous Perception)를 지원한다.

자연어 처리(Natural Language Processing, NLP)에서 특징 학습은 이산적인 언어 요소(Discrete Linguistic Element)를 연속적인 수치 표현(Continuous Numerical Representation)으로 변환한다. 신경망 언어 모델(Neural Language Model)은 단어와 문장 사이의 구문 구조(Syntactic Structure), 의미적 관계(Semantic Relationship), 문맥적 의존성(Contextual Dependency), 통계적 연관성(Statistical Association)을 포착하는 특징을 학습한다. 트랜스포머 아키텍처(Transformer Architecture)는 어텐션 메커니즘(Attention Mechanism)을 통해 문맥적 표현(Contextual Representation)을 동적으로 구성함으로써 이러한 능력을 더욱 향상시킨다.

특징 학습의 수학적 기반(Mathematical Foundation)은 매개변수화된 함수(Parameterized Function)를 통해 입력 변수(Input Variable)를 표현으로 변환하는 과정에 있다. 이러한 함수는 선형 변환(Linear Transformation), 비선형 활성화 함수(Nonlinear Activation Function), 정규화 연산(Normalization Operation), 어텐션 메커니즘으로 구성될 수 있다. 결과적으로 생성된 특징 표현(Feature Representation)은 정보를 연산에 유용한 형태로 인코딩(Encoding)하며, 이후의 신경망 구성 요소가 특정 학습 과제(Learning Task)를 더욱 효과적으로 수행할 수 있도록 한다.

지도 특징 학습(Supervised Feature Learning)은 레이블이 지정된 학습 데이터(Labeled Training Data)를 사용하여 내부 표현(Internal Representation)의 형성을 유도한다. 역전파(Backpropagation) 과정에서 예측 오차(Prediction Error)는 특징 추출을 담당하는 매개변수를 수정하기 위한 기울기(Gradient)를 생성한다. 결과적으로 신경망은 정확한 예측에 기여하는 특성을 강조하도록 학습한다. 그러나 이렇게 생성된 표현은 최초의 학습 목표에 지나치게 특화될 수 있다.

비지도 특징 학습(Unsupervised Feature Learning)은 사람이 명시적으로 생성한 레이블(Label) 없이 데이터 내부에 존재하는 근본적인 구조(Underlying Structure)를 발견한다. 오토인코더(Autoencoder), 군집화 기반 신경망 기법(Clustering-Based Neural Method), 생성 모델(Generative Model)은 통계적 의존성(Statistical Dependency)을 식별하거나 관측값(Observation)을 재구성하고 데이터 분포(Data Distribution)를 모델링함으로써 표현을 학습할 수 있다. 이러한 접근 방식은 레이블이 지정된 데이터셋(Labeled Dataset)의 확보 비용이 높거나 수량이 제한적이며 수집이 어려운 경우에 특히 유용하다.

자기지도 특징 학습(Self-Supervised Feature Learning)은 사용 가능한 데이터 자체로부터 지도 신호(Supervisory Signal)를 생성함으로써 이러한 원리를 확장한다. 모델은 마스킹 예측(Masked Prediction), 대조 학습(Contrastive Learning), 변환된 관측값 사이의 일관성(Consistency)과 같은 학습 목표를 통해 표현을 학습한다. 대규모 비레이블 정보(Unlabeled Information)를 활용함으로써 자기지도 학습(Self-Supervised Learning) 기법은 광범위한 하위 응용 과제(Downstream Application)를 지원하는 전이 가능한 특징(Transferable Feature)을 개발할 수 있다.

특징 학습의 중요한 목표 중 하나는 불변성(Invariance)과 민감도(Sensitivity) 사이에서 적절한 균형을 달성하는 것이다. 효과적인 표현은 관련성이 없는 변환(Irrelevant Transformation)에 대해서는 안정성을 유지하면서 의미 있는 차이와 관련된 정보는 보존해야 한다. 예를 들어 객체 인식 시스템(Object Recognition System)은 합리적인 범위의 조명 변화(Illumination Change)를 허용하면서도 서로 다른 객체 범주(Object Category)를 구별하는 데 필요한 시각적 특성(Visual Characteristic)을 유지해야 한다.

분산 특징 표현(Distributed Feature Representation)은 각각의 개념을 개별 뉴런(Individual Neuron)에 할당하는 대신 여러 연산 단위(Computational Unit)에 걸쳐 정보를 인코딩한다. 이러한 분산 구성(Distributed Organization)은 신경망이 서로 협조하는 활성화 패턴(Activation Pattern)을 통해 복잡한 특성의 조합을 표현할 수 있도록 한다. 또한 조합적 일반화(Compositional Generalization)를 지원하지만, 분산 표현(Distributed Representation)이 이전에 경험하지 못한 조합을 항상 올바르게 해석할 수 있도록 보장하는 것은 아니다.

특징 학습은 차원 축소(Dimensionality Reduction) 및 잠재 공간 모델링(Latent Space Modeling)과 밀접하게 관련되어 있다. 신경망은 고차원 관측값(High-Dimensional Observation)을 중요한 정보를 보존하면서 불필요한 중복성(Redundancy)을 억제하는 압축된 표현(Compact Representation)으로 변환할 수 있다. 그러나 효과적인 표현이 반드시 저차원(Low-Dimensional)이어야 하는 것은 아니다. 복잡한 과제에서는 관련 패턴의 분리 능력(Separability)을 향상시키는 확장된 특징 공간(Expanded Feature Space)이 더욱 유용할 수 있기 때문이다.

학습된 특징(Learned Feature)의 품질은 신경망 아키텍처(Network Architecture), 학습 목표(Learning Objective), 데이터 다양성(Data Diversity), 최적화 전략(Optimization Strategy), 규제 기법(Regularization Technique)에 따라 달라진다. 부적절하게 설계된 학습 목표는 신경망이 의미 있는 구조 대신 피상적인 상관관계(Superficial Correlation)를 활용하도록 유도할 수 있다. 따라서 학습된 특징을 평가하기 위해서는 판별 능력(Discriminative Capability), 강건성(Robustness), 전이 가능성(Transferability), 변화하는 데이터 분포(Data Distribution)에서의 성능을 검토해야 한다.

전이 학습(Transfer Learning)은 재사용 가능한 특징 표현(Reusable Feature Representation)의 실질적인 가치를 보여준다. 대규모 데이터셋(Large-Scale Dataset)을 통해 사전 학습(Pretraining)된 신경망은 제한된 학습 자원을 가진 특화 응용 분야(Specialized Application)를 위한 특징 추출기(Feature Extractor)를 제공할 수 있다. 대상 도메인(Target Domain)에 따라 사전 학습된 특징(Pretrained Feature)은 신경망 계층을 동결(Frozen Layer)하여 유지하거나 미세 조정(Fine-Tuning)을 통해 적응시킬 수 있다. 이러한 접근 방식은 학습 비용(Training Cost)을 절감하고 학습 효율성(Learning Efficiency)을 향상시킬 수 있다.

현대 기반 모델(Modern Foundation Model)은 특징 학습을 대규모 범용 표현 구축(General-Purpose Representation Construction)의 영역으로 확장한다. 광범위한 사전 학습을 통해 이러한 모델은 언어(Language), 비전(Vision), 오디오(Audio), 로봇 인지(Robotic Perception)를 포함한 다양한 과제(Task)와 양식(Modality)을 지원할 수 있는 특징을 획득한다. 따라서 특징 학습은 잠재 공간 모델링(Latent Space Modeling), 임베딩 기법(Embedding Method), 분리된 표현(Disentangled Representation), 표현 평가(Representation Evaluation), 기반 표현(Foundation Representation)을 이해하기 위한 개념적 토대(Conceptual Foundation)를 제공한다.

## 11.01 Latent Space Modeling

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

잠재 공간 모델링(Latent Space Modeling)은 복잡한 관측값(Observation)을 내재 변수(Underlying Variable)를 통해 표현할 수 있는 내부 공간(Internal Space)을 구축하는 데 중점을 두는 표현 학습(Representation Learning)의 핵심 영역이다. 잠재 변수(Latent Variable)라고 불리는 이러한 변수는 원본 데이터(Original Data)에서 직접 관측되지 않으며 학습을 통해 추론된다. 잠재 표현(Latent Representation)은 인공지능(Artificial Intelligence) 시스템이 복잡한 데이터셋(Dataset)에 내재된 숨겨진 구조(Hidden Structure), 통계적 관계(Statistical Relationship), 의미 있는 추상화(Meaningful Abstraction)를 포착할 수 있도록 한다.

잠재 공간 모델링의 주요 동기는 실제 세계 정보(Real-World Information)의 복잡성(Complexity)과 고차원성(High Dimensionality)에서 비롯된다. 이미지(Image), 오디오 신호(Audio Signal), 자연어(Natural Language), 로봇 센서 측정값(Robotic Sensor Measurement)은 흔히 중복 정보(Redundant Information)와 복잡한 의존성(Intricate Dependency)을 포함한다. 이러한 관측값을 구조화된 잠재 표현(Structured Latent Representation)으로 변환함으로써 신경망(Neural Network)은 학습(Learning), 예측(Prediction), 생성(Generation), 의사결정(Decision-Making)을 용이하게 하는 형태로 핵심 정보를 구성할 수 있다.

잠재 공간(Latent Space)은 개별 데이터 샘플(Data Sample)이 점(Point) 또는 분포(Distribution)에 대응하는 수학적 표현 공간(Mathematical Representation Space)으로 이해할 수 있다. 각 표현의 위치는 학습 데이터(Training Data)로부터 학습된 특성을 반영한다. 학습 목표(Learning Objective)에 따라 유사한 속성을 공유하는 관측값은 인접 영역(Neighboring Region)에 위치할 수 있으며, 상당히 다른 관측값은 서로 분리될 수 있다. 이러한 공간적 구성은 정보를 표현하기 위한 연산적 기하 구조(Computational Geometry)를 형성한다.

잠재 공간 모델링의 수학적 정식화(Mathematical Formulation)는 일반적으로 관측된 입력(Observed Input)을 잠재 표현으로 변환하는 인코더 함수(Encoder Function)를 포함한다. 결정론적 모델(Deterministic Model)에서 인코더(Encoder)는 특정 잠재 벡터(Latent Vector)를 생성하는 반면, 확률적 모델(Probabilistic Model)은 가능한 잠재 변수에 대한 확률 분포(Probability Distribution)를 추정한다. 이후 디코더(Decoder) 또는 예측 신경망(Prediction Network)은 이러한 표현을 활용하여 관측값을 재구성하거나 새로운 샘플을 생성하고 하위 연산 과제(Downstream Computational Task)를 수행한다.

오토인코더(Autoencoder)는 재구성(Reconstruction)을 통해 잠재 표현을 학습하는 대표적인 프레임워크(Framework)를 제공한다. 인코더는 원본 입력(Original Input)을 잠재 표현으로 압축하거나 변환하며, 디코더는 원본 관측값(Original Observation)을 재구성하려고 시도한다. 적절한 아키텍처 제약(Architectural Constraint) 또는 규제 제약(Regularization Constraint) 아래에서 재구성 오차(Reconstruction Error)를 최소화함으로써 신경망은 중요한 정보를 보존하면서 불필요한 중복성(Redundancy)을 억제할 수 있는 표현을 학습한다.

변분 오토인코더(Variational Autoencoder, VAE)는 확률적 잠재 변수(Probabilistic Latent Variable)를 도입함으로써 기존 오토인코더(Conventional Autoencoder)를 확장한다. 인코더는 각각의 관측값을 하나의 결정론적 표현(Deterministic Representation)에 매핑하는 대신 확률 분포의 매개변수(Parameter)를 추정한다. 학습 과정에서는 재구성 정확도(Reconstruction Accuracy)와 사전에 정의된 잠재 사전 분포(Latent Prior Distribution)를 향한 규제(Regularization) 사이의 균형을 유지한다. 이러한 확률적 정식화(Probabilistic Formulation)는 구조화된 잠재 공간, 제어된 샘플링(Controlled Sampling), 이전에 관측되지 않은 데이터의 생성을 지원한다.

잠재 공간의 차원성(Dimensionality)은 표현 능력(Representational Capability)에 상당한 영향을 미친다. 압축된 잠재 공간(Compact Latent Space)은 핵심 특성(Essential Characteristic)의 추출을 촉진하고 연산 복잡도(Computational Complexity)를 감소시킬 수 있지만, 과도한 압축(Excessive Compression)은 중요한 정보를 제거할 수 있다. 반대로 고차원 잠재 공간(High-Dimensional Latent Space)은 더욱 풍부한 관계를 보존할 수 있지만 중복성을 증가시킬 가능성이 있다. 따라서 적절한 차원성은 데이터 복잡성(Data Complexity)과 목표 응용 분야(Intended Application)에 따라 결정된다.

잠재 공간 기하학(Latent Space Geometry)은 관측값 사이의 관계가 연산적으로 표현되는 방식을 결정한다. 잠재 공간 내부의 거리(Distance), 방향(Direction), 이웃 영역(Neighborhood), 궤적(Trajectory)은 원본 데이터에서 발생하는 의미 있는 변화(Meaningful Variation)에 대응할 수 있다. 그러나 적절한 학습 목표가 없다면 이러한 관계가 의미론적으로 유의미하다고 보장할 수 없다. 거리 척도(Distance Metric), 정규화 기법(Normalization Method), 아키텍처 제약은 결과적으로 형성되는 기하학적 구성(Geometric Organization)에 영향을 미친다.

잠재 공간 보간(Latent Space Interpolation)은 학습된 표현이 관측값 사이의 연속적인 전이(Continuous Transition)를 어떻게 지원할 수 있는지를 보여준다. 두 잠재 벡터 사이의 중간 지점(Intermediate Point)을 선택함으로써 생성 디코더(Generative Decoder)는 각각의 특성을 점진적으로 결합하는 샘플을 생성할 수 있다. 성공적인 보간(Interpolation)은 모델이 데이터 분포(Data Distribution) 내부의 유용한 관계를 포착했음을 시사하지만, 중간 표현(Intermediate Representation)이 때로는 비현실적이거나 유효하지 않은 관측값에 대응할 수도 있다.

잠재 공간 모델링의 중요한 목표 중 하나는 복잡한 데이터셋에 내재된 다양체 구조(Manifold Structure)를 포착하는 것이다. 다양체 가설(Manifold Hypothesis)은 많은 고차원 관측값(High-Dimensional Observation)이 내재된 변동 요인(Factor of Variation)에 의해 결정되는 저차원 구조(Lower-Dimensional Structure) 주변에 집중되어 있다고 설명한다. 신경망은 비선형 변환(Nonlinear Transformation)을 통해 이러한 구조를 근사(Approximation)할 수 있으며, 이를 통해 일반화(Generalization) 성능을 향상시키고 복잡한 정보를 더욱 효율적으로 표현할 수 있다.

잠재 변수는 객체 정체성(Object Identity), 방향 및 자세(Orientation), 조명(Illumination), 언어적 의미(Linguistic Meaning), 환경 조건(Environmental Condition), 물리적 상태(Physical State)와 같은 특성을 인코딩(Encoding)할 수 있다. 이상적으로는 독립적인 변동 요인(Independent Factor of Variation)이 서로 구별되는 구성 요소(Component) 또는 부분 공간(Subspace)에 표현될 수 있다. 그러나 일반적인 학습 목표가 반드시 이러한 분리를 생성하는 것은 아니다. 해석 가능하고 분리된 표현(Interpretable and Disentangled Representation)을 개발하기 위해서는 추가적인 지도 신호(Supervision), 귀납적 편향(Inductive Bias), 규제가 필요할 수 있다.

현대 생성형 인공지능(Modern Generative Artificial Intelligence) 시스템은 잠재 공간 모델링을 광범위하게 활용한다. 잠재 확산 모델(Latent Diffusion Model)은 고차원 관측값을 직접 처리하는 대신 학습된 표현 공간(Learned Representation Space) 내부에서 반복적 잡음 제거(Iterative Denoising)를 수행한다. 이러한 접근 방식은 생성 능력(Generative Capability)을 유지하면서 연산 요구량(Computational Requirement)을 상당히 감소시킬 수 있다. 다른 생성 아키텍처(Generative Architecture) 역시 잠재 변수를 활용하여 샘플 다양성(Sample Diversity), 의미적 특성(Semantic Characteristic), 조건부 생성 과정(Conditional Generation Process)을 제어한다.

잠재 공간 모델링은 체화 지능(Embodied Intelligence)과 자율 로봇 시스템(Autonomous Robotic System)에서도 중요한 역할을 수행한다. 고차원 감각 관측값(High-Dimensional Sensory Observation)은 관련 환경 조건, 객체 관계(Object Relationship), 로봇 구성 상태(Robot Configuration)를 요약하는 잠재 상태(Latent State)로 변환될 수 있다. 학습된 동역학 모델(Learned Dynamics Model)은 미래 잠재 상태(Future Latent State)를 예측할 수 있으며, 이를 통해 각 연산 단계(Computational Step)에서 물리적 환경(Physical Environment)의 모든 세부 정보를 재구성하지 않고도 계획(Planning)과 의사결정을 수행할 수 있다.

잠재 표현의 효과성(Effectiveness)은 단순한 재구성 정확도를 넘어서는 기준을 통해 평가되어야 한다. 유용한 잠재 공간은 과제 관련 정보(Task-Relevant Information)를 보존하고, 일반화를 지원하며, 관련성이 없는 외란(Irrelevant Disturbance)에 대한 강건성(Robustness)을 유지하고, 효율적인 하위 과제 학습(Downstream Learning)을 가능하게 해야 한다. 잠재적인 한계로는 사후 분포 붕괴(Posterior Collapse), 얽힌 변수(Entangled Variable), 분포 불일치(Distribution Mismatch), 의미 있는 내재 구조 대신 피상적인 상관관계(Superficial Correlation)를 포착하는 표현 등이 있다.

현대 기반 모델(Modern Foundation Model)은 잠재 공간 모델링을 여러 과제(Task)와 양식(Modality)에 걸쳐 정보를 구성할 수 있는 대규모 표현 시스템(Large-Scale Representation System)으로 확장한다. 공유 잠재 공간(Shared Latent Space) 또는 정렬된 잠재 공간(Aligned Latent Space)은 언어(Language), 이미지(Image), 오디오(Audio), 물리적 관측값(Physical Observation) 사이의 관계를 형성할 수 있다. 따라서 잠재 공간 모델링은 임베딩 기법(Embedding Method), 멀티모달 지능(Multimodal Intelligence), 생성 모델링(Generative Modeling), 고급 표현 학습(Advanced Representation Learning)을 위한 필수적인 수학적 및 연산적 기반(Mathematical and Computational Foundation)을 제공한다.

## 11.02 Embedding Methods

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

임베딩 기법(Embedding Method)은 이산적 개체(Discrete Entity), 복잡한 관측값(Complex Observation), 고차원 데이터(High-Dimensional Data)를 연속적인 표현 공간(Continuous Representation Space) 내부의 수치 벡터(Numerical Vector)로 변환하는 표현 학습(Representation Learning)의 핵심 기술이다. 임베딩(Embedding)이라고 불리는 이러한 벡터는 관련 특성과 관계를 연산적으로 접근 가능한 형태로 인코딩(Encoding)한다. 임베딩은 인공지능(Artificial Intelligence) 시스템이 정보를 효율적으로 비교(Comparison), 구성(Organization), 검색(Retrieval), 처리(Processing)할 수 있도록 한다.

임베딩 기법의 주요 목적은 기존 데이터 표현(Conventional Data Representation)의 한계를 극복하는 것이다. 이산 식별자(Discrete Identifier)와 원-핫 인코딩(One-Hot Encoding) 방식은 개체 사이의 관계를 명시적으로 포착하지 않고 각각의 개체를 독립적인 요소로 표현한다. 반면 임베딩 기법은 개체 사이의 유사성(Similarity)과 차이점(Difference)이 학습을 통해 나타날 수 있는 밀집 수치 표현(Dense Numerical Representation)을 구축함으로써 연산 지능(Computational Intelligence)을 위한 더욱 풍부한 기반을 제공한다.

수학적으로 임베딩 함수(Embedding Function)는 입력 개체(Input Entity) 또는 관측값을 사전에 정의되거나 학습된 차원성(Dimensionality)을 가진 벡터 공간(Vector Space)으로 매핑(Mapping)한다. 이러한 함수의 매개변수(Parameter)는 특정 학습 목표(Learning Objective)에 따라 최적화된다. 아키텍처(Architecture)에 따라 임베딩은 학습 가능한 조회 테이블(Trainable Lookup Table), 신경망 인코더(Neural Network Encoder), 행렬 분해(Matrix Factorization), 복잡한 통계적 의존성(Statistical Dependency)을 포착하는 비선형 변환(Nonlinear Transformation)을 통해 생성될 수 있다.

단어 임베딩(Word Embedding)은 현대 임베딩 기법이 초기에 광범위하게 활용된 대표적인 응용 분야 중 하나이다. Word2Vec, GloVe, FastText와 같은 기법은 언어 요소(Linguistic Element)의 분포적 관계(Distributional Relationship)를 분석하여 연속적인 벡터 표현(Continuous Vector Representation)을 학습한다. 유사한 언어적 문맥(Linguistic Context)에서 등장하는 단어는 흔히 서로 관련된 표현을 형성하며, 이를 통해 연산 모델(Computational Model)은 의미적 연관성(Semantic Association), 구문 패턴(Syntactic Pattern), 특정 언어적 규칙성(Linguistic Regularity)을 포착할 수 있다.

전통적인 단어 임베딩 기법은 일반적으로 주변 문맥(Surrounding Context)과 관계없이 각각의 어휘 요소(Vocabulary Element)에 고정된 표현(Fixed Representation)을 할당한다. 문맥적 임베딩 기법(Contextual Embedding Method)은 시퀀스(Sequence) 내부의 토큰(Token) 사이에 존재하는 관계에 따라 표현을 동적으로 생성함으로써 이러한 한계를 극복한다. 트랜스포머 기반 언어 모델(Transformer-Based Language Model)은 문맥 의존적 임베딩(Context-Dependent Embedding)을 구축하여 다양한 언어적 환경에서 동일한 단어가 가지는 서로 다른 의미를 구별할 수 있다.

문장 및 문서 임베딩(Sentence and Document Embedding)은 표현 학습을 개별 언어 요소의 범위를 넘어 확장한다. 신경망 인코더(Neural Encoder)는 완전한 문장(Sentence), 문단(Paragraph), 문서(Document)를 관련 의미 정보(Semantic Information)를 요약하는 벡터로 변환한다. 이러한 표현은 정확한 키워드 일치(Exact Keyword Correspondence)가 아닌 의미를 기반으로 비교할 수 있도록 함으로써 의미 기반 검색(Semantic Search), 문서 분류(Document Classification), 정보 검색(Information Retrieval), 추천 시스템(Recommendation System), 검색 증강 생성(Retrieval-Augmented Generation, RAG)을 지원한다.

시각적 임베딩 기법(Visual Embedding Method)은 이미지(Image)와 시각적 관측값(Visual Observation)을 외형(Appearance), 기하학적 구조(Geometry), 객체 정체성(Object Identity), 의미적 특성(Semantic Characteristic)을 포착하는 수치 표현으로 변환한다. 합성곱 신경망(Convolutional Neural Network, CNN)과 비전 트랜스포머(Vision Transformer, ViT)는 일반적으로 시각적 인코더(Visual Encoder)로 활용된다. 학습된 시각적 임베딩은 이미지 유사도 검색(Image Similarity Search), 객체 인식(Object Recognition), 시각적 위치 추정(Visual Localization), 산업 검사(Industrial Inspection), 다양한 환경 조건에서 작동하는 인지 시스템(Perception System)을 지원한다.

대조 학습(Contrastive Learning)은 의미 있는 임베딩 공간(Embedding Space)을 구축하기 위한 중요한 프레임워크(Framework)를 제공한다. 학습 과정에서 서로 관련된 관측값에 대응하는 표현은 더욱 가까워지도록 유도되며, 관련성이 없는 관측값에 대응하는 표현은 서로 분리될 수 있다. 양성 샘플(Positive Example)과 음성 샘플(Negative Example)의 선택, 유사도 함수(Similarity Function), 최적화 목표(Optimization Objective)는 결과적으로 생성되는 임베딩의 의미적 구성(Semantic Organization)과 판별 능력(Discriminative Capability)에 상당한 영향을 미친다.

거리 척도 학습(Metric Learning)은 관측값 사이의 거리가 과제 관련 관계(Task-Relevant Relationship)를 반영하는 임베딩 공간을 구축하는 데 중점을 둔다. 샴 신경망(Siamese Network), 삼중항 신경망(Triplet Network), 마진 기반 학습 목표(Margin-Based Objective)는 이러한 표현을 학습하기 위해 일반적으로 활용된다. 기존 분류 접근 방식(Conventional Classification Approach)과 달리 거리 척도 학습은 최초의 학습 데이터셋(Training Dataset)에 명시적으로 포함되지 않았던 범주(Category)나 개체에 대해서도 유사도 기반 인식(Similarity-Based Recognition)과 검색을 지원할 수 있다.

임베딩 공간의 기하학적 구조(Embedding Space Geometry)는 수치 표현이 비교되고 해석되는 방식을 결정한다. 유클리드 거리(Euclidean Distance), 코사인 유사도(Cosine Similarity), 내적 유사도(Dot-Product Similarity)는 임베딩 벡터(Embedding Vector) 사이의 관계를 측정하기 위해 빈번하게 사용된다. 방향적 유사성(Directional Similarity)이 중요한 경우 정규화(Normalization)는 벡터 크기(Vector Magnitude)의 영향을 감소시킬 수 있다. 그러나 각각의 유사도 척도(Similarity Measure)의 적합성은 학습 목표와 학습된 표현의 통계적 특성(Statistical Property)에 따라 달라진다.

그래프 임베딩 기법(Graph Embedding Method)은 표현 학습을 노드(Node), 간선(Edge), 상호 연결된 개체(Interconnected Entity)로 구성된 관계형 구조(Relational Structure)로 확장한다. 이러한 기법은 구조적 이웃 관계(Structural Neighborhood), 연결 패턴(Connectivity Pattern), 잠재적인 의미적 관계(Semantic Relationship)를 연속적인 벡터로 인코딩한다. 그래프 신경망(Graph Neural Network, GNN)은 연결된 노드 사이의 정보 교환(Information Exchange)을 통해 임베딩 구축 능력을 더욱 향상시키며, 추천 시스템, 지식 그래프(Knowledge Graph), 분자 분석(Molecular Analysis), 네트워크 지능(Network Intelligence)을 지원한다.

멀티모달 임베딩 기법(Multimodal Embedding Method)은 서로 다른 감각적 및 정보적 양식(Sensory and Informational Modality)에서 발생하는 정보를 위한 공유 표현 공간(Shared Representation Space) 또는 정렬된 표현 공간(Aligned Representation Space)을 구축한다. 예를 들어 비전-언어 모델(Vision-Language Model, VLM)은 교차 모달 학습 목표(Cross-Modal Training Objective)를 통해 이미지와 텍스트 설명(Textual Description) 사이의 관계를 학습할 수 있다. 이러한 표현은 교차 모달 검색(Cross-Modal Retrieval), 의미적 정렬(Semantic Alignment), 제로샷 인식(Zero-Shot Recognition), 시각적·언어적·청각적·물리적 정보의 통합적인 처리를 가능하게 한다.

임베딩 차원성(Embedding Dimensionality)은 정보 수용 능력(Information Capacity), 연산 효율성(Computational Efficiency), 저장 공간 요구량(Storage Requirement), 일반화 성능(Generalization Performance)에 영향을 미친다. 저차원 임베딩(Low-Dimensional Embedding)은 압축된 표현(Compact Representation)을 제공할 수 있지만 관측값 사이의 중요한 차이를 제거할 수 있다. 고차원 임베딩(High-Dimensional Embedding)은 더욱 복잡한 관계를 보존할 수 있지만 연산 비용(Computational Cost)과 메모리 비용(Memory Cost)을 증가시킨다. 따라서 적절한 차원성을 선택하기 위해서는 표현 품질(Representational Quality)과 운영 제약(Operational Constraint) 사이의 균형을 고려해야 한다.

임베딩 기법의 효과성(Effectiveness)은 학습 데이터의 품질(Quality)과 다양성(Diversity), 아키텍처 설계(Architectural Design), 최적화 전략(Optimization Strategy), 학습 목표에 따라 달라진다. 임베딩 공간에서는 바람직하지 않은 편향(Bias), 비등방성(Anisotropy), 표현 붕괴(Representation Collapse), 오해를 유발하는 의미적 관계(Misleading Semantic Relationship)가 나타날 수 있다. 따라서 임베딩 평가(Evaluation)는 기하학적 시각화(Geometric Visualization)나 유사도 측정에만 의존하지 않고 검색 정확도(Retrieval Accuracy), 군집화 품질(Clustering Quality), 하위 과제 성능(Downstream Task Performance), 강건성(Robustness), 전이 가능성(Transferability)을 종합적으로 고려해야 한다.

현대 기반 모델(Modern Foundation Model)은 임베딩 기법을 다양한 연산 과제(Computational Task)를 지원할 수 있는 대규모 재사용 가능 표현(Large-Scale Reusable Representation)으로 확장한다. 임베딩 벡터는 신경망 모델(Neural Model), 벡터 데이터베이스(Vector Database), 검색 시스템(Retrieval System), 자율 에이전트(Autonomous Agent), 멀티모달 지능 아키텍처(Multimodal Intelligence Architecture) 사이를 연결하는 인터페이스(Interface)로서 점차 중요한 역할을 수행한다. 이러한 임베딩 기법의 발전은 분리된 표현(Disentangled Representation), 표현 평가(Representation Evaluation), 의미 기반 정보 처리(Semantic Information Processing), 고급 인공지능 시스템(Advanced Artificial Intelligence System)을 위한 필수적인 기반을 제공한다.

## 11.03 Disentangled Representations

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

분리된 표현(Disentangled Representation)은 복잡한 데이터 내부에 존재하는 내재적 변동 요인(Underlying Factor of Variation)을 서로 구별되는 표현 구성 요소(Representational Component)로 분리하는 데 중점을 두는 표현 학습(Representation Learning)의 중요한 개념이다. 여러 특성을 분리하기 어려운 조합으로 인코딩(Encoding)하는 대신, 분리된 표현은 개별 요인을 다른 요인의 간섭(Interference)을 최소화하면서 식별(Identification), 해석(Interpretation), 조작(Manipulation)할 수 있도록 정보를 구성하고자 한다.

실제 세계의 관측값(Real-World Observation)은 일반적으로 여러 내재적 요인(Underlying Factor) 사이의 상호작용(Interaction)으로부터 발생한다. 객체의 이미지(Image)는 객체 정체성(Object Identity), 형태(Shape), 위치(Position), 방향 및 자세(Orientation), 색상(Color), 조명(Illumination), 주변 환경(Surrounding Environment)을 동시에 반영할 수 있다. 기존 신경망(Conventional Neural Network)은 이러한 특성을 내부 활성화(Internal Activation)의 복잡한 조합을 통해 인코딩하는 경우가 많다. 분리된 표현 학습(Disentangled Representation Learning)은 이러한 특성을 더욱 독립적으로 접근할 수 있는 표현으로 분리하고자 한다.

분리된 표현의 수학적 기반(Mathematical Foundation)은 관측 데이터(Observed Data)를 개별 차원(Dimension) 또는 부분 공간(Subspace)이 서로 구별되는 생성 요인(Generative Factor)에 대응하는 잠재 공간(Latent Space)으로 매핑(Mapping)하는 과정에 있다. 이상적으로는 하나의 잠재 구성 요소(Latent Component)를 변경하면 관련성이 없는 다른 특성을 유지하면서 재구성되거나 생성된 관측값의 특정 특성만 변화한다. 이러한 속성은 학습된 표현(Learned Representation)의 제어된 조작(Controlled Manipulation)과 체계적인 탐색(Systematic Exploration)을 지원한다.

표현 분리(Disentanglement)는 통계적 독립성(Statistical Independence)과 밀접하게 관련되어 있지만 두 개념이 동일한 것은 아니다. 잠재 변수(Latent Variable) 사이의 통계적 독립성이 각각의 변수가 의미 있는 의미론적 요인(Semantic Factor)에 대응한다는 것을 반드시 보장하지는 않는다. 또한 실제 세계의 생성 요인에는 자연적인 의존성(Natural Dependency)이 존재할 수 있다. 따라서 효과적인 표현 분리를 위해서는 통계적 구조(Statistical Structure), 의미적 관련성(Semantic Relevance), 목표 연산 응용 분야(Intended Computational Application)를 종합적으로 고려해야 한다.

변분 오토인코더(Variational Autoencoder, VAE)는 분리된 표현 학습을 위한 중요한 아키텍처 기반(Architectural Foundation)을 제공한다. 변분 오토인코더의 확률적 잠재 공간(Probabilistic Latent Space)은 연구자가 내재적 요인의 분리를 촉진하는 제약 조건(Constraint)을 도입할 수 있도록 한다. 재구성 정확도(Reconstruction Accuracy)와 잠재 분포 규제(Latent Distribution Regularization) 사이의 균형을 유지함으로써 변분 오토인코더는 제어된 생성(Controlled Generation)을 용이하게 하는 구조화된 표현(Structured Representation)을 학습할 수 있다. 그러나 기존의 정식화(Conventional Formulation)가 표현 분리를 반드시 보장하는 것은 아니다.

베타 변분 오토인코더(Beta Variational Autoencoder, β-VAE)는 잠재 분포 규제의 상대적 중요도를 제어하는 가중 계수(Weighting Coefficient)를 도입함으로써 기존 변분 오토인코더를 확장한다. 이러한 계수를 증가시키면 정보 수용 능력(Information Capacity)을 제한하여 더욱 요인화된 잠재 표현(Factorized Latent Representation)의 형성을 촉진할 수 있다. 그러나 과도한 규제(Excessive Regularization)는 재구성 품질(Reconstruction Quality)을 저하시키고 유용한 정보를 제거할 수 있으며, 결과적으로 표현 분리와 표현 정확도(Representational Accuracy) 사이에 상충 관계(Trade-Off)가 발생한다.

FactorVAE와 β-TCVAE를 포함한 다른 접근 방식은 잠재 차원(Latent Dimension) 사이의 통계적 의존성(Statistical Dependency)에 명시적으로 페널티(Penalty)를 부과하는 학습 목표(Learning Objective)를 도입한다. 이러한 기법은 결합 확률 분포(Joint Probability Distribution)와 개별 주변 확률 분포(Marginal Probability Distribution)의 곱 사이의 차이를 측정하는 총상관(Total Correlation, TC)을 빈번하게 활용한다. 총상관을 감소시키면 통계적으로 요인화된 표현(Statistically Factorized Representation)의 형성을 촉진할 수 있지만, 의미론적 해석 가능성(Semantic Interpretability)은 여전히 추가적인 조건에 의존한다.

정보 이론적 접근 방식(Information-Theoretic Approach)은 분리된 표현 학습을 위한 또 다른 기반을 제공한다. 상호 정보량(Mutual Information)은 특정 잠재 변수가 생성된 관측값(Generated Observation)의 서로 구별되는 특성에 관한 정보를 유지하도록 유도하는 데 활용될 수 있다. InfoGAN은 구조화된 잠재 코드(Structured Latent Code)를 도입하고 잠재 코드와 생성된 샘플(Generated Sample) 사이의 상호 정보량에 대한 하한(Lower Bound)을 최대화함으로써 이러한 원리를 보여주며, 특정 생성 요인에 대한 해석 가능한 제어(Interpretable Control)를 촉진한다.

지도 표현 분리(Supervised Disentanglement)는 객체 범주(Object Category), 방향 및 자세, 환경 조건(Environmental Condition)과 같은 내재적 요인을 설명하는 명시적 주석(Explicit Annotation)을 활용한다. 반면 약지도 접근 방식(Weakly Supervised Approach)은 부분 주석(Partial Annotation), 쌍을 이루는 관측값(Paired Observation), 시간적 관계(Temporal Relationship), 제어된 변환(Controlled Transformation)을 활용한다. 이러한 추가적인 학습 신호(Learning Signal)는 잠재 공간 구성(Latent Space Organization)의 모호성(Ambiguity)을 감소시키고 학습된 구성 요소와 의미 있는 특성 사이의 대응 관계(Correspondence)를 향상시킬 수 있다.

비지도 표현 분리(Unsupervised Disentanglement)의 근본적인 과제 중 하나는 식별 가능성 문제(Identifiability Problem)이다. 여러 잠재 표현은 동일한 관측 데이터 분포(Observed Data Distribution)를 설명하면서도 내재적 요인을 상당히 다른 방식으로 구성할 수 있다. 적절한 가정(Assumption), 귀납적 편향(Inductive Bias), 추가 정보(Additional Information)가 없다면 실제 생성 요인(True Generative Factor)을 복원하는 것은 일반적으로 불가능하다. 이러한 한계는 신중하게 설계된 학습 목표와 아키텍처 제약(Architectural Constraint)의 중요성을 강조한다.

분리된 표현은 학습된 특성을 이전에 관측되지 않았던 구성으로 재조합(Recombination)할 수 있도록 함으로써 조합적 일반화(Compositional Generalization)에 기여할 수 있다. 객체 정체성, 색상, 방향 및 자세를 독립적으로 표현하는 모델은 이러한 특성의 익숙하지 않은 조합(Unfamiliar Combination)을 더욱 효과적으로 인식할 가능성이 있다. 그러나 성공적인 요인 분리(Factor Separation)만으로 체계적 일반화(Systematic Generalization)가 보장되는 것은 아니다. 하위 추론(Downstream Reasoning) 및 예측 메커니즘(Prediction Mechanism) 역시 학습된 구조를 효과적으로 활용해야 하기 때문이다.

분리된 표현과 인과 학습(Causal Learning) 사이의 관계는 고급 인공지능(Advanced Artificial Intelligence)에서 특히 중요하다. 잠재 요인(Latent Factor)을 분리하면 안정적인 메커니즘(Stable Mechanism)과 우연적인 상관관계(Incidental Correlation)를 구별하고 개입(Intervention)에 관한 추론(Reasoning)을 지원하는 데 도움이 될 수 있다. 그럼에도 불구하고 통계적으로 분리된 변수(Statistically Disentangled Variable)가 자동으로 인과 변수(Causal Variable)를 구성하는 것은 아니다. 인과관계(Causal Relationship)를 확립하기 위해서는 추가적인 가정, 환경적 변화(Environmental Variation), 개입 또는 명시적인 인과 모델링(Explicit Causal Modeling)이 필요하다.

체화 지능(Embodied Intelligence)과 자율 로봇공학(Autonomous Robotics)에서 분리된 표현은 환경적 특성(Environmental Characteristic)과 로봇 고유 상태(Robot-Specific State)를 분리하는 데 도움을 줄 수 있다. 인지 시스템(Perception System)은 객체 정체성, 공간적 위치(Spatial Position), 조명 조건(Lighting Condition), 로봇 구성 상태(Robot Configuration), 환경 동역학(Environmental Dynamics)에 대해 서로 구별되는 표현을 학습할 수 있다. 이러한 분리는 다양한 운영 환경(Operating Environment)에 대한 적응성(Adaptability)을 향상시키고 조작(Manipulation), 자율 주행(Navigation), 예측 모델링(Predictive Modeling), 행동 조건부 계획(Action-Conditioned Planning)을 지원할 수 있다.

분리된 표현을 평가하기 위해서는 학습된 구성 요소가 관련 정보를 보존하면서 서로 구별되는 요인에 대응하는지를 검토해야 한다. 상호 정보량 격차(Mutual Information Gap, MIG), DCI 분리도(DCI Disentanglement), 분리 속성 예측 가능성(Separated Attribute Predictability, SAP)과 같은 평가 지표(Evaluation Metric)는 요인 분리의 서로 다른 측면을 정량화(Quantification)한다. 이러한 평가 지표는 알려진 생성 요인(Known Generative Factor)을 요구하는 경우가 많으므로 복잡한 실제 세계 환경에서의 평가는 여전히 어려운 과제로 남아 있으며, 하위 과제 성능(Downstream Task Performance)과 강건성 평가(Robustness Assessment)를 함께 고려해야 한다.

현대 기반 모델(Modern Foundation Model)은 대규모 사전 학습(Large-Scale Pretraining), 멀티모달 지도 학습(Multimodal Supervision), 구조화된 잠재 아키텍처(Structured Latent Architecture)를 통해 분리된 표현 학습의 새로운 가능성을 창출한다. 의미적 내용(Semantic Content), 문맥 정보(Contextual Information), 물리적 속성(Physical Property), 과제 특화 특성(Task-Specific Characteristic)을 분리하면 제어 가능성(Controllability), 해석 가능성(Interpretability), 지식 전이(Knowledge Transfer)를 향상시킬 수 있다. 따라서 분리된 표현은 표현 평가(Representation Evaluation), 기반 표현(Foundation Representation), 더욱 높은 적응성을 갖춘 인공지능 시스템(Adaptable Artificial Intelligence System)을 위한 중요한 개념적 토대(Conceptual Foundation)를 제공한다.

## 11.04 Representation Evaluation

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

표현 평가(Representation Evaluation)는 학습된 내부 표현(Learned Internal Representation)의 품질(Quality), 유용성(Usefulness), 신뢰성(Reliability)을 검토하는 현대 심층 학습(Modern Deep Learning)의 핵심 과정이다. 신경망(Neural Network)을 최종 예측 정확도(Final Prediction Accuracy)만으로 평가하는 대신, 표현 평가는 학습된 특징(Feature)이 의미 있는 정보를 얼마나 효과적으로 포착하고, 관련 관계(Relationship)를 보존하며, 다양한 연산 과제(Computational Task)에 걸쳐 일반화(Generalization)를 지원하는지를 분석한다.

표현 평가의 주요 동기는 성공적인 학습(Successful Training)이 반드시 유용하거나 전이 가능한 특징(Transferable Feature)을 생성하지는 않는다는 관찰에서 비롯된다. 신경망은 피상적인 상관관계(Superficial Correlation), 데이터셋 특화 편향(Dataset-Specific Bias), 관련성이 없는 환경적 특성(Irrelevant Environmental Characteristic)에 의존하면서도 특정 데이터셋(Dataset)에서 높은 정확도를 달성할 수 있다. 내부 표현을 평가하면 학습된 특징이 단순히 통계적 지름길(Statistical Shortcut)을 활용하는 것이 아니라 의미 있는 구조(Meaningful Structure)를 포착하는지를 판단할 수 있다.

선형 탐침(Linear Probing)은 학습된 표현을 평가하기 위해 가장 널리 사용되는 기법 중 하나이다. 사전 학습된 특징 추출기(Pretrained Feature Extractor)의 매개변수를 동결(Freezing)하고, 출력 특징(Output Feature)을 사용하여 단순한 선형 분류기(Linear Classifier) 또는 회귀 모델(Regression Model)을 학습한다. 높은 성능은 과제 관련 정보(Task-Relevant Information)가 비교적 단순한 변환(Transformation)을 통해 접근 가능하다는 것을 나타낸다. 이러한 접근 방식은 기존 신경망을 크게 변경하지 않고도 표현 품질(Representation Quality)을 비교할 수 있는 실용적인 방법을 제공한다.

미세 조정 평가(Fine-Tuning Evaluation)는 추가적인 매개변수 최적화(Parameter Optimization)를 통해 학습된 표현이 하위 과제(Downstream Task)에 얼마나 효과적으로 적응할 수 있는지를 검토한다. 선형 탐침과 달리 미세 조정(Fine-Tuning)은 학습 과정에서 사전 학습된 신경망 매개변수(Pretrained Network Parameter)의 일부 또는 전체를 변경할 수 있도록 한다. 다양한 미세 조정 전략(Fine-Tuning Strategy)에 따른 성능을 비교하면 서로 다른 양의 레이블 데이터(Labeled Data)와 연산 자원(Computational Resource) 아래에서 학습된 특징의 적응성(Adaptability), 유연성(Flexibility), 전이 가능성(Transferability)을 확인할 수 있다.

최근접 이웃 평가(Nearest-Neighbor Evaluation)는 임베딩 공간(Embedding Space) 내부의 관측값(Observation) 사이에 존재하는 관계를 검토함으로써 표현 품질을 평가한다. K-최근접 이웃(K-Nearest Neighbors, KNN)과 같은 기법은 표현의 유사도(Similarity)에 따라 샘플(Sample)을 분류하거나 검색한다. 높은 성능은 학습된 공간(Learned Space)이 서로 관련된 관측값을 의미 있는 이웃 영역(Meaningful Neighborhood)으로 구성한다는 것을 시사한다. 그러나 이러한 평가의 효과성은 선택된 거리 척도(Distance Metric)와 특징 정규화 전략(Feature Normalization Strategy)에 따라 달라진다.

군집화 평가(Clustering Evaluation)는 학습된 표현이 별도의 지도 학습 분류기(Supervised Classifier)를 요구하지 않고 관측값을 일관성 있는 집단(Coherent Group)으로 자연스럽게 구성하는지를 분석한다. 실루엣 점수(Silhouette Score), 정규화 상호 정보량(Normalized Mutual Information, NMI), 조정 랜드 지수(Adjusted Rand Index, ARI)와 같은 평가 지표(Evaluation Metric)는 군집 품질(Cluster Quality)의 다양한 측면을 정량화(Quantification)한다. 이러한 측정값은 표현이 복잡한 데이터셋 내부의 의미 있는 범주(Meaningful Category), 구조적 관계(Structural Relationship), 내재적 통계 패턴(Underlying Statistical Pattern)을 보존하는지를 판단하는 데 도움을 준다.

검색 기반 평가(Retrieval-Based Evaluation)는 대규모 데이터 집합(Large Data Collection)에서 관련 관측값(Relevant Observation)을 식별하는 표현의 능력을 측정한다. 일반적으로 사용되는 평가 지표에는 상위 K개 정밀도(Precision at K), 상위 K개 재현율(Recall at K), 평균 정밀도의 평균(Mean Average Precision, mAP), 정규화 할인 누적 이득(Normalized Discounted Cumulative Gain, NDCG)이 포함된다. 이러한 측정값은 표현의 상대적 구성(Relative Organization)이 시스템 성능에 직접적인 영향을 미치는 의미 기반 검색(Semantic Search), 추천 시스템(Recommendation System), 이미지 검색(Image Retrieval), 벡터 데이터베이스(Vector Database), 멀티모달 응용 분야(Multimodal Application)에서 특히 중요하다.

기하학적 평가(Geometric Evaluation)는 학습된 표현 공간(Learned Representation Space)의 구조적 속성(Structural Property)을 검토한다. 차원성(Dimensionality), 거리 분포(Distance Distribution), 등방성(Isotropy), 공분산 구조(Covariance Structure), 유효 계수(Effective Rank)와 같은 특성은 정보가 표현 구성 요소(Representational Component) 전반에 걸쳐 어떻게 분포하는지에 대한 통찰력을 제공한다. 부적절한 기하학적 구성(Geometric Organization)은 과도한 중복성(Excessive Redundancy), 표현 붕괴(Representation Collapse), 유사도 기반 연산 시스템(Similarity-Based Computational System)의 판별 능력(Discriminative Capability)을 제한하는 고도로 집중된 임베딩(Highly Concentrated Embedding)을 나타낼 수 있다.

표현 유사도 분석(Representation Similarity Analysis)은 서로 다른 신경망, 아키텍처 계층(Architectural Layer), 학습 단계(Training Stage), 학습 목표(Learning Objective)에 걸쳐 내부 특징(Internal Feature)을 비교한다. 정준 상관 분석(Canonical Correlation Analysis, CCA)과 중심화 커널 정렬(Centered Kernel Alignment, CKA)과 같은 기법은 학습된 활성화 구조(Learned Activation Structure) 사이의 유사성을 측정한다. 이러한 접근 방식은 연구자가 학습 과정에서 표현이 어떻게 변화하는지, 서로 다른 아키텍처가 유사한 특징을 발견하는지, 어떤 계층이 전이 가능한 정보(Transferable Information)를 포함하는지를 분석할 수 있도록 한다.

강건성 평가(Robustness Evaluation)는 외란(Disturbance)과 분포 변화(Distributional Change) 아래에서도 학습된 표현이 유용성을 유지하는지를 판단한다. 입력 잡음(Input Noise), 이미지 손상(Image Corruption), 환경적 변화(Environmental Variation), 적대적 교란(Adversarial Perturbation), 도메인 변화(Domain Shift)는 기존 평가 절차(Conventional Evaluation Procedure)가 간과할 수 있는 취약점을 드러낼 수 있다. 효과적인 표현은 관련성이 없는 변환(Irrelevant Transformation) 아래에서도 과제 관련 정보를 보존하면서 예측(Prediction)이나 운영상 의사결정(Operational Decision)에 영향을 미치는 변화에 대해서는 충분한 민감도(Sensitivity)를 유지해야 한다.

표현 분리 평가(Disentanglement Evaluation)는 서로 구별되는 표현 구성 요소가 독립적으로 구분 가능한 내재적 변동 요인(Underlying Factor of Variation)에 대응하는지를 분석한다. 상호 정보량 격차(Mutual Information Gap, MIG), DCI 분리도(DCI Disentanglement), 분리 속성 예측 가능성(Separated Attribute Predictability, SAP)과 같은 평가 지표는 요인 분리(Factor Separation)의 서로 다른 측면을 평가한다. 그러나 이러한 측정 방법은 알려진 생성 요인(Known Generative Factor)에 대한 접근을 요구하는 경우가 많으므로 복잡하고 자연적으로 발생하는 데이터셋(Naturally Occurring Dataset)에 적용하는 것은 특히 어려운 과제이다.

정보 이론적 평가(Information-Theoretic Evaluation)는 학습된 표현이 입력 관측값(Input Observation)과 목표 변수(Target Variable)에 관련된 정보를 어떻게 보존하고, 변환하며, 제거하는지를 검토한다. 상호 정보량(Mutual Information), 엔트로피(Entropy), 정보 병목(Information Bottleneck)과 같은 개념은 표현 효율성(Representational Efficiency)을 분석하기 위한 이론적 프레임워크(Theoretical Framework)를 제공한다. 그럼에도 불구하고 고차원 신경망(High-Dimensional Neural Network)에서 정보 이론적 측정량(Information-Theoretic Quantity)을 정확하게 추정하는 것은 여전히 어려우며, 일반적으로 근사 기법(Approximation Method)이 요구된다.

전이 가능성 평가(Transferability Evaluation)는 하나의 데이터셋, 도메인(Domain), 과제(Task)에서 학습된 표현이 서로 다른 환경에서의 학습을 지원할 수 있는지를 측정한다. 교차 도메인 벤치마크(Cross-Domain Benchmark), 퓨샷 학습 실험(Few-Shot Learning Experiment), 제한된 데이터 기반 적응(Limited-Data Adaptation)은 표현의 범용성(Representation Generality)에 대한 실질적인 근거를 제공한다. 높은 전이 성능(Transfer Performance)은 학습된 특징이 최초의 학습 분포(Original Training Distribution)에 관련된 특성에만 의존하는 것이 아니라 재사용 가능한 구조(Reusable Structure)를 포착하고 있음을 시사한다.

체화 지능(Embodied Intelligence)과 자율 로봇공학(Autonomous Robotics)에서 표현 평가는 물리적 일관성(Physical Consistency), 시간적 안정성(Temporal Stability), 공간적 정확도(Spatial Accuracy), 행동 관련성(Action Relevance)을 고려해야 한다. 학습된 표현은 변화하는 환경 조건(Environmental Condition) 아래에서 신뢰성 있는 인지(Perception), 위치 추정(Localization), 조작(Manipulation), 자율 주행(Navigation), 예측 모델링(Predictive Modeling)을 지원해야 한다. 이러한 능력을 평가하기 위해서는 기존 기계 학습 벤치마크(Conventional Machine Learning Benchmark)를 시뮬레이션 실험(Simulation Experiment) 및 실제 환경 운영 시험(Real-World Operational Testing)과 결합해야 한다.

현대 기반 모델(Modern Foundation Model)은 다양한 과제, 도메인, 정보 양식(Informational Modality)에 걸친 종합적인 표현 평가(Comprehensive Representation Evaluation)를 요구한다. 의미적 정렬(Semantic Alignment), 일반화, 강건성, 연산 효율성(Computational Efficiency), 표현 편향(Representational Bias)을 평가하면 사전 학습된 특징(Pretrained Feature)이 하위 지능 시스템(Downstream Intelligence)을 위한 신뢰성 있는 기반으로 활용될 수 있는지를 판단할 수 있다. 따라서 표현 평가는 대규모 기반 표현(Large-Scale Foundation Representation)을 개발(Development), 비교(Comparison), 검증(Validation)하기 위한 필수적인 방법론적 기반(Methodological Foundation)을 확립한다.

## 11.05 Foundation Representations

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

기반 표현(Foundation Representation)은 광범위하고 다양한 데이터셋(Dataset)으로부터 학습되어 폭넓은 연산 과제(Computational Task)를 지원하는 대규모 재사용 가능 내부 표현(Large-Scale Reusable Internal Representation)이다. 기존의 과제 특화 특징(Task-Specific Feature)과 달리 기반 표현은 여러 도메인(Domain)에 걸쳐 유용성을 유지하는 일반적인 구조(General Structure), 의미적 관계(Semantic Relationship), 통계적 규칙성(Statistical Regularity)을 포착하는 것을 목표로 한다. 이러한 표현은 현대 기반 모델(Modern Foundation Model)과 범용 인공지능(General-Purpose Artificial Intelligence)의 필수적인 구성 요소를 형성한다.

기반 표현의 발전은 과제 특화 학습(Task-Specific Learning)에서 범용 표현 학습(General-Purpose Representation Learning)으로의 근본적인 전환을 반영한다. 전통적인 신경망(Traditional Neural Network)은 개별 응용 분야(Application)에 최적화되는 경우가 많으며, 그 결과 특정 학습 목표(Training Objective)에 크게 의존하는 특징(Feature)을 생성한다. 반면 기반 표현은 이후 다양한 특화 응용 분야(Specialized Application)를 지원할 수 있는 재사용 가능한 지식(Reusable Knowledge)을 획득하도록 설계된 광범위한 사전 학습 과정(Pretraining Process)을 통해 형성된다.

대규모 사전 학습(Large-Scale Pretraining)은 기반 표현을 구축하기 위한 핵심 메커니즘(Mechanism)을 제공한다. 신경망은 지도 학습(Supervised Learning), 자기지도 학습(Self-Supervised Learning), 멀티모달 학습(Multimodal Learning) 목표를 통해 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video), 기타 관측값(Observation)으로 구성된 방대한 데이터 집합을 처리한다. 다양한 정보원(Information Source)으로부터 학습함으로써 이러한 신경망은 개별 학습 과제(Training Task)의 범위를 넘어 공통적인 구조(Common Structure)와 관계(Relationship)를 포착하는 표현을 획득할 수 있다.

자기지도 학습은 신경망이 대규모 비레이블 데이터(Unlabeled Data)를 활용할 수 있도록 하므로 기반 표현 개발(Foundation Representation Development)에서 특히 중요한 역할을 수행한다. 마스킹 예측(Masked Prediction), 대조 학습(Contrastive Learning), 자기회귀 예측(Autoregressive Prediction), 자기 증류(Self-Distillation)는 관측값으로부터 의미 있는 정보를 추출하기 위한 서로 다른 메커니즘을 제공한다. 이러한 학습 목표(Learning Objective)는 결과적으로 생성되는 표현의 의미적 구성(Semantic Organization), 문맥적 민감도(Contextual Sensitivity), 전이 가능성(Transferability)에 영향을 미친다.

트랜스포머 아키텍처(Transformer Architecture)는 기반 표현을 구축하기 위한 대표적인 연산 프레임워크(Computational Framework)로 자리 잡았다. 트랜스포머는 어텐션 메커니즘(Attention Mechanism)을 통해 입력 시퀀스(Input Sequence) 내부의 서로 다른 요소 사이에 존재하는 관계를 동적으로 모델링한다. 계층적 연산 구조(Hierarchical Computational Structure)는 지역적 특성(Local Characteristic), 문맥적 의존성(Contextual Dependency), 추상적 의미 정보(Abstract Semantic Information)를 통합할 수 있도록 하며, 다양한 정보 도메인(Informational Domain)에 걸친 표현 학습을 지원한다.

자연어 처리(Natural Language Processing, NLP)에서 기반 표현은 언어적 구조(Linguistic Structure), 의미적 연관성(Semantic Association), 문맥적 관계(Contextual Relationship), 인간의 지식(Human Knowledge)과 관련된 통계적 패턴(Statistical Pattern)을 포착한다. 대규모 언어 모델(Large Language Model, LLM)은 언어 이해(Language Understanding), 텍스트 생성(Text Generation), 정보 검색(Information Retrieval), 추론 관련 과제(Reasoning-Related Task)를 지원하는 내부 표현(Internal Representation)을 구축한다. 그러나 이러한 표현이 반드시 정확하고 완전하며 인과적 근거를 갖춘 현실 모델(Causally Grounded Model of Reality)을 구성하는 것은 아니다.

시각적 기반 표현(Visual Foundation Representation)은 대규모 표현 학습(Large-Scale Representation Learning)을 이미지, 비디오, 공간적 관측값(Spatial Observation)의 영역으로 확장한다. 비전 트랜스포머(Vision Transformer, ViT)와 자기지도 시각 인코더(Self-Supervised Visual Encoder)는 객체 정체성(Object Identity), 기하학적 구조(Geometry), 외형(Appearance), 장면 구성(Scene Composition)과 관련된 특징을 획득할 수 있다. 이러한 표현은 이미지 분류(Image Classification), 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 시각적 위치 추정(Visual Localization), 산업 인지(Industrial Perception)를 위한 재사용 가능한 연산 기반(Reusable Computational Foundation)을 제공한다.

멀티모달 기반 표현(Multimodal Foundation Representation)은 서로 다른 감각적 및 정보적 양식(Sensory and Informational Modality)에서 발생하는 정보를 통합한다. 공유 임베딩 공간(Shared Embedding Space), 교차 어텐션 메커니즘(Cross-Attention Mechanism), 양식 특화 인코더(Modality-Specific Encoder)를 통해 신경망은 언어(Language), 비전(Vision), 오디오, 물리적 관측값(Physical Observation) 사이의 관계를 형성할 수 있다. 이러한 통합(Integration)은 교차 모달 검색(Cross-Modal Retrieval), 멀티모달 추론(Multimodal Reasoning), 문맥적 이해(Contextual Understanding), 통합적인 정보 처리(Coordinated Information Processing)를 지원한다.

기반 표현 공간(Foundation Representation Space)의 기하학적 구조(Geometry)는 학습된 정보(Learned Information)에 접근하고 이를 활용하는 방식에 영향을 미친다. 의미적 이웃 영역(Semantic Neighborhood), 방향적 관계(Directional Relationship), 분산 특징(Distributed Feature), 잠재 부분 공간(Latent Subspace)은 내재된 데이터(Underlying Data)의 서로 다른 측면을 인코딩(Encoding)할 수 있다. 그러나 기하학적 근접성(Geometric Proximity)이 반드시 사실적 동등성(Factual Equivalence)이나 인과관계(Causal Relationship)를 나타내는 것은 아니며, 표현 구성(Representational Organization)은 학습 목표와 아키텍처 제약(Architectural Constraint)에 크게 의존한다.

전이 학습(Transfer Learning)은 기반 표현의 실질적인 장점을 보여준다. 사전 학습된 신경망(Pretrained Neural Network)은 동결된 특징 추출(Frozen Feature Extraction), 선형 탐침(Linear Probing), 전체 미세 조정(Full Fine-Tuning), 매개변수 효율적 적응(Parameter-Efficient Adaptation)을 통해 특화 응용 분야에 적응할 수 있다. 이러한 접근 방식은 조직이 이전에 학습된 표현을 재사용하면서 하위 과제 개발(Downstream Development)에 필요한 레이블 데이터(Labeled Data), 연산 자원(Computational Resource), 공학적 노력(Engineering Effort)을 감소시킬 수 있도록 한다.

기반 표현은 이전에 획득한 구조(Previously Acquired Structure)를 익숙하지 않은 과제에 적용할 수 있도록 함으로써 퓨샷 학습(Few-Shot Learning)과 제로샷 학습(Zero-Shot Learning)도 지원한다. 모델은 광범위한 과제 특화 학습 없이도 새로운 범주(New Category)를 인식하고, 지시사항(Instruction)을 해석하며, 관측값 사이의 관계를 형성할 수 있다. 그럼에도 불구하고 성공적인 적응(Successful Adaptation)은 사전 학습된 지식(Pretrained Knowledge)의 관련성, 문맥 정보(Contextual Information)의 품질, 데이터 분포 차이(Distributional Difference)의 정도에 따라 달라진다.

체화 지능(Embodied Intelligence)과 물리적 인공지능(Physical Artificial Intelligence, Physical AI)에서 기반 표현은 시각적 관측값(Visual Observation), 언어적 지시사항(Linguistic Instruction), 고유수용감각 측정값(Proprioceptive Measurement), 환경 상태(Environmental State)를 통합할 수 있다. 로봇 기반 모델(Robot Foundation Model)은 이러한 표현을 활용하여 인지(Perception), 조작(Manipulation), 자율 주행(Navigation), 행동 예측(Action Prediction)을 지원한다. 효과적인 물리적 표현(Physical Representation)은 공간적 관계(Spatial Relationship), 시간적 의존성(Temporal Dependency), 환경과의 상호작용(Interaction)에 관련된 정보를 보존해야 한다.

기반 표현의 개발은 상당한 연산적 및 운영적 과제(Computational and Operational Challenge)를 수반한다. 대규모 사전 학습에는 방대한 데이터셋, 가속기 자원(Accelerator Resource), 메모리 용량(Memory Capacity), 분산 컴퓨팅 인프라(Distributed Computing Infrastructure)가 필요하다. 표현 압축(Representation Compression), 지식 증류(Knowledge Distillation), 양자화(Quantization), 효율적 적응 기법(Efficient Adaptation Technique)은 배포 요구량(Deployment Requirement)을 감소시킬 수 있다. 그러나 이러한 과정은 표현 품질(Representational Quality)을 저하시키거나 유용한 능력(Useful Capability)을 제거할 수도 있다.

기반 표현을 평가하기 위해서는 여러 과제, 도메인, 정보 양식에 걸친 종합적인 평가(Comprehensive Assessment)가 필요하다. 선형 탐침, 검색 벤치마크(Retrieval Benchmark), 전이 학습 실험(Transfer Learning Experiment), 강건성 시험(Robustness Testing), 표현 유사도 분석(Representation Similarity Analysis)은 상호 보완적인 평가 방법(Complementary Evaluation Method)을 제공한다. 익숙하지 않은 환경에서 신뢰성(Reliability)을 저하시킬 수 있는 표현 편향(Representational Bias), 분포 변화(Distribution Shift), 정보 손실(Information Loss), 통계적 지름길(Statistical Shortcut)에 특별한 주의를 기울여야 한다.

기반 표현의 미래 발전(Future Development)은 구조화된 지식(Structured Knowledge), 인과관계, 시간적 동역학(Temporal Dynamics), 물리적 상호작용 모델(Physical Interaction Model)을 점차 더욱 적극적으로 통합할 수 있다. 대규모 통계적 학습(Large-Scale Statistical Learning)을 적절한 아키텍처 제약 및 실제 환경에 기반한 학습 경험(Grounded Learning Experience)과 결합하면 적응성(Adaptability), 해석 가능성(Interpretability), 일반화(Generalization)를 향상시킬 수 있다. 이러한 발전은 모델 규모(Model Size)의 증가에 따라 자동으로 보장되는 결과가 아니라 여전히 중요한 연구 방향(Research Direction)으로 남아 있다.

기반 표현은 특징 학습(Feature Learning), 잠재 공간 모델링(Latent Space Modeling), 임베딩 기법(Embedding Method), 분리된 표현(Disentangled Representation), 표현 평가(Representation Evaluation)의 근본적인 원리를 통합한다. 기반 표현의 중요성은 개별 신경망 아키텍처(Neural Architecture)의 범위를 넘어 점차 통합되는 지능 시스템(Integrated Intelligence System)을 위한 재사용 가능한 연산 기반으로 확장된다. 따라서 기반 표현은 표현 학습, 현대 신경망 아키텍처(Modern Neural Architecture), 멀티모달 지능(Multimodal Intelligence), 고급 기반 모델(Advanced Foundation Model)을 연결하는 개념적 가교(Conceptual Bridge)를 확립한다.
