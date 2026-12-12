**Volume 00.02. Modern Deep Learning**

# 14. Attention Mechanisms

## 14.00 Attention Fundamentals

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

어텐션(Attention)은 신경망(Neural Network)이 입력 데이터(Input Data)에서 관련성이 높은 정보에 선택적으로 집중할 수 있도록 하는 현대 딥러닝(Modern Deep Learning)의 핵심 메커니즘이다. 모든 입력 요소를 동일하게 중요하다고 처리하는 대신, 어텐션은 현재의 연산 문맥(Computational Context)에 따라 서로 다른 중요도를 동적으로 할당한다. 이러한 능력을 통해 인공지능(Artificial Intelligence) 시스템은 더욱 풍부한 정보 표현(Information Representation)을 구성하고 대규모 데이터세트(Dataset) 내부의 복잡한 관계를 효과적으로 처리할 수 있다.

어텐션의 개념적 영감은 인간의 인지 과정(Human Cognitive Process)에서 비롯되었다. 인간은 주변 환경을 관찰하거나 문서를 읽거나 대화를 들을 때 자신의 현재 목적과 관련된 정보에 선택적으로 집중한다. 인공 어텐션 메커니즘(Artificial Attention Mechanism)은 입력 표현(Input Representation)에 수치적 가중치(Numerical Weight)를 할당함으로써 이러한 행동을 연산적으로 추상화(Computational Abstraction)한다. 그러나 이러한 메커니즘이 반드시 인간의 주의 집중을 구성하는 생물학적 과정(Biological Process)을 재현하는 것은 아니다.

전통적인 신경망 아키텍처(Neural Network Architecture)는 복잡한 의존 관계(Dependency)를 포함하는 긴 시퀀스(Long Sequence)를 처리할 때 어려움을 겪는 경우가 많다. 순환 신경망(Recurrent Neural Network, RNN)은 은닉 상태(Hidden State) 내부에 정보를 순차적으로 축적하며, 기존의 인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 전체 입력 시퀀스를 고정 길이 표현(Fixed-Length Representation)으로 압축할 수 있다. 이러한 압축은 정보 병목 현상(Information Bottleneck)을 발생시키며, 특히 긴 시퀀스를 처리할 때 중요한 문맥 정보(Contextual Information)에 대한 접근성을 감소시킬 수 있다.

어텐션은 신경망이 출력을 생성할 때 여러 입력 표현에 직접 접근할 수 있도록 함으로써 이러한 한계를 해결한다. 압축된 표현에만 의존하는 대신, 신경망은 사용 가능한 정보의 관련성(Relevance)을 평가하고 문맥 의존적 표현(Context-Dependent Representation)을 구성한다. 이러한 접근 방식은 정보 접근성(Information Accessibility)을 향상시키며, 모델이 시퀀스 내부에서 상당히 멀리 떨어진 요소들 사이의 관계를 형성할 수 있도록 한다.

어텐션의 기본적인 연산 원리(Computational Principle)는 쿼리(Query), 키(Key), 값(Value)이라고 불리는 세 가지 구성 요소를 포함한다. 쿼리는 현재 요청되는 정보를 나타내며, 키는 사용 가능한 정보의 특성을 설명한다. 값은 최종 출력에 기여할 수 있는 실제 정보 표현을 포함한다. 이러한 구성 요소는 일반적으로 입력 임베딩(Input Embedding) 또는 신경망의 중간 표현(Intermediate Representation)에 학습 가능한 선형 변환(Learnable Linear Transformation)을 적용하여 생성된다.

어텐션 연산(Attention Computation)은 호환성 함수(Compatibility Function)를 통해 쿼리와 사용 가능한 키를 비교하는 과정에서 시작된다. 이 함수는 쿼리와 각각의 키 사이의 관계를 정량화하는 어텐션 점수(Attention Score)를 생성한다. 대표적인 호환성 함수에는 가산형 어텐션(Additive Attention), 곱셈형 어텐션(Multiplicative Attention), 내적 어텐션(Dot-Product Attention)이 포함된다. 일반적으로 높은 호환성 점수(Compatibility Score)는 해당 정보가 최종 문맥 표현(Contextual Representation)에 더욱 강하게 기여해야 함을 의미한다.

어텐션 점수는 일반적으로 소프트맥스 함수(Softmax Function)를 사용하여 정규화(Normalization)된다. 소프트맥스 함수는 수치적 점수를 전체 합이 1인 음이 아닌 가중치(Nonnegative Weight)로 변환한다. 이러한 가중치는 개별 값 벡터(Value Vector)의 상대적인 기여도를 결정한다. 최종 어텐션 출력(Attention Output)은 이러한 벡터들의 가중 결합(Weighted Combination)을 통해 계산된다. 결과적으로 생성된 표현은 여러 정보원(Information Source)의 정보를 통합하면서 현재 쿼리와 높은 관련성을 나타내는 요소를 강조한다.

스케일링된 내적 어텐션(Scaled Dot-Product Attention)은 소프트맥스 정규화를 적용하기 전에 호환성 점수를 키 벡터 차원(Key Vector Dimension)의 제곱근으로 나누는 방식으로 기존의 내적 어텐션을 확장한다. 이러한 스케일링 연산(Scaling Operation)이 없으면 고차원 벡터(High-Dimensional Vector)가 지나치게 큰 어텐션 점수를 생성하여 소프트맥스 포화(Softmax Saturation)를 발생시키고 기울기(Gradient)의 유효성을 감소시킬 수 있다. 스케일링은 수치적 안정성(Numerical Stability)을 향상시키고 신경망 학습 과정에서 더욱 안정적인 최적화(Optimization)를 지원한다.

어텐션의 핵심적인 특징은 동적이고 문맥 의존적인 동작(Dynamic and Context-Dependent Behavior)이다. 추론(Inference) 과정에서 고정된 상태를 유지하는 일반적인 신경망 매개변수(Neural Network Parameter)와 달리, 어텐션 가중치(Attention Weight)는 현재의 입력 표현을 기반으로 계산된다. 따라서 동일한 입력 요소라도 서로 다른 상황에서는 상이한 어텐션 가중치를 부여받을 수 있다. 이러한 적응형 정보 선택(Adaptive Information Selection)은 신경망이 변화하는 의미적 관계(Semantic Relationship)를 반영하는 표현을 구성할 수 있도록 한다.

어텐션 메커니즘은 일반적으로 연속적인 가중 함수(Continuous Weighting Function)를 사용하여 구현될 때 미분 가능성(Differentiability)을 갖는다. 학습 과정에서 역전파(Backpropagation)는 어텐션 점수, 정규화 함수(Normalization Function), 가중 집계 연산(Weighted Aggregation Operation)을 통해 기울기를 전파한다. 신경망은 학습 목적 함수(Training Objective)를 최소화함으로써 적절한 쿼리, 키, 값 변환을 학습한다. 따라서 어텐션 패턴(Attention Pattern)은 모든 정보 관계에 대한 명시적인 인간의 지도(Explicit Human Supervision)를 요구하지 않고 최적화 과정을 통해 형성된다.

어텐션은 마스킹 연산(Masking Operation)을 통해 정보 접근성을 제어하는 유연한 메커니즘도 제공한다. 패딩 마스크(Padding Mask)는 인위적으로 추가된 패딩 요소(Padding Element)가 어텐션 출력에 영향을 미치는 것을 방지하며, 인과적 마스크(Causal Mask)는 자기회귀 생성(Autoregressive Generation) 과정에서 미래 시퀀스 요소에 대한 접근을 제한한다. 이러한 제약 조건(Constraint)은 어텐션이 다양한 학습 작업의 구조적 및 시간적 요구사항(Structural and Temporal Requirement)에 일관되게 동작하도록 보장하며, 특히 언어 모델링(Language Modeling)과 시퀀스 예측(Sequence Prediction)에서 중요하다.

여러 아키텍처 변형(Architectural Variation)은 기본적인 어텐션 메커니즘을 확장한다. 자기 어텐션(Self-Attention)은 동일한 입력 표현 내부의 요소들 사이에 관계를 형성하며, 교차 어텐션(Cross-Attention)은 서로 다른 표현에서 비롯된 정보를 연결한다. 다중 헤드 어텐션(Multi-Head Attention)은 여러 어텐션 연산이 상호 보완적인 관계(Complementary Relationship)를 동시에 포착할 수 있도록 한다. 이러한 메커니즘은 시퀀스, 모달리티(Modality), 다양한 연산 작업(Computational Task)에 걸쳐 더욱 정교한 문맥 학습(Contextual Learning)을 지원한다.

이러한 장점에도 불구하고 기존의 밀집 어텐션(Dense Attention)은 상당한 연산 및 메모리 요구사항(Computational and Memory Requirement)을 발생시킨다. 시퀀스 내부의 모든 요소가 다른 모든 요소와 상호작용할 때, 쌍별 어텐션 점수(Pairwise Attention Score)의 개수는 시퀀스 길이(Sequence Length)에 대해 제곱으로 증가한다. 이러한 특성은 긴 문서, 고해상도 이미지(High-Resolution Image), 광범위한 시간적 관측 데이터(Temporal Observation)를 처리할 때 확장성 문제(Scalability Challenge)를 발생시킨다. 효율적 어텐션(Efficient Attention) 기술은 개선된 알고리즘과 제한된 상호작용 패턴(Restricted Interaction Pattern)을 통해 이러한 한계를 해결한다.

어텐션 메커니즘은 트랜스포머 아키텍처(Transformer Architecture), 대규모 언어 모델(Large Language Model, LLM), 컴퓨터 비전(Computer Vision) 시스템, 멀티모달 기반 모델(Multimodal Foundation Model), 지능형 로봇 시스템(Intelligent Robotic System)의 핵심 구성 요소가 되었다. 이러한 메커니즘은 모델이 문맥적 관련성(Contextual Relevance)에 따라 언어적, 시각적, 공간적, 시간적 정보를 통합할 수 있도록 한다. 그러나 다른 연산 구성 요소들도 최종 출력에 영향을 미치므로, 어텐션 가중치를 모델의 의사결정(Model Decision)에 대한 신뢰할 수 있는 설명으로 자동 해석해서는 안 된다.

어텐션의 기본 원리(Attention Fundamentals)를 이해하는 것은 자기 어텐션(Self-Attention), 다중 헤드 어텐션(Multi-Head Attention), 교차 어텐션(Cross-Attention), 효율적 어텐션(Efficient Attention), 현대 기반 모델(Modern Foundation Model)을 학습하기 위한 개념적 토대(Conceptual Foundation)를 형성한다. 어텐션은 순차적이거나 국소적으로 제한된 정보 처리(Information Processing) 방식에서 적응형 관계 연산(Adaptive Relational Computation) 방식으로의 전환을 나타낸다. 문맥 정보를 동적으로 구성하고 통합하는 이러한 능력은 어텐션을 현대 딥러닝 아키텍처(Modern Deep Learning Architecture)의 핵심 구성 요소로 자리매김하게 한다.

## 14.01 Self Attention

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

자기 어텐션(Self-Attention)은 입력 시퀀스(Input Sequence) 내부의 개별 요소가 동일한 시퀀스에 속하는 다른 요소들과 상호작용할 수 있도록 하는 현대 딥러닝(Modern Deep Learning)의 핵심 메커니즘이다. 주로 순차적 전이(Sequential Transition) 또는 국소적 연산(Localized Operation)을 통해 정보를 처리하는 기존 신경망 아키텍처(Neural Architecture)와 달리, 자기 어텐션은 입력 요소 사이에 직접적인 관계를 형성한다. 이러한 능력을 통해 신경망은 국소적 의존 관계(Local Dependency)와 전역적 의존 관계(Global Dependency)를 모두 반영하는 문맥 표현(Contextual Representation)을 구성할 수 있다.

자기 어텐션의 주요 목적은 입력 내부의 서로 다른 요소들이 특정 요소의 표현(Representation)에 어떻게 기여하는지를 결정하는 것이다. 자연어 처리(Natural Language Processing, NLP)에서 단어의 의미는 주변 단어와 보다 광범위한 언어적 문맥(Linguistic Context)에 의존하는 경우가 많다. 자기 어텐션은 모델이 이러한 관계를 동적으로 평가할 수 있도록 하며, 동일한 단어라도 서로 다른 문장 내에서 수행하는 의미적 역할(Semantic Role)에 따라 상이한 문맥 표현을 획득할 수 있도록 한다.

자기 어텐션은 전통적인 순환 신경망(Recurrent Neural Network, RNN)과 합성곱 신경망(Convolutional Neural Network, CNN)에 관련된 여러 한계를 해결한다. 순환 신경망 아키텍처(Recurrent Architecture)는 정보를 순차적으로 전파하기 때문에 장거리 의존 관계(Long-Range Dependency)를 학습할 때 어려움이 발생할 수 있다. 합성곱 아키텍처(Convolutional Architecture)는 주로 국소적 수용 영역(Local Receptive Field) 내부의 관계를 포착한다. 자기 어텐션은 정보가 수많은 중간 연산 단계(Intermediate Computational Stage)를 거치지 않고도 멀리 떨어진 요소들 사이에서 직접적인 상호작용을 수행할 수 있도록 한다.

자기 어텐션의 연산 아키텍처(Computational Architecture)는 쿼리(Query), 키(Key), 값(Value)이라고 불리는 세 가지 기본 표현을 기반으로 구성된다. 각각의 입력 요소는 독립적으로 학습 가능한 가중치 행렬(Learnable Weight Matrix)을 사용하여 이러한 표현으로 변환된다. 쿼리와 키-값 쌍(Key-Value Pair)이 서로 다른 표현에서 비롯되는 교차 어텐션(Cross-Attention)과 달리, 자기 어텐션은 세 가지 구성 요소를 모두 동일한 입력 시퀀스로부터 생성함으로써 내부 관계(Internal Relationship)를 동적으로 평가할 수 있도록 한다.

쿼리 표현(Query Representation)은 특정 입력 요소가 다른 요소들로부터 찾고자 하는 정보를 나타낸다. 키 표현(Key Representation)은 해당 요소가 관련성 있는 정보로 식별될 수 있도록 하는 특성을 설명한다. 값 표현(Value Representation)은 최종 문맥 출력(Contextual Output)에 기여할 정보를 포함한다. 이러한 표현들은 동일한 입력에서 비롯되지만, 각각 독립적인 변환(Independent Transformation)을 적용함으로써 서로 구별되는 연산 기능(Computational Function)을 수행할 수 있다.

자기 어텐션은 각각의 쿼리 벡터(Query Vector)를 사용 가능한 키 벡터(Key Vector)와 비교하여 호환성 점수(Compatibility Score)를 계산한다. 스케일링된 내적 어텐션(Scaled Dot-Product Attention)에서는 벡터 내적(Vector Inner Product)을 통해 이러한 점수를 계산하고 키 차원(Key Dimension)의 제곱근으로 나눈다. 이러한 스케일링 연산(Scaling Operation)은 지나치게 큰 수치가 소프트맥스 함수(Softmax Function)를 포화시키는 현상을 방지하여 더욱 안정적인 기울기 전파(Gradient Propagation)를 유지하고 학습 과정에서 최적화(Optimization)를 향상시킨다.

계산된 호환성 점수는 소프트맥스 함수를 사용하여 정규화(Normalization)되며, 각각의 쿼리에 대한 어텐션 분포(Attention Distribution)를 생성한다. 정규화된 각각의 가중치(Normalized Weight)는 대응하는 값 벡터(Value Vector)의 상대적인 기여도(Relative Contribution)를 나타낸다. 이후 출력 표현(Output Representation)은 이러한 값 벡터들의 가중 결합(Weighted Combination)을 통해 계산된다. 결과적으로 각각의 입력 요소는 동일한 시퀀스 내부의 다른 관련 요소들로부터 얻은 정보를 통합하는 문맥 표현을 획득한다.

자기 어텐션이 행렬 연산(Matrix Operation)을 사용하여 구현될 때 쿼리, 키, 값은 각각 독립적인 행렬로 구성된다. 쿼리 행렬(Query Matrix)과 키 행렬(Key Matrix)의 전치 행렬(Transposed Matrix)을 곱하면 쌍별 어텐션 점수 행렬(Pairwise Attention Score Matrix)이 생성된다. 스케일링과 행 단위 정규화(Row-Wise Normalization)를 수행한 후 생성된 어텐션 행렬(Attention Matrix)을 값 행렬(Value Matrix)과 곱한다. 이러한 연산 방식은 현대 그래픽 처리 장치(Graphics Processing Unit, GPU)와 특수 목적 인공지능 가속기(Specialized AI Accelerator)를 활용한 효율적인 병렬 연산(Parallel Computation)을 지원한다.

자기 어텐션의 중요한 장점은 입력 요소들의 표현이 동시에 사용 가능한 경우 이들을 병렬적으로 처리할 수 있다는 것이다. 이전에 계산된 은닉 상태(Hidden State)에 의존하는 순환 신경망 아키텍처와 달리, 자기 어텐션은 배치 행렬 연산(Batched Matrix Operation)을 통해 여러 관계를 동시에 평가할 수 있다. 이러한 연산적 특성(Computational Characteristic)은 학습 병렬성(Training Parallelism)을 크게 향상시킨다. 그러나 자기회귀 생성(Autoregressive Generation)에서는 여전히 새로운 출력 토큰(Output Token)을 순차적으로 생성해야 한다.

위치 정보(Positional Information)가 없는 표준 자기 어텐션(Standard Self-Attention)은 순열 등변성(Permutation Equivariance)을 갖는다. 이는 입력 요소의 순서를 재배열하면 출력 표현도 그에 대응하여 재배열된다는 것을 의미한다. 따라서 자기 어텐션 메커니즘만으로는 시퀀스 순서(Sequence Order)를 구별할 수 없다. 위치 인코딩(Positional Encoding), 학습 가능한 위치 임베딩(Learnable Positional Embedding), 상대 위치 편향(Relative Position Bias), 회전 위치 임베딩(Rotary Positional Embedding, RoPE)은 모델이 순서와 상대적 거리(Relative Distance)를 인식할 수 있도록 구조적 정보(Structural Information)를 제공한다.

자기 어텐션은 서로 다른 정보 접근성 제약 조건(Information Accessibility Constraint)에서 동작할 수 있다. 양방향 자기 어텐션(Bidirectional Self-Attention)은 각각의 요소가 시퀀스 내부에서 자신보다 앞에 위치한 요소 및 뒤에 위치한 요소와 상호작용할 수 있도록 한다. 인과적 자기 어텐션(Causal Self-Attention)은 각각의 요소가 자신의 위치와 이전 위치에만 접근하도록 제한한다. 인과적 마스킹(Causal Masking)은 학습 과정에서 미래 정보(Future Information)가 예측에 영향을 미치는 것을 방지하므로 자기회귀 언어 모델(Autoregressive Language Model)에서 특히 중요하다.

자기 어텐션의 매개변수(Parameter)는 역전파(Backpropagation)와 기울기 기반 학습 알고리즘(Gradient-Based Learning Algorithm)을 통해 최적화된다. 학습 과정에서 신경망은 작업 성능(Task Performance)을 향상시키는 표현을 생성하기 위해 쿼리, 키, 값의 투영 행렬(Projection Matrix)을 조정한다. 결과적으로 형성되는 어텐션 패턴(Attention Pattern)은 학습 목적 함수(Training Objective), 입력 분포(Input Distribution), 주변 아키텍처(Surrounding Architecture)에 의존한다. 이러한 패턴은 구문적 관계(Syntactic Relationship), 의미적 연관성(Semantic Association), 공간적 의존 관계(Spatial Dependency), 기타 의미 있는 구조를 포착할 수 있다.

자기 어텐션은 뛰어난 표현 능력(Representational Capability)을 제공하지만, 기존의 밀집 자기 어텐션(Dense Self-Attention)은 표현 차원(Representation Dimension)이 고정되어 있을 때 시퀀스 길이(Sequence Length)에 대해 제곱으로 증가하는 연산 복잡도(Computational Complexity)를 발생시킨다. 시퀀스 길이가 두 배로 증가하면 쌍별 어텐션 점수의 개수는 약 네 배로 증가한다. 이러한 특성은 긴 문서, 고해상도 이미지(High-Resolution Image), 대규모 비디오 시퀀스(Video Sequence), 연속적인 센서 관측 데이터(Continuous Sensor Observation)를 처리할 때 상당한 연산 및 메모리 문제(Computational and Memory Challenge)를 발생시킨다.

자기 어텐션은 트랜스포머 아키텍처(Transformer Architecture)와 현대 기반 모델(Modern Foundation Model)의 핵심 구성 요소가 되었다. 자기 어텐션의 응용 분야는 자연어 처리를 넘어 컴퓨터 비전(Computer Vision), 음성 인식(Speech Recognition), 시계열 예측(Time-Series Forecasting), 멀티모달 학습(Multimodal Learning), 자율 로봇 공학(Autonomous Robotics)으로 확장된다. 비전 트랜스포머(Vision Transformer, ViT)는 이미지 패치 표현(Image Patch Representation)에 자기 어텐션을 적용하며, 로봇 학습 시스템(Robotic Learning System)은 공간적 관측 정보(Spatial Observation), 시간적 상태(Temporal State), 작업 관련 정보(Task-Related Information)를 통합하기 위해 자기 어텐션을 활용할 수 있다.

어텐션 행렬은 내부 관계에 대한 유용한 정보를 제공하지만, 그 가중치를 모델 동작(Model Behavior)에 대한 결정적인 설명으로 자동 해석해서는 안 된다. 값 변환(Value Transformation), 잔차 연결(Residual Connection), 순방향 신경망(Feedforward Neural Network), 후속 어텐션 계층(Subsequent Attention Layer) 역시 예측 결과에 영향을 미친다. 따라서 자기 어텐션을 이해하기 위해서는 수학적 연산(Mathematical Operation)과 전체 신경망 아키텍처(Broader Neural Architecture) 내에서의 상호작용을 함께 분석해야 한다. 이러한 이해는 다중 헤드 어텐션(Multi-Head Attention)과 고도화된 트랜스포머 모델(Advanced Transformer Model)을 학습하기 위한 개념적 토대를 형성한다.

## 14.02 Multi Head Attention

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

다중 헤드 어텐션(Multi-Head Attention)은 신경망(Neural Network)이 입력 표현(Input Representation) 내부의 여러 관계를 동시에 분석할 수 있도록 하는 고도화된 어텐션 메커니즘(Attention Mechanism)이다. 문맥적 관련성(Contextual Relevance)을 결정하기 위해 단일 어텐션 연산(Single Attention Operation)에 의존하는 대신, 다중 헤드 어텐션은 독립적인 매개변수(Parameter)를 갖는 여러 어텐션 헤드(Attention Head)를 사용한다. 각각의 헤드는 서로 다른 정보 상호작용 패턴(Information Interaction Pattern)을 학습할 수 있으며, 이를 통해 신경망은 더욱 풍부하고 포괄적인 문맥 표현(Contextual Representation)을 구성할 수 있다.

다중 헤드 어텐션의 개발 동기(Motivation)는 단일 헤드 어텐션(Single-Head Attention)의 한계에서 비롯된다. 단일 어텐션 분포(Attention Distribution)는 복잡한 데이터 내부에 존재하는 다양한 유형의 관계를 동시에 표현하는 데 어려움을 겪을 수 있다. 예를 들어 자연어(Natural Language)는 문법적 의존 관계(Grammatical Dependency), 의미적 연관성(Semantic Association), 위치적 관계(Positional Relationship), 문맥적 참조(Contextual Reference)를 포함한다. 여러 어텐션 헤드는 이러한 다양한 관계를 표현하고 통합할 수 있는 독립적인 연산 경로(Computational Pathway)를 제공한다.

다중 헤드 어텐션의 기본 아키텍처(Fundamental Architecture)는 여러 개의 병렬 어텐션 연산(Parallel Attention Operation)으로 구성되며, 각각의 연산은 독립적으로 학습 가능한 쿼리(Query), 키(Key), 값(Value) 투영 행렬(Projection Matrix)을 갖는다. 이러한 행렬은 원래의 입력 표현을 서로 다른 표현 부분 공간(Representation Subspace)으로 변환한다. 개별 어텐션 헤드는 서로 구별되는 학습된 부분 공간에서 동작함으로써 관계의 유형을 수동으로 사전 정의하지 않고도 동일한 입력의 서로 다른 특성을 강조할 수 있다.

각각의 어텐션 헤드는 일반적으로 스케일링된 내적 어텐션(Scaled Dot-Product Attention)을 수행한다. 쿼리 벡터(Query Vector)와 키 벡터(Key Vector)를 비교하여 호환성 점수(Compatibility Score)를 계산하고, 이를 키 차원(Key Dimension)의 제곱근으로 나눈 후 소프트맥스 함수(Softmax Function)를 사용하여 정규화(Normalization)한다. 생성된 어텐션 가중치(Attention Weight)는 대응하는 값 벡터(Value Vector)의 기여도를 결정한다. 모든 헤드는 동일한 연산 절차(Computational Procedure)를 따르지만, 독립적으로 학습된 변환(Transformation)을 통해 서로 다른 어텐션 분포를 생성할 수 있다.

일반적인 다중 헤드 어텐션에서는 전체 모델 차원(Model Dimension)을 사용 가능한 어텐션 헤드 사이에 분할한다. 예를 들어 임베딩 차원(Embedding Dimension)이 512이고 어텐션 헤드가 8개인 모델은 일반적으로 각각의 헤드에 64차원을 할당한다. 이러한 차원 분할(Dimensional Partitioning)은 여러 어텐션 연산이 동시에 실행될 수 있도록 하면서도 전체 차원을 사용하는 단일 어텐션 연산(Full-Dimensional Attention Operation)과 대체로 유사한 수준의 연산 요구사항(Computational Requirement)을 유지할 수 있도록 한다.

개별 어텐션 헤드가 연산을 완료하면 각각의 출력 표현(Output Representation)은 연결 연산(Concatenation)을 통해 하나의 통합 표현(Unified Representation)으로 결합된다. 이후 학습 가능한 출력 투영 행렬(Learnable Output Projection Matrix)은 결합된 표현을 요구되는 모델 차원으로 변환한다. 이러한 집계 과정(Aggregation Process)은 서로 다른 어텐션 헤드에서 포착된 정보가 상호작용할 수 있도록 하며, 신경망이 상호 보완적인 문맥 관계(Complementary Contextual Relationship)를 일관된 하나의 표현으로 통합할 수 있도록 한다.

다중 헤드 어텐션의 중요한 특징은 표현 다양성(Representation Diversity)을 확보할 수 있다는 것이다. 학습 과정에서 일부 어텐션 헤드는 국소적 관계(Local Relationship)에 민감해질 수 있으며, 다른 헤드는 장거리 의존 관계(Long-Range Dependency) 또는 더욱 광범위한 문맥 구조(Contextual Structure)를 강조할 수 있다. 언어 모델(Language Model)에서는 특정 헤드가 문법적 관계나 문맥적 참조를 포착할 수 있다. 그러나 개별 헤드의 전문화(Head Specialization)는 최적화(Optimization) 과정을 통해 형성되며, 반드시 인간이 명확하게 식별할 수 있는 개념과 대응하는 것은 아니다.

다중 헤드 어텐션은 자기 어텐션(Self-Attention)과 교차 어텐션(Cross-Attention) 아키텍처를 모두 지원한다. 다중 헤드 자기 어텐션(Multi-Head Self-Attention)에서는 쿼리, 키, 값이 동일한 입력 시퀀스(Input Sequence)에서 비롯되므로 내부 관계(Internal Relationship)를 여러 관점에서 분석할 수 있다. 다중 헤드 교차 어텐션(Multi-Head Cross-Attention)에서는 쿼리가 하나의 표현에서 비롯되는 반면, 키와 값은 다른 표현에서 비롯된다. 이러한 유연성(Flexibility)은 서로 다른 시퀀스, 연산 모듈(Computational Module), 데이터 모달리티(Data Modality) 사이의 정보 통합(Information Integration)을 지원한다.

다중 헤드 어텐션의 병렬 구조(Parallel Structure)는 현대 그래픽 처리 장치(Graphics Processing Unit, GPU) 및 특수 목적 인공지능 가속기(Specialized AI Accelerator)와 특히 높은 호환성을 갖는다. 각각의 연산을 순차적으로 실행하는 대신, 배치 행렬 곱셈(Batched Matrix Multiplication)을 사용하여 여러 어텐션 헤드를 처리할 수 있다. 최적화된 구현 방식(Optimized Implementation)은 투영 연산(Projection Operation)을 결합하고 텐서 차원(Tensor Dimension)을 재구성함으로써 하드웨어 활용률(Hardware Utilization)을 향상시키고 불필요한 메모리 전송(Memory Transfer)을 감소시키며, 학습(Training) 및 추론(Inference) 과정에서 연산 처리량(Computational Throughput)을 증가시킨다.

다중 헤드 어텐션의 매개변수는 역전파(Backpropagation)와 기울기 기반 최적화(Gradient-Based Optimization)를 통해 학습된다. 학습 목적 함수(Training Objective)는 출력 투영(Output Projection), 개별 어텐션 연산, 그리고 각각에 대응하는 투영 행렬을 통해 전파되는 기울기(Gradient)를 생성한다. 결과적으로 각각의 헤드는 전체 학습 목적(Overall Learning Objective)에 따라 자신의 연산 동작(Computational Behavior)을 적응적으로 변화시킨다. 이러한 학습된 표현(Learned Representation)의 효과는 데이터 품질(Data Quality), 모델 아키텍처(Model Architecture), 최적화 조건(Optimization Condition)에 의존한다.

적절한 어텐션 헤드 개수를 선택하는 것은 중요한 아키텍처 설계 결정(Architectural Design Decision)에 해당한다. 헤드의 개수를 증가시키면 추가적인 표현 유연성(Representational Flexibility)을 확보할 수 있지만, 지나치게 작은 헤드 차원(Head Dimension)은 개별 어텐션의 표현 능력(Attention Capacity)을 제한할 수 있다. 반대로 너무 적은 헤드를 사용하면 학습된 관계의 다양성이 제한될 수 있다. 따라서 효과적인 아키텍처 설계(Architecture Design)를 위해서는 모델 차원, 어텐션 헤드 차원, 연산 효율성(Computational Efficiency), 작업별 성능(Task-Specific Performance) 사이의 균형을 유지해야 한다.

기존의 다중 헤드 어텐션은 긴 시퀀스(Long Sequence)를 처리할 때 상당한 메모리 요구사항(Memory Requirement)을 발생시키기도 한다. 밀집 자기 어텐션(Dense Self-Attention)에서 각각의 어텐션 헤드는 시퀀스 길이(Sequence Length)에 대해 제곱으로 증가하는 크기의 독립적인 어텐션 점수 행렬(Attention Score Matrix)을 생성한다. 자기회귀 추론(Autoregressive Inference) 과정에서는 여러 헤드에 대한 키와 값 표현(Key and Value Representation)을 저장함으로써 메모리 사용량(Memory Consumption)이 더욱 증가한다. 이러한 한계는 표현 능력(Representational Capability)을 지나치게 감소시키지 않으면서 어텐션 효율성(Attention Efficiency)을 향상시키는 대안적 아키텍처(Alternative Architecture)의 개발을 촉진한다.

다중 쿼리 어텐션(Multi-Query Attention, MQA)과 그룹화된 쿼리 어텐션(Grouped-Query Attention, GQA)은 특히 자기회귀 추론 과정에서 메모리 및 연산 오버헤드(Memory and Computational Overhead)를 감소시키기 위해 설계된 중요한 변형 기법이다. 다중 쿼리 어텐션은 여러 쿼리 헤드(Query Head)가 하나의 키와 값 표현 집합을 공유할 수 있도록 한다. 그룹화된 쿼리 어텐션은 여러 쿼리 헤드 그룹이 각각 키-값 표현(Key-Value Representation)을 공유하는 중간 형태의 구성(Intermediate Configuration)을 형성함으로써 메모리 효율성(Memory Efficiency)과 모델 표현력(Model Expressiveness) 사이의 균형을 확보한다.

다중 헤드 어텐션은 트랜스포머 아키텍처(Transformer Architecture), 대규모 언어 모델(Large Language Model, LLM), 비전 트랜스포머(Vision Transformer, ViT), 멀티모달 기반 모델(Multimodal Foundation Model), 자율 로봇 시스템(Autonomous Robotic System)의 핵심 구성 요소가 되었다. 여러 문맥 관계를 동시에 분석하는 능력은 언어적 영역(Linguistic Domain), 시각적 영역(Visual Domain), 공간적 영역(Spatial Domain), 시간적 영역(Temporal Domain)에 걸친 복잡한 정보 통합을 지원한다. 로봇 응용 분야(Robotic Application)에서는 서로 다른 어텐션 헤드가 환경 관측 정보(Environmental Observation), 센서 측정값(Sensor Measurement), 작업 관련 표현(Task-Related Representation)을 통합하는 데 기여할 수 있다.

다중 헤드 어텐션은 높은 효과성을 제공하지만, 모든 어텐션 헤드가 고유하거나 독립적으로 유용한 정보를 학습한다는 것을 보장하지는 않는다. 일부 헤드는 중복된 어텐션 패턴(Redundant Attention Pattern)을 나타낼 수 있으며, 특정 헤드를 가지치기(Pruning)하더라도 모델 성능(Model Performance)에 미치는 영향이 제한적일 수 있다. 또한 어텐션 가중치는 신경망의 의사결정(Neural Network Decision)에 대한 완전한 설명을 제공하지 않는다. 이러한 특성을 이해하는 것은 교차 어텐션(Cross-Attention), 효율적 어텐션(Efficient Attention), 고도화된 트랜스포머 아키텍처(Advanced Transformer Architecture)를 학습하기 위한 개념적 토대(Conceptual Foundation)를 형성한다.

## 14.03 Cross Attention

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

교차 어텐션(Cross-Attention)은 신경망(Neural Network)이 서로 구별되는 두 표현 집합(Representation Set) 사이의 관계를 형성할 수 있도록 하는 핵심 어텐션 메커니즘(Attention Mechanism)이다. 동일한 입력 시퀀스(Input Sequence) 내부의 요소들 사이에서 상호작용을 평가하는 자기 어텐션(Self-Attention)과 달리, 교차 어텐션은 하나의 시퀀스가 다른 시퀀스로부터 관련 정보를 선택적으로 검색할 수 있도록 한다. 이러한 능력은 서로 다른 연산 영역(Computational Domain) 사이의 정보 교환(Information Exchange), 문맥적 정렬(Contextual Alignment), 정보 통합(Information Integration)을 위한 유연한 기반을 제공한다.

교차 어텐션의 개발 동기(Motivation)는 서로 분리된 신경망 구성 요소(Neural Network Component)에서 생성된 정보를 연결해야 하는 필요성에서 비롯된다. 많은 인공지능(Artificial Intelligence) 작업에서는 모델이 하나의 표현을 해석하면서 다른 표현을 생성하거나 정제해야 한다. 기계 번역(Machine Translation), 이미지 캡셔닝(Image Captioning), 시각적 질의응답(Visual Question Answering, VQA), 멀티모달 추론(Multimodal Reasoning)은 서로 다른 정보원(Information Source) 사이에 의미 있는 관계를 형성하는 능력에 따라 성능이 결정되는 대표적인 사례이다.

교차 어텐션의 기본 연산 구조(Fundamental Computational Structure)는 쿼리(Query), 키(Key), 값(Value)으로 구성된다. 쿼리는 대상 표현(Target Representation) 또는 수신 표현(Receiving Representation)으로부터 생성되며, 키와 값은 별도의 원천 표현(Source Representation)으로부터 도출된다. 독립적으로 학습 가능한 투영 행렬(Learnable Projection Matrix)은 이러한 입력을 상호 호환되는 표현 공간(Compatible Representation Space)으로 변환한다. 이러한 분리 구조를 통해 수신 표현은 원천으로부터 어떤 정보를 검색해야 하는지를 동적으로 결정할 수 있다.

교차 어텐션은 각각의 쿼리 벡터(Query Vector)를 사용 가능한 키 벡터(Key Vector)와 비교하여 호환성 점수(Compatibility Score)를 계산한다. 스케일링된 내적 어텐션(Scaled Dot-Product Attention)은 일반적으로 벡터 내적(Vector Inner Product)을 수행한 후 키 차원(Key Dimension)의 제곱근으로 나누는 방식으로 이러한 비교를 수행한다. 생성된 점수는 대상 요소(Target Element)와 원천 요소(Source Element) 사이에서 학습된 관계를 정량화하며, 신경망이 현재의 연산 요구사항(Computational Requirement)과 관련된 정보를 식별할 수 있도록 한다.

호환성 점수는 소프트맥스 함수(Softmax Function)를 사용하여 정규화(Normalization)되며, 각각의 쿼리에 대해 원천 요소 전체에 걸친 어텐션 분포(Attention Distribution)를 생성한다. 이러한 정규화된 가중치(Normalized Weight)는 대응하는 값 벡터(Value Vector)의 상대적인 기여도(Relative Contribution)를 결정한다. 값 표현(Value Representation)의 가중 집계(Weighted Aggregation)는 각각의 쿼리와 연관된 문맥 출력(Contextual Output)을 생성한다. 결과적으로 수신 표현은 개별 요소 사이의 고정된 대응 관계(Fixed Correspondence)를 요구하지 않고 원천으로부터 선택된 정보를 통합한다.

교차 어텐션의 중요한 특징은 서로 다른 길이를 갖는 시퀀스 사이에서도 동작할 수 있다는 것이다. 쿼리 벡터의 개수는 키 벡터 및 값 벡터의 개수와 동일할 필요가 없다. 생성되는 어텐션 행렬(Attention Matrix)은 각각의 쿼리에 대응하는 행(Row)과 각각의 원천 요소에 대응하는 열(Column)로 구성된다. 이러한 직사각형 연산 구조(Rectangular Computational Structure)는 서로 다른 크기(Size), 해상도(Resolution), 구성 특성(Organizational Characteristic)을 갖는 표현 사이에서 유연한 정보 검색(Information Retrieval)을 가능하게 한다.

교차 어텐션은 전통적인 트랜스포머 인코더-디코더 아키텍처(Transformer Encoder-Decoder Architecture)에서 핵심적인 역할을 수행한다. 인코더(Encoder)는 입력 시퀀스를 처리하여 문맥 표현(Contextual Representation)을 생성하며, 디코더(Decoder)는 출력 시퀀스(Output Sequence)를 생성한다. 디코더 계층(Decoder Layer) 내부에서 교차 어텐션은 디코더 표현(Decoder Representation)을 쿼리로 사용하고 인코더 표현(Encoder Representation)을 키와 값으로 사용한다. 이러한 구성은 디코더가 연속적인 출력 생성(Output Generation) 단계에서 관련 원천 정보를 검색할 수 있도록 한다.

신경망 기계 번역(Neural Machine Translation, NMT)에서 교차 어텐션은 디코더가 생성된 대상 언어 토큰(Target-Language Token)을 관련 원천 언어 토큰(Source-Language Token)과 연결할 수 있도록 한다. 서로 다른 언어는 상이한 문법 구조(Grammatical Structure)와 어순(Word Order)을 나타내는 경우가 많으므로, 고정된 위치 대응 관계(Fixed Positional Correspondence)만으로는 정확한 번역을 수행하기 어렵다. 교차 어텐션은 문맥적 해석(Contextual Interpretation), 의미 보존(Semantic Preservation), 언어적으로 적절한 출력 시퀀스 생성을 지원하는 유연한 정렬 패턴(Alignment Pattern)을 학습한다.

교차 어텐션은 다중 헤드 어텐션(Multi-Head Attention)을 통해 확장될 수 있으며, 여러 독립적인 어텐션 헤드(Attention Head)가 원천 표현과 대상 표현 사이의 관계를 동시에 평가할 수 있도록 한다. 개별 헤드는 서로 다른 학습된 표현 부분 공간(Learned Representation Subspace)에서 동작하며, 상호 보완적인 의미적 관계(Semantic Relationship), 구조적 관계(Structural Relationship), 공간적 관계(Spatial Relationship), 시간적 관계(Temporal Relationship)를 포착할 수 있다. 각각의 출력은 연결 연산(Concatenation)과 투영(Projection)을 통해 하나의 통합 표현(Unified Representation)으로 변환되며, 서로 다른 연산 영역에 걸쳐 더욱 풍부한 정보 통합을 지원한다.

교차 어텐션은 서로 다른 데이터 모달리티(Data Modality)가 근본적으로 상이한 표현 특성(Representational Characteristic)을 갖기 때문에 멀티모달 학습(Multimodal Learning)에서 특히 중요하다. 텍스트(Text)는 언어적 토큰(Linguistic Token)으로 구성되며, 이미지(Image)는 공간적 특징(Spatial Feature)을 포함하고, 오디오(Audio)는 시간적 신호 패턴(Temporal Signal Pattern)을 포함한다. 교차 어텐션은 하나의 모달리티에서 생성된 표현이 다른 모달리티로부터 정보를 선택적으로 검색할 수 있도록 하며, 동일한 입력 구조나 수동으로 설정된 요소 수준의 대응 관계(Element-Level Correspondence)를 요구하지 않고 의미적 정렬(Semantic Alignment)을 지원한다.

비전-언어 모델(Vision-Language Model, VLM)에서 교차 어텐션은 텍스트 쿼리(Textual Query)를 이미지 또는 비디오 시퀀스(Video Sequence)로부터 추출된 시각적 표현(Visual Representation)과 연결할 수 있다. 이미지에 관한 질문에 답변할 때 언어적 표현(Linguistic Representation)은 관련 시각 영역(Visual Region)이나 객체 특징(Object Feature)에 집중할 수 있다. 반대로 아키텍처가 언어 조건부 인식(Language-Conditioned Perception)을 요구하는 경우, 시각적 표현은 언어적 정보를 검색할 수 있다. 이러한 상호작용은 이미지 캡셔닝(Image Captioning), 시각적 그라운딩(Visual Grounding), 멀티모달 이해(Multimodal Understanding)를 지원한다.

교차 어텐션은 조건부 생성형 인공지능(Conditional Generative Artificial Intelligence)에도 기여한다. 텍스트 조건부 확산 모델(Text-Conditioned Diffusion Model)에서는 중간 이미지 표현(Intermediate Image Representation)이 쿼리 역할을 수행하고, 텍스트 임베딩(Textual Embedding)이 키와 값을 제공할 수 있다. 반복적인 교차 어텐션 연산(Cross-Attention Operation)을 통해 생성 신경망(Generative Neural Network)은 텍스트 지시사항(Textual Instruction)에 포함된 의미적 정보를 이미지 생성 과정(Image Generation Process)에 통합한다. 이러한 메커니즘은 시각적 구성(Visual Composition)의 유연성을 유지하면서 조건부 합성(Conditional Synthesis)을 지원한다.

자율 로봇 공학(Autonomous Robotics)과 체화 인공지능(Embodied Artificial Intelligence)에서 교차 어텐션은 환경 관측 정보(Environmental Observation)를 작업 지시사항(Task Instruction), 과거 상태(Historical State), 행동 표현(Action Representation)과 연결하는 메커니즘을 제공한다. 로봇 정책(Robotic Policy)은 작업 관련 쿼리(Task-Related Query)를 사용하여 센서 표현(Sensor Representation)으로부터 관련 시각적 정보 또는 공간적 정보를 검색할 수 있다. 이러한 정보 통합은 복잡한 물리적 환경(Physical Environment)에서 문맥 의존적 인식(Context-Dependent Perception), 조작(Manipulation), 항법(Navigation), 행동 생성(Action Generation)을 지원한다.

교차 어텐션의 매개변수(Parameter)는 역전파(Backpropagation)를 통해 최적화되며, 투영 행렬과 주변 신경망 구성 요소가 학습 목적 함수(Training Objective)에 따라 공동으로 적응할 수 있도록 한다. 교차 어텐션의 연산 복잡도(Computational Complexity)는 단일 시퀀스 길이의 제곱이 아니라 쿼리 시퀀스 길이(Query Sequence Length)와 원천 시퀀스 길이(Source Sequence Length)의 곱에 의존한다. 따라서 대규모 원천 표현(Large Source Representation)은 상당한 연산 및 메모리 요구사항(Computational and Memory Requirement)을 발생시킬 수 있으며, 이는 효율적 어텐션 알고리즘(Efficient Attention Algorithm)과 표현 압축(Representation Compression) 기술의 개발을 촉진한다.

이러한 장점에도 불구하고 교차 어텐션은 정확한 의미적 정렬, 신뢰할 수 있는 추론(Reliable Reasoning), 효과적인 정보 검색을 보장하지는 않는다. 교차 어텐션의 성능은 표현 품질(Representation Quality), 학습 데이터(Training Data), 아키텍처 설계(Architectural Design), 최적화 조건(Optimization Condition)에 의존한다. 어텐션 가중치(Attention Weight)만으로는 모델의 의사결정(Model Decision)을 완전하게 설명할 수 없다. 이러한 한계와 연산 원리(Computational Principle)를 이해하는 것은 효율적 어텐션 메커니즘(Efficient Attention Mechanism), 트랜스포머 아키텍처(Transformer Architecture), 고도화된 멀티모달 기반 모델(Advanced Multimodal Foundation Model)을 학습하기 위한 개념적 토대(Conceptual Foundation)를 형성한다.

## 14.04 Efficient Attention

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

효율적 어텐션(Efficient Attention)은 기존 어텐션 메커니즘(Attention Mechanism)의 처리 시간(Processing Time), 메모리 사용량(Memory Consumption), 자원 요구사항(Resource Requirement)을 감소시키기 위해 설계된 연산 기술(Computational Technique)의 집합을 의미한다. 표준 어텐션(Standard Attention)은 문맥적 관계(Contextual Relationship)를 모델링하는 강력한 능력을 제공하지만, 입력 시퀀스(Input Sequence)가 길어질수록 연산 비용(Computational Cost)이 급격하게 증가한다. 효율적 어텐션은 어텐션 기반 신경망 아키텍처(Attention-Based Neural Architecture)의 표현 능력을 유지하면서 이러한 한계를 해결하고자 한다.

효율적 어텐션의 주요 개발 동기(Motivation)는 기존 밀집 자기 어텐션(Dense Self-Attention)의 이차 복잡도(Quadratic Complexity)에서 비롯된다. N개의 요소를 포함하는 입력 시퀀스에 대해 표준 자기 어텐션은 N의 제곱에 해당하는 쌍별 관계(Pairwise Relationship)를 평가한다. 표현 차원(Representation Dimension)이 고정되어 있을 때 어텐션 연산과 기존 어텐션 행렬 저장(Attention Matrix Storage)에 필요한 자원은 모두 시퀀스 길이(Sequence Length)의 제곱에 비례하여 증가한다. 이러한 특성은 긴 문서, 비디오, 고해상도 이미지(High-Resolution Image)를 처리할 때 특히 심각한 문제가 된다.

효율적 어텐션 기술은 표준 어텐션의 수학적 동작(Mathematical Behavior)을 유지하는지 또는 연산 구조(Computational Structure)를 변경하는지에 따라 크게 구분할 수 있다. 정확 어텐션 최적화(Exact Attention Optimization)는 어텐션 연산을 근본적으로 변경하지 않으면서 실행 효율성(Execution Efficiency)을 향상시킨다. 근사 어텐션(Approximate Attention)과 구조화된 어텐션(Structured Attention) 방식은 관계를 평가하고 표현하거나 집계하는 방식을 변경하여 연산 복잡도(Computational Complexity)를 감소시키지만, 모델 정확도(Model Accuracy) 측면에서 절충 관계(Trade-Off)가 발생할 수 있다.

희소 어텐션(Sparse Attention)은 가능한 모든 관계를 평가하는 대신 선택된 입력 요소의 부분 집합(Subset)으로 상호작용을 제한함으로써 연산 요구사항(Computational Requirement)을 감소시킨다. 이러한 부분 집합은 사전 정의된 패턴(Predefined Pattern), 학습된 선택 메커니즘(Learned Selection Mechanism), 입력 의존적 기준(Input-Dependent Criterion)을 통해 결정될 수 있다. 평가해야 하는 어텐션 점수(Attention Score)의 개수를 감소시킴으로써 희소 어텐션은 문맥적으로 중요한 정보에 대한 접근성을 유지하면서 신경망이 더욱 긴 시퀀스를 처리할 수 있도록 한다.

국소 어텐션(Local Attention)은 각각의 쿼리(Query)가 사전 정의된 어텐션 윈도우(Attention Window) 내부의 인접 요소(Neighboring Element)와만 상호작용하도록 제한한다. 윈도우 크기(Window Size)가 고정되어 있을 때 연산 복잡도는 시퀀스 길이에 대해 대략 선형적으로 증가한다. 이러한 접근 방식은 자연어(Natural Language), 이미지(Image), 시계열 관측 데이터(Time-Series Observation)와 같이 강한 국소적 의존 관계(Local Dependency)를 나타내는 데이터에 특히 효과적이다. 그러나 멀리 떨어진 요소들 사이의 관계를 포착하기 위해서는 추가적인 메커니즘이 필요할 수 있다.

전역 어텐션(Global Attention)과 국소 어텐션(Local Attention)은 연산 효율성(Computational Efficiency)과 장거리 정보 접근성(Long-Range Information Accessibility) 사이의 균형을 확보하기 위해 결합될 수 있다. 선택된 전역 토큰(Global Token)은 입력 시퀀스의 광범위한 영역과 상호작용하며, 일반 토큰(Ordinary Token)은 주로 인접 요소와 상호작용한다. 롱포머(Longformer)와 빅버드(BigBird) 같은 아키텍처는 모든 입력 요소 쌍 사이의 기존 밀집 상호작용(Dense Interaction)을 요구하지 않으면서 확장된 문맥 처리(Extended Context Processing)를 지원하기 위해 구조화된 어텐션 패턴(Structured Attention Pattern)을 사용한다.

선형 어텐션(Linear Attention)은 특징 차원(Feature Dimension)이 고정된 조건에서 연산 복잡도가 시퀀스 길이에 대해 선형적으로 증가하도록 어텐션 연산을 재구성하고자 한다. 커널 기반 특징 변환(Kernel-Based Feature Transformation)은 전체 어텐션 행렬을 명시적으로 구성하지 않고도 행렬 곱셈 연산(Matrix Multiplication Operation)의 순서를 재구성할 수 있도록 한다. 퍼포머(Performer)와 같은 아키텍처는 무작위 특징 표현(Random Feature Representation)을 사용하여 소프트맥스 어텐션(Softmax Attention)을 근사하지만, 근사 품질(Approximation Quality)과 수치적 안정성(Numerical Stability)은 여전히 중요한 고려사항이다.

저랭크 어텐션(Low-Rank Attention) 접근 방식은 대규모 어텐션 구조를 저차원 근사(Lower-Dimensional Approximation)를 통해 표현할 수 있다는 가능성을 활용한다. 이러한 방식은 모든 쌍별 관계를 직접 처리하는 대신 키 표현(Key Representation)과 값 표현(Value Representation)을 압축하거나 차원이 축소된 구조(Reduced-Dimensional Structure)를 통해 어텐션 행렬을 근사한다. 린포머(Linformer)는 연산 및 메모리 요구사항(Computational and Memory Requirement)을 감소시키기 위해 시퀀스 차원 투영(Sequence-Dimension Projection)을 적용하는 대표적인 아키텍처이다.

플래시 어텐션(FlashAttention)은 하드웨어 인식 알고리즘 설계(Hardware-Aware Algorithm Design)를 통한 정확 어텐션 최적화의 중요한 접근 방식이다. 수학적 어텐션 상호작용(Mathematical Attention Interaction)의 개수를 감소시키는 대신, 플래시 어텐션은 연산을 블록(Block) 단위로 재구성하고 그래픽 처리 장치(Graphics Processing Unit, GPU)의 서로 다른 메모리 계층(Memory Hierarchy) 사이에서 발생하는 데이터 전송(Data Transfer)을 최소화한다. 고대역폭 메모리(High-Bandwidth Memory, HBM)에 전체 어텐션 행렬을 명시적으로 생성하고 저장하는 과정을 제거함으로써 정확한 어텐션 연산 의미(Exact Attention Semantics)를 유지하면서 실행 속도(Execution Speed)와 메모리 효율성(Memory Efficiency)을 향상시킨다.

메모리 효율적 어텐션 구현(Memory-Efficient Attention Implementation)은 타일링(Tiling), 온라인 소프트맥스 연산(Online Softmax Computation), 커널 융합(Kernel Fusion), 역전파(Backpropagation) 과정에서의 선택적 재연산(Selective Recomputation)과 같은 기술을 빈번하게 활용한다. 이러한 기술은 중간 메모리 할당(Intermediate Memory Allocation)을 감소시키고 하드웨어 활용률(Hardware Utilization)을 향상시킨다. 밀집 어텐션(Dense Attention)의 산술 연산 복잡도(Arithmetic Complexity)는 여전히 이차 복잡도를 유지하지만, 최적화된 메모리 접근 패턴(Optimized Memory Access Pattern)은 대규모 모델 학습(Large-Scale Model Training) 및 추론(Inference) 과정에서 실제 성능을 크게 향상시킬 수 있다.

다중 쿼리 어텐션(Multi-Query Attention, MQA)과 그룹화된 쿼리 어텐션(Grouped-Query Attention, GQA)은 독립적인 키 헤드(Key Head)와 값 헤드(Value Head)의 개수를 감소시킴으로써 효율성을 향상시킨다. 다중 쿼리 어텐션은 여러 쿼리 헤드(Query Head)가 하나의 키-값 헤드(Key-Value Head)를 공유하도록 하며, 그룹화된 쿼리 어텐션은 그룹 내부에서 키-값 헤드를 공유하도록 한다. 이러한 아키텍처는 키-값 캐시 저장 공간(Key-Value Cache Storage)과 메모리 대역폭 요구사항(Memory Bandwidth Requirement)을 감소시키므로 자기회귀 언어 모델 추론(Autoregressive Language Model Inference)에서 특히 중요하다.

키-값 캐싱(Key-Value Caching, KV Caching)은 자기회귀 트랜스포머 모델(Autoregressive Transformer Model)을 위한 또 다른 핵심 최적화 기술이다. 이전에 계산된 키와 값 표현은 저장된 후 후속 토큰(Subsequent Token)을 생성할 때 재사용되므로 이전 위치에 대한 중복 투영 연산(Redundant Projection Computation)이 제거된다. 그러나 기존 키-값 캐시(Key-Value Cache)는 문맥 길이(Context Length)가 증가함에 따라 함께 증가하므로, 캐시 양자화(Cache Quantization), 슬라이딩 윈도우 캐싱(Sliding-Window Caching), 과거 표현의 선택적 유지(Selective Retention of Historical Representation)와 같은 추가적인 최적화 기술의 개발을 촉진한다.

효율적 어텐션은 멀티모달 학습(Multimodal Learning), 컴퓨터 비전(Computer Vision), 자율 로봇 공학(Autonomous Robotics), 엣지 인공지능(Edge Artificial Intelligence)에서 점점 더 중요해지고 있다. 고해상도 시각적 관측 정보(High-Resolution Visual Observation), 연속적인 센서 스트림(Continuous Sensor Stream), 광범위한 시간적 이력(Temporal History)은 대량의 입력 토큰(Input Token)을 생성할 수 있다. 효율적 어텐션은 제한된 연산 자원(Computational Budget), 메모리 용량(Memory Capacity), 에너지 소비 한계(Energy Consumption Limit), 실시간 처리 요구사항(Real-Time Processing Requirement) 아래에서 이러한 시스템이 더욱 광범위한 문맥 정보를 통합할 수 있도록 한다.

효율적 어텐션의 효과성(Effectiveness)은 이론적 복잡도(Theoretical Complexity)와 실제 시스템 성능(Practical System Performance)을 모두 사용하여 평가해야 한다. 관련 평가 지표(Evaluation Metric)에는 추론 지연시간(Inference Latency), 학습 처리량(Training Throughput), 최대 메모리 사용량(Peak Memory Consumption), 에너지 효율성(Energy Efficiency), 문맥 길이(Context Length), 작업 정확도(Task Accuracy)가 포함된다. 유리한 점근적 복잡도(Asymptotic Complexity)를 갖는 알고리즘이 반드시 최적화된 밀집 어텐션보다 우수한 성능을 제공하는 것은 아니다. 하드웨어 특성(Hardware Characteristic), 구현 오버헤드(Implementation Overhead), 입력 차원(Input Dimension) 역시 실행 성능에 영향을 미치기 때문이다.

효율적 어텐션은 신경망 아키텍처(Neural Network Architecture)와 실제 인공지능 시스템 공학(Practical AI Systems Engineering)을 연결하는 핵심 기술을 나타낸다. 서로 다른 응용 분야에서는 정확도(Accuracy), 연산 효율성(Computational Efficiency), 문맥 접근성(Contextual Accessibility) 사이에서 서로 다른 균형이 요구되므로, 모든 상황에서 우수한 단일 최적화 전략(Optimization Strategy)은 존재하지 않는다. 이러한 절충 관계를 이해하는 것은 기반 모델(Foundation Model)의 어텐션 메커니즘, 확장 가능한 트랜스포머 아키텍처(Scalable Transformer Architecture), 자원 효율적 지능형 시스템(Resource-Efficient Intelligent System)을 학습하기 위한 개념적 토대(Conceptual Foundation)를 형성한다.

## 14.05 Attention in Foundation Models

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

어텐션 메커니즘(Attention Mechanism)은 현대 기반 모델(Modern Foundation Model)의 핵심적인 연산 기반(Computational Foundation)을 구성한다. 이러한 모델은 다양한 하위 작업(Downstream Task)에 적응할 수 있는 범용 표현(General-Purpose Representation)을 획득하기 위해 대규모 데이터세트(Large-Scale Dataset)를 사용하여 학습된다. 어텐션은 기반 모델이 관련 정보를 동적으로 식별하고 문맥적 관계(Contextual Relationship)를 형성하며 대규모 입력 시퀀스(Input Sequence)에 걸쳐 지식을 통합할 수 있도록 함으로써 유연하고 문맥 의존적인 정보 처리(Context-Dependent Information Processing)를 지원한다.

기반 모델에서 어텐션의 중요성은 기존의 순차적 신경망 아키텍처(Sequential Neural Architecture)와 국소적으로 제한된 신경망 아키텍처(Locally Constrained Neural Architecture)의 여러 한계를 극복할 수 있는 능력에서 비롯된다. 순환 은닉 상태(Recurrent Hidden State) 또는 고정된 수용 영역(Fixed Receptive Field)에만 의존하는 대신, 어텐션은 멀리 떨어진 입력 요소 사이의 직접적인 상호작용(Direct Interaction)을 가능하게 한다. 이러한 능력은 복잡한 의미적 관계(Semantic Relationship), 구조적 관계(Structural Relationship), 공간적 관계(Spatial Relationship), 시간적 관계(Temporal Relationship)를 포착하는 문맥 표현(Contextual Representation)의 구성을 지원한다.

트랜스포머 기반 모델(Transformer-Based Foundation Model)은 주로 자기 어텐션(Self-Attention)을 사용하여 입력 시퀀스 내부의 요소들 사이에 관계를 형성한다. 각각의 토큰(Token)은 학습 가능한 변환(Learnable Transformation)을 통해 쿼리(Query), 키(Key), 값(Value) 표현을 생성한다. 어텐션 가중치(Attention Weight)는 접근 가능한 다른 토큰의 정보가 해당 토큰의 문맥 표현에 어떻게 기여하는지를 결정한다. 여러 계층(Layer)에 걸쳐 반복적으로 수행되는 자기 어텐션 연산(Self-Attention Operation)은 더욱 정교한 정보 통합(Information Integration)과 계층적 표현 학습(Hierarchical Representation Learning)을 가능하게 한다.

다중 헤드 어텐션(Multi-Head Attention)은 여러 어텐션 연산이 서로 다른 관계를 동시에 분석할 수 있도록 함으로써 기반 모델의 표현 능력(Representational Capacity)을 향상시킨다. 개별 어텐션 헤드(Attention Head)는 독립적으로 학습된 표현 부분 공간(Learned Representation Subspace)에서 동작하며, 상호 보완적인 문맥 패턴(Complementary Contextual Pattern)을 포착할 수 있다. 여러 어텐션 출력(Attention Output)을 통합함으로써 기반 모델은 단일 어텐션 분포(Single Attention Distribution)를 사용해서는 포착하기 어려운 다양한 관계를 표현할 수 있다.

대규모 언어 모델(Large Language Model, LLM)에서 어텐션은 문맥적 언어 이해(Contextual Language Understanding)와 자기회귀 텍스트 생성(Autoregressive Text Generation)에서 핵심적인 역할을 수행한다. 디코더 전용 아키텍처(Decoder-Only Architecture)는 각각의 토큰이 자신의 위치와 이전 위치의 정보에만 접근하도록 제한하기 위해 인과적 자기 어텐션(Causal Self-Attention)을 사용한다. 이러한 메커니즘은 언어 모델이 사용 가능한 언어적 문맥(Linguistic Context)을 동적으로 통합하여 일관성 있는 시퀀스(Coherent Sequence)를 생성할 수 있도록 한다. 그러나 신뢰할 수 있는 추론(Reliable Reasoning)과 사실적 정확성(Factual Accuracy)이 본질적으로 보장되는 것은 아니다.

인코더 기반 모델(Encoder-Based Foundation Model)은 일반적으로 양방향 자기 어텐션(Bidirectional Self-Attention)을 사용하여 입력 토큰이 이전 토큰 및 이후 토큰과 상호작용할 수 있도록 한다. 이러한 아키텍처는 문서 분류(Document Classification), 의미적 검색(Semantic Search), 정보 추출(Information Extraction), 언어 이해(Language Understanding)와 같은 응용 분야를 위한 포괄적인 문맥 표현 학습(Contextual Representation Learning)을 지원한다. 인코더-디코더 모델(Encoder-Decoder Model)은 인코딩된 원천 표현(Encoded Source Representation)을 생성된 출력 시퀀스(Output Sequence)와 연결하기 위해 교차 어텐션(Cross-Attention)을 추가적으로 사용한다.

어텐션은 문맥 내 학습(In-Context Learning, ICL)을 위한 중요한 연산 기반도 제공한다. 대규모 언어 모델은 모델 매개변수(Model Parameter)를 변경하지 않고도 입력 시퀀스 내부에 제공된 지시사항(Instruction), 시연(Demonstration), 문맥적 예제(Contextual Example)를 활용하여 출력을 적응적으로 변경할 수 있다. 어텐션은 이러한 문맥 요소(Contextual Element) 사이의 정보 검색(Information Retrieval)과 상호작용을 촉진한다. 그러나 문맥 내 학습은 어텐션, 순방향 신경망(Feedforward Neural Network), 기타 아키텍처 구성 요소(Architectural Component)의 결합된 동작을 통해 형성된다.

비전 기반 모델(Vision Foundation Model)은 이미지와 비디오에서 추출된 공간적 표현(Spatial Representation)으로 어텐션 메커니즘을 확장한다. 비전 트랜스포머(Vision Transformer, ViT)는 이미지를 패치(Image Patch) 단위로 분할하고 이러한 패치를 토큰 임베딩(Token Embedding)으로 변환한다. 자기 어텐션은 공간적으로 분산된 시각적 요소(Spatially Distributed Visual Element) 사이의 관계를 형성하여 모델이 국소적 특징(Local Feature)을 전역적 장면 정보(Global Scene Information)와 통합할 수 있도록 한다. 이러한 능력은 이미지 인식(Image Recognition), 객체 검출(Object Detection), 분할(Segmentation), 시각적 표현 학습(Visual Representation Learning)을 지원한다.

멀티모달 기반 모델(Multimodal Foundation Model)은 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video), 센서 측정값(Sensor Measurement)을 포함하는 서로 다른 데이터 모달리티(Data Modality)에서 비롯된 정보를 통합하기 위해 어텐션을 활용한다. 교차 어텐션은 하나의 모달리티에서 생성된 표현이 다른 모달리티로부터 관련 정보를 검색할 수 있도록 하며, 결합 자기 어텐션(Joint Self-Attention)은 통합된 멀티모달 토큰 시퀀스(Multimodal Token Sequence)를 처리한다. 이러한 메커니즘은 의미적 정렬(Semantic Alignment), 시각적 그라운딩(Visual Grounding), 멀티모달 추론(Multimodal Reasoning), 조건부 생성(Conditional Generation)을 지원한다.

어텐션 메커니즘은 기존의 언어 생성(Language Generation)을 넘어 생성형 기반 모델(Generative Foundation Model)에도 기여한다. 텍스트 조건부 확산 모델(Text-Conditioned Diffusion Model)은 언어적 지시사항(Linguistic Instruction)을 중간 시각적 표현(Intermediate Visual Representation)에 통합하기 위해 교차 어텐션을 사용할 수 있다. 트랜스포머 기반 생성 아키텍처(Transformer-Based Generative Architecture)는 그 대신 텍스트 토큰(Text Token)과 시각적 토큰(Visual Token)을 공동으로 처리할 수 있다. 이러한 접근 방식은 복잡한 멀티모달 콘텐츠(Multimodal Content)를 생성하는 과정에서 문맥적 조건화(Contextual Conditioning)와 정보 통합을 가능하게 한다.

체화 인공지능(Embodied Artificial Intelligence)과 로봇 기반 모델(Robotic Foundation Model)에서 어텐션은 환경 관측 정보(Environmental Observation), 언어 지시사항(Language Instruction), 과거 상태(Historical State), 행동 표현(Action Representation)을 연결한다. 비전-언어-행동 모델(Vision-Language-Action Model, VLA)은 인식 정보(Perceptual Information)를 작업 목표(Task Objective)와 통합하고 문맥 의존적 로봇 행동(Context-Dependent Robotic Action)을 생성하기 위해 어텐션을 활용할 수 있다. 그러나 신뢰할 수 있는 물리적 상호작용(Physical Interaction)을 구현하기 위해서는 적절한 학습 데이터(Training Data), 피드백 메커니즘(Feedback Mechanism), 제어 아키텍처(Control Architecture), 안전 제약 조건(Safety Constraint)이 추가적으로 요구된다.

점점 더 대규모화되는 기반 모델에 어텐션을 확장하는 과정에서는 상당한 연산 및 메모리 문제(Computational and Memory Challenge)가 발생한다. 기존의 밀집 자기 어텐션(Dense Self-Attention)은 표현 차원(Representation Dimension)이 고정되어 있을 때 시퀀스 길이(Sequence Length)에 대해 이차 산술 복잡도(Quadratic Arithmetic Complexity)를 나타낸다. 플래시 어텐션(FlashAttention), 희소 어텐션(Sparse Attention), 슬라이딩 윈도우 어텐션(Sliding-Window Attention)을 포함하는 효율적 어텐션 알고리즘(Efficient Attention Algorithm)은 최적화된 실행(Optimized Execution) 또는 변경된 상호작용 패턴(Modified Interaction Pattern)을 통해 이러한 문제의 다양한 측면을 해결한다.

자기회귀 기반 모델(Autoregressive Foundation Model)은 토큰 생성(Token Generation) 과정에서 이전에 계산된 어텐션 표현을 재사용하기 위해 키-값 캐싱(Key-Value Caching, KV Caching)을 빈번하게 활용한다. 다중 쿼리 어텐션(Multi-Query Attention, MQA)과 그룹화된 쿼리 어텐션(Grouped-Query Attention, GQA)은 여러 쿼리 헤드(Query Head) 사이에서 키-값 표현(Key-Value Representation)을 공유함으로써 캐시 저장 공간(Cache Storage)과 메모리 대역폭 요구사항(Memory Bandwidth Requirement)을 더욱 감소시킨다. 이러한 최적화 기술(Optimization Technique)은 특히 확장된 문맥 윈도우(Extended Context Window)와 제한된 연산 자원(Constrained Computational Resource)을 갖는 환경에서 대규모 모델을 배포할 때 추론 효율성(Inference Efficiency)을 향상시킨다.

강력한 정보 통합 능력에도 불구하고 어텐션은 의미적 이해(Semantic Understanding), 인과적 추론(Causal Reasoning), 정확한 지식 검색(Accurate Knowledge Retrieval)을 본질적으로 보장하지 않는다. 어텐션 가중치는 모델의 의사결정(Model Decision)에 대한 완전한 설명이 아니라 내부 연산 관계(Internal Computational Relationship)를 반영한다. 기반 모델은 필요한 정보가 입력 시퀀스 내부에 존재하는 경우에도 관련 문맥 정보(Relevant Contextual Information)를 간과하거나 위치 편향(Positional Bias)을 나타내거나 잘못된 결론(Incorrect Conclusion)을 생성할 수 있다.

기반 모델에서 어텐션의 효과성(Effectiveness)은 아키텍처 설계(Architectural Design), 학습 목적 함수(Training Objective), 데이터 품질(Data Quality), 위치 표현(Positional Representation), 최적화 전략(Optimization Strategy), 연산 인프라(Computational Infrastructure)에 의존한다. 향후 기술 발전은 더욱 효율적인 문맥 처리(Efficient Contextual Processing), 적응형 정보 선택(Adaptive Information Selection), 외부 메모리 통합(External Memory Integration), 멀티모달 상호작용(Multimodal Interaction)을 지속적으로 탐구하는 방향으로 이루어질 것이다. 따라서 어텐션은 확장 가능한 트랜스포머(Scalable Transformer)와 점차 향상된 능력을 갖추는 범용 인공지능 시스템(General-Purpose Artificial Intelligence System)을 구현하기 위한 핵심적인 아키텍처 기반(Architectural Foundation)을 나타낸다.
