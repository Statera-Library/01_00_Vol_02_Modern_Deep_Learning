**Volume 00.02. Modern Deep Learning**

# 15. Transformers

## 15.00 Transformer Architecture

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

트랜스포머 아키텍처(Transformer Architecture)는 어텐션 기반 정보 처리(Attention-based Information Processing) 방식을 도입하여 현대 딥러닝(Deep Learning)을 혁신한 핵심 신경망 설계(Neural Network Design)이다. 2017년 연구 논문인 "Attention Is All You Need"에서 처음 제안된 트랜스포머는 순환 연산(Recurrent Computation)을 어텐션 메커니즘(Attention Mechanism)으로 대체함으로써 신경망이 시퀀스(Sequence)를 더욱 효율적으로 처리하고, 서로 멀리 떨어진 요소 사이의 복잡한 관계를 학습할 수 있도록 하였다.

순환 신경망(Recurrent Neural Network, RNN), 장단기 기억 네트워크(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU)과 같은 전통적인 시퀀스 모델(Sequence Model)은 정보를 순차적으로 처리한다. 이러한 의존성(Dependency)은 연산 병렬성(Computational Parallelism)을 제한하고 장거리 관계(Long-range Relationship)의 학습을 어렵게 만든다. 트랜스포머는 어텐션을 통해 시퀀스 요소들이 직접 상호작용하도록 함으로써 이러한 한계를 극복하고, 정보 흐름(Information Flow)과 학습 효율성(Training Efficiency)을 크게 향상시킨다.

초기 트랜스포머는 인코더(Encoder)와 디코더(Decoder)라는 두 가지 주요 아키텍처 구성 요소(Architectural Component)로 이루어진다. 인코더는 입력 시퀀스(Input Sequence)를 문맥적 표현(Contextual Representation)으로 변환하며, 디코더는 이러한 표현과 이전에 생성된 요소를 활용하여 출력 시퀀스(Output Sequence)를 생성한다. 두 구성 요소는 모두 여러 개의 신경망 계층(Neural Network Layer)이 적층된 구조를 가지며, 정보를 점진적으로 추출하고 통합하며 변환하여 더욱 정교한 표현을 형성한다.

입력 처리 단계(Input Processing Stage)는 원시 정보(Raw Information)를 토큰(Token)이라고 하는 이산적인 연산 단위(Discrete Computational Unit)로 변환하는 토큰화(Tokenization) 과정에서 시작된다. 자연어 처리(Natural Language Processing, NLP)에서 토큰은 단어(Word), 부분 단어(Subword) 또는 문자(Character)를 나타낼 수 있다. 각 토큰은 임베딩 계층(Embedding Layer)을 통해 연속 벡터(Continuous Vector)로 매핑된다. 이러한 임베딩은 트랜스포머가 의미적 관계(Semantic Relationship)와 문맥적 의존성(Contextual Dependency)을 학습하기 위한 초기 수치 표현(Numerical Representation)을 제공한다.

순환 신경망과 달리 트랜스포머는 입력 요소의 순차적 순서(Sequential Order)를 본질적으로 인식하지 못한다. 따라서 위치 정보(Positional Information)를 아키텍처에 도입해야 한다. 초기 트랜스포머는 정현파 위치 인코딩(Sinusoidal Positional Encoding)을 사용하였으며, 현대적인 구현에서는 학습형 위치 임베딩(Learned Positional Embedding), 상대 위치 표현(Relative Position Representation), 회전 위치 임베딩(Rotary Position Embedding, RoPE) 등을 활용하여 시퀀스 구조(Sequence Structure)를 어텐션 연산(Attention Computation)에 반영한다.

자기 어텐션(Self-Attention)은 트랜스포머 아키텍처의 핵심 연산 메커니즘(Computational Mechanism)이다. 자기 어텐션은 각 토큰이 시퀀스 내의 다른 토큰들과 어떠한 관계를 가지는지 평가할 수 있도록 한다. 인접한 요소에만 의존하는 대신, 자기 어텐션은 접근 가능한 전체 문맥(Context)에서 관련 정보를 동적으로 집계(Dynamic Aggregation)하여 문맥적 표현을 구성한다. 이러한 메커니즘은 지역적 패턴(Local Pattern)과 장거리 의존성(Long-range Dependency)을 모두 학습할 수 있도록 지원한다.

자기 어텐션 메커니즘은 쿼리(Query), 키(Key), 값(Value)이라고 하는 세 가지 학습된 벡터 표현(Vector Representation)을 통해 동작한다. 쿼리는 요청하는 정보를 나타내고, 키는 일치 여부를 판단할 수 있는 정보를 표현하며, 값은 실제로 집계되는 정보를 포함한다. 이러한 표현은 입력 임베딩(Input Embedding)에 학습 가능한 선형 투영(Trainable Linear Projection)을 적용하여 생성되며, 신경망이 시퀀스 요소 사이의 작업별 관계(Task-specific Relationship)를 학습할 수 있도록 한다.

스케일드 내적 어텐션(Scaled Dot-Product Attention)은 쿼리 벡터(Query Vector)와 키 벡터(Key Vector)의 내적(Dot Product)을 사용하여 적합도 점수(Compatibility Score)를 계산한다. 이러한 점수는 수치적 안정성(Numerical Stability)을 유지하기 위해 키 벡터 차원(Key Dimension)의 제곱근(Square Root)으로 나누어지며, 소프트맥스 함수(Softmax Function)를 통해 정규화(Normalization)된다. 생성된 어텐션 가중치(Attention Weight)는 각 값 벡터(Value Vector)가 출력 표현(Output Representation)에 얼마나 기여하는지를 결정하여 문맥 의존적 정보 선택(Context-dependent Information Selection)을 가능하게 한다.

다중 헤드 어텐션(Multi-Head Attention)은 여러 개의 어텐션 연산을 병렬(Parallel)로 수행함으로써 이러한 메커니즘을 확장한다. 각각의 어텐션 헤드(Attention Head)는 독립적인 쿼리, 키, 값 투영(Projection)을 학습하여 동일한 시퀀스 내에서 서로 다른 관계를 포착할 수 있도록 한다. 일부 헤드는 구문적 구조(Syntactic Structure)에 반응할 수 있으며, 다른 헤드는 의미적 연관성(Semantic Association), 위치 관계(Positional Relationship) 또는 학습 목표(Learning Objective)와 관련된 의존성을 포착할 수 있다.

각 트랜스포머 계층(Transformer Layer)은 모든 토큰의 표현을 독립적으로 변환하는 위치별 순방향 신경망(Position-wise Feedforward Neural Network, FFN)을 포함한다. 이러한 신경망은 일반적으로 비선형 활성화 함수(Nonlinear Activation Function)를 사이에 둔 선형 변환(Linear Transformation)으로 구성된다. 현대적인 아키텍처에서는 표현 능력(Representational Capacity)과 연산 효과성(Computational Effectiveness)을 향상시키기 위해 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)이나 SwiGLU와 같은 게이트 기반 활성화 메커니즘(Gated Activation Mechanism)을 빈번하게 활용한다.

잔차 연결(Residual Connection)과 정규화 메커니즘(Normalization Mechanism)은 트랜스포머 계층의 필수 구성 요소이다. 잔차 연결은 하위 계층(Sublayer)의 입력을 변환된 출력에 더함으로써 기존 정보를 보존한다. 계층 정규화(Layer Normalization)는 활성화 분포(Activation Distribution)를 안정화하고 안정적인 기울기 전파(Gradient Propagation)를 지원한다. 현대 트랜스포머는 심층 신경망(Deep Neural Network)의 학습 안정성(Training Stability)을 향상시키기 위해 사전 정규화(Pre-Normalization) 또는 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)를 빈번하게 사용한다.

어텐션 마스킹(Attention Masking)은 어떠한 시퀀스 요소들이 서로 정보를 교환할 수 있는지를 제어한다. 인코더 아키텍처(Encoder Architecture)는 일반적으로 양방향 어텐션(Bidirectional Attention)을 사용하여 토큰이 주변 문맥에 접근할 수 있도록 한다. 자기회귀 디코더 아키텍처(Autoregressive Decoder Architecture)는 토큰이 미래 위치(Future Position)의 정보에 접근하지 못하도록 인과적 마스크(Causal Mask)를 적용한다. 또한 패딩 마스크(Padding Mask)는 배치 처리(Batch Processing) 과정에서 인위적으로 추가된 패딩 토큰(Padding Token)이 문맥적 표현에 영향을 미치지 않도록 한다.

인코더-디코더 트랜스포머(Encoder-Decoder Transformer)는 아키텍처 구성 요소 사이에서 정보를 전달하기 위한 메커니즘으로 교차 어텐션(Cross-Attention)을 도입한다. 교차 어텐션 과정에서 쿼리는 디코더 표현(Decoder Representation)으로부터 생성되며, 키와 값은 인코더 출력(Encoder Output)으로부터 생성된다. 이러한 구성은 디코더가 출력을 생성하는 동안 관련 입력 정보를 선택적으로 검색(Selective Retrieval)할 수 있도록 하며, 특히 시퀀스 변환 작업(Sequence Transformation Task)에서 높은 효과성을 제공한다.

현대 트랜스포머 아키텍처는 일반적으로 인코더 전용(Encoder-only), 디코더 전용(Decoder-only), 인코더-디코더(Encoder-Decoder) 구성으로 구분된다. 인코더 전용 모델은 문맥적 표현 학습(Contextual Representation Learning)과 이해 작업(Understanding Task)에 특화되어 있다. 디코더 전용 모델은 자기회귀 생성(Autoregressive Generation)을 지원하며, 인코더-디코더 모델은 조건부 시퀀스 변환(Conditional Sequence Transformation)을 수행한다. 이러한 구성은 기본적인 연산 원리(Computational Principle)를 공유하지만, 정보 흐름과 어텐션 구조(Attention Structure)에서 차이를 가진다.

다양한 장점에도 불구하고 기존의 자기 어텐션은 시퀀스 길이(Sequence Length)에 따라 제곱으로 증가하는 연산 복잡도(Computational Complexity)를 발생시킨다. 따라서 긴 시퀀스(Long Sequence)는 연산 요구량(Computational Requirement)과 메모리 사용량(Memory Consumption)을 증가시킨다. 효율적 어텐션 알고리즘(Efficient Attention Algorithm), 희소 어텐션 패턴(Sparse Attention Pattern), 그룹화 쿼리 어텐션(Grouped-Query Attention, GQA), 키-값 캐싱(Key-Value Caching, KV Caching)은 서로 다른 연산 병목 현상(Computational Bottleneck)을 해결하여 다양한 배포 환경(Deployment Environment)에서 더욱 실용적인 학습(Training)과 추론(Inference)을 지원한다.

트랜스포머 아키텍처는 자연어 처리(Natural Language Processing), 컴퓨터 비전(Computer Vision), 음성 인식(Speech Recognition), 멀티모달 학습(Multimodal Learning), 로봇 지능(Robotic Intelligence)을 위한 통합 연산 기반(Unified Computational Foundation)을 제공한다. 모듈형 구조(Modular Structure)는 아키텍처 확장(Architectural Scaling), 전이 학습(Transfer Learning), 기반 모델 개발(Foundation Model Development)을 지원한다. 트랜스포머는 문맥적 어텐션(Contextual Attention), 비선형 변환(Nonlinear Transformation), 계층적 표현 학습(Hierarchical Representation Learning)을 결합함으로써 현대 인공지능(Artificial Intelligence)을 위한 범용적인 프레임워크(Versatile Framework)로 자리 잡았다.

## 15.01 Encoder Models

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

인코더 모델(Encoder Model)은 입력 정보를 풍부한 문맥적 표현(Contextual Representation)으로 변환하도록 설계된 트랜스포머 프레임워크(Transformer Framework)의 주요 아키텍처 유형(Architectural Category)이다. 주로 순차적 출력(Sequential Output)을 생성하는 생성형 아키텍처(Generative Architecture)와 달리, 인코더 모델은 입력 데이터로부터 의미적 정보(Semantic Meaning), 구조적 관계(Structural Relationship), 문맥적 의존성(Contextual Dependency)을 추출하는 데 집중한다. 이러한 표현은 다양한 이해(Understanding), 분류(Classification), 검색(Retrieval), 분석(Analysis) 작업을 지원한다.

트랜스포머 인코더 모델(Transformer Encoder Model)의 근본적인 특징은 양방향 정보 처리(Bidirectional Information Processing)이다. 각 입력 토큰(Input Token)은 시퀀스(Sequence) 내에서 상대적 위치(Relative Position)와 관계없이 접근 가능한 다른 토큰에 어텐션(Attention)을 적용할 수 있다. 이러한 능력은 인코더가 앞선 정보와 이후의 정보를 모두 활용하여 개별 요소를 해석할 수 있도록 하며, 표현 학습(Representation Learning)에 특히 유용한 포괄적인 문맥 이해(Contextual Understanding)를 제공한다.

인코딩 과정(Encoding Process)은 토큰화(Tokenization) 또는 특징 추출(Feature Extraction)을 통해 원시 입력 데이터(Raw Input Data)를 연산 단위(Computational Unit)로 변환하는 것에서 시작된다. 자연어 처리(Natural Language Processing, NLP)에서는 텍스트 정보를 토큰으로 분할하고 연속적인 임베딩 벡터(Embedding Vector)로 매핑한다. 시퀀스 순서(Sequence Order)를 보존하기 위해 위치 정보(Positional Information)가 이러한 표현에 통합되며, 이를 통해 인코더는 서로 다른 구조적 위치와 문맥적 위치에 등장하는 동일한 토큰을 구분할 수 있다.

트랜스포머 인코더(Transformer Encoder)는 여러 개의 인코더 계층(Encoder Layer)이 적층된 구조로 구성되며, 각 계층은 다중 헤드 자기 어텐션(Multi-Head Self-Attention) 메커니즘과 위치별 순방향 신경망(Position-wise Feedforward Neural Network)을 포함한다. 잔차 연결(Residual Connection)과 정규화 연산(Normalization Operation)은 정보 보존(Information Preservation)과 안정적인 최적화(Stable Optimization)를 지원한다. 표현이 연속적인 계층을 통과하면서 인코더는 초기 임베딩을 점진적으로 더욱 문맥화되고 추상화된 특징 표현(Feature Representation)으로 변환한다.

다중 헤드 자기 어텐션(Multi-Head Self-Attention)은 학습된 쿼리(Query), 키(Key), 값(Value) 투영(Projection)을 통해 인코더 모델이 입력 요소 사이의 관계를 평가할 수 있도록 한다. 여러 어텐션 헤드(Attention Head)는 서로 다른 표현 부분 공간(Representational Subspace)을 독립적으로 처리하여 아키텍처가 다양한 문맥적 관계(Contextual Relationship)를 동시에 포착할 수 있도록 한다. 이러한 헤드의 결합된 출력은 의미적 연관성(Semantic Association), 구조적 의존성(Structural Dependency), 전역 정보 패턴(Global Information Pattern)에 대한 더욱 풍부한 표현을 제공한다.

각 인코더 계층 내부의 순방향 신경망(Feedforward Neural Network, FFN)은 개별 토큰 표현(Token Representation)에 비선형 변환(Nonlinear Transformation)을 수행한다. 자기 어텐션(Self-Attention)이 토큰 사이의 정보 교환(Information Exchange)을 촉진하는 반면, 순방향 신경망은 각 토큰과 관련된 특징을 독립적으로 정제한다. 이러한 상호 보완적 구성(Complementary Arrangement)은 인코더 모델이 문맥 정보를 통합하는 동시에 신경망 계층 전반에 걸쳐 더욱 풍부한 표현 능력을 갖춘 내부 표현(Internal Representation)을 형성할 수 있도록 한다.

트랜스포머 기반 양방향 인코더 표현(Bidirectional Encoder Representations from Transformers, BERT)은 인코더 전용 아키텍처(Encoder-only Architecture)의 대표적인 초기 사례이다. BERT는 양방향 문맥 정보(Bidirectional Contextual Information)를 활용한 대규모 사전 학습(Large-scale Pretraining)이 자연어 이해(Natural Language Understanding, NLU)를 크게 향상시킬 수 있음을 입증하였다. 초기 학습 프레임워크(Training Framework)는 마스크 언어 모델링(Masked Language Modeling)과 다음 문장 예측(Next Sentence Prediction)을 결합하여 신경망이 대규모 비라벨링 텍스트 데이터(Unlabeled Text Data)로부터 문맥적 표현을 학습할 수 있도록 한다.

마스크 언어 모델링(Masked Language Modeling, MLM)은 트랜스포머 인코더에서 널리 사용되는 자기지도 학습 목표(Self-Supervised Learning Objective)이다. 학습 과정에서 선택된 입력 토큰은 마스킹(Masking)되거나 다른 방식으로 변경되며, 모델은 주변 문맥(Surrounding Context)을 활용하여 원래 토큰을 복원하도록 학습한다. 이러한 학습 목표는 수동으로 주석이 지정된 학습 데이터셋(Manually Annotated Training Dataset) 없이도 인코더가 언어적 구조(Linguistic Structure), 의미적 연관성(Semantic Association), 문맥적 의존성을 습득할 수 있도록 유도한다.

여러 인코더 아키텍처(Encoder Architecture)는 BERT가 확립한 기본 원리를 확장한다. RoBERTa는 개선된 학습 전략(Training Strategy)과 더욱 대규모의 데이터셋(Dataset)을 통해 사전 학습을 향상시키며, ALBERT는 임베딩 분해(Embedding Factorization)와 파라미터 공유(Parameter Sharing)를 통해 필요한 파라미터 수를 감소시킨다. DeBERTa는 내용 정보(Content Information)와 위치 정보(Positional Information)를 구분하는 분리형 어텐션 메커니즘(Disentangled Attention Mechanism)을 도입하여 아키텍처 개선(Architectural Refinement)이 문맥적 표현 학습을 향상시킬 수 있음을 보여준다.

인코더 모델은 토큰 수준(Token Level)과 시퀀스 수준(Sequence Level)에서 표현을 생성한다. 토큰 수준 표현(Token-level Representation)은 개별 입력 요소와 관련된 문맥 정보를 보존하여 개체명 인식(Named Entity Recognition, NER)과 시퀀스 라벨링(Sequence Labeling) 등의 작업을 지원한다. 시퀀스 수준 표현(Sequence-level Representation)은 특수 분류 토큰(Special Classification Token) 또는 풀링 연산(Pooling Operation)을 통해 여러 토큰의 정보를 집계하며, 분류(Classification), 유사도 추정(Similarity Estimation), 의미 기반 검색(Semantic Retrieval)을 지원한다.

의미적 임베딩 생성(Semantic Embedding Generation)은 트랜스포머 인코더 모델의 중요한 응용 분야이다. 인코더는 문장(Sentence), 문서(Document) 또는 기타 입력 구조(Input Structure)를 고정 차원 벡터(Fixed-dimensional Vector)로 변환함으로써 연속적인 표현 공간(Continuous Representation Space)에서 유사도 비교(Similarity Comparison)를 가능하게 한다. 대조 학습(Contrastive Learning)과 특화된 미세 조정 목표(Fine-tuning Objective)는 임베딩 거리(Embedding Distance)와 의미적 관계 사이의 정렬(Alignment)을 향상시켜 효과적인 정보 검색 시스템(Information Retrieval System)을 지원한다.

트랜스포머 인코더는 컴퓨터 비전(Computer Vision)을 위한 강력한 기반도 제공한다. 비전 트랜스포머(Vision Transformer, ViT)는 이미지를 패치(Image Patch)로 분할하고, 이러한 패치를 임베딩 벡터로 변환한 후 적층된 인코더 계층을 통해 처리한다. 자기 어텐션은 시각적 요소(Visual Element)가 서로 다른 공간 영역(Spatial Region)에 걸쳐 상호작용할 수 있도록 하며, 신경망이 기존 합성곱 연산(Convolutional Operation)의 지역적 수용 영역(Local Receptive Field)을 넘어 전역 이미지 구조(Global Image Structure)와 관계를 포착할 수 있도록 한다.

멀티모달 인코더 아키텍처(Multimodal Encoder Architecture)는 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video), 센서 정보(Sensor Information)에 걸쳐 문맥적 표현 학습을 확장한다. 모달리티별 인코더(Modality-specific Encoder)는 이질적인 입력(Heterogeneous Input)을 상호 호환 가능한 표현 공간(Compatible Representation Space)으로 변환할 수 있으며, 공동 인코더(Joint Encoder)는 여러 정보 소스를 통합할 수 있다. 이러한 능력은 교차 모달 검색(Cross-modal Retrieval), 멀티모달 이해(Multimodal Understanding), 환경 인지(Environmental Perception), 다양한 감각 입력을 활용하여 동작하는 지능형 로봇 시스템(Intelligent Robotic System)을 지원한다.

사전 학습된 인코더 모델(Pretrained Encoder Model)은 일반적으로 전이 학습(Transfer Learning)을 통해 다운스트림 응용 분야(Downstream Application)에 적용된다. 미세 조정(Fine-tuning)은 작업별 데이터셋(Task-specific Dataset)을 활용하여 사전 학습된 파라미터를 수정하는 반면, 특징 추출(Feature Extraction)은 기존 인코더를 유지하면서 추가적인 예측 계층(Prediction Layer)을 학습시킨다. 어댑터(Adapter)와 저순위 적응(Low-Rank Adaptation, LoRA)을 포함하는 파라미터 효율적 적응 방법(Parameter-efficient Adaptation Method)은 가치 있는 사전 학습 표현을 보존하면서 연산 요구량(Computational Requirement)을 더욱 감소시킨다.

표현 학습 측면의 다양한 장점에도 불구하고, 기존 트랜스포머 인코더는 제곱 어텐션 복잡도(Quadratic Attention Complexity)와 관련된 연산상의 한계(Computational Limitation)에 직면한다. 입력 시퀀스 길이(Input Sequence Length)가 증가하면 어텐션 연산량(Attention Computation)과 메모리 요구량(Memory Requirement)이 크게 증가한다. 희소 어텐션(Sparse Attention), 지역 어텐션(Local Attention), 효율적 어텐션 구현(Efficient Attention Implementation), 모델 압축(Model Compression), 최적화된 추론 기술(Optimized Inference Technique)은 대규모 환경과 자원 제약 환경(Resource-constrained Environment)에서 이러한 한계를 해결하는 데 기여한다.

인코더 모델은 복잡한 입력 정보를 재사용 가능한 연산 표현(Reusable Computational Representation)으로 변환하기 때문에 현대 인공지능 시스템(Artificial Intelligence System)의 필수 구성 요소이다. 양방향 문맥 처리(Bidirectional Contextual Processing), 모듈형 아키텍처(Modular Architecture), 자기지도 학습(Self-Supervised Learning)과의 호환성은 자연어 이해부터 산업용 인지(Industrial Perception)에 이르기까지 다양한 응용 분야를 지원한다. 이러한 특성은 인코더 모델을 기반 모델(Foundation Model), 멀티모달 지능(Multimodal Intelligence), 고도화된 표현 학습(Advanced Representation Learning)을 위한 핵심 구성 요소(Fundamental Building Block)로 자리매김하게 한다.

## 15.02 Decoder Models

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

디코더 모델(Decoder Model)은 기존의 문맥 정보(Contextual Information)로부터 구조화된 출력 시퀀스(Structured Output Sequence)를 생성하도록 설계된 트랜스포머 프레임워크(Transformer Framework)의 주요 아키텍처 유형(Architectural Category)이다. 주로 표현 학습(Representation Learning)과 입력 이해(Input Understanding)에 집중하는 인코더 모델(Encoder Model)과 달리, 디코더 모델은 순차적 예측(Sequential Prediction)과 콘텐츠 생성(Content Generation)을 강조한다. 이러한 아키텍처는 대규모 언어 모델(Large Language Model, LLM), 생성형 인공지능(Generative AI), 자율 의사결정 시스템(Autonomous Decision-making System)을 위한 연산 기반(Computational Foundation)을 제공한다.

트랜스포머 디코더 모델(Transformer Decoder Model)의 근본적인 특징은 자기회귀 정보 처리(Autoregressive Information Processing)이다. 자기회귀 생성(Autoregressive Generation)은 이전에 제공된 토큰(Token)과 문맥적 표현(Contextual Representation)을 기반으로 다음 토큰을 예측한다. 이러한 과정은 가능한 출력에 대한 조건부 확률 분포(Conditional Probability Distribution)를 형성하며, 모델이 새로운 요소를 반복적으로 예측하고 기존 문맥(Context)에 통합함으로써 일관성 있는 시퀀스(Coherent Sequence)를 생성할 수 있도록 한다.

트랜스포머 디코더(Transformer Decoder)는 일반적으로 마스크된 다중 헤드 자기 어텐션(Masked Multi-Head Self-Attention) 메커니즘, 위치별 순방향 신경망(Position-wise Feedforward Neural Network), 잔차 연결(Residual Connection), 정규화 연산(Normalization Operation)을 포함하는 여러 개의 신경망 계층(Neural Network Layer)이 적층된 구조로 구성된다. 인코더-디코더 아키텍처(Encoder-Decoder Architecture)에서 디코더 계층은 추가적으로 교차 어텐션(Cross-Attention) 메커니즘을 포함한다. 이러한 구성 요소들은 문맥 정보를 순차적 출력 예측(Sequential Output Prediction)에 적합한 표현으로 변환한다.

인과적 자기 어텐션(Causal Self-Attention)은 자기회귀 트랜스포머 디코더(Autoregressive Transformer Decoder)를 정의하는 핵심 연산 메커니즘(Computational Mechanism)이다. 기존 인코더 모델에서 사용되는 양방향 자기 어텐션(Bidirectional Self-Attention)과 달리, 인과적 자기 어텐션은 각 토큰이 현재 위치와 이전 위치의 정보에만 접근하도록 제한한다. 이러한 제약은 미래 토큰(Future Token)으로부터의 정보 누출(Information Leakage)을 방지하는 인과적 어텐션 마스크(Causal Attention Mask)를 통해 구현되며, 자기회귀 생성에 필요한 순차적 의존성(Sequential Dependency)을 보존한다.

입력 처리 단계(Input Processing Stage)는 토큰을 연속적인 임베딩 벡터(Embedding Vector)로 변환하고 위치 정보(Positional Information)를 통합한다. 학습형 위치 임베딩(Learned Positional Embedding), 상대 위치 표현(Relative Positional Representation), 회전 위치 임베딩(Rotary Position Embedding, RoPE)은 디코더 모델이 시퀀스 순서(Sequence Order)와 위치 관계(Positional Relationship)를 인식할 수 있도록 한다. 이러한 표현은 연속적인 디코더 계층(Decoder Layer)을 통과하면서 문맥적 의존성(Contextual Dependency)과 점진적으로 추상화된 의미적 특징(Semantic Feature)을 형성한다.

다중 헤드 자기 어텐션(Multi-Head Self-Attention)은 디코더 모델이 접근 가능한 문맥 내에서 다양한 관계를 포착할 수 있도록 한다. 각각의 어텐션 헤드(Attention Head)는 독립적인 쿼리(Query), 키(Key), 값(Value) 투영(Projection)을 수행하여 아키텍처가 서로 다른 문맥적 패턴(Contextual Pattern)을 식별할 수 있도록 한다. 결합된 어텐션 출력(Attention Output)은 언어적 구조(Linguistic Structure), 의미적 관계(Semantic Relationship), 과거 정보에 대한 의존성(Historical Dependency), 작업별 문맥 요구사항(Task-specific Contextual Requirement)과 관련된 정보를 통합한다.

위치별 순방향 신경망(Position-wise Feedforward Neural Network)은 개별 토큰 표현(Token Representation)에 독립적으로 비선형 변환(Nonlinear Transformation)을 적용함으로써 어텐션 메커니즘(Attention Mechanism)을 보완한다. 현대 디코더 아키텍처는 가우시안 오차 선형 유닛(Gaussian Error Linear Unit, GELU)과 같은 활성화 함수(Activation Function) 및 SwiGLU와 같은 게이트 기반 메커니즘(Gated Mechanism)을 빈번하게 활용한다. 잔차 연결(Residual Connection)과 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)를 포함하는 정규화 방법은 깊게 적층된 디코더 계층 전반에서 안정적인 기울기 전파(Gradient Propagation)와 효과적인 최적화(Optimization)를 지원한다.

디코더 전용 트랜스포머 아키텍처(Decoder-only Transformer Architecture)는 별도의 인코더 구성 요소를 제거하고 문맥 처리(Contextual Processing)와 출력 생성(Output Generation)을 위해 인과적 자기 어텐션에 의존한다. 생성형 사전 학습 트랜스포머(Generative Pretrained Transformer, GPT) 계열은 이러한 아키텍처 접근 방식의 대표적인 사례이다. 입력 지시문(Input Instruction), 문맥 정보(Contextual Information), 생성된 출력(Generated Output)은 하나의 통합된 토큰 시퀀스(Unified Token Sequence) 내에서 표현되며, 이를 통해 전체 생성 모델링 프레임워크(Generative Modeling Framework)가 단순화된다.

다음 토큰 예측(Next-token Prediction)은 많은 디코더 전용 모델에서 사용되는 주요 자기지도 학습 목표(Self-Supervised Learning Objective)이다. 사전 학습(Pretraining) 과정에서 신경망은 대규모 데이터셋(Large-scale Dataset)에 포함된 선행 문맥 정보를 기반으로 후속 토큰을 예측하도록 학습한다. 교차 엔트로피 손실(Cross-Entropy Loss)과 기울기 기반 최적화(Gradient-based Optimization)를 통해 예측 오차(Prediction Error)를 최소화함으로써 디코더 모델은 통계적 규칙성(Statistical Regularity), 언어적 구조(Linguistic Structure), 의미적 연관성(Semantic Association), 작업 관련 패턴(Task-relevant Pattern)을 습득한다.

자기회귀 추론(Autoregressive Inference)은 순차적으로 진행되지만, 디코더 모델은 학습 과정에서 여러 토큰 위치(Token Position)를 동시에 처리할 수 있다. 인과적 어텐션 마스크(Causal Attention Mask)는 신경망이 예측을 병렬적으로 계산하는 동안 각 위치가 허용된 문맥 정보에만 접근하도록 보장한다. 이러한 아키텍처 특성(Architectural Property)은 대규모 모델 학습(Large-scale Model Training) 과정에서 그래픽 처리 장치(Graphics Processing Unit, GPU)와 특화된 인공지능 가속기(Specialized AI Accelerator)를 효율적으로 활용할 수 있도록 한다.

추론(Inference) 과정에서 디코더는 어휘 투영 계층(Vocabulary Projection Layer)을 통해 로짓(Logit)이라고 하는 출력 점수 벡터(Output Score Vector)를 생성한다. 이러한 점수는 소프트맥스 함수(Softmax Function)를 사용하여 확률 분포(Probability Distribution)로 변환될 수 있다. 탐욕적 디코딩(Greedy Decoding), 온도 스케일링(Temperature Scaling), 상위 K개 샘플링(Top-k Sampling), 핵심 확률 질량 샘플링(Nucleus Sampling), 빔 탐색(Beam Search)과 같은 생성 전략(Generation Strategy)은 응용 분야의 요구사항에 따라 생성된 시퀀스의 다양성(Diversity), 일관성(Consistency), 예측 가능성(Predictability)에 영향을 미친다.

키-값 캐싱(Key-Value Caching, KV Caching)은 자기회귀 트랜스포머 디코더를 위한 핵심 추론 최적화 기술(Inference Optimization Technique)이다. 이전에 계산된 키와 값 표현(Key and Value Representation)을 저장하고 이후 생성 단계에서 재사용함으로써 앞선 토큰에 대한 중복 연산(Redundant Computation)을 방지한다. 캐싱(Caching)은 생성 효율성(Generation Efficiency)을 향상시키지만, 문맥 길이(Context Length), 배치 크기(Batch Size), 신경망 깊이(Network Depth), 키-값 어텐션 헤드(Key-Value Attention Head)의 수가 증가함에 따라 메모리 요구량(Memory Requirement)도 증가한다.

현대 디코더 아키텍처는 키-값 캐시 요구량(Key-Value Cache Requirement)을 감소시키고 추론 효율성(Inference Efficiency)을 향상시키기 위해 다중 쿼리 어텐션(Multi-Query Attention, MQA)과 그룹화 쿼리 어텐션(Grouped-Query Attention, GQA)을 활용한다. 이러한 접근 방식은 여러 쿼리 헤드(Query Head)가 키와 값 표현을 공유할 수 있도록 한다. 효율적인 어텐션 커널(Efficient Attention Kernel), 양자화(Quantization), 최적화된 메모리 관리(Optimized Memory Management)와 결합함으로써 클라우드 인프라(Cloud Infrastructure)와 자원 제약 연산 환경(Resource-constrained Computing Environment) 전반에서 실용적인 배포(Deployment)를 지원한다.

디코더 모델은 자연어 생성(Natural Language Generation)을 넘어 컴퓨터 비전(Computer Vision), 음성 합성(Speech Synthesis), 소프트웨어 개발(Software Development), 멀티모달 지능(Multimodal Intelligence), 로보틱스(Robotics) 분야로 확장된다. 비전-언어-행동 아키텍처(Vision-Language-Action Architecture, VLA)는 자기회귀 디코더를 활용하여 시각적 관측(Visual Observation)과 언어 지시문(Language Instruction)을 조건으로 행동 토큰(Action Token)을 생성할 수 있다. 이러한 응용 사례는 순차적 생성 메커니즘(Sequential Generation Mechanism)이 연산 지능(Computational Intelligence)과 물리적 환경(Physical Environment) 사이의 상호작용을 어떻게 지원할 수 있는지를 보여준다.

다양한 생성 능력(Generative Capability)에도 불구하고 디코더 모델은 연산 복잡도(Computational Complexity), 순차적 추론 지연시간(Sequential Inference Latency), 제한된 문맥 윈도우(Finite Context Window), 신뢰성이 부족한 출력 생성(Unreliable Output Generation)과 관련된 한계에 직면한다. 통계적 예측(Statistical Prediction)은 사실적 정확성(Factual Accuracy), 논리적 일관성(Logical Consistency), 물리적 실현 가능성(Physical Feasibility)을 본질적으로 보장하지 않는다. 검색 증강(Retrieval Augmentation), 외부 도구 통합(External Tool Integration), 제약 기반 디코딩(Constrained Decoding), 검증 메커니즘(Verification Mechanism), 정렬 기술(Alignment Technique)은 이러한 한계를 해결하는 데 기여할 수 있다.

디코더 모델은 현대 생성형 인공지능(Generative Artificial Intelligence)을 위한 핵심 아키텍처 프레임워크(Foundational Architectural Framework)를 구성한다. 인과적 어텐션(Causal Attention), 자기회귀 예측(Autoregressive Prediction), 계층적 표현 학습(Hierarchical Representation Learning), 확장 가능한 신경망 연산(Scalable Neural Computation)의 결합은 다양한 정보 영역(Information Domain)에 걸쳐 유연한 생성(Flexible Generation)을 가능하게 한다. 아키텍처 효율성(Architectural Efficiency), 학습 방법론(Training Methodology), 추론 최적화(Inference Optimization)의 지속적인 발전은 더욱 높은 역량을 갖춘 기반 모델(Foundation Model)과 지능형 자율 시스템(Intelligent Autonomous System)의 개발을 지원한다.

## 15.03 Encoder Decoder Models

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

인코더-디코더 모델(Encoder-Decoder Model)은 입력 시퀀스(Input Sequence)를 의미 있는 출력 시퀀스(Output Sequence)로 변환하도록 설계된 트랜스포머 프레임워크(Transformer Framework)의 핵심 아키텍처 구성(Architectural Configuration)이다. 문맥적 표현 학습(Contextual Representation Learning)과 조건부 생성(Conditional Generation)을 결합함으로써 이러한 모델은 입력 이해(Input Understanding)와 출력 생성(Output Production) 사이의 구조적 관계(Structured Relationship)를 형성한다. 이러한 아키텍처는 서로 다른 정보 영역(Information Domain) 사이의 변환을 포함하는 작업에서 특히 효과적이다.

인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 서로 다른 연산 책임(Computational Responsibility)을 가지는 두 개의 상호 연결된 신경망 구성 요소(Neural Network Component)로 이루어진다. 인코더(Encoder)는 입력 정보를 처리하고 문맥적 표현(Contextual Representation)을 구성하며, 디코더(Decoder)는 이러한 표현을 조건으로 출력 시퀀스를 생성한다. 이러한 기능적 분리(Functional Separation)는 아키텍처가 서로 다른 길이(Length), 구조(Structure), 의미적 특성(Semantic Characteristic)을 가지는 입력 및 출력 시퀀스를 처리할 수 있도록 한다.

인코더 구성 요소(Encoder Component)는 일반적으로 양방향 자기 어텐션(Bidirectional Self-Attention) 메커니즘과 위치별 순방향 신경망(Position-wise Feedforward Neural Network)을 포함하는 여러 개의 트랜스포머 계층(Transformer Layer)이 적층된 구조로 구성된다. 각 입력 토큰(Input Token)은 문맥 정보(Contextual Information)를 획득하기 위해 접근 가능한 다른 토큰들과 상호작용한다. 연속적인 변환(Successive Transformation)을 통해 인코더는 의미적 관계(Semantic Relationship), 구조적 의존성(Structural Dependency), 전역 입력 특성(Global Input Characteristic)을 포착하는 점진적으로 추상화된 표현(Abstract Representation)을 형성한다.

디코더 구성 요소(Decoder Component)는 인과적 자기 어텐션(Causal Self-Attention), 교차 어텐션(Cross-Attention), 순방향 신경망(Feedforward Neural Network)을 포함하는 적층된 트랜스포머 계층으로 구성된다. 인과적 자기 어텐션은 디코더가 미래 정보(Future Information)에 접근하지 않고 이전에 제공된 출력 토큰(Output Token)을 처리할 수 있도록 한다. 교차 어텐션은 인코더 표현(Encoder Representation)과의 연결을 형성하여 디코더가 전체 생성 과정(Generation Process)에서 관련 입력 정보를 검색할 수 있도록 한다.

교차 어텐션(Cross-Attention)은 인코더와 디코더 구성 요소를 연결하는 핵심 메커니즘(Defining Mechanism)이다. 교차 어텐션 과정에서 쿼리 벡터(Query Vector)는 디코더 표현(Decoder Representation)으로부터 생성되며, 키 벡터(Key Vector)와 값 벡터(Value Vector)는 인코더 출력(Encoder Output)으로부터 생성된다. 이러한 구성은 각 디코더 위치(Decoder Position)가 현재의 생성 요구사항(Generation Requirement)과 이전에 생성된 문맥 정보를 기반으로 인코딩된 입력 시퀀스(Encoded Input Sequence)에서 관련 정보를 선택적으로 집계(Selective Aggregation)할 수 있도록 한다.

입력 및 출력 처리 파이프라인(Input and Output Processing Pipeline)은 일반적으로 독립적이거나 공유된 토큰화 전략(Tokenization Strategy), 임베딩 계층(Embedding Layer), 위치 표현(Positional Representation)을 활용한다. 입력 임베딩(Input Embedding)은 인코더에 원본 정보(Source Information)의 수치적 표현(Numerical Representation)을 제공하며, 출력 임베딩(Output Embedding)은 이전에 제공된 목표 토큰(Target Token)을 표현한다. 위치 인코딩(Positional Encoding)은 시퀀스 구조(Sequence Structure)를 보존하고 두 아키텍처 구성 요소가 순서(Ordering)와 위치 의존성(Positional Dependency)을 인식할 수 있도록 한다.

조건부 시퀀스 생성(Conditional Sequence Generation)은 주어진 입력 시퀀스에 대한 출력 시퀀스의 확률 분포(Probability Distribution)를 형성한다. 디코더는 정보를 독립적으로 생성하는 대신, 인코딩된 입력 표현(Encoded Input Representation)과 선행 출력 토큰(Preceding Output Token)을 모두 활용하여 다음 출력 토큰을 예측한다. 이러한 확률적 정식화(Probabilistic Formulation)는 모델이 명시적인 변환 규칙(Explicit Transformation Rule) 없이도 원본 정보와 목표 시퀀스(Target Sequence) 사이의 복잡한 매핑(Complex Mapping)을 학습할 수 있도록 한다.

지도 학습(Supervised Learning) 과정에서 인코더-디코더 모델은 일반적으로 정답 목표 토큰(Ground-truth Target Token)을 디코더 입력(Decoder Input)으로 제공하는 교사 강요(Teacher Forcing) 방식을 활용한다. 디코더는 후속 목표 토큰을 예측하며, 교차 엔트로피 손실(Cross-Entropy Loss)은 예측된 확률 분포(Predicted Distribution)와 기대 출력(Expected Output) 사이의 차이를 측정한다. 역전파(Backpropagation)는 두 구성 요소 전체의 파라미터(Parameter)를 갱신하여 인코더와 디코더가 상호 보완적인 표현(Complementary Representation)과 생성 능력(Generation Capability)을 형성할 수 있도록 한다.

추론(Inference) 과정에서 인코더는 일반적으로 입력 시퀀스를 한 번 처리하고 생성된 문맥적 표현을 디코더가 활용할 수 있도록 제공한다. 이후 디코더는 시퀀스 종료 토큰(End-of-Sequence Token, EOS) 또는 다른 종료 조건(Termination Condition)에 도달할 때까지 자기회귀 방식(Autoregressive Method)으로 출력 토큰을 생성한다. 키-값 캐싱(Key-Value Caching, KV Caching)은 중복 연산(Redundant Computation)을 감소시키며, 빔 탐색(Beam Search)과 샘플링(Sampling) 등의 디코딩 전략(Decoding Strategy)은 출력 품질(Output Quality), 다양성(Diversity), 생성 효율성(Generation Efficiency)에 영향을 미친다.

초기 트랜스포머 아키텍처(Original Transformer Architecture)는 신경망 기계 번역(Neural Machine Translation, NMT)에서 인코더-디코더 모델의 효과성을 입증하였다. 인코더는 원본 언어 문장(Source-language Sentence)의 의미와 구조를 표현하며, 디코더는 이에 대응하는 목표 언어 문장(Target-language Sentence)을 생성한다. 교차 어텐션은 원본 요소(Source Element)와 목표 요소(Target Element) 사이의 동적 정렬(Dynamic Alignment)을 지원하여 문법적 차이(Grammatical Difference), 가변적인 문장 길이(Variable Sentence Length), 복잡한 언어적 변환(Linguistic Transformation)을 처리할 수 있도록 한다.

텍스트-텍스트 전이 트랜스포머(Text-to-Text Transfer Transformer, T5)는 다양한 자연어 처리(Natural Language Processing, NLP) 작업을 통합된 텍스트-텍스트 프레임워크(Unified Text-to-Text Framework) 내에서 표현함으로써 인코더-디코더 아키텍처를 확장한다. 분류(Classification), 번역(Translation), 요약(Summarization), 질의응답(Question Answering)은 조건부 텍스트 생성 문제(Conditional Text Generation Problem)로 정식화된다. 이러한 접근 방식은 공통 아키텍처(Common Architecture)와 학습 방법론(Training Methodology)이 적절하게 구조화된 텍스트 입력 및 출력을 통해 다양한 작업을 지원할 수 있음을 보여준다.

양방향 및 자기회귀 트랜스포머(Bidirectional and Auto-Regressive Transformers, BART)는 잡음 제거 사전 학습 목표(Denoising Pretraining Objective)를 통해 양방향 인코딩(Bidirectional Encoding)과 자기회귀 디코딩(Autoregressive Decoding)을 결합한다. 사전 학습(Pretraining) 과정에서 입력 텍스트는 선택된 잡음 변환(Noise Transformation)을 통해 손상되며, 모델은 원본 시퀀스(Original Sequence)를 복원하도록 학습한다. 이러한 접근 방식은 문맥 이해 능력(Contextual Understanding Capability)과 생성 능력을 형성하여 아키텍처가 특히 요약 작업과 텍스트 복원 작업(Text Reconstruction Task)에 적합하도록 한다.

인코더-디코더 아키텍처는 인코더와 디코더가 서로 다른 정보 모달리티(Information Modality)에서 동작하도록 함으로써 멀티모달 학습(Multimodal Learning)을 지원한다. 이미지 인코더(Image Encoder)는 언어 디코더(Language Decoder)의 생성 조건으로 활용되는 시각적 표현(Visual Representation)을 추출할 수 있으며, 오디오 인코더(Audio Encoder)는 텍스트 생성(Text Generation)을 위한 음향 표현(Acoustic Representation)을 제공할 수 있다. 이와 유사한 구성은 이미지 캡셔닝(Image Captioning), 음성 인식(Speech Recognition), 문서 이해(Document Understanding), 교차 모달 정보 변환(Cross-modal Information Transformation)을 지원한다.

피지컬 인공지능(Physical AI)과 로보틱스(Robotics) 분야에서 인코더-디코더 아키텍처는 환경 관측 정보(Environmental Observation)를 구조화된 행동(Structured Action) 또는 제어 시퀀스(Control Sequence)로 변환할 수 있다. 인코더는 시각적 관측(Visual Observation), 센서 측정값(Sensor Measurement), 언어 지시문(Language Instruction)을 처리하며, 디코더는 작업 계획(Task Plan), 행동 토큰(Action Token), 궤적 표현(Trajectory Representation)을 생성한다. 신뢰성 있는 배포(Reliable Deployment)를 위해서는 생성된 출력의 운용 가능성(Operational Feasibility)을 보장하기 위한 물리적 제약조건(Physical Constraint), 안전성 검증(Safety Validation), 피드백 메커니즘(Feedback Mechanism)이 추가적으로 요구된다.

다양한 유연성(Flexibility)에도 불구하고 인코더-디코더 모델은 독립적인 신경망 구성 요소를 유지하고 교차 어텐션을 수행하는 과정에서 추가적인 연산 및 메모리 요구량(Computational and Memory Requirement)을 발생시킨다. 긴 입력 시퀀스(Long Input Sequence)는 인코더 처리 비용(Encoder Processing Cost)을 증가시키며, 확장된 출력 시퀀스(Extended Output Sequence)는 자기회귀 디코딩 지연시간(Autoregressive Decoding Latency)을 증가시킨다. 효율적 어텐션 메커니즘(Efficient Attention Mechanism), 파라미터 공유(Parameter Sharing), 모델 압축(Model Compression), 최적화된 캐싱(Optimized Caching)은 자원 제약 환경(Resource-constrained Environment)에서 성능을 향상시키는 데 기여한다.

인코더-디코더 모델은 조건부 생성(Conditional Generation), 시퀀스 변환(Sequence Transformation), 멀티모달 지능(Multimodal Intelligence)을 위한 범용적인 기반(Versatile Foundation)을 제공한다. 입력 표현(Input Representation)과 출력 생성(Output Generation) 사이의 명시적 분리(Explicit Separation)는 원본 정보와 목표 정보가 상당히 다른 특성을 가지는 경우 아키텍처 측면의 장점(Architectural Advantage)을 제공한다. 문맥적 인코딩(Contextual Encoding), 교차 어텐션(Cross-Attention), 순차적 디코딩(Sequential Decoding)을 통합함으로써 이러한 모델은 광범위한 트랜스포머 생태계(Transformer Ecosystem)에서 중요한 핵심 구성 요소(Fundamental Building Block)로 자리 잡고 있다.

## 15.04 Scaling Transformers

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

트랜스포머 확장(Scaling Transformers)은 모델의 능력을 향상시키기 위해 트랜스포머 아키텍처(Transformer Architecture), 학습 데이터셋(Training Dataset), 연산 자원(Computational Resource)을 체계적으로 확장하는 것을 의미한다. 트랜스포머의 모듈형 구조(Modular Structure)는 신경망이 상대적으로 작은 모델에서 수십억 개의 파라미터(Parameter)를 포함하는 대규모 기반 모델(Large-scale Foundation Model)로 성장할 수 있도록 한다. 이러한 확장성(Scalability)은 언어 처리(Language Processing), 멀티모달 지능(Multimodal Intelligence), 생성형 인공지능(Generative AI)의 발전을 이끄는 핵심 원동력이 되었다.

아키텍처 확장(Architectural Scaling)은 트랜스포머 계층(Transformer Layer)의 수, 은닉 표현 차원(Hidden Representation Dimension), 어텐션 헤드(Attention Head)의 수, 순방향 신경망 차원(Feedforward Network Dimension)을 증가시키는 것을 포함한다. 신경망 깊이(Network Depth)의 증가는 정보에 대한 더욱 많은 연속적 변환(Successive Transformation)을 가능하게 하며, 신경망 너비(Network Width)의 증가는 표현 능력(Representational Capacity)을 확장한다. 대규모 신경망은 추가적인 연산 요구량(Computational Requirement)과 최적화 과제(Optimization Challenge)를 발생시키므로 이러한 아키텍처 차원은 신중하게 균형을 이루어야 한다.

모델 확장 법칙(Model Scaling Law)은 모델 크기(Model Size), 학습 데이터셋 크기(Training Dataset Size), 연산 비용(Computational Expenditure), 예측 성능(Predictive Performance) 사이의 경험적 관계(Empirical Relationship)를 설명한다. 연구 결과에 따르면 조사된 범위 내에서 이러한 자원이 증가할수록 학습 손실(Training Loss)은 대체로 근사적인 멱법칙 관계(Power-law Relationship)에 따라 감소한다. 이러한 관계는 높은 비용이 요구되는 학습 실험(Training Experiment)을 수행하기 전에 성능 향상(Performance Improvement)을 추정하고 연산 자원을 할당하기 위한 실용적인 지침을 제공한다.

효과적인 트랜스포머 확장(Effective Transformer Scaling)을 위해서는 파라미터 수(Parameter Count)와 학습 데이터 규모(Training Data Volume) 사이의 적절한 균형이 요구된다. 충분한 학습 데이터 없이 모델 파라미터만 증가시키면 잠재적 능력(Potential Capability)을 충분히 발휘하지 못하는 학습 부족 모델(Undertrained Model)이 생성될 수 있다. 연산 최적 학습 전략(Compute-optimal Training Strategy)은 가용 연산 자원을 모델 용량(Model Capacity)과 학습 토큰(Training Token) 사이에 적절하게 배분하여 제한된 연산 예산(Computational Budget) 내에서 학습 효율성(Learning Efficiency)을 향상시키는 것을 목표로 한다.

데이터 확장(Data Scaling)은 학습 정보의 양(Quantity), 다양성(Diversity), 품질(Quality)을 확대하는 것을 포함한다. 대규모 트랜스포머 모델은 다양한 언어적 구조(Linguistic Structure), 의미적 관계(Semantic Relationship), 시각적 패턴(Visual Pattern), 도메인 특화 지식(Domain-specific Knowledge)에 노출됨으로써 학습상의 이점을 얻는다. 데이터 규모의 증가만으로 일반화(Generalization) 또는 다운스트림 성능(Downstream Performance)의 향상이 반드시 보장되는 것은 아니므로 데이터 필터링(Data Filtering), 중복 제거(Deduplication), 품질 평가(Quality Assessment), 균형 잡힌 데이터셋 구성(Balanced Dataset Composition)이 필수적이다.

연산 확장(Computational Scaling)은 현대 하드웨어 가속기(Hardware Accelerator)의 병렬 처리 능력(Parallel Processing Capability)에 크게 의존한다. 그래픽 처리 장치(Graphics Processing Unit, GPU)와 텐서 처리 장치(Tensor Processing Unit, TPU)는 트랜스포머 연산의 대부분을 차지하는 행렬 곱셈 연산(Matrix Multiplication Operation)을 효율적으로 수행한다. 고대역폭 메모리(High-Bandwidth Memory, HBM), 최적화된 수치 정밀도(Optimized Numerical Precision), 고속 인터커넥트(High-speed Interconnect)는 분산 연산 인프라(Distributed Computing Infrastructure) 전반에서 더욱 대규모의 모델을 학습할 수 있도록 한다.

분산 학습 전략(Distributed Training Strategy)은 개별 처리 장치(Processing Device)의 연산 및 메모리 한계(Computational and Memory Limitation)를 해결한다. 데이터 병렬성(Data Parallelism)은 학습 샘플(Training Sample)을 여러 장치에 분산시키며, 텐서 병렬성(Tensor Parallelism)은 개별 수학적 연산(Mathematical Operation)을 분할한다. 파이프라인 병렬성(Pipeline Parallelism)은 연속적인 신경망 계층을 여러 장치에 분산시켜 단일 가속기의 메모리 용량(Memory Capacity)을 초과하는 모델도 협조적 실행(Coordinated Execution)을 통해 학습할 수 있도록 한다.

트랜스포머 아키텍처의 깊이와 너비가 증가함에 따라 학습 안정성(Training Stability)은 더욱 중요해진다. 부적절한 초기화(Poor Initialization), 불안정한 활성화 분포(Unstable Activation Distribution), 과도한 기울기 크기(Excessive Gradient Magnitude)는 최적화(Optimization) 과정을 방해할 수 있다. 사전 정규화(Pre-Normalization), 학습률 웜업(Learning Rate Warmup), 기울기 클리핑(Gradient Clipping), 적응형 최적화(Adaptive Optimization), 신중하게 설계된 잔차 연결(Residual Connection)과 같은 기술은 대규모 학습 과정 전반에서 안정적인 정보 전파(Stable Information Propagation)를 유지하는 데 기여한다.

메모리 효율성(Memory Efficiency)은 트랜스포머 확장에서 고려해야 하는 또 다른 핵심 요소이다. 모델 파라미터(Model Parameter), 기울기(Gradient), 옵티마이저 상태(Optimizer State), 중간 활성화 값(Intermediate Activation)은 학습 과정에서 상당한 메모리를 소비한다. 혼합 정밀도 연산(Mixed-Precision Computation), 활성화 체크포인팅(Activation Checkpointing), 옵티마이저 상태 분할(Optimizer State Partitioning), 완전 샤딩 데이터 병렬성(Fully Sharded Data Parallelism, FSDP)은 메모리 요구량(Memory Requirement)을 감소시켜 가용 하드웨어 제약조건(Hardware Constraint) 내에서 더욱 대규모의 모델과 긴 시퀀스를 처리할 수 있도록 한다.

문맥 길이 확장(Context Length Scaling)은 트랜스포머 모델이 단일 연산 시퀀스(Computational Sequence) 내에서 처리할 수 있는 정보의 양을 확대한다. 더욱 긴 문맥 윈도우(Context Window)는 문서 이해(Document Understanding), 장시간 대화(Extended Conversation), 복잡한 추론 작업(Complex Reasoning Task), 멀티모달 정보 통합(Multimodal Information Integration)을 지원한다. 그러나 기존의 밀집 자기 어텐션(Dense Self-Attention)은 시퀀스 길이(Sequence Length)에 대해 제곱으로 증가하는 연산 복잡도(Quadratic Computational Complexity)를 발생시키므로 장문맥 처리(Long-context Processing)에 상당한 기술적 과제를 초래한다.

효율적 어텐션 메커니즘(Efficient Attention Mechanism)은 시퀀스 길이 증가와 관련된 다양한 연산 병목 현상(Computational Bottleneck)을 해결한다. 플래시 어텐션(FlashAttention)은 하드웨어 인식형 어텐션 연산(Hardware-aware Attention Computation)을 통해 메모리 트래픽(Memory Traffic)을 감소시키며, 희소 어텐션(Sparse Attention)과 슬라이딩 윈도우 어텐션(Sliding-window Attention)은 시퀀스 요소 사이의 상호작용을 제한한다. 그룹화 쿼리 어텐션(Grouped-Query Attention, GQA)은 키-값 표현 요구량(Key-Value Representation Requirement)을 감소시켜 모델 깊이를 반드시 줄이지 않고도 자기회귀 추론(Autoregressive Inference) 과정의 메모리 효율성을 향상시킨다.

전문가 혼합 아키텍처(Mixture-of-Experts Architecture, MoE)는 트랜스포머 신경망 내부에 조건부 연산(Conditional Computation)을 도입함으로써 대안적인 확장 전략(Alternative Scaling Strategy)을 제공한다. 각 입력 토큰에 대해 모든 모델 파라미터를 활성화하는 대신, 라우팅 메커니즘(Routing Mechanism)이 특화된 전문가 신경망(Specialized Expert Network)의 일부를 선택한다. 이러한 접근 방식은 활성 연산량(Active Computation)을 제한하면서 전체 파라미터 용량(Total Parameter Capacity)을 증가시키지만, 전문가 부하 균형(Expert Load Balancing)과 분산 통신(Distributed Communication)은 추가적인 엔지니어링 과제(Engineering Challenge)를 발생시킨다.

추론 확장(Inference Scaling)은 학습 과정에서 발생하는 문제와는 다른 기술적 과제를 제시한다. 대규모 트랜스포머 모델은 생성 과정에서 상당한 메모리 대역폭(Memory Bandwidth), 파라미터 저장 공간(Parameter Storage), 키-값 캐시 용량(Key-Value Cache Capacity)을 요구한다. 양자화(Quantization), 연속 배치 처리(Continuous Batching), 추측 디코딩(Speculative Decoding), 최적화된 어텐션 커널(Optimized Attention Kernel), 분산 추론(Distributed Inference)은 처리량(Throughput)을 향상시키고 지연시간(Latency)을 감소시켜 클라우드 및 엣지 컴퓨팅 환경(Cloud and Edge Computing Environment) 전반에서 실용적인 배포(Deployment)를 지원한다.

트랜스포머 규모의 증가는 다양한 응용 분야에서 표현 품질(Representation Quality), 문맥 이해(Contextual Understanding), 작업 적응성(Task Adaptability), 일반화 능력(Generalization Capability)을 향상시킬 수 있다. 모델 용량과 학습 자원이 증가함에 따라 일부 능력이 더욱 뚜렷하게 나타날 수 있지만, 관찰되는 창발성(Emergence)은 평가 방법(Evaluation Method)에 따라 달라질 수 있다. 더욱 대규모의 모델이 사실적 정확성(Factual Accuracy), 신뢰성 있는 추론(Reliable Reasoning), 강건성(Robustness), 인간의 목표와의 정렬(Alignment with Human Objectives)을 본질적으로 보장하는 것은 아니다.

트랜스포머 확장은 경제적(Economic), 환경적(Environmental), 운영적(Operational) 고려사항도 발생시킨다. 대규모 학습(Large-scale Training)은 연산 인프라(Computing Infrastructure), 전기 에너지(Electrical Energy), 냉각 시스템(Cooling System), 데이터 엔지니어링(Data Engineering)에 상당한 투자를 요구한다. 따라서 지속 가능한 개발(Sustainable Development)은 성능 향상과 연산 비용(Computational Expenditure), 배포 요구사항(Deployment Requirement), 자원 가용성(Resource Availability), 대규모 모델이 제공하는 실질적 가치(Practical Value) 사이의 균형을 유지하는 데 의존한다.

확장 가능한 트랜스포머(Scalable Transformer)의 미래 발전은 모델 용량과 함께 연산 효율성(Computational Efficiency)을 점차 강조하는 방향으로 진행되고 있다. 아키텍처 혁신(Architectural Innovation), 개선된 학습 목표(Improved Training Objective), 고품질 데이터셋(High-quality Dataset), 특화 가속기(Specialized Accelerator), 효율적인 추론 전략(Efficient Inference Strategy)은 이러한 발전 방향에 종합적으로 기여한다. 효과적인 확장은 단순히 파라미터 증가(Parameter Growth)에만 의존하는 것이 아니라, 가용 연산 자원 대비 지능(Intelligence)과 실용적 유용성(Practical Utility)을 극대화하는 것을 목표로 한다.

## 15.05 Transformer Ecosystem

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

트랜스포머 생태계(Transformer Ecosystem)는 어텐션 기반 신경망(Attention-based Neural Network)을 중심으로 발전해 온 아키텍처(Architecture), 사전 학습 모델(Pretrained Model), 소프트웨어 프레임워크(Software Framework), 연산 인프라(Computational Infrastructure), 응용 기술(Application Technology)을 포괄한다. 2017년 초기 트랜스포머 아키텍처(Original Transformer Architecture)가 도입된 이후, 이러한 생태계는 자연어 처리(Natural Language Processing)를 넘어 컴퓨터 비전(Computer Vision), 음성 처리(Speech Processing), 멀티모달 지능(Multimodal Intelligence), 과학적 컴퓨팅(Scientific Computing), 자율 로봇 시스템(Autonomous Robotic System)으로 확장되었다.

트랜스포머 생태계의 아키텍처 다양성(Architectural Diversity)은 인코더 전용(Encoder-only), 디코더 전용(Decoder-only), 인코더-디코더(Encoder-Decoder) 모델이라는 세 가지 기본 구성(Fundamental Configuration)에서 비롯된다. 인코더 전용 아키텍처는 문맥적 표현 학습(Contextual Representation Learning)을 강조하며, 디코더 전용 아키텍처는 자기회귀 생성(Autoregressive Generation)에 특화되어 있고, 인코더-디코더 아키텍처는 조건부 시퀀스 변환(Conditional Sequence Transformation)을 지원한다. 이러한 구성은 다양한 인공지능 응용 분야(Artificial Intelligence Application)에 상호 보완적인 능력(Complementary Capability)을 제공한다.

BERT, RoBERTa, ALBERT, DeBERTa와 같은 인코더 기반 모델(Encoder-based Model)은 문맥 이해(Contextual Understanding)와 의미적 표현 학습(Semantic Representation Learning)을 위한 중요한 기반을 확립하였다. 이러한 모델의 양방향 어텐션 메커니즘(Bidirectional Attention Mechanism)은 텍스트 분류(Text Classification), 정보 검색(Information Retrieval), 의미적 유사도 추정(Semantic Similarity Estimation), 지식 추출(Knowledge Extraction)을 지원한다. 트랜스포머 인코더로부터 파생된 특화 임베딩 모델(Specialized Embedding Model)은 현대 검색 시스템(Search System)과 지식 관리 시스템(Knowledge Management System)의 핵심 구성 요소도 제공한다.

GPT, Llama, Mistral, Qwen, Gemma 모델 계열을 포함하는 디코더 기반 아키텍처(Decoder-based Architecture)는 생성형 인공지능(Generative AI)의 능력을 크게 확장하였다. 대규모 자기회귀 사전 학습(Large-scale Autoregressive Pretraining)을 통해 이러한 모델은 언어적 패턴(Linguistic Pattern), 문맥적 연관성(Contextual Association), 적응 가능한 생성 능력(Adaptable Generation Capability)을 습득한다. 지시문 미세 조정(Instruction Tuning)과 정렬 기술(Alignment Technique)은 대화형 어시스턴트(Interactive Assistant), 소프트웨어 개발(Software Development), 자동화된 작업 흐름(Automated Workflow)에 대한 적용 가능성을 더욱 확대한다.

T5와 BART와 같은 인코더-디코더 모델(Encoder-Decoder Model)은 문맥적 인코딩(Contextual Encoding)과 조건부 생성(Conditional Generation)을 결합하는 방식의 효과성을 보여준다. 입력 이해(Input Understanding)와 출력 생성(Output Production) 사이의 아키텍처적 분리(Architectural Separation)는 기계 번역(Machine Translation), 문서 요약(Document Summarization), 질의응답(Question Answering), 정보 변환(Information Transformation)을 지원한다. 이와 유사한 원리는 음성 인식(Speech Recognition)과 이미지 캡셔닝(Image Captioning)을 포함하여 서로 다른 입력 및 출력 모달리티(Input and Output Modality)를 활용하는 응용 분야로 확장되었다.

트랜스포머 생태계는 비전 트랜스포머(Vision Transformer, ViT), 스윈 트랜스포머(Swin Transformer), 검출 트랜스포머(Detection Transformer, DETR)와 같은 아키텍처를 통해 컴퓨터 비전(Computer Vision) 분야로도 크게 확장되었다. 이러한 모델은 이미지 패치(Image Patch), 계층적 특징(Hierarchical Feature), 객체 쿼리(Object Query)를 통해 시각적 정보(Visual Information)를 표현한다. 어텐션 기반 시각 처리(Attention-based Visual Processing)는 전역 관계 모델링(Global Relationship Modeling)을 가능하게 하며, 인식(Recognition), 검출(Detection), 분할(Segmentation)을 위한 기존 합성곱 아키텍처(Convolutional Architecture)의 대안적 접근 방식을 제공한다.

멀티모달 트랜스포머(Multimodal Transformer)는 텍스트(Text), 이미지(Image), 오디오(Audio), 비디오(Video), 센서 측정값(Sensor Measurement)을 포함하는 이질적인 정보 소스(Heterogeneous Information Source)를 통합한다. CLIP과 같은 아키텍처는 교차 모달 표현 정렬(Cross-modal Representation Alignment)을 보여주며, 비전-언어 모델(Vision-Language Model, VLM)은 시각적 이해(Visual Understanding)와 언어 생성(Language Generation)을 결합한다. 이러한 발전은 복잡한 환경(Complex Environment)을 해석하고 문맥적으로 적절한 응답(Contextually Relevant Response)을 생성할 수 있는 시스템을 위한 연산 기반(Computational Foundation)을 확립한다.

기반 모델(Foundation Model)은 현대 트랜스포머 생태계의 핵심 구성 요소를 형성한다. 대규모 사전 학습(Large-scale Pretraining)은 다양한 다운스트림 응용 분야(Downstream Application)에 적용할 수 있는 재사용 가능한 표현(Reusable Representation)과 생성 능력(Generative Capability)을 제공한다. 전이 학습(Transfer Learning), 지시문 미세 조정(Instruction Tuning), 프롬프트 기반 적응(Prompt-based Adaptation), 파라미터 효율적 미세 조정(Parameter-Efficient Fine-Tuning, PEFT)은 조직이 전체 모델을 처음부터 반복적으로 학습하지 않고도 특화된 인공지능 시스템(Specialized AI System)을 개발할 수 있도록 한다.

오픈소스 소프트웨어 프레임워크(Open-source Software Framework)는 트랜스포머 기술의 개발(Development)과 접근성(Accessibility)을 가속화하였다. PyTorch, TensorFlow, JAX는 모델 구현(Model Implementation)과 최적화(Optimization)를 위한 기본적인 연산 환경(Computational Environment)을 제공한다. 허깅 페이스 트랜스포머(Hugging Face Transformers)는 사전 학습 아키텍처(Pretrained Architecture), 토크나이저(Tokenizer), 학습 작업 흐름(Training Workflow), 모델 배포(Model Distribution)를 위한 표준화된 인터페이스(Standardized Interface)를 제공함으로써 엔지니어링 진입 장벽(Engineering Barrier)을 낮추고 재현 가능한 연구(Reproducible Research)를 지원한다.

대규모 학습 프레임워크(Large-scale Training Framework)는 분산 연산(Distributed Computation)과 메모리 관리(Memory Management) 문제를 해결함으로써 트랜스포머 생태계를 확장한다. DeepSpeed, Megatron-LM, 완전 샤딩 데이터 병렬성(Fully Sharded Data Parallel, FSDP)과 같은 기술은 모델 분할(Model Partitioning), 옵티마이저 상태 분산(Optimizer State Distribution), 협조적 가속기 실행(Coordinated Accelerator Execution)을 지원한다. 이러한 능력은 연구자와 조직이 개별 하드웨어 장치(Hardware Device)의 연산 용량(Computational Capacity)을 초과하는 트랜스포머 모델을 학습할 수 있도록 한다.

추론 프레임워크(Inference Framework)는 트랜스포머 생태계의 또 다른 핵심 계층(Essential Layer)을 구성한다. vLLM, TensorRT-LLM, llama.cpp, ONNX Runtime과 같은 기술은 서로 다른 하드웨어 환경(Hardware Environment)에서 최적화된 모델 실행(Optimized Model Execution)을 지원한다. 연속 배치 처리(Continuous Batching), 양자화(Quantization), 효율적인 어텐션 커널(Efficient Attention Kernel), 키-값 캐시 관리(Key-Value Cache Management)는 연산 효율성(Computational Efficiency)을 향상시키고 추론 지연시간(Inference Latency)을 감소시키며, 클라우드 및 엣지 인프라(Cloud and Edge Infrastructure) 전반에서 모델 배포(Deployment)를 용이하게 한다.

검색 증강 생성(Retrieval-Augmented Generation, RAG)은 생성 모델(Generative Model)을 외부 정보 저장소(External Information Repository)와 연결함으로써 트랜스포머의 능력을 확장한다. 임베딩 모델(Embedding Model), 벡터 데이터베이스(Vector Database), 검색 알고리즘(Retrieval Algorithm), 재순위화 메커니즘(Reranking Mechanism)은 추론 과정에서 관련 문맥 정보(Relevant Contextual Information)를 종합적으로 제공한다. 이러한 아키텍처는 모델 파라미터(Model Parameter) 내부에만 저장된 지식에 대한 의존성을 감소시키고, 더욱 적응 가능하고(Adaptable), 추적 가능하며(Traceable), 도메인에 특화된(Domain-specific) 응용 시스템을 지원한다.

에이전트형 인공지능(Agentic AI)은 외부 도구(External Tool), 메모리 시스템(Memory System), 계획 메커니즘(Planning Mechanism), 실행 환경(Execution Environment)과의 통합을 통해 트랜스포머 생태계를 확장한다. 트랜스포머 기반 언어 모델(Transformer-based Language Model)은 지시문(Instruction)을 해석하고, 작업 계획(Task Plan)을 생성하며, 소프트웨어 함수(Software Function)를 호출하고, 중간 결과(Intermediate Result)를 평가할 수 있다. 신뢰성 있는 에이전트형 시스템(Reliable Agentic System)을 구현하기 위해서는 실행 제약조건(Execution Constraint), 상태 관리(State Management), 검증 메커니즘(Verification Mechanism), 적절한 인간 감독(Human Oversight)이 추가적으로 요구된다.

피지컬 인공지능(Physical AI)과 로보틱스(Robotics) 분야에서 트랜스포머 아키텍처는 환경 인지(Environmental Perception), 멀티모달 센서 융합(Multimodal Sensor Fusion), 작업 계획(Task Planning), 행동 생성(Action Generation)을 지원한다. 비전-언어-행동 모델(Vision-Language-Action Model, VLA)은 시각적 관측(Visual Observation)과 언어 지시문(Linguistic Instruction)을 로봇 행동(Robotic Behavior)과 연결한다. 기존 제어 시스템(Conventional Control System), 안전 메커니즘(Safety Mechanism), 실시간 연산 인프라(Real-time Computing Infrastructure)와의 통합은 어텐션 기반 지능(Attention-based Intelligence)이 물리적 의사결정 과정(Physical Decision-making Process)에 참여할 수 있도록 한다.

확장되는 트랜스포머 생태계는 연산 비용(Computational Expenditure), 모델 신뢰성(Model Reliability), 데이터 거버넌스(Data Governance), 보안(Security), 상호운용성(Interoperability)과 관련된 과제도 발생시킨다. 이러한 문제를 해결하기 위해서는 표준화된 평가 방법(Standardized Evaluation Method), 책임 있는 배포 관행(Responsible Deployment Practice), 모델 모니터링(Model Monitoring), 투명한 문서화(Transparent Documentation)가 필요하다. 오픈소스 생태계(Open-source Ecosystem)와 독점형 생태계(Proprietary Ecosystem)는 접근성(Accessibility), 사용자 맞춤화(Customization), 운영 제어(Operational Control), 유지보수 책임(Maintenance Responsibility) 측면에서 서로 다른 절충 관계(Trade-off)를 제공한다.

미래의 트랜스포머 생태계는 효율적인 아키텍처(Efficient Architecture), 특화 기반 모델(Specialized Foundation Model), 멀티모달 표현(Multimodal Representation), 외부 지식 시스템(External Knowledge System), 자율 실행 메커니즘(Autonomous Execution Mechanism) 사이의 통합(Integration)을 점차 강조하게 될 것이다. 하드웨어 가속(Hardware Acceleration), 모델 압축(Model Compression), 분산 컴퓨팅(Distributed Computing), 학습 효율성(Training Efficiency)의 발전은 실질적인 기술 접근성(Practical Accessibility)을 확대할 것이다. 따라서 트랜스포머는 단순한 신경망 아키텍처(Neural Network Architecture)를 넘어 현대 인공지능(Artificial Intelligence)을 위한 핵심 기술 생태계(Foundational Technological Ecosystem)를 형성한다.
