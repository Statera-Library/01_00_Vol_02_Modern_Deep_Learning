**Volume 00.02. Modern Deep Learning**

# 13. Sequence Models

## 13.00 Sequence Modeling Fundamentals

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

시퀀스 모델링(Sequence Modeling)은 순서가 있는 데이터(Ordered Data)를 이해하고, 표현하며, 예측하는 딥러닝(Deep Learning)의 핵심 분야이다. 관측값을 독립적인 샘플로 취급하는 기존의 머신러닝(Machine Learning) 접근 방식과 달리, 시퀀스 모델(Sequence Model)은 서로 다른 위치 또는 시간 단계(Time Step)에 존재하는 요소 간의 관계를 명시적으로 고려한다. 이러한 능력은 자연어(Natural Language), 음성(Speech), 금융 거래(Financial Transaction), 생물학적 시퀀스(Biological Sequence), 로봇 센서 측정값(Robotic Sensor Measurement)을 처리하는 데 필수적이다.

시퀀스(Sequence)는 순서가 지정된 이산적(Discrete) 또는 연속적(Continuous) 관측값의 집합으로 구성된다. 각각의 관측값(Observation)은 단어, 문자, 수치 측정값, 이미지 프레임(Image Frame) 또는 다차원 특징 벡터(Multidimensional Feature Vector)를 나타낼 수 있다. 이러한 관측값의 순서는 개별 값 자체만큼이나 중요한 정보를 포함할 수 있다. 따라서 시퀀스 요소의 순서를 변경하면 해당 요소의 해석(Interpretation), 의미(Meaning) 및 관련 예측(Prediction)이 크게 달라질 수 있다.

시간적 의존성(Temporal Dependency)은 시퀀스 모델링의 핵심 원리 중 하나이다. 특정 관측값에 대한 해석은 이전 관측값에서 획득한 정보에 의존하는 경우가 많다. 예를 들어 문장을 이해하려면 앞서 등장한 단어에 대한 지식이 필요하며, 로봇의 움직임을 예측하려면 이전 위치(Position), 속도(Velocity), 환경과의 상호작용(Environmental Interaction)에 관한 정보가 필요하다. 시퀀스 모델은 이러한 의존성을 데이터로부터 직접 학습한다.

순차적 의존성(Sequential Dependency)은 유효한 시간적 범위(Temporal Range)에 따라 분류할 수 있다. 단기 의존성(Short-Term Dependency)은 인접한 관측값 사이의 관계를 나타내는 반면, 장기 의존성(Long-Term Dependency)은 상당한 시간적 간격으로 분리된 정보 사이의 관계를 나타낸다. 효과적인 시퀀스 모델링을 위해서는 관련성이 높은 과거 정보(Historical Information)를 보존하면서 불필요한 관측값을 제거하고, 기반이 되는 시퀀스 동역학(Sequence Dynamics)의 변화에 적응할 수 있는 메커니즘이 필요하다.

전통적인 시퀀스 모델링 접근 방식에는 마르코프 모델(Markov Model), 은닉 마르코프 모델(Hidden Markov Model, HMM), 자기회귀 모델(Autoregressive Model), 통계적 시계열 예측 방법(Statistical Time-Series Forecasting Method)이 포함된다. 이러한 접근 방식은 상태 전이(State Transition), 조건부 확률(Conditional Probability), 시간적 관계(Temporal Relationship)를 표현하기 위한 수학적 기반을 제공한다. 그러나 의존성 구조(Dependency Structure)와 확률 분포(Probability Distribution)에 관한 가정은 복잡한 고차원 순차 데이터(High-Dimensional Sequential Data)를 처리할 때 모델의 효과를 제한할 수 있다.

딥러닝(Deep Learning)은 학습 가능한 비선형 표현(Trainable Nonlinear Representation)을 도입하여 기존의 시퀀스 모델링을 확장한다. 신경망 기반 시퀀스 모델(Neural Sequence Model)은 광범위한 수동 특징 공학(Manual Feature Engineering) 없이도 시간적 패턴(Temporal Pattern)과 계층적 관계(Hierarchical Relationship)를 자동으로 발견한다. 연속적인 변환(Successive Transformation)을 통해 원시 순차 관측값(Raw Sequential Observation)은 지역적 특성과 광범위한 문맥 정보(Contextual Information)를 모두 포착하는 의미 있는 잠재 표현(Latent Representation)으로 변환될 수 있다.

신경망 기반 시퀀스 모델링의 기본 개념 중 하나는 내부 상태(Internal State)이다. 내부 상태는 이전에 처리된 관측값에서 추출한 정보를 요약하고, 후속 연산(Subsequent Computation)에 필요한 문맥 정보를 제공한다. 상태 기반 아키텍처(State-Based Architecture)는 모든 과거 관측값을 명시적으로 저장하는 대신, 관련성이 높은 시퀀스 이력(Sequence History)을 압축된 형태로 표현하고 유지한다. 이러한 표현의 품질은 모델의 예측 성능(Predictive Performance)에 직접적인 영향을 미친다.

순환 신경망(Recurrent Neural Network, RNN)은 순차 학습(Sequential Learning)을 위한 중요한 아키텍처 접근 방식이다. 순환 신경망은 새롭게 입력되는 관측값과 이전 은닉 상태(Hidden State)에 공유된 변환(Shared Transformation)을 반복적으로 적용한다. 시퀀스 위치 전반에 걸친 매개변수 공유(Parameter Sharing)는 각각의 시간 단계에 독립적인 매개변수를 할당하지 않고도 가변 길이 입력(Variable-Length Input)을 처리할 수 있도록 한다. 이러한 설계는 시간적 관계를 학습하기 위한 자연스러운 메커니즘을 제공한다.

순환 시퀀스 모델(Recurrent Sequence Model)의 학습 과정에서는 여러 시간 단계에 걸친 기울기 전파(Gradient Propagation)와 관련된 문제가 발생한다. 시간 역전파(Backpropagation Through Time, BPTT)는 순환 연산(Recurrent Computation)을 시간적 계산 그래프(Temporal Computational Graph)로 전개하여 기존의 역전파(Backpropagation)를 확장한다. 최적화(Optimization) 과정에서 기울기가 점진적으로 감소하거나 증가할 수 있으며, 이로 인해 장시간에 걸친 학습을 어렵게 만드는 기울기 소실(Vanishing Gradient) 또는 기울기 폭주(Exploding Gradient) 문제가 발생한다.

장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 학습 가능한 게이팅 메커니즘(Trainable Gating Mechanism)을 통해 이러한 한계를 해결한다. 게이트(Gate)는 정보가 내부 메모리 표현(Internal Memory Representation)에 유입되고, 유지되거나 제거되는 방식을 제어한다. 게이트 기반 아키텍처(Gated Architecture)는 관련성이 높은 과거 정보를 선택적으로 보존함으로써 장기 의존성의 학습 능력을 향상시키고, 다양한 응용 분야에서 기존 순환 아키텍처보다 효과적인 시간적 표현(Temporal Representation)을 제공한다.

시퀀스 모델링은 응용 분야의 요구사항에 따라 다양한 입출력 구성(Input-Output Configuration)을 지원한다. 다대일 아키텍처(Many-to-One Architecture)는 전체 시퀀스를 감성 분류(Sentiment Classification)와 같은 단일 예측 결과로 변환한다. 일대다 아키텍처(One-to-Many Architecture)는 개별 입력으로부터 시퀀스를 생성하며, 다대다 아키텍처(Many-to-Many Architecture)는 순차적 관측값으로부터 여러 개의 출력을 생성한다. 이러한 구성은 다양한 예측 작업(Prediction Task)과 생성 작업(Generation Task)을 지원한다.

시퀀스 간 학습(Sequence-to-Sequence Learning)은 입력 시퀀스(Input Sequence)를 서로 다른 길이를 가질 수 있는 출력 시퀀스(Output Sequence)로 변환함으로써 순차 처리(Sequential Processing)를 확장한다. 인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 입력 표현(Input Representation)과 출력 생성(Output Generation)을 분리하는 일반적인 구현 방식을 제공한다. 이러한 접근 방식은 기계 번역(Machine Translation), 음성 인식(Speech Recognition), 문서 요약(Document Summarization), 궤적 예측(Trajectory Prediction) 및 구조화된 순차 변환이 필요한 다양한 응용 분야를 지원한다.

자기회귀 시퀀스 모델링(Autoregressive Sequence Modeling)은 이전에 이용 가능한 요소를 기반으로 조건부 확률(Conditional Probability)을 추정하여 새로운 관측값을 생성한다. 생성 과정에서 예측된 출력(Predicted Output)은 후속 출력을 생성하는 데 사용되는 문맥(Context)의 일부가 된다. 이러한 반복적 과정(Iterative Process)은 유연한 시퀀스 생성(Sequence Generation)을 가능하게 하지만, 예측 오차(Prediction Error)가 누적될 수도 있다. 따라서 학습 전략(Training Strategy)은 관측된 학습 시퀀스(Training Sequence)와 생성된 추론 시퀀스(Inference Sequence) 사이의 차이를 고려해야 한다.

현대적인 시퀀스 학습(Modern Sequence Learning)은 서로 다른 시퀀스 위치 사이에 직접적인 관계를 형성하는 어텐션 메커니즘(Attention Mechanism)을 점차 적극적으로 활용하고 있다. 순환 상태 전이(Recurrent State Transition)에 전적으로 의존하는 아키텍처와 달리, 어텐션 기반 모델(Attention-Based Model)은 관련성이 높은 문맥 정보를 동적으로 식별할 수 있다. 트랜스포머 아키텍처(Transformer Architecture)는 병렬화 가능한 어텐션 연산(Parallelizable Attention Operation)을 통해 이러한 원리를 확장하며, 상태 공간 모델(State Space Model, SSM)은 긴 시퀀스를 효율적으로 처리하기 위한 대안적 메커니즘을 제공한다.

실용적인 시퀀스 모델링(Practical Sequence Modeling)을 위해서는 시퀀스 길이(Sequence Length), 샘플링 주파수(Sampling Frequency), 위치 정보(Positional Information), 누락된 관측값(Missing Observation), 연산 자원(Computational Resource)을 신중하게 고려해야 한다. 패딩(Padding)과 마스킹(Masking)은 가변 길이 배치 처리(Variable-Length Batch Processing)를 지원하며, 적절한 평가 방법(Evaluation Method)은 시간적 정보 누출(Temporal Information Leakage)을 방지한다. 궁극적으로 시퀀스 모델링은 과거 문맥(Historical Context)을 해석하고, 미래 사건(Future Event)을 예측하며, 일관성 있는 순차적 행동(Coherent Sequential Behavior)을 생성할 수 있는 지능형 시스템(Intelligent System)의 핵심 기반을 제공한다.

## 13.01 Recurrent Neural Networks

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

순환 신경망(Recurrent Neural Network, RNN)은 연속적인 시간 단계(Time Step)에 걸쳐 정보를 유지함으로써 순차 데이터(Sequential Data)를 처리하도록 설계된 신경망 아키텍처(Neural Network Architecture)이다. 독립적인 연산 경로(Computational Path)를 통해 입력을 처리하는 기존의 순방향 신경망(Feedforward Neural Network)과 달리, 순환 신경망은 이전 연산 상태(Computational State)가 현재 출력에 영향을 미칠 수 있도록 피드백 연결(Feedback Connection)을 포함한다. 이러한 아키텍처의 특성은 순서가 있는 관측값으로부터 학습하는 것을 가능하게 한다.

순환 신경망의 기본 원리는 은닉 상태(Hidden State) 사이의 순환 연결(Recurrent Connection)이다. 각 시간 단계에서 신경망은 새로운 입력 관측값(Input Observation)을 수신하고, 이를 이전 은닉 상태에 표현된 정보와 결합한다. 그 결과 생성된 은닉 상태는 현재 및 과거 관측값(Historical Observation)의 관련 특성을 모두 포착하여, 처리 중인 시퀀스(Sequence)에 대한 지속적으로 갱신되는 표현(Representation)을 제공한다.

은닉 상태는 순환 아키텍처(Recurrent Architecture) 내부의 메모리 메커니즘(Memory Mechanism)으로 기능한다. 신경망은 이전의 모든 관측값을 명시적으로 저장하는 대신, 과거 정보를 고정 차원 표현(Fixed-Dimensional Representation)으로 압축한다. 이러한 표현은 추가적인 시퀀스 요소(Sequence Element)가 처리됨에 따라 지속적으로 변화한다. 순환 학습(Recurrent Learning)의 효과는 미래 연산(Future Computation)에 필요한 정보를 보존하는 은닉 상태의 능력에 크게 의존한다.

매개변수 공유(Parameter Sharing)는 순환 신경망의 중요한 특성 중 하나이다. 동일한 가중치 행렬(Weight Matrix)과 편향 매개변수(Bias Parameter)가 서로 다른 시간 단계에 반복적으로 적용되므로, 학습 가능한 매개변수(Trainable Parameter)의 수를 증가시키지 않고도 다양한 길이의 시퀀스를 처리할 수 있다. 이러한 메커니즘은 매개변수 효율성(Parameter Efficiency)을 향상시키며, 시퀀스 내의 위치와 관계없이 반복적으로 나타나는 시간적 패턴(Temporal Pattern)을 모델이 인식할 수 있도록 한다.

일반적인 순환 연산(Recurrent Computation)은 가중 선형 변환(Weighted Linear Transformation)을 통해 현재 입력 벡터(Input Vector)와 이전 은닉 상태를 결합한 후, 비선형 활성화 함수(Nonlinear Activation Function)를 적용한다. 쌍곡 탄젠트 함수(Hyperbolic Tangent Function, Tanh)와 정류 선형 유닛(Rectified Linear Unit, ReLU) 함수는 순환 아키텍처에서 일반적으로 사용되는 활성화 함수이다. 생성된 은닉 상태는 출력 예측(Output Prediction)으로 변환되거나 추가적인 순차 처리(Sequential Processing)를 위해 다음 시간 단계로 전달될 수 있다.

순환 신경망은 연산 구조(Computational Structure)를 명확하게 이해하기 위해 시간축을 따라 개념적으로 전개(Unfolding)할 수 있다. 전개된 각각의 구성 요소는 특정 시퀀스 위치에서 동일한 순환 변환(Recurrent Transformation)이 적용되는 과정을 나타낸다. 전개된 표현은 심층 순방향 신경망(Deep Feedforward Neural Network)과 유사하지만, 각각의 연산 구성 요소는 매개변수를 공유한다. 따라서 시퀀스 길이(Sequence Length)는 순환 연산의 유효 깊이(Effective Depth)를 결정한다.

순환 신경망의 학습에는 일반적으로 기존 역전파(Backpropagation)를 확장한 시간 역전파(Backpropagation Through Time, BPTT)가 사용된다. 이 알고리즘은 전개된 시간적 계산 그래프(Temporal Computational Graph)를 따라 예측 오차(Prediction Error)를 역방향으로 전파하여 기울기(Gradient)를 계산한다. 서로 다른 시간 단계에서 발생하는 기울기의 기여분은 공유 매개변수(Shared Parameter)를 갱신하기 위해 누적되며, 이를 통해 신경망은 과거 관측값과 후속 예측(Subsequent Prediction) 사이의 관계를 학습할 수 있다.

순환 학습과 관련된 주요 문제 중 하나는 기울기 소실 문제(Vanishing Gradient Problem)이다. 역방향 기울기 전파(Backward Gradient Propagation) 과정에서 순환 가중치 행렬(Recurrent Weight Matrix)과 활성화 함수의 도함수(Activation Derivative)가 반복적으로 곱해지면서 기울기의 크기(Gradient Magnitude)가 점진적으로 감소할 수 있다. 기울기가 0에 가까워질수록 이전 관측값이 매개변수 갱신(Parameter Update)에 기여하는 정도가 감소하므로, 기존 순환 아키텍처는 장기 의존성(Long-Term Dependency)을 학습하기 어려워진다.

기울기 폭주 문제(Exploding Gradient Problem)는 순환 신경망 최적화(Recurrent Network Optimization)에서 발생하는 또 다른 중요한 문제이다. 특정 조건에서는 반복적인 기울기 변환(Gradient Transformation)이 지나치게 큰 기울기 값을 생성하여 불안정한 매개변수 갱신과 수치적 불안정성(Numerical Instability)을 초래할 수 있다. 기울기 클리핑(Gradient Clipping)은 기울기의 크기를 제한하기 위해 자주 사용되며, 적절한 가중치 초기화(Weight Initialization)와 학습률 선택(Learning Rate Selection)은 더욱 안정적인 순환 학습에 기여한다.

절단 시간 역전파(Truncated Backpropagation Through Time, TBPTT)는 전체 시간적 기울기 전파(Full Temporal Gradient Propagation)에 대한 연산 효율적인 대안을 제공한다. 이 알고리즘은 전체 시퀀스에 걸쳐 기울기를 전파하는 대신, 역방향 연산(Backward Computation)을 사전에 정의된 시간 단계의 수로 제한한다. 은닉 상태는 계속해서 과거 정보를 전달할 수 있지만, 이러한 절단(Truncation)은 시간적으로 멀리 떨어진 관측값 사이의 직접적인 기울기 기반 학습(Gradient-Based Learning)을 제한하며, 연산상의 절충 관계(Computational Trade-Off)를 발생시킨다.

순환 아키텍처는 입력 시퀀스(Input Sequence)와 출력 시퀀스(Output Sequence) 사이의 다양한 관계를 지원한다. 다대일 신경망(Many-to-One Network)은 여러 순차 관측값으로부터 단일 예측을 생성하는 반면, 다대다 신경망(Many-to-Many Network)은 여러 시간 단계에서 출력을 생성한다. 일대다 구성(One-to-Many Configuration)은 초기 입력(Initial Input) 또는 문맥 표현(Context Representation)으로부터 순차적 출력을 생성한다. 이러한 아키텍처의 변형(Architectural Variation)은 순환 신경망이 다양한 분류(Classification), 예측(Forecasting), 생성(Generation) 문제를 해결할 수 있도록 한다.

양방향 순환 신경망(Bidirectional Recurrent Neural Network, BiRNN)은 시퀀스를 순방향(Forward Direction)과 역방향(Backward Direction)으로 모두 처리함으로써 기존의 순환 구조를 확장한다. 독립적인 순환 계층(Recurrent Layer)은 이전 및 이후 관측값으로부터 정보를 포착하며, 각각의 은닉 표현(Hidden Representation)은 문맥 인식 출력(Context-Aware Output)을 생성하기 위해 결합된다. 양방향 아키텍처는 오프라인 시퀀스 분석(Offline Sequence Analysis)에 효과적이지만, 미래 관측값(Future Observation)을 이용할 수 없는 엄격한 인과적 실시간 예측(Causal Real-Time Prediction)에는 일반적으로 적합하지 않다.

심층 순환 신경망(Deep Recurrent Neural Network, Deep RNN)은 계층적 시간 표현(Hierarchical Temporal Representation)을 학습하기 위해 여러 개의 순환 계층을 포함한다. 하위 계층(Lower Layer)은 직접적인 순차 패턴(Sequential Pattern)을 포착할 수 있으며, 상위 계층(Higher Layer)은 관측값 사이의 더욱 추상적인 관계(Abstract Relationship)를 통합한다. 적층 순환 아키텍처(Stacked Recurrent Architecture)는 표현 능력(Representational Capacity)을 향상시키지만, 특히 길거나 고차원적인 시퀀스(High-Dimensional Sequence)를 처리할 때 추가적인 연산 요구사항(Computational Requirement)과 최적화 문제(Optimization Challenge)를 발생시킨다.

순환 신경망의 실용적인 응용 분야에는 언어 모델링(Language Modeling), 음성 인식(Speech Recognition), 시계열 예측(Time-Series Forecasting), 이상 탐지(Anomaly Detection), 산업 장비 모니터링(Industrial Equipment Monitoring), 로봇 상태 추정(Robotic State Estimation)이 포함된다. 자율 시스템(Autonomous System)에서 순환 아키텍처는 과거 센서 측정값(Historical Sensor Measurement)을 통합하여 움직임 예측(Motion Prediction), 환경 해석(Environmental Interpretation), 의사결정(Decision-Making)을 지원할 수 있다. 지속적으로 유지되는 은닉 상태(Persistent Hidden State)는 특히 연속적인 스트리밍 응용 분야(Continuous Streaming Application)에서 유용하다.

이러한 장점에도 불구하고 기존의 순환 아키텍처는 순차 연산(Sequential Computation), 고정 차원 메모리(Fixed-Dimensional Memory), 장기 의존성 학습(Long-Term Dependency Learning)과 관련된 한계를 가진다. 각각의 은닉 상태가 이전 은닉 상태에 의존하기 때문에 시간 단계 전반에 걸친 연산을 일반적으로 완전히 병렬화(Parallelization)할 수 없다. 이러한 한계는 장단기 기억 신경망(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU), 어텐션 메커니즘(Attention Mechanism), 현대적인 시퀀스 아키텍처(Modern Sequence Architecture)의 개발을 촉진하였다.

## 13.02 LSTM Networks

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

장단기 기억 신경망(Long Short-Term Memory, LSTM)은 장시간의 순차적 구간(Sequential Interval)에 걸친 의존성을 학습하도록 설계된 특수한 순환 신경망 아키텍처(Recurrent Neural Network Architecture)이다. 기존의 순환 신경망(Recurrent Neural Network, RNN)은 기울기 소실(Vanishing Gradient)로 인해 긴 시퀀스에 걸쳐 정보를 보존하는 데 어려움을 겪는 경우가 많다. LSTM은 순차 연산(Sequential Computation) 전반에 걸쳐 정보 흐름(Information Flow)을 제어하는 전용 메모리 셀(Memory Cell)과 학습 가능한 게이팅 메커니즘(Trainable Gating Mechanism)을 도입하여 이러한 한계를 해결한다.

LSTM의 핵심적인 아키텍처 혁신(Architectural Innovation)은 셀 상태(Cell State)와 은닉 상태(Hidden State)를 분리하는 것이다. 셀 상태는 시간 단계(Time Step)에 걸쳐 과거 정보를 전달하기 위한 지속적인 경로(Persistent Pathway)를 제공하는 반면, 은닉 상태는 후속 연산(Subsequent Computation)과 출력 계층(Output Layer)에 전달되는 정보를 표현한다. 이러한 분리를 통해 신경망은 새롭게 수신되는 관측값에 동적으로 반응하면서 장기적인 문맥 정보(Long-Term Contextual Information)를 유지할 수 있다.

LSTM 셀(LSTM Cell)은 망각 게이트(Forget Gate), 입력 게이트(Input Gate), 출력 게이트(Output Gate)라고 불리는 세 가지 주요 게이팅 메커니즘을 포함한다. 각각의 게이트는 메모리 셀 내부에서 서로 다른 정보 처리(Information Processing) 측면을 제어한다. 이러한 게이트는 일반적으로 0과 1 사이의 연속적인 값을 생성하는 시그모이드 활성화 함수(Sigmoid Activation Function)를 사용한다. 이러한 값은 순환 연산 과정에서 개별 정보 구성 요소가 유지되고, 수정되거나 전달되는 정도를 결정한다.

망각 게이트(Forget Gate)는 이전 셀 상태의 정보 중 어떤 정보를 보존하거나 제거할 것인지를 결정한다. 망각 게이트는 현재 입력(Current Input)과 이전 은닉 상태(Previous Hidden State)를 학습 가능한 변환(Trainable Transformation)을 통해 처리한 후 시그모이드 활성화 함수를 적용한다. 0에 가까운 값은 해당 메모리 구성 요소(Memory Component)를 억제하는 반면, 1에 가까운 값은 해당 정보를 보존한다. 이러한 메커니즘을 통해 신경망은 오래되어 불필요해진 정보를 제거하고 관련성이 높은 과거 특징(Historical Feature)을 유지할 수 있다.

입력 게이트(Input Gate)는 새롭게 획득한 정보가 셀 상태에 통합되는 과정을 제어한다. 입력 게이트는 후보 메모리 값(Candidate Memory Value)이 기존 내부 표현(Internal Representation)에 얼마나 강하게 영향을 미칠 것인지를 결정한다. 별도의 비선형 변환(Nonlinear Transformation)은 일반적으로 쌍곡 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function, Tanh)를 사용하여 후보 정보(Candidate Information)를 생성한다. 이러한 연산의 결합을 통해 신경망은 이전에 저장된 지식(Stored Knowledge)을 불필요하게 훼손하지 않으면서 의미 있는 관측값을 선택적으로 통합할 수 있다.

셀 상태 갱신(Cell State Update)은 원소별 곱셈(Element-Wise Multiplication)과 덧셈(Addition)을 통해 보존된 과거 정보와 새롭게 선택된 후보 정보를 결합한다. 전체 은닉 표현(Hidden Representation)에 비선형 연산(Nonlinear Operation)을 반복적으로 적용하는 기존의 순환 변환(Recurrent Transformation)과 달리, 이러한 가산적 갱신(Additive Update)은 정보 및 기울기 전파(Gradient Propagation)를 위한 더욱 직접적인 경로를 형성한다. 결과적으로 관련성이 높은 메모리 구성 요소는 훨씬 더 긴 시간적 구간(Temporal Interval)에 걸쳐 접근 가능한 상태로 유지될 수 있다.

출력 게이트(Output Gate)는 갱신된 셀 상태의 구성 요소 중 어떤 요소가 현재 은닉 상태(Current Hidden State)에 기여할 것인지를 결정한다. 셀 상태는 일반적으로 쌍곡 탄젠트 활성화 함수를 통해 변환된 후 출력 게이트 값과 원소별로 곱해진다. 이러한 연산은 내부적으로 유지되는 정보와 외부로 노출되는 정보를 분리함으로써 모든 메모리 구성 요소가 각각의 예측에 영향을 미치도록 요구하지 않으면서 과거 문맥(Historical Context)을 보존할 수 있도록 한다.

메모리 셀과 게이팅 메커니즘 사이의 상호작용(Interaction)은 LSTM이 복잡한 시간적 관계(Temporal Relationship)를 자동으로 학습할 수 있도록 한다. 학습 과정에서 신경망은 수동으로 정의된 메모리 규칙(Memory Rule)에 의존하는 대신 예측 목적(Prediction Objective)에 따라 게이트 매개변수(Gate Parameter)를 조정한다. 서로 다른 메모리 차원(Memory Dimension)은 각기 다른 시간적 특성(Temporal Characteristic)을 형성할 수 있으며, 일부 구성 요소는 즉각적인 관측값을 포착하고 다른 구성 요소는 긴 시퀀스에 걸쳐 정보를 보존할 수 있다.

LSTM은 일반적으로 연속적인 시간 단계에 걸친 순환 연산을 통해 기울기를 전파하는 시간 역전파(Backpropagation Through Time, BPTT)를 사용하여 학습된다. 셀 상태 갱신의 가산적 구조(Additive Structure)는 기존의 순환 아키텍처보다 더욱 유리한 기울기 전파 경로(Gradient Propagation Pathway)를 제공한다. 그럼에도 불구하고 LSTM은 기울기 소실(Vanishing Gradient)이나 기울기 폭주(Exploding Gradient)를 완전히 제거하지는 못하며, 그 효과는 초기화(Initialization), 최적화(Optimization), 시퀀스 특성(Sequence Characteristic)에 따라 달라진다.

적층 LSTM 아키텍처(Stacked LSTM Architecture)는 계층적 시간 표현(Hierarchical Temporal Representation)을 구성하기 위해 여러 개의 순환 계층(Recurrent Layer)을 포함한다. 하위 계층(Lower Layer)은 지역적 패턴(Local Pattern)과 즉각적인 상태 전이(Immediate Transition)를 식별할 수 있으며, 상위 계층(Higher Layer)은 더욱 광범위한 문맥적 관계(Contextual Relationship)와 추상적인 순차 구조(Abstract Sequential Structure)를 통합한다. 신경망 깊이(Network Depth)를 증가시키면 표현 능력(Representational Capacity)을 향상시킬 수 있지만, 더 많은 연산 요구사항(Computational Requirement), 메모리 소비(Memory Consumption), 학습 과정에서의 잠재적인 과적합(Overfitting) 문제도 발생한다.

양방향 LSTM(Bidirectional LSTM, BiLSTM)은 입력 시퀀스를 순방향(Forward Direction)과 역방향(Backward Direction)으로 모두 처리함으로써 기존 LSTM 아키텍처를 확장한다. 결합된 은닉 표현(Combined Hidden Representation)은 이전 및 이후 관측값으로부터 얻은 정보를 통합하여 음성 인식(Speech Recognition)과 시퀀스 레이블링(Sequence Labeling) 같은 응용 분야에서 문맥적 해석(Contextual Interpretation)을 향상시킨다. 그러나 미래 관측값(Future Observation)에 대한 접근이 필요하므로 엄격한 인과적 스트리밍 응용 분야(Causal Streaming Application)와 즉각적인 실시간 예측(Real-Time Prediction)에는 적합성이 제한된다.

LSTM은 시퀀스 분류(Sequence Classification), 시퀀스 예측(Sequence Forecasting), 시퀀스 간 변환(Sequence-to-Sequence Transformation)을 포함한 다양한 순차 학습 구성(Sequential Learning Configuration)을 지원한다. 인코더-디코더 아키텍처(Encoder-Decoder Architecture)에서 LSTM 인코더(LSTM Encoder)는 입력 시퀀스를 내부 표현으로 처리하는 반면, LSTM 디코더(LSTM Decoder)는 이에 대응하는 출력 시퀀스를 생성한다. 이러한 아키텍처 접근 방식은 초기 신경망 기계 번역(Neural Machine Translation), 자동 요약(Automatic Summarization), 대화형 인공지능 시스템(Conversational Artificial Intelligence System)의 발전에 크게 기여하였다.

LSTM의 산업적 응용 분야(Industrial Application)에는 예지 보전(Predictive Maintenance), 장비 상태 모니터링(Equipment Condition Monitoring), 에너지 소비 예측(Energy Consumption Forecasting), 다변량 시계열 분석(Multivariate Time-Series Analysis)이 포함된다. LSTM 모델은 과거 측정값 사이의 관계를 학습함으로써 점진적인 성능 저하 패턴(Gradual Degradation Pattern)을 식별하고 비정상적인 작동 상태(Abnormal Operating Condition)를 예측할 수 있다. 로봇 시스템(Robotic System)에서는 순차적 센서 관측값(Sequential Sensor Observation)을 통합하여 움직임 예측(Motion Prediction), 상태 추정(State Estimation), 적응 제어(Adaptive Control)를 지원할 수 있다.

실용적인 구현(Practical Implementation)을 위해서는 은닉 차원(Hidden Dimension), 신경망 깊이(Network Depth), 시퀀스 길이(Sequence Length), 학습률(Learning Rate), 정규화 전략(Regularization Strategy)을 신중하게 선택해야 한다. 기울기 클리핑(Gradient Clipping), 드롭아웃(Dropout), 적절한 정규화 기법(Normalization Technique)은 학습 안정성(Training Stability)과 일반화 성능(Generalization Performance)을 향상시킬 수 있다. 가변 길이 시퀀스(Variable-Length Sequence)는 적절한 패딩(Padding)과 마스킹(Masking)을 필요로 하며, 연속 스트리밍 시스템(Continuous Streaming System)은 독립적인 시퀀스 사이에서 의도하지 않은 정보 전달(Information Transfer)이 발생하지 않도록 은닉 상태와 셀 상태를 신중하게 관리해야 한다.

이러한 장점에도 불구하고 LSTM은 각각의 시간 단계에서 여러 게이팅 연산(Gating Computation)을 수행해야 하므로 기존의 순환 신경망보다 높은 연산 복잡도(Computational Complexity)를 가진다. 또한 순차적 의존성(Sequential Dependency)은 시간적 위치 전반에 걸친 병렬 처리(Parallel Processing)를 제한한다. 이러한 한계는 게이트 순환 유닛(Gated Recurrent Unit, GRU)과 같은 더욱 단순한 게이트 기반 아키텍처뿐만 아니라 어텐션 메커니즘(Attention Mechanism), 트랜스포머(Transformer), 현대적인 상태 공간 모델(Modern State Space Model)의 개발을 촉진하였다. 그럼에도 불구하고 LSTM은 효율적인 상태 유지형 순차 학습(Stateful Sequential Learning)을 위한 중요한 신경망 아키텍처로 여전히 활용되고 있다.

## 13.03 GRU Networks

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

게이트 순환 유닛(Gated Recurrent Unit, GRU) 신경망은 장단기 기억 신경망(Long Short-Term Memory, LSTM)의 연산 복잡도(Computational Complexity)를 줄이면서 시간적 의존성(Temporal Dependency)을 포착하도록 설계된 특수한 순환 신경망 아키텍처(Recurrent Neural Network Architecture)이다. 2014년에 소개된 GRU는 연속적인 시간 단계(Time Step)에 걸쳐 정보 흐름(Information Flow)을 제어하기 위해 단순화된 게이팅 메커니즘(Gating Mechanism)을 사용한다. 이러한 아키텍처는 메모리 유지(Memory Retention), 연산 효율성(Computational Efficiency), 순차 학습 성능(Sequential Learning Performance) 사이에서 효과적인 균형을 제공한다.

GRU 신경망의 기본 원리는 메모리 표현(Memory Representation)과 은닉 표현(Hidden Representation)을 하나의 통합된 내부 상태(Unified Internal State)로 결합하는 것이다. 독립적인 셀 상태(Cell State)와 은닉 상태(Hidden State)를 유지하는 LSTM과 달리, GRU는 과거 정보(Historical Information)와 현재 연산 문맥(Current Computational Context)을 표현하기 위해 단일 은닉 상태(Single Hidden State)를 사용한다. 이러한 구조적 단순화(Structural Simplification)는 의미 있는 장기 의존성(Long-Term Dependency)을 학습하는 능력을 유지하면서 학습 가능한 매개변수(Trainable Parameter)의 수를 감소시킨다.

GRU 셀(GRU Cell)은 갱신 게이트(Update Gate)와 리셋 게이트(Reset Gate)라고 불리는 두 가지 주요 게이팅 메커니즘을 포함한다. 이러한 게이트는 과거 정보가 보존되는 방식과 새롭게 획득한 관측값이 내부 상태에 영향을 미치는 방식을 동적으로 제어한다. 두 게이트는 일반적으로 0과 1 사이의 연속적인 값을 생성하는 시그모이드 활성화 함수(Sigmoid Activation Function)를 사용하며, 이를 통해 은닉 표현의 개별 구성 요소에 대한 미분 가능한 제어(Differentiable Control)가 가능해진다.

갱신 게이트(Update Gate)는 이전 은닉 상태(Previous Hidden State)를 보존하는 것과 새롭게 계산된 후보 정보(Candidate Information)를 통합하는 것 사이의 균형을 결정한다. 이러한 메커니즘은 LSTM 아키텍처의 망각 게이트(Forget Gate)와 입력 게이트(Input Gate)에 분산되어 있는 기능을 결합한다. 갱신 게이트는 과거 정보와 현재 정보의 상대적인 기여도(Relative Contribution)를 제어함으로써 신경망이 장시간의 순차적 구간(Sequential Interval)에 걸쳐 관련성이 높은 시간적 문맥(Temporal Context)을 유지할 수 있도록 한다.

리셋 게이트(Reset Gate)는 이전 은닉 상태의 정보가 후보 은닉 표현(Candidate Hidden Representation)의 생성에 얼마나 기여할 것인지를 제어한다. 리셋 게이트 값이 0에 가까워지면 해당 과거 정보는 상당 부분 억제된다. 반대로 이러한 값이 1에 가까워지면 후보 연산(Candidate Computation) 과정에서 과거 정보를 계속 활용할 수 있다. 이러한 메커니즘은 GRU가 변화하는 시간적 패턴(Temporal Pattern)과 시퀀스 내부의 불연속성(Discontinuity)에 적응할 수 있도록 한다.

후보 은닉 상태(Candidate Hidden State)는 현재 입력(Current Input)과 선택적으로 보존된 과거 문맥(Historical Context)으로부터 새롭게 계산된 정보를 나타낸다. 리셋 게이트는 이전 은닉 표현의 기여도를 조절하며, 학습 가능한 가중치 행렬(Trainable Weight Matrix)은 그 결과로 얻어진 정보를 변환한다. 일반적으로 쌍곡 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function, Tanh)를 적용하여 의미 있는 순차적 관계(Sequential Relationship)를 포착하는 비선형 후보 표현(Nonlinear Candidate Representation)을 생성한다.

최종 은닉 상태(Final Hidden State)는 이전 은닉 상태와 후보 은닉 상태 사이의 원소별 보간(Element-Wise Interpolation)을 통해 계산된다. 갱신 게이트는 각각의 표현이 기여하는 상대적인 비율을 결정한다. 이러한 가산적 연산 구조(Additive Computational Structure)는 시간 단계에 걸쳐 정보를 전달하기 위한 비교적 직접적인 경로를 형성하며, 기존 순환 신경망에서 반복적인 비선형 변환(Repeated Nonlinear Transformation)으로 인해 발생하는 어려움을 감소시킨다.

GRU 신경망은 기울기 기반 최적화(Gradient-Based Optimization)를 통해 시간적 메모리 동작(Temporal Memory Behavior)을 자동으로 학습한다. 서로 다른 은닉 차원(Hidden Dimension)은 학습 목적(Training Objective)에 따라 각기 다른 정보 유지 특성(Information Retention Characteristic)을 형성할 수 있다. 일부 차원은 변화하는 관측값에 신속하게 반응하는 반면, 다른 차원은 장시간의 구간에 걸쳐 비교적 안정적인 표현을 유지한다. 이러한 적응적 동작(Adaptive Behavior)은 GRU가 하나의 통합된 아키텍처 내부에서 다양한 시간적 규모(Temporal Scale)를 포착할 수 있도록 한다.

GRU 신경망의 학습에는 일반적으로 연속적인 순환 연산(Recurrent Operation)에 걸쳐 기울기를 계산하는 시간 역전파(Backpropagation Through Time, BPTT)가 사용된다. 게이트 기반의 가산적 구조(Gated and Additive Structure)는 기존 순환 신경망보다 기울기 전파(Gradient Propagation)를 개선하여 기울기 소실 문제(Vanishing Gradient Problem)를 완화하는 데 기여한다. 그러나 GRU는 기울기 불안정성(Gradient Instability)을 완전히 제거하지는 못하므로, 기울기 클리핑(Gradient Clipping)과 적절한 초기화(Initialization) 등의 기법은 여전히 중요하다.

표준 LSTM 신경망과 비교할 때 GRU는 일반적으로 더 적은 수의 학습 가능한 매개변수를 필요로 한다. 이는 세 개의 게이트와 별도의 후보 변환(Candidate Transformation)을 사용하는 LSTM과 달리, GRU는 두 개의 게이트와 하나의 후보 변환을 사용하기 때문이다. 동일한 입력 차원(Input Dimension)과 은닉 차원을 기준으로 표준 GRU 구현(Standard GRU Implementation)은 일반적으로 약 25% 적은 순환 셀 매개변수(Recurrent Cell Parameter)를 포함한다. 이러한 감소는 메모리 효율성(Memory Efficiency)과 연산 성능(Computational Performance)을 향상시킬 수 있다.

GRU와 LSTM 아키텍처의 상대적인 효과는 데이터세트 특성(Dataset Characteristic), 시퀀스 길이(Sequence Length), 모델 구성(Model Configuration), 응용 분야의 요구사항(Application Requirement)에 따라 달라진다. GRU는 더 적은 연산 자원(Computational Resource)을 요구하면서도 경쟁력 있는 예측 성능(Predictive Performance)을 제공하는 경우가 많다. 그러나 LSTM의 독립적인 메모리 경로(Separate Memory Pathway)는 특정한 복잡한 순차 작업(Complex Sequential Task)에서 장점을 제공할 수 있다. 따라서 아키텍처 선택(Architecture Selection)은 실증적 평가(Empirical Evaluation)를 기반으로 이루어져야 한다.

적층 GRU 아키텍처(Stacked GRU Architecture)는 계층적 시간 표현(Hierarchical Temporal Representation)을 구성하기 위해 여러 개의 순환 계층(Recurrent Layer)을 결합한다. 하위 계층(Lower Layer)은 직접적인 순차적 특성(Sequential Characteristic)을 처리하는 반면, 상위 계층(Higher Layer)은 점차 추상화된 문맥적 관계(Contextual Relationship)를 포착한다. 양방향 GRU 아키텍처(Bidirectional GRU Architecture)는 순방향(Forward Direction)과 역방향(Backward Direction)의 시퀀스 정보를 추가적으로 통합하여 예측 이전에 전체 입력 시퀀스를 이용할 수 있는 경우 문맥적 해석(Contextual Interpretation)을 향상시킨다.

GRU 신경망은 자연어 처리(Natural Language Processing, NLP), 음성 인식(Speech Recognition), 시계열 예측(Time-Series Forecasting), 이상 탐지(Anomaly Detection), 산업 모니터링(Industrial Monitoring) 등에 광범위하게 적용될 수 있다. 로봇 및 자율 시스템(Robotic and Autonomous System)에서 GRU는 과거 센서 측정값(Historical Sensor Measurement)을 통합하여 상태 추정(State Estimation), 궤적 예측(Trajectory Prediction), 적응적 의사결정(Adaptive Decision-Making)을 지원할 수 있다. 비교적 간결한 내부 표현(Compact Internal Representation)은 특히 자원이 제한된 스트리밍 응용 분야(Resource-Constrained Streaming Application)에서 높은 활용 가치를 제공한다.

실용적인 GRU 구현(Practical GRU Implementation)을 위해서는 은닉 차원, 시퀀스 길이, 배치 크기(Batch Size), 최적화 알고리즘(Optimization Algorithm), 정규화 전략(Regularization Strategy)을 신중하게 선택해야 한다. 패딩(Padding)과 마스킹(Masking)은 가변 길이 시퀀스 처리(Variable-Length Sequence Processing)를 지원하며, 적절한 상태 초기화(State Initialization)는 독립적인 샘플 사이에서 의도하지 않은 의존성(Unintended Dependency)이 발생하는 것을 방지한다. 연속 스트리밍 응용 분야(Continuous Streaming Application)에서는 운영 경계(Operational Boundary)와 시스템 리셋 조건(System Reset Condition)에 따라 지속적으로 유지되는 은닉 상태(Persistent Hidden State)를 관리해야 한다.

이러한 연산상의 장점에도 불구하고 GRU 신경망은 순환 아키텍처에 내재된 순차 처리의 한계(Sequential Processing Limitation)를 여전히 가진다. 각각의 은닉 상태는 이전 연산에 의존하므로 시간적 위치 전반에 걸친 병렬화(Parallelization)가 제한된다. 또한 고정 차원의 내부 메모리(Fixed-Dimensional Internal Memory)는 매우 긴 시퀀스에 걸친 정보 유지 능력을 제한할 수 있다. 이러한 문제는 어텐션 기반 아키텍처(Attention-Based Architecture), 트랜스포머(Transformer), 현대적인 상태 공간 모델(Modern State Space Model)의 개발을 촉진하였으며, GRU는 간결한 상태 유지형 학습(Compact Stateful Learning)을 위한 중요한 신경망 아키텍처로 여전히 활용되고 있다.

## 13.04 Sequence to Sequence Models

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

시퀀스 간 모델(Sequence-to-Sequence Model, Seq2Seq)은 입력 시퀀스(Input Sequence)를 이에 대응하는 출력 시퀀스(Output Sequence)로 변환하도록 설계된 신경망 아키텍처(Neural Network Architecture)이다. 개별적인 예측 결과를 생성하는 기존의 시퀀스 분류 모델(Sequence Classification Model)과 달리, Seq2Seq 모델은 여러 요소를 포함하는 구조화된 출력(Structured Output)을 생성할 수 있다. 입력 및 출력 시퀀스는 길이(Length), 차원(Dimensionality), 표현(Representation), 의미적 구조(Semantic Structure)가 서로 다를 수 있으므로 다양한 응용 분야에서 유연한 변환(Flexible Transformation)이 가능하다.

시퀀스 간 모델링(Sequence-to-Sequence Modeling)의 기본 원리는 입력 시퀀스와 출력 시퀀스 사이의 조건부 관계(Conditional Relationship)를 학습하는 것이다. 순서가 지정된 입력 관측값(Input Observation)의 집합이 주어지면 모델은 이에 대응하는 출력 요소(Output Element)의 확률 분포(Probability Distribution)를 추정한다. 이러한 정식화(Formulation)를 통해 신경망은 시퀀스 사이의 관계를 제어하는 명시적으로 프로그래밍된 규칙 없이도 쌍을 이루는 학습 샘플(Paired Training Example)로부터 복잡한 변환(Complex Transformation)을 직접 학습할 수 있다.

인코더-디코더 아키텍처(Encoder-Decoder Architecture)는 시퀀스 간 학습(Sequence-to-Sequence Learning)의 전통적인 기반을 구성한다. 인코더(Encoder)는 입력 시퀀스를 처리하고 관련성이 높은 문맥 정보(Contextual Information)를 포함하는 내부 표현(Internal Representation)을 구성한다. 이후 디코더(Decoder)는 이러한 표현을 활용하여 출력 시퀀스를 생성한다. 인코딩(Encoding)과 디코딩(Decoding) 연산을 분리함으로써 모델은 입력 해석(Input Interpretation)과 출력 생성(Output Generation)을 위한 서로 다른 표현을 학습할 수 있다.

초기의 시퀀스 간 아키텍처(Sequence-to-Sequence Architecture)는 일반적으로 순환 신경망(Recurrent Neural Network, RNN), 장단기 기억 신경망(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU)을 인코더와 디코더의 구성 요소로 사용하였다. 순환 인코더(Recurrent Encoder)는 입력 요소를 순차적으로 처리하고 내부 상태(Internal State)를 갱신한다. 최종 인코더 상태(Final Encoder State)는 디코더를 초기화하거나 조건화하는 문맥 표현(Context Representation)을 제공하여 출력 생성 과정에서 전체 입력 시퀀스로부터 추출된 정보를 활용할 수 있도록 한다.

문맥 벡터(Context Vector)는 기존 시퀀스 간 아키텍처의 중요한 개념 중 하나이다. 문맥 벡터는 입력 시퀀스의 정보를 고정 차원의 잠재 표현(Fixed-Dimensional Latent Representation)으로 압축한다. 이러한 메커니즘은 가변 길이 시퀀스 변환(Variable-Length Sequence Transformation)을 가능하게 하지만, 방대한 입력 정보를 하나의 벡터로 압축하는 과정에서 정보 병목 현상(Information Bottleneck)이 발생한다. 이러한 한계는 길거나 구조적으로 복잡한 시퀀스(Structurally Complex Sequence)를 처리할 때 더욱 두드러진다.

디코더는 반복적인 자기회귀 과정(Iterative Autoregressive Process)을 통해 출력 요소를 생성한다. 각각의 디코딩 단계(Decoding Step)에서 모델은 내부 상태, 이전에 생성된 요소(Previously Generated Element), 이용 가능한 인코더 정보(Encoder Information)를 고려한다. 가능한 출력 요소에 대한 확률 분포를 계산하여 디코더가 후속 예측값을 선택하거나 샘플링(Sampling)할 수 있도록 한다. 생성 과정은 일반적으로 시퀀스 종료 토큰(End-of-Sequence Token, EOS)이 생성되거나 사전에 정의된 길이 제한(Length Limit)에 도달할 때까지 지속된다.

교사 강요(Teacher Forcing)는 자기회귀 시퀀스 간 모델(Autoregressive Sequence-to-Sequence Model)에서 널리 사용되는 학습 전략(Training Strategy)이다. 학습 과정에서 디코더는 자신의 이전 예측값 대신 실제 이전 목표 요소(Previous Target Element)를 입력으로 받는다. 이러한 접근 방식은 일관된 문맥 정보를 제공하고 효율적인 최적화(Optimization)를 지원한다. 그러나 학습 조건(Training Condition)과 추론 조건(Inference Condition) 사이의 차이는 노출 편향(Exposure Bias)을 발생시킬 수 있으며, 자율적인 생성 과정(Autonomous Generation)에서 예측 오차(Prediction Error)가 누적될 가능성이 있다.

시퀀스 간 모델은 이산적 출력 시퀀스(Discrete Output Sequence)를 처리할 때 일반적으로 최대 우도 추정(Maximum Likelihood Estimation, MLE)과 교차 엔트로피 손실(Cross-Entropy Loss)을 통해 최적화된다. 학습 목적(Training Objective)은 입력 정보와 이전 목표 요소를 조건으로 하여 올바른 목표 요소에 더 높은 확률을 할당하도록 모델을 유도한다. 연속적 출력 시퀀스(Continuous Output Sequence)의 경우 정확하고 불확실성을 고려한 순차 예측(Uncertainty-Aware Sequential Prediction)을 학습하기 위해 회귀 손실(Regression Loss) 또는 확률 분포 기반 목적 함수(Probabilistic Distribution Objective)를 사용할 수 있다.

어텐션 메커니즘(Attention Mechanism)은 디코더가 서로 다른 인코더 표현(Encoder Representation)에 동적으로 접근할 수 있도록 함으로써 시퀀스 간 아키텍처를 크게 개선한다. 고정 차원의 문맥 벡터에 전적으로 의존하는 대신, 디코더는 입력 위치(Input Position) 전반에 걸쳐 관련성 가중치(Relevance Weight)를 계산한다. 그 결과 생성된 문맥 표현은 출력 생성 과정에서 동적으로 변화하며, 입력 요소와 출력 요소 사이의 더욱 효과적인 정렬(Alignment)을 가능하게 하고 긴 시퀀스의 정보 검색(Long-Sequence Information Retrieval) 능력을 향상시킨다.

디코딩 전략(Decoding Strategy)은 생성된 시퀀스의 품질(Quality), 다양성(Diversity), 연산 효율성(Computational Efficiency)에 영향을 미친다. 탐욕적 디코딩(Greedy Decoding)은 각 단계에서 가장 높은 확률을 가진 요소를 선택하는 반면, 빔 탐색(Beam Search)은 대안적인 예측 결과를 탐색하기 위해 여러 후보 시퀀스(Candidate Sequence)를 유지한다. 샘플링 기반 방법(Sampling-Based Method)은 생성 과정에 제어된 무작위성(Controlled Randomness)을 도입한다. 적절한 디코딩 전략은 응용 분야에서 결정론적 정확성(Deterministic Accuracy), 출력 다양성(Output Diversity), 연산 지연 시간(Computational Latency) 중 무엇을 우선시하는지에 따라 달라진다.

트랜스포머 기반 시퀀스 간 아키텍처(Transformer-Based Sequence-to-Sequence Architecture)는 기존의 순환 연산(Recurrent Computation)을 어텐션 기반 연산(Attention-Based Operation)으로 대체한다. 인코더 자기 어텐션(Encoder Self-Attention)은 입력 위치 전반에 걸친 문맥적 관계(Contextual Relationship)를 포착하는 반면, 디코더 자기 어텐션(Decoder Self-Attention)은 이전에 생성된 요소를 모델링한다. 교차 어텐션(Cross-Attention)은 인코더 표현과 디코더 표현 사이의 관계를 형성한다. 이러한 메커니즘은 병렬 학습 효율성(Parallel Training Efficiency)을 향상시키고 장거리 문맥 정보(Long-Range Contextual Information)에 대한 더욱 유연한 접근을 제공한다.

실용적인 시퀀스 간 학습(Practical Sequence-to-Sequence Learning)을 위해서는 적절한 전처리(Preprocessing), 토큰화(Tokenization), 패딩(Padding), 마스킹(Masking), 시퀀스 경계 관리(Sequence Boundary Management)가 필요하다. 특수 토큰(Special Token)은 일반적으로 출력 시퀀스의 시작과 종료를 식별하는 데 사용된다. 패딩 마스크(Padding Mask)는 인위적으로 추가된 시퀀스 요소가 관련 연산에 영향을 미치는 것을 방지하며, 인과적 마스크(Causal Mask)는 디코더가 미래 목표 정보(Future Target Information)에 접근하는 것을 방지한다. 이러한 메커니즘은 가변 길이 시퀀스 배치(Variable-Length Sequence Batch) 전반에 걸쳐 일관된 학습을 지원한다.

시퀀스 간 모델의 평가 방법(Evaluation Method)은 대상 응용 분야(Target Application)의 특성에 따라 달라진다. 기계 번역(Machine Translation)은 일반적으로 이중 언어 평가 보조 지표(Bilingual Evaluation Understudy, BLEU)와 관련 의미적 평가 지표(Semantic Evaluation Metric)를 사용하며, 문서 요약(Document Summarization)은 재현율 기반 요약 평가 지표(Recall-Oriented Understudy for Gisting Evaluation, ROUGE)를 자주 활용한다. 음성 인식 시스템(Speech Recognition System)은 단어 오류율(Word Error Rate, WER)을 사용하며, 궤적 예측(Trajectory Forecasting) 응용 분야는 변위(Displacement) 및 예측 오차 측정값(Prediction Error Measurement)을 활용한다. 종합적인 평가(Comprehensive Evaluation)는 의미적 정확성(Semantic Correctness), 시간적 일관성(Temporal Consistency), 연산 효율성을 고려해야 한다.

시퀀스 간 모델은 기존의 자연어 처리(Natural Language Processing, NLP)를 넘어 다양한 응용 분야를 지원한다. 로봇 및 자율 시스템(Robotic and Autonomous System)에서는 과거 센서 관측값(Historical Sensor Observation)을 미래 궤적(Future Trajectory), 제어 시퀀스(Control Sequence) 또는 구조화된 행동 계획(Structured Action Plan)으로 변환할 수 있다. 산업적 응용 분야(Industrial Application)에는 다단계 시계열 예측(Multistep Time-Series Forecasting), 예지 보전(Predictive Maintenance), 운영 시퀀스 생성(Operational Sequence Generation)이 포함된다. 유연한 입출력 구조(Flexible Input-Output Structure)는 이기종 순차 표현(Heterogeneous Sequential Representation) 사이의 관계를 학습할 수 있도록 한다.

현대적인 시퀀스 간 학습(Modern Sequence-to-Sequence Learning)은 어텐션 메커니즘, 사전 학습된 인코더-디코더 모델(Pretrained Encoder-Decoder Model), 멀티모달 아키텍처(Multimodal Architecture), 효율적인 상태 공간 모델(Efficient State Space Model)을 통해 지속적으로 발전하고 있다. 대규모 사전 학습(Large-Scale Pretraining)은 다양한 작업에 대한 문맥 표현과 적응 능력(Adaptation Capability)을 향상시키며, 고도화된 디코딩 및 정렬 전략(Advanced Decoding and Alignment Strategy)은 생성 신뢰성(Generation Reliability)을 개선한다. 이러한 발전은 시퀀스 간 모델링을 생성형 인공지능(Generative Artificial Intelligence)과 지능형 순차 의사결정(Intelligent Sequential Decision-Making)을 위한 핵심 패러다임(Fundamental Paradigm)으로 확립하고 있다.

## 13.05 Modern Sequence Learning

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

현대적인 시퀀스 학습(Modern Sequence Learning)은 다양한 응용 분야에서 순서가 있는 정보(Ordered Information)를 처리하고, 해석하며, 생성하도록 설계된 신경망 아키텍처(Neural Network Architecture)의 발전을 나타낸다. 전통적인 시퀀스 모델(Sequence Model)은 주로 순환 연산(Recurrent Computation)과 고정 차원 메모리 표현(Fixed-Dimensional Memory Representation)에 의존하는 반면, 현대적인 접근 방식은 학습 효율성(Learning Efficiency)과 문맥적 이해(Contextual Understanding)를 향상시키기 위해 어텐션 메커니즘(Attention Mechanism), 병렬 처리(Parallel Processing), 구조화된 상태 표현(Structured State Representation), 대규모 사전 학습(Large-Scale Pretraining)을 통합한다.

기존 순환 신경망(Recurrent Neural Network, RNN)의 한계는 대안적인 시퀀스 학습 아키텍처(Alternative Sequence Learning Architecture)의 개발을 촉진하였다. 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 시간적 메모리 유지(Temporal Memory Retention) 능력을 향상시키지만, 순차적 연산 의존성(Sequential Computational Dependency)으로 인해 병렬화(Parallelization)가 제한된다. 현대적인 아키텍처는 더욱 직접적인 정보 전달 경로(Information Pathway)와 효율적인 장거리 의존성 학습(Long-Range Dependency Learning)을 지원하는 연산 메커니즘(Computational Mechanism)을 도입하여 이러한 한계를 해결한다.

어텐션 메커니즘(Attention Mechanism)은 현대적인 시퀀스 학습의 핵심적인 기술적 발전을 나타낸다. 과거 정보(Historical Information)를 순환 은닉 상태(Recurrent Hidden State)에만 압축하는 대신, 어텐션은 모델이 시퀀스 요소(Sequence Element) 사이의 관련성 높은 관계를 동적으로 식별할 수 있도록 한다. 서로 다른 위치에 문맥 의존적 중요도 가중치(Context-Dependent Importance Weight)를 할당함으로써 어텐션 메커니즘은 정보 검색(Information Retrieval), 문맥 표현(Contextual Representation), 복잡한 순차적 의존성(Sequential Dependency)의 모델링 능력을 향상시킨다.

트랜스포머 아키텍처(Transformer Architecture)는 기존의 순환 구조를 자기 어텐션(Self-Attention)과 순방향 변환(Feedforward Transformation)으로 대체함으로써 어텐션 기반 시퀀스 학습(Attention-Based Sequence Learning)을 확장한다. 자기 어텐션은 아키텍처의 마스킹 제약조건(Masking Constraint)에 따라 개별 시퀀스 요소가 다른 관련 요소와 직접적으로 상호작용할 수 있도록 한다. 이러한 연산 구조(Computational Structure)는 학습 과정에서 병렬 처리를 지원하며, 광범위한 문맥적 구간(Contextual Interval)에 걸친 관계를 학습하기 위한 유연한 메커니즘을 제공한다.

위치 정보(Positional Information)는 어텐션 기반 시퀀스 아키텍처(Attention-Based Sequence Architecture)에서 필수적인 역할을 수행한다. 이는 표준 자기 어텐션(Standard Self-Attention)이 본질적으로 입력 요소의 순서를 구분하지 못하기 때문이다. 위치 임베딩(Positional Embedding), 정현파 인코딩(Sinusoidal Encoding), 상대 위치 표현(Relative Position Representation), 회전 위치 임베딩(Rotary Positional Embedding, RoPE)은 시퀀스 구조(Sequence Structure)에 관한 정보를 도입한다. 이러한 메커니즘을 통해 모델은 순차 데이터(Sequential Data) 내부의 순서(Ordering), 상대적 거리(Relative Distance), 위치 의존적 관계(Position-Dependent Relationship)를 인식할 수 있다.

표준 자기 어텐션의 연산 복잡도(Computational Complexity)는 시퀀스 길이(Sequence Length)에 따라 제곱의 비율로 증가하므로, 광범위한 문맥 정보(Contextual Information)를 처리하는 응용 분야에서 문제가 발생한다. 효율적인 어텐션 메커니즘(Efficient Attention Mechanism)은 희소 연결성(Sparse Connectivity), 지역 어텐션 윈도우(Local Attention Window), 저계수 근사(Low-Rank Approximation), 커널 기반 변환(Kernel-Based Transformation)을 통해 이러한 한계를 해결한다. 이러한 접근 방식은 관련성이 높은 순차적 관계에 대한 접근 능력을 유지하면서 연산 및 메모리 요구사항(Computational and Memory Requirement)을 감소시키는 것을 목표로 한다.

시간 합성곱 신경망(Temporal Convolutional Network, TCN)은 시간 차원(Temporal Dimension)에 적용되는 합성곱 연산(Convolutional Operation)을 통해 현대적인 시퀀스 학습을 위한 대안적 접근 방식을 제공한다. 인과적 합성곱(Causal Convolution)은 미래 관측값(Future Observation)에 대한 접근을 방지하며, 팽창 합성곱(Dilated Convolution)은 신경망 깊이(Network Depth)를 비례적으로 증가시키지 않고도 유효 수용 영역(Effective Receptive Field)을 확장한다. 이러한 아키텍처는 병렬 연산(Parallel Computation)을 지원하며, 예측(Forecasting)과 신호 처리(Signal Processing) 응용 분야에서 계층적 시간 패턴(Hierarchical Temporal Pattern)을 효율적으로 포착할 수 있다.

상태 공간 모델(State Space Model, SSM)은 긴 시퀀스를 효율적으로 처리하기 위한 중요한 아키텍처로 등장하였다. 상태 공간 모델은 수학적 제어 이론(Mathematical Control Theory)에서 영감을 얻은 내부 상태 전이(Internal State Transition)와 관측 변환(Observation Transformation)을 통해 시퀀스 동역학(Sequence Dynamics)을 표현한다. 현대적인 신경망 기반 상태 공간 아키텍처(Neural State Space Architecture)는 학습 가능한 구조화된 변환(Trainable Structured Transformation)과 효율적인 연산 알고리즘(Computational Algorithm)을 통합하여, 연산 및 메모리 확장 특성(Computational and Memory Scaling Characteristic)을 유리하게 유지하면서 방대한 시퀀스를 처리할 수 있도록 한다.

맘바(Mamba)를 포함한 선택적 상태 공간 아키텍처(Selective State Space Architecture)는 입력 의존적 정보 처리 메커니즘(Input-Dependent Information Processing Mechanism)을 도입하여 기존의 상태 공간 모델링(State Space Modeling)을 확장한다. 이러한 메커니즘은 관측값이 내부 상태(Internal State)에 영향을 미치는 방식과 과거 정보가 유지되는 방식을 동적으로 제어한다. 효율적인 스캔 알고리즘(Efficient Scan Algorithm)은 병렬화 가능한 학습 연산(Parallelizable Training Computation)을 지원하며, 순환 추론(Recurrent Inference)은 연속적인 시퀀스 처리(Continuous Sequence Processing)에 적합한 간결한 내부 상태(Compact Internal State)를 유지할 수 있다.

하이브리드 시퀀스 아키텍처(Hybrid Sequence Architecture)는 문맥적 이해, 메모리 효율성(Memory Efficiency), 추론 성능(Inference Performance) 사이의 균형을 유지하기 위해 상호 보완적인 연산 메커니즘(Complementary Computational Mechanism)을 결합한다. 어텐션 계층(Attention Layer)은 선택된 문맥 정보에 직접적으로 접근할 수 있도록 하는 반면, 순환 또는 상태 공간 구성 요소(Recurrent or State Space Component)는 시퀀스 이력(Sequence History)에 대한 간결한 표현을 유지한다. 합성곱 구성 요소(Convolutional Component)는 지역적 시간 패턴(Local Temporal Pattern)을 추가적으로 포착하여 모델이 다양한 시간적 규모(Temporal Scale)에 걸친 정보를 통합할 수 있도록 한다.

자기지도 학습(Self-Supervised Learning, SSL)은 현대적인 시퀀스 아키텍처의 핵심 학습 패러다임(Training Paradigm)으로 자리 잡았다. 자기회귀 예측(Autoregressive Prediction), 마스킹된 시퀀스 복원(Masked Sequence Reconstruction), 대조 학습(Contrastive Learning), 잡음 제거 목적 함수(Denoising Objective)는 모델이 대량의 레이블이 없는 순차 데이터(Unlabeled Sequential Data)로부터 의미 있는 표현을 추출할 수 있도록 한다. 이러한 접근 방식은 수동으로 주석이 지정된 데이터세트(Manually Annotated Dataset)에 대한 의존성을 감소시키고, 다양한 다운스트림 응용 분야(Downstream Application)에 적응할 수 있는 전이 가능한 표현(Transferable Representation)을 형성한다.

대규모 시퀀스 사전 학습(Large-Scale Sequence Pretraining)은 언어(Language), 오디오(Audio), 비디오(Video), 생물학적 시퀀스(Biological Sequence), 로봇 관측값(Robotic Observation)을 처리할 수 있는 기반 모델(Foundation Model)의 등장에 크게 기여하였다. 멀티모달 시퀀스 학습(Multimodal Sequence Learning)은 이기종 정보(Heterogeneous Information)를 공유 연산 표현(Shared Computational Representation)으로 통합함으로써 이러한 능력을 확장한다. 이러한 아키텍처는 언어적 명령(Linguistic Instruction), 시각적 관측값(Visual Observation), 환경 상태(Environmental State), 순차적 행동(Sequential Action) 사이의 관계를 학습할 수 있다.

현대적인 시퀀스 학습은 체화 인공지능(Embodied Artificial Intelligence)과 자율 시스템(Autonomous System)에서 연속적인 의사결정(Continuous Decision-Making)을 지원한다. 과거 센서 측정값(Historical Sensor Measurement), 환경 관측값(Environmental Observation), 이전 행동(Previous Action)을 통합하여 시스템 상태(System State)를 추정하고 미래 행동(Future Behavior)을 예측할 수 있다. 시퀀스 기반 세계 모델(Sequence-Based World Model)과 행동 생성 아키텍처(Action Generation Architecture)는 궤적 예측(Trajectory Forecasting), 행동 계획(Behavioral Planning), 적응 제어(Adaptive Control), 문맥 인식 로봇 상호작용(Context-Aware Robotic Interaction)을 위한 메커니즘을 제공한다.

현대적인 시퀀스 아키텍처의 실용적인 배포(Practical Deployment)를 위해서는 예측 정확도(Predictive Accuracy), 문맥 길이(Context Length), 추론 지연 시간(Inference Latency), 메모리 소비(Memory Consumption), 에너지 효율성(Energy Efficiency) 사이의 균형을 유지해야 한다. 키-값 캐싱(Key-Value Caching, KV Caching), 양자화(Quantization), 최적화된 연산 커널(Optimized Computational Kernel), 간결한 상태 표현(Compact State Representation)은 배포 성능(Deployment Performance)을 향상시킬 수 있다. 스트리밍 응용 분야(Streaming Application)에서는 추가적으로 인과적 처리(Causal Processing), 일관된 상태 관리(Consistent State Management), 정보 누출(Information Leakage)을 발생시키지 않으면서 변화하는 운영 조건(Operational Condition)에 적응하기 위한 메커니즘이 필요하다.

현대적인 시퀀스 학습의 지속적인 발전은 기존의 시간적 패턴 인식(Temporal Pattern Recognition)에서 확장 가능한 문맥 모델링(Scalable Contextual Modeling)과 지능형 순차 의사결정(Intelligent Sequential Decision-Making)으로의 전환을 반영한다. 향후 기술 발전은 효율적인 어텐션(Efficient Attention), 적응형 메모리(Adaptive Memory), 구조화된 상태 동역학(Structured State Dynamics), 멀티모달 표현(Multimodal Representation), 예측적 세계 모델(Predictive World Model)을 점차 더욱 긴밀하게 통합할 것이다. 이러한 능력은 생성형 인공지능(Generative Artificial Intelligence), 자율 에이전트(Autonomous Agent), 물리 인공지능 시스템(Physical AI System)의 발전을 위한 중요한 기반을 제공한다.
