**Volume 00.02. Modern Deep Learning**

# 20. Deep Reinforcement Learning

## 20.00 Deep Value Methods

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

심층 가치 기반 방법(Deep Value Methods)은 신경망(Neural Networks)을 활용하여 상태(State)와 행동(Action)의 장기적인 이점을 추정하는 심층 강화학습(Deep Reinforcement Learning)의 핵심적인 접근 방식이다. 명시적인 조회 테이블(Lookup Table)에 의존하는 전통적인 가치 기반 알고리즘(Value-based Algorithms)과 달리, 심층 가치 기반 방법은 비선형 함수 근사기(Nonlinear Function Approximator)를 활용하여 복잡한 가치 함수(Value Function)를 표현한다. 이러한 접근 방식은 기존의 테이블 기반 표현(Tabular Representation)이 계산적으로 비효율적인 고차원 환경(High-dimensional Environment)에서도 지능형 에이전트(Intelligent Agent)가 동작할 수 있도록 한다.

심층 가치 기반 방법의 이론적 기반은 에이전트(Agent)와 환경(Environment) 사이의 순차적 상호작용(Sequential Interaction)을 설명하는 마르코프 의사결정 과정(Markov Decision Process, MDP)에서 비롯된다. 각 시간 단계(Time Step)에서 에이전트는 상태를 관찰하고, 행동을 선택하며, 보상(Reward)을 받은 후 다른 상태로 전이한다. 학습의 목적은 단순히 가장 높은 즉각적 보상(Immediate Reward)을 제공하는 행동을 선택하는 것이 아니라, 시간에 따른 기대 누적 할인 보상(Expected Cumulative Discounted Reward)을 최대화하는 것이다.

가치 함수(Value Function)는 특정 상태 또는 행동과 관련된 미래 보상(Future Reward)의 정량적 추정치를 제공한다. 상태 가치 함수(State-value Function) V(s)는 주어진 정책(Policy)에 따라 특정 상태에서 얻을 수 있는 기대 반환값(Expected Return)을 나타낸다. 반면 행동 가치 함수(Action-value Function) Q(s, a)는 해당 상태에서 특정 행동을 선택하고 이후 주어진 정책을 따를 때 얻을 수 있는 기대 반환값을 추정한다. 이러한 함수는 다양한 의사결정 대안(Decision Alternatives)을 평가하기 위한 수학적 기반(Mathematical Foundation)을 제공한다.

벨만 방정식(Bellman Equation)은 현재 상태 또는 행동의 가치와 후속 상태(Subsequent State)의 기대 가치 사이의 재귀적 관계(Recursive Relationship)를 정의한다. 장기 반환값(Long-term Return)을 즉각적 보상과 할인된 미래 반환값(Discounted Future Return)으로 분해함으로써 벨만 방정식은 점진적인 가치 추정(Incremental Value Estimation)을 가능하게 한다. 심층 가치 기반 방법은 이러한 재귀적 구조를 활용하여 환경의 상태 전이 확률(State Transition Probability)에 대한 완전한 지식 없이도 학습 목표값(Learning Target)을 구성한다.

시간차 학습(Temporal Difference Learning, TD Learning)은 환경과의 상호작용을 통해 가치 추정치(Value Estimate)를 갱신하는 핵심 메커니즘(Mechanism)이다. 전체 에피소드(Episode)가 종료될 때까지 기다리는 대신, 시간차 학습은 관측된 보상(Observed Reward)과 추정된 미래 가치(Estimated Future Value)를 활용하여 예측값을 갱신한다. 예측된 가치와 새롭게 구성된 목표값 사이의 차이를 시간차 오차(Temporal Difference Error)라고 하며, 이는 신경망 매개변수(Neural Network Parameters)를 조정하기 위한 학습 신호(Learning Signal)를 제공한다.

심층 신경망(Deep Neural Network)은 이미지(Image), 센서 측정값(Sensor Measurement), 다차원 상태 벡터(Multidimensional State Vector)를 포함한 복잡한 관측값(Observation)으로부터 표현(Representation)을 직접 학습함으로써 기존의 가치 추정 방법을 확장한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 특징(Spatial Feature)을 추출할 수 있으며, 순환 신경망(Recurrent Neural Network, RNN)과 트랜스포머(Transformer)는 과거 정보를 통합할 수 있다. 이러한 학습된 표현(Learned Representation)은 환경 조건(Environmental Condition)과 장기적인 의사결정 결과(Long-term Decision Outcome) 사이의 관계를 가치 함수가 포착할 수 있도록 한다.

심층 Q 학습(Deep Q-learning)은 이산 행동 공간(Discrete Action Space)을 가진 환경에서 심층 가치 추정을 구현하는 대표적인 방법이다. 신경망은 행동 가치 함수를 근사하고, 선택 가능한 행동과 관련된 기대 반환값을 예측한다. 학습 과정(Training Process)에서 신경망은 현재 예측값과 벨만 최적성 방정식(Bellman Optimality Equation)으로부터 도출된 목표값 사이의 차이를 최소화한다. 이를 통해 행동 선택(Action Selection)의 품질을 점진적으로 향상시킨다.

경험 재현(Experience Replay)은 이전에 관측된 상태 전이(Transition)를 재현 버퍼(Replay Buffer)에 저장함으로써 학습 안정성(Learning Stability)을 향상시킨다. 에이전트는 연속적인 환경 상호작용만을 이용하여 학습하는 대신, 저장된 경험으로부터 학습 배치(Training Batch)를 표본 추출(Sampling)한다. 이러한 메커니즘은 학습 표본 사이의 시간적 상관관계(Temporal Correlation)를 감소시키고, 데이터 활용도(Data Utilization)를 향상시키며, 가치 있는 경험이 가치 신경망(Value Network)의 최적화(Optimization)에 반복적으로 기여할 수 있도록 한다.

목표 신경망(Target Network)은 심층 가치 추정의 안정성을 확보하기 위한 추가적인 메커니즘을 제공한다. 동일한 신경망이 예측값과 학습 목표값을 동시에 생성하는 경우, 매개변수 갱신(Parameter Update)으로 인해 목표값이 급격하게 변화하면서 불안정한 최적화 동역학(Optimization Dynamics)이 발생할 수 있다. 매개변수를 주기적으로 또는 점진적으로 갱신하는 별도의 목표 신경망을 사용하면 이러한 피드백 효과(Feedback Effect)를 감소시키고, 학습 과정에서 더욱 일관된 기준값(Reference Value)을 제공할 수 있다.

탐색(Exploration)과 활용(Exploitation)은 가치 기반 의사결정(Value-based Decision-making)에서 서로 경쟁하는 요구사항을 나타낸다. 활용은 가장 높은 추정 가치를 가진 행동을 선택하는 반면, 탐색은 더 높은 장기적 보상을 제공할 가능성이 있는 대안적 행동을 조사한다. 엡실론 탐욕 탐색(Epsilon-greedy Exploration), 매개변수 잡음(Parameter Noise), 불확실성 인식 행동 선택(Uncertainty-aware Action Selection)과 같은 전략은 에이전트가 다양한 경험을 획득하고 차선의 행동(Suboptimal Behavior)으로 조기에 수렴하는 현상(Premature Convergence)을 감소시키는 데 기여한다.

심층 가치 기반 방법의 안정성은 여전히 중요한 이론적·실용적 과제(Theoretical and Practical Challenge)로 남아 있다. 비선형 함수 근사(Nonlinear Function Approximation), 부트스트래핑(Bootstrapping), 비정책 학습(Off-policy Learning)의 결합은 일반적으로 치명적인 삼요소(Deadly Triad)라고 불린다. 이러한 구성 요소 사이의 상호작용은 부정확한 가치 추정, 진동하는 학습 동역학(Oscillating Learning Dynamics), 또는 발산(Divergence)을 유발할 수 있다. 따라서 적절한 최적화 설정(Optimization Setting), 경험 재현 메커니즘(Replay Mechanism), 목표값 구성(Target Construction)이 필수적이다.

분포적 가치 학습(Distributional Value Learning)은 각 행동을 단일 기대값(Expected Value)으로 표현하는 대신, 미래 반환값의 확률 분포(Probability Distribution)를 추정함으로써 기존의 접근 방식을 확장한다. 이러한 풍부한 표현은 발생 가능한 결과의 변동성(Variability)을 포착하고, 환경의 불확실성(Environmental Uncertainty)에 대한 추가적인 정보를 제공한다. 분포적 학습 방법(Distributional Learning Methods)은 학습 성능(Learning Performance)을 향상시킬 수 있지만, 위험 민감형 의사결정(Risk-sensitive Decision-making)을 수행하기 위해서는 명시적으로 정의된 목적(Objective)이 필요하다.

심층 가치 기반 방법은 대규모 행동 공간(Large Action Space) 또는 연속 행동 공간(Continuous Action Space)을 가진 환경에서도 한계에 직면한다. 가장 높은 추정 가치를 가진 행동을 식별하기 위해 높은 계산 비용(Computational Cost)이 요구되는 최적화 과정이 필요할 수 있기 때문이다. 행동 이산화(Action Discretization)는 이러한 문제를 단순화할 수 있지만, 제어 정밀도(Control Precision)를 감소시킬 수 있다. 대안적인 접근 방식은 구조화된 가치 표현(Structured Value Representation)을 도입하거나 가치 추정과 정책 신경망(Policy Network)을 결합하여 더욱 유연한 의사결정을 지원한다.

심층 가치 기반 방법의 실용적인 응용 분야에는 자율 주행 및 항법(Autonomous Navigation), 로봇 작업 선택(Robotic Task Selection), 산업 일정 계획(Industrial Scheduling), 자원 할당(Resource Allocation), 적응형 시스템 관리(Adaptive System Management) 등이 포함된다. 이러한 환경에서 가치 함수는 운영 효율성(Operational Efficiency), 에너지 소비(Energy Consumption), 작업 완료(Task Completion), 장기적 성능(Long-term Performance)을 기준으로 의사결정을 평가할 수 있다. 그러나 추정된 가치만으로는 물리적 안전성(Physical Safety)을 보장할 수 없으므로 독립적인 제약조건(Independent Constraint)과 검증(Validation)이 필요하다.

궁극적으로 심층 가치 기반 방법은 고전적 강화학습 이론(Classical Reinforcement Learning Theory)과 현대적인 신경망 표현 학습(Neural Representation Learning)을 연결하는 가교 역할을 수행한다. 이러한 방법의 효과는 정확한 가치 추정(Accurate Value Estimation), 유용한 정보를 제공하는 보상(Informative Reward), 충분한 탐색(Sufficient Exploration), 안정적인 최적화(Stable Optimization), 대표성 있는 환경 경험(Representative Environmental Experience)에 의존한다. 이러한 원리는 고도화된 심층 Q 신경망(Deep Q-Network, DQN) 아키텍처, 심층 정책 최적화(Deep Policy Optimization), 행위자-비평자 시스템(Actor-Critic System), 확장 가능한 강화학습 프레임워크(Scalable Reinforcement Learning Framework)의 기반을 제공한다.

## 20.01 DQN and Variants

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

심층 Q 신경망(Deep Q-Network, DQN)은 고전적인 Q 학습(Q-learning)과 심층 신경망(Deep Neural Network)을 통합함으로써 강화학습(Reinforcement Learning)의 중요한 발전을 이끌어낸 방법이다. 전통적인 Q 학습은 행동 가치(Action Value)를 테이블에 저장하기 때문에 대규모 또는 고차원 상태 공간(High-dimensional State Space)을 가진 환경에는 적합하지 않다. DQN은 이러한 명시적 표현(Explicit Representation)을 매개변수화된 신경망(Parameterized Neural Network)으로 대체하여 행동 가치 함수(Action-value Function)를 근사하고, 학습된 경험을 이전에 관측하지 않은 상태로 일반화(Generalization)한다.

DQN의 근본적인 목적은 주어진 상태에서 특정 행동을 선택한 이후 획득할 수 있는 최대 기대 누적 할인 보상(Expected Cumulative Discounted Reward)을 나타내는 최적 행동 가치 함수(Optimal Action-value Function)를 추정하는 것이다. 신경망은 환경 관측값(Environmental Observation)을 입력으로 받아 선택 가능한 이산 행동(Discrete Action)에 대한 추정 가치(Estimated Value)를 생성한다. 에이전트(Agent)는 이러한 예측값에 따라 행동을 선택하면서 의사결정 능력(Decision-making Capability)을 점진적으로 향상시킬 수 있다.

DQN은 즉각적 보상(Immediate Reward)과 미래 행동 가치의 할인된 추정치(Discounted Estimate)를 결합하는 벨만 최적성 방정식(Bellman Optimality Equation)을 활용하여 학습 목표값(Learning Target)을 구성한다. 예측된 행동 가치와 구성된 목표값 사이의 차이는 시간차 오차(Temporal Difference Error)로 정의된다. 신경망 매개변수(Neural Network Parameters)는 역전파(Backpropagation)와 경사 기반 최적화(Gradient-based Optimization)를 통해 최적화되며, 일반적으로 평균 제곱 오차(Mean Squared Error, MSE) 또는 후버 손실(Huber Loss)을 활용하여 예측값 사이의 차이를 감소시킨다.

경험 재현(Experience Replay)은 학습 안정성(Training Stability)과 표본 효율성(Sample Efficiency)을 향상시키는 DQN의 핵심 구성 요소이다. 상태(State), 행동(Action), 보상(Reward), 후속 상태(Subsequent State), 종료 지표(Termination Indicator)를 포함하는 환경 전이 정보(Environmental Transition)는 재현 버퍼(Replay Buffer)에 저장된다. 무작위로 표본 추출된 미니배치(Randomly Sampled Minibatch)는 연속적인 관측값 사이의 시간적 상관관계(Temporal Correlation)를 감소시키고, 이전에 수집된 경험이 신경망 최적화(Neural Network Optimization)에 반복적으로 기여할 수 있도록 한다.

목표 신경망(Target Network)은 학습 과정에서 급격하게 변화하는 가치 추정치(Value Estimate)로 인해 발생하는 불안정성(Instability)을 해결한다. DQN은 학습과 행동 선택(Action Selection)을 담당하는 온라인 신경망(Online Network)과 미래 가치 추정치를 계산하는 별도의 목표 신경망을 유지한다. 주기적인 매개변수 동기화(Parameter Synchronization) 또는 점진적인 매개변수 갱신(Parameter Update)은 학습 목표값을 안정화하고, 예측값과 최적화 목적(Optimization Objective) 사이에서 발생할 수 있는 파괴적인 피드백(Destructive Feedback)을 감소시킨다.

기존 DQN의 탐색(Exploration)은 일반적으로 무작위 행동 선택(Random Action Selection)과 추정 행동 가치에 기반한 탐욕적 의사결정(Greedy Decision-making) 사이의 균형을 유지하는 엡실론 탐욕 전략(Epsilon-greedy Strategy)에 의존한다. 초기 학습 단계에서는 높은 탐색 확률(Exploration Probability)을 통해 다양한 환경 경험(Environmental Experience)의 발견을 촉진한다. 학습이 진행됨에 따라 탐색 확률을 점진적으로 감소시킬 수 있으며, 이를 통해 에이전트는 획득한 지식을 활용(Exploitation)하면서도 개선된 행동을 발견할 수 있는 기회를 유지한다.

이중 DQN(Double DQN)은 기존 Q 학습에서 발생하는 과대 추정 편향(Overestimation Bias)을 해결한다. 표준 DQN(Standard DQN)은 동일한 목표 신경망의 추정치를 사용하여 가장 높은 가치를 가진 행동을 식별하고 평가하기 때문에 추정 오차(Estimation Error)가 증폭될 수 있다. 이중 DQN은 온라인 신경망을 통해 행동을 선택하고 목표 신경망을 통해 해당 행동을 평가함으로써 이러한 연산을 분리한다. 이를 통해 체계적인 과대 추정(Systematic Overestimation)을 감소시키고 가치 추정의 신뢰성(Value Estimation Reliability)을 향상시킨다.

듀얼링 DQN(Dueling DQN)은 상태 가치 추정(State-value Estimation)과 행동 이점 추정(Action-advantage Estimation)을 분리하는 신경망 아키텍처(Neural Network Architecture)를 도입한다. 상태 가치 스트림(State-value Stream)은 특정 상태의 전반적인 바람직성을 평가하는 반면, 이점 스트림(Advantage Stream)은 개별 행동의 상대적인 이점(Relative Benefit)을 추정한다. 이러한 표현을 결합함으로써 선택 가능한 행동 사이의 차이가 상대적으로 중요하지 않은 경우에도 신경망은 유용한 상태 평가(State Evaluation)를 학습할 수 있다.

우선순위 기반 경험 재현(Prioritized Experience Replay, PER)은 저장된 상태 전이에 서로 다른 표본 추출 확률(Sampling Probability)을 할당함으로써 기존 경험 재현 방식을 개선한다. 더 큰 시간차 오차(Temporal Difference Error)와 관련된 경험은 일반적으로 더 많은 정보를 제공하는 것으로 간주되며, 더 높은 빈도로 표본 추출된다. 중요도 표본 추출 가중치(Importance Sampling Weight)는 이로 인해 발생하는 표본 추출 편향(Sampling Bias)을 보정하는 데 기여하며, 비균일 표본 추출(Nonuniform Sampling)로 인한 왜곡을 감소시키면서 학습 효율성(Learning Efficiency)을 향상시킨다.

다단계 학습(Multi-step Learning)은 여러 환경 전이(Environmental Transition)에 걸쳐 누적된 보상을 통합함으로써 기존의 단일 단계 시간차 갱신(Single-step Temporal Difference Update)을 확장한다. 즉각적 보상과 후속 가치 예측(Subsequent Value Prediction)에만 의존하는 대신, 다단계 목표값(Multi-step Target)은 더 긴 시간적 구간(Temporal Interval)에 걸쳐 보상 정보를 전파한다. 이러한 접근 방식은 지연 보상 환경(Delayed-reward Environment)에서 학습을 가속할 수 있지만, 더 긴 구간을 사용하는 목표값은 추정 분산(Estimation Variance)을 증가시킬 수 있다.

분포적 DQN 방법(Distributional DQN Methods)은 미래 반환값(Future Return)의 기대값(Expected Value)만을 예측하는 대신, 해당 반환값의 확률 분포(Probability Distribution)를 추정한다. 일반적으로 C51로 알려진 범주형 DQN(Categorical DQN)은 고정된 이산 지지점(Discrete Support Value)의 집합을 활용하여 반환값 분포(Return Distribution)를 표현한다. 반면 분위수 회귀 DQN(Quantile Regression DQN)은 반환값의 분위수(Return Quantile)를 추정함으로써 결과의 변동성(Outcome Variability)을 유연하게 표현하며, 향상된 가치 학습(Value Learning)과 명시적으로 설계된 위험 민감형 의사결정(Risk-sensitive Decision-making)을 지원할 수 있다.

잡음 신경망(Noisy Networks)은 탐색을 지원하기 위해 신경망 매개변수에 학습 가능한 확률적 섭동(Trainable Stochastic Perturbation)을 도입한다. 개별 행동을 독립적으로 무작위화하는 엡실론 탐욕 전략과 달리, 매개변수 공간 잡음(Parameter-space Noise)은 연속적인 의사결정 과정에서 더욱 일관된 탐색 행동(Exploratory Behavior)을 생성할 수 있다. 이러한 섭동의 크기(Magnitude)는 최적화 과정에서 학습되므로 탐색 특성(Exploration Characteristics)이 환경 경험과 학습 진행 상황(Training Progress)에 적응할 수 있다.

레인보우 DQN(Rainbow DQN)은 상호 보완적인 여러 개선 기법을 하나의 통합 강화학습 아키텍처(Unified Reinforcement Learning Architecture)로 결합한다. 이중 DQN(Double DQN), 듀얼링 신경망(Dueling Networks), 우선순위 기반 경험 재현(Prioritized Experience Replay), 다단계 학습(Multi-step Learning), 분포적 가치 추정(Distributional Value Estimation), 잡음 신경망(Noisy Networks)을 통합한다. 이러한 구성 요소는 기존 DQN의 서로 다른 한계를 해결하며, 종합적으로 표본 효율성과 벤치마크 성능(Benchmark Performance)을 향상시킨다. 다만 그 효과는 여전히 환경 특성(Environmental Characteristics)에 의존한다.

순환 DQN(Recurrent DQN)은 개별 관측값만으로는 실제 내부 상태(Underlying State)에 대한 충분한 정보를 제공할 수 없는 부분 관측 환경(Partially Observable Environment)으로 가치 기반 학습(Value-based Learning)을 확장한다. 심층 순환 Q 신경망(Deep Recurrent Q-Network, DRQN)은 순환 신경망 계층(Recurrent Neural Network Layer)을 통합하여 관측값의 시퀀스(Observation Sequence)를 처리하고 과거 맥락(Historical Context)을 유지한다. 효과적인 구현을 위해서는 시퀀스 인식 경험 재현(Sequence-aware Experience Replay)과 학습 과정에서 순환 신경망의 은닉 상태(Recurrent Hidden State)를 적절하게 관리하는 것이 필요하다.

이러한 장점에도 불구하고 DQN과 그 변형 모델(DQN Variants)은 주로 이산 행동 공간(Discrete Action Space)에 적합하다. 대규모 조합적 행동 공간(Large Combinatorial Action Space)은 계산 요구량(Computational Requirement)을 증가시키며, 연속 제어 문제(Continuous Control Problem)는 모든 행동을 대상으로 하는 행동 가치 최대화(Exhaustive Action-value Maximization)를 비현실적으로 만든다. 행동 이산화(Action Discretization)와 구조화된 가치 표현(Structured Value Representation)은 이러한 한계를 부분적으로 해결할 수 있지만, 연속 제어에서는 정책 최적화(Policy Optimization)와 행위자-비평자 방법(Actor-Critic Methods)이 더욱 적합한 대안을 제공하는 경우가 많다.

DQN의 실용적인 응용 분야(Practical Applications)에는 자율 주행 및 항법(Autonomous Navigation), 로봇 행동 선택(Robotic Behavior Selection), 산업 공정 일정 계획(Industrial Process Scheduling), 에너지 관리(Energy Management), 적응형 자원 할당(Adaptive Resource Allocation) 등이 포함된다. 성공적인 배포(Deployment)를 위해서는 신중하게 설계된 보상(Reward), 대표성 있는 학습 환경(Representative Training Environment), 적절한 탐색 전략(Exploration Strategy), 독립적인 안전 메커니즘(Independent Safety Mechanism)이 필요하다. 성능 평가(Performance Evaluation)에서는 누적 반환값(Cumulative Return), 표본 효율성, 수렴 안정성(Convergence Stability), 강건성(Robustness), 계산 비용(Computational Cost)을 고려해야 한다.

DQN과 그 변형 모델의 발전은 신경망 아키텍처(Neural Network Architecture), 통계적 추정 기법(Statistical Estimation Technique), 탐색 메커니즘(Exploration Mechanism), 최적화 전략(Optimization Strategy)이 어떻게 상호 결합되어 강화학습의 성능을 향상시킬 수 있는지를 보여준다. 그러나 어떠한 개별 변형 모델도 모든 환경에서 우수한 성능을 보장하지는 않는다. 따라서 알고리즘 선택(Algorithm Selection)은 작업 특성(Task Characteristics), 가용 계산 자원(Available Computational Resources), 행동 공간의 복잡성(Action-space Complexity), 운영 제약조건(Operational Constraint)을 종합적으로 반영해야 한다.

## 20.02 Deep Policy Optimization

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

심층 정책 최적화(Deep Policy Optimization)는 신경망(Neural Network)을 활용하여 의사결정 정책(Decision-making Policy)을 직접 매개변수화(Parameterization)하고 최적화(Optimization)하는 심층 강화학습(Deep Reinforcement Learning)의 핵심적인 접근 방식이다. 추정된 행동 가치(Action Value)로부터 행동을 도출하는 가치 기반 방법(Value-based Methods)과 달리, 정책 최적화는 환경 관측값(Environmental Observation)에서 행동(Action) 또는 행동 분포(Action Distribution)로의 매핑(Mapping)을 학습한다. 이러한 접근 방식은 연속 제어(Continuous Control)와 고차원 의사결정 공간(High-dimensional Decision Space)을 포함하는 복잡한 환경에서 특히 효과적이다.

정책(Policy)은 다양한 환경 조건(Environmental Condition)에서 에이전트(Agent)가 행동을 선택하는 방식을 정의한다. 결정론적 정책(Deterministic Policy)은 주어진 상태에 대해 특정 행동을 생성하는 반면, 확률적 정책(Stochastic Policy)은 가능한 행동에 대한 확률 분포(Probability Distribution)를 생성한다. 심층 신경망(Deep Neural Network)은 이미지(Image), 센서 측정값(Sensor Measurement), 과거 시퀀스(Historical Sequence), 다중 모달 환경 정보(Multimodal Environmental Information)를 포함하는 복잡한 관측값을 처리할 수 있는 유연한 정책 표현(Policy Representation)을 제공한다.

심층 정책 최적화의 주요 목적은 환경과의 상호작용(Interaction)을 통해 획득하는 기대 누적 할인 보상(Expected Cumulative Discounted Reward)을 최대화하는 것이다. 정책 매개변수(Policy Parameter)는 유리한 장기적 결과(Long-term Outcome)와 관련된 행동의 선택 확률을 증가시키도록 조정된다. 목표 출력값(Target Output)이 명시적으로 제공되는 지도학습(Supervised Learning)과 달리, 정책 최적화는 환경 피드백(Environmental Feedback)과 표본 추출된 궤적(Sampled Trajectory)을 통해 효과적인 행동을 발견해야 한다.

정책 경사 방법(Policy Gradient Methods)은 매개변수화된 정책(Parameterized Policy)을 직접 최적화하기 위한 수학적 기반(Mathematical Foundation)을 제공한다. 정책 경사 정리(Policy Gradient Theorem)는 기대 반환값(Expected Return)의 경사(Gradient)와 선택된 행동의 확률 사이의 관계를 정의한다. 표본 추출된 경험(Sampled Experience)으로부터 이러한 경사를 추정함으로써 환경의 상태 전이 동역학(Environmental Transition Dynamics)을 명시적으로 모델링하지 않고도 경사 상승법(Gradient Ascent)을 통해 신경망 매개변수(Neural Network Parameter)를 갱신하고 기대 성능(Expected Performance)을 향상시킬 수 있다.

REINFORCE는 완전한 에피소드(Complete Episode)에서 수집된 반환값(Return)을 활용하여 정책 매개변수를 갱신하는 기초적인 몬테카를로 정책 경사 알고리즘(Monte Carlo Policy Gradient Algorithm)이다. 더 높은 관측 반환값(Observed Return)과 관련된 행동은 더욱 강하게 강화되며, 학습된 정책(Learned Policy)에서 해당 행동이 선택될 확률이 증가한다. 이론적으로는 비교적 단순하지만, REINFORCE는 높은 경사 분산(Gradient Variance)과 비효율적인 표본 활용(Sample Utilization) 문제를 겪는 경우가 많으며, 특히 장기 의사결정 문제(Long-horizon Decision Problem)에서 이러한 문제가 두드러진다.

분산 감소(Variance Reduction)는 심층 정책 최적화의 안정성(Stability)과 효율성(Efficiency)을 향상시키는 데 필수적이다. 기준 함수(Baseline Function)는 적절하게 구성될 경우 편향(Bias)을 발생시키지 않으면서 경사 추정치(Gradient Estimate)의 불필요한 변동성을 감소시킨다. 상태 가치 함수(State-value Function)는 일반적으로 기준 함수로 활용되며, 이를 통해 최적화 과정은 특정 상태에서 기대되는 결과보다 우수하거나 열등한 성능을 나타내는 행동을 구분할 수 있다.

이점 함수(Advantage Function)는 기대 정책 성능(Expected Policy Performance)과 비교하여 선택된 행동의 상대적 효과(Relative Effectiveness)를 측정함으로써 더욱 유용한 학습 신호(Learning Signal)를 제공한다. 일반화 이점 추정(Generalized Advantage Estimation, GAE)은 여러 시간 단계(Time Step)에 걸친 시간차 오차(Temporal Difference Error)를 결합하여 추정 편향(Estimation Bias)과 분산(Variance) 사이의 균형을 유지한다. 이러한 메커니즘은 경사 추정의 신뢰성(Gradient Reliability)을 향상시키고 복잡한 순차적 의사결정 환경(Sequential Decision-making Environment)에서 안정적인 정책 갱신(Policy Update)을 지원한다.

신뢰 영역 정책 최적화(Trust Region Policy Optimization, TRPO)는 지나치게 큰 정책 갱신으로 인해 발생하는 불안정성(Instability)을 해결한다. TRPO는 제한 없는 매개변수 변경(Parameter Change)을 허용하는 대신, 쿨백-라이블러 발산(Kullback-Leibler Divergence, KL Divergence)을 활용하여 이전 정책 분포(Previous Policy Distribution)와 갱신된 정책 분포(Updated Policy Distribution) 사이의 발산을 제한한다. 이러한 제약은 급격한 행동 변화(Behavioral Change)를 방지하는 데 기여하지만, 관련된 제약 최적화(Constrained Optimization)는 상당한 계산 복잡성(Computational Complexity)과 구현 복잡성(Implementation Complexity)을 발생시킨다.

근접 정책 최적화(Proximal Policy Optimization, PPO)는 과도한 정책 변화를 억제하는 실용적인 대리 목적 함수(Surrogate Objective Function)를 도입함으로써 신뢰 영역 원리(Trust Region Principle)를 단순화한다. 널리 사용되는 절단 목적 함수(Clipped Objective Function)는 갱신된 정책과 이전 정책 사이의 확률 비율(Probability Ratio)이 사전에 정의된 구간(Predefined Interval)을 벗어날 때 추가적인 최적화 유인(Optimization Incentive)을 제한한다. PPO는 구현 단순성(Implementation Simplicity), 계산 효율성(Computational Efficiency), 학습 안정성(Training Stability) 사이에서 실용적인 균형을 달성한다.

엔트로피 정규화(Entropy Regularization)는 학습 과정에서 확률적 정책이 행동 선택(Action Selection)의 충분한 다양성(Diversity)을 유지하도록 유도한다. 정책 엔트로피(Policy Entropy)를 최적화 목적 함수(Optimization Objective Function)에 통합함으로써 에이전트의 정책이 지나치게 일찍 결정론적으로 변화하는 것을 억제한다. 적절한 엔트로피 계수(Entropy Coefficient)는 탐색(Exploration)과 활용(Exploitation) 사이의 균형을 유지하지만, 과도한 정규화(Excessive Regularization)는 정책이 일관되게 효과적인 의사결정 행동(Decision-making Behavior)으로 수렴하는 것을 방해할 수 있다.

동일 정책 최적화 방법(On-policy Optimization Methods)은 주로 현재 정책(Current Policy) 또는 최근 정책(Recent Policy)에 의해 생성된 경험으로부터 학습하며, 경사 추정치가 의도된 최적화 목적과 일관성을 유지하도록 한다. 비동일 정책 방법(Off-policy Methods)은 서로 다른 행동 정책(Behavior Policy)에 의해 생성된 경험을 재사용할 수 있으므로 표본 효율성(Sample Efficiency)을 향상시킬 가능성이 있다. 그러나 분포 불일치(Distribution Discrepancy)로 인해 발생하는 추정 편향을 제어하고 학습 안정성을 유지하기 위해서는 적절한 보정 메커니즘(Correction Mechanism)이 필요하다.

중요도 표본 추출(Importance Sampling)은 행동 정책(Behavior Policy)과 목표 정책(Target Policy)의 확률 분포 사이에서 발생하는 차이를 보정하는 메커니즘을 제공한다. 서로 다른 정책에서 표본 추출된 경험이 발생할 상대적 가능성(Relative Likelihood)에 따라 가중치(Weight)를 부여함으로써 최적화 과정은 분포 불일치(Distribution Mismatch)를 고려할 수 있다. 그러나 지나치게 큰 중요도 가중치(Importance Weight)는 높은 분산을 가진 경사 추정치(High-variance Gradient Estimate)를 생성할 수 있으므로 절단(Clipping), 정규화(Normalization) 또는 기타 안정화 기법(Stabilization Technique)이 필요하다.

연속 행동 최적화(Continuous Action Optimization)는 기존의 심층 Q 신경망(Deep Q-Network, DQN)과 비교하여 심층 정책 방법(Deep Policy Methods)이 제공하는 주요 장점이다. 정책 신경망(Policy Network)은 가능한 모든 행동을 평가하는 대신 연속 제어 명령(Continuous Control Command)을 직접 생성하거나 연속 확률 분포(Continuous Probability Distribution)를 매개변수화한다. 이러한 능력은 로봇 관절 운동(Robotic Joint Movement), 차량 조향(Vehicle Steering), 구동기 제어(Actuator Control), 궤적 조정(Trajectory Adjustment), 기타 다차원 물리적 과정(Multidimensional Physical Process)을 포함하는 응용 분야를 지원한다.

심층 정책 최적화는 보상 설계(Reward Design), 신경망 아키텍처(Network Architecture), 학습률(Learning Rate), 배치 크기(Batch Size), 환경 동역학(Environmental Dynamics)에 여전히 민감하다. 부적절하게 정의된 보상(Poorly Specified Reward)은 의도하지 않은 행동(Unintended Behavior)을 유도할 수 있으며, 불충분한 탐색(Insufficient Exploration)은 차선의 정책(Suboptimal Policy)을 생성할 수 있다. 보상 정규화(Reward Normalization), 관측값 정규화(Observation Normalization), 경사 절단(Gradient Clipping), 체계적인 초매개변수 평가(Systematic Hyperparameter Evaluation)는 학습 신뢰성(Training Reliability)을 향상시키고 구현 방식에 대한 민감도(Sensitivity)를 감소시킬 수 있다.

대규모 정책 최적화(Large-scale Policy Optimization)는 다양한 경험을 수집하고 학습을 가속하기 위해 병렬 환경 시뮬레이션(Parallel Environment Simulation)을 빈번하게 활용한다. 여러 환경 인스턴스(Environment Instance)는 궤적(Trajectory)을 생성하며, 이러한 궤적은 신경망 갱신을 위한 학습 배치(Training Batch)로 통합된다. 분산 롤아웃 수집(Distributed Rollout Collection)은 계산 처리량(Computational Throughput)을 향상시키지만, 통신 오버헤드(Communication Overhead), 정책 동기화(Policy Synchronization), 시뮬레이션 환경(Simulated Environment)과 실제 환경(Real Environment) 사이의 차이는 여전히 중요한 공학적 고려사항(Engineering Consideration)으로 남아 있다.

심층 정책 최적화의 산업적 응용 분야(Industrial Applications)에는 자율 이동 로봇(Autonomous Mobile Robot, AMR), 로봇 조작(Robotic Manipulation), 적응형 제조(Adaptive Manufacturing), 에너지 관리(Energy Management), 지능형 교통 시스템(Intelligent Transportation System) 등이 포함된다. 정책은 변화하는 환경 조건에서 복잡한 운영 목적(Operational Objective)을 최적화할 수 있다. 그러나 물리적 시스템(Physical System)에 배포(Deployment)하기 위해서는 독립적인 안전 제약조건(Independent Safety Constraint), 광범위한 검증(Extensive Validation), 불확실성 평가(Uncertainty Assessment), 예상하지 못한 운영 조건(Unexpected Operating Condition)으로부터 복구하기 위한 메커니즘이 필요하다.

궁극적으로 심층 정책 최적화는 환경과의 상호작용으로부터 복잡한 행동(Complex Behavior)을 직접 학습하기 위한 유연한 프레임워크(Flexible Framework)를 확립한다. 이러한 접근 방식의 효과는 신뢰성 있는 경사 추정(Reliable Gradient Estimation), 대표성 있는 경험 수집(Representative Experience Collection), 적절한 정책 제약조건(Policy Constraint), 신중하게 정의된 목적(Objective)에 의존한다. 이러한 원리는 고도화된 행위자-비평자 아키텍처(Advanced Actor-Critic Architecture), 최대 엔트로피 강화학습(Maximum-entropy Reinforcement Learning), 다중 에이전트 협조(Multi-agent Coordination), 기반 강화학습 시스템(Foundation Reinforcement Learning System)의 토대를 제공한다.

## 20.03 Advanced Actor Critic

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

고급 행위자-비평자 방법(Advanced Actor-Critic Methods)은 가치 추정(Value Estimation)과 직접적인 정책 최적화(Direct Policy Optimization)를 하나의 통합 심층 강화학습 프레임워크(Unified Deep Reinforcement Learning Framework)로 결합한다. 행위자(Actor)는 에이전트(Agent)가 실행해야 할 행동(Action)을 결정하는 반면, 비평자(Critic)는 해당 행동의 기대 결과(Expected Consequence)를 평가한다. 이러한 상호 보완적 아키텍처(Complementary Architecture)는 순수 가치 기반 방법(Value-based Methods) 또는 정책 기반 방법(Policy-based Methods)이 상당한 한계에 직면하는 복잡한 환경에서 효율적인 학습을 가능하게 한다.

행위자(Actor)는 일반적으로 환경 관측값(Environmental Observation)을 결정론적 행동(Deterministic Action) 또는 확률적 행동 분포(Stochastic Action Distribution)로 매핑(Mapping)하는 심층 신경망(Deep Neural Network)으로 표현된다. 비평자(Critic)는 행위자의 의사결정을 평가하는 상태 가치 함수(State-value Function) 또는 행동 가치 함수(Action-value Function)를 근사한다. 두 구성 요소는 환경과의 상호작용(Environmental Interaction)을 통해 최적화되며, 정책 개선(Policy Improvement)과 가치 추정이 지속적으로 상호 영향을 미치는 피드백 메커니즘(Feedback Mechanism)을 형성한다.

행위자-비평자 아키텍처(Actor-Critic Architecture)는 기존의 몬테카를로 정책 경사 방법(Monte Carlo Policy Gradient Methods)에서 일반적으로 발생하는 높은 경사 분산(Gradient Variance) 문제를 해결한다. 비평자는 완전한 에피소드 반환값(Episodic Return)에만 의존하는 대신 기대 미래 보상(Expected Future Reward)을 추정하고 중간 학습 신호(Intermediate Learning Signal)를 제공한다. 시간차 학습(Temporal Difference Learning, TD Learning)은 점진적인 갱신(Incremental Update)을 가능하게 하여 표본 활용도(Sample Utilization)를 향상시키고 정책 최적화를 가속하지만, 잠재적으로 추정 편향(Estimation Bias)을 발생시킬 수 있다.

이점 행위자-비평자(Advantage Actor-Critic, A2C)는 선택된 행동이 기대 성능보다 우수하거나 열등한지를 평가하기 위해 이점 추정치(Advantage Estimate)를 활용함으로써 정책 학습(Policy Learning)을 개선한다. 여러 환경 인스턴스(Environment Instance)는 동시에 경험을 생성할 수 있으며, 이러한 경험은 동기화된 학습 배치(Synchronized Training Batch)로 통합된다. 이러한 접근 방식은 경험 다양성(Experience Diversity)을 향상시키고 효율적인 병렬 연산(Parallel Computation)을 지원하며, 최적화 과정에서 더욱 일관된 경사 추정치(Gradient Estimate)를 제공한다.

비동기 이점 행위자-비평자(Asynchronous Advantage Actor-Critic, A3C)는 서로 독립적인 환경 인스턴스와 상호작용하고 공유 신경망 매개변수(Shared Neural Network Parameter)를 비동기적으로 갱신하는 다수의 독립 작업자(Independent Worker)를 도입한다. 이러한 아키텍처는 기존의 경험 재현(Experience Replay)을 요구하지 않으면서 수집된 경험 사이의 상관관계(Correlation)를 감소시킨다. 그러나 비동기 갱신(Asynchronous Update)은 경사 정보의 노후화(Gradient Staleness), 동기화 문제(Synchronization Challenge), 비결정론적 학습 동작(Nondeterministic Training Behavior)을 발생시킬 수 있다.

심층 결정론적 정책 경사(Deep Deterministic Policy Gradient, DDPG)는 결정론적 정책 신경망(Deterministic Policy Network)과 행동 가치 비평자(Action-value Critic)를 활용하여 행위자-비평자 학습을 연속 행동 공간(Continuous Action Space)으로 확장한다. 행위자는 연속적인 행동(Continuous Action)을 직접 생성하는 반면, 비평자는 해당 행동의 기대 반환값(Expected Return)을 평가한다. 경험 재현(Experience Replay), 목표 신경망(Target Network), 외부에서 적용되는 탐색 잡음(Exploration Noise)은 비동일 정책 학습(Off-policy Learning)을 지원하지만, 알고리즘은 여전히 초매개변수 선택(Hyperparameter Selection)과 추정 오차(Estimation Error)에 민감하다.

이중 지연 심층 결정론적 정책 경사(Twin Delayed Deep Deterministic Policy Gradient, TD3)는 두 개의 독립적인 비평자 신경망(Critic Network), 지연된 행위자 갱신(Delayed Actor Update), 목표 정책 평활화(Target Policy Smoothing)를 도입하여 DDPG의 여러 한계를 해결한다. 두 목표 가치 추정치(Target Value Estimate) 중 더 작은 값을 사용함으로써 과대 추정 편향(Overestimation Bias)을 감소시킨다. 정책 갱신을 지연시키면 비평자가 행위자에게 영향을 미치기 전에 추정 정확도를 향상시킬 수 있으며, 목표 정책 평활화는 국소적인 가치 추정 오차(Value Estimation Error)를 악용하는 현상을 억제한다.

소프트 행위자-비평자(Soft Actor-Critic, SAC)는 최대 엔트로피 강화학습(Maximum-entropy Reinforcement Learning)을 행위자-비평자 프레임워크(Actor-Critic Framework)에 도입한다. 최적화 목적 함수(Optimization Objective Function)는 기대 누적 보상(Expected Cumulative Reward)과 정책 엔트로피(Policy Entropy)를 결합하여 에이전트가 다양하고 효과적인 행동을 발견하도록 유도한다. 결정론적 정책 방법(Deterministic Policy Methods)과 달리, SAC는 일반적으로 확률적 행위자(Stochastic Actor)와 다중 비평자(Multiple Critics)를 활용하여 탐색(Exploration)을 개선하고 연속 제어 환경(Continuous Control Environment)에서 강건한 학습 능력(Robust Learning Capability)을 제공한다.

자동 엔트로피 온도 조정(Automatic Entropy Temperature Adjustment)은 보상 최대화(Reward Maximization)와 탐색 행동(Exploratory Behavior) 사이의 균형을 동적으로 조절함으로써 SAC를 더욱 개선한다. 온도 매개변수(Temperature Parameter)는 최적화 목적 함수에서 엔트로피의 상대적 중요도(Relative Importance)를 제어하며, 목표 엔트로피(Target Entropy)에 따라 학습될 수 있다. 이러한 메커니즘은 수동으로 선택된 탐색 계수(Exploration Coefficient)에 대한 의존성을 감소시키고, 학습 과정에서 정책이 확률적 행동(Stochastic Behavior)을 적응적으로 조정할 수 있도록 한다.

고급 행위자-비평자 시스템(Advanced Actor-Critic System)은 가치 추정의 신뢰성(Value Estimation Reliability)을 향상시키기 위해 다중 비평자(Multiple Critics)를 빈번하게 활용한다. 앙상블 비평자(Ensemble Critics)는 다양한 예측값(Diverse Prediction)을 제공하고 체계적인 추정 오차(Systematic Estimation Error)를 감소시키며 불확실성 평가(Uncertainty Assessment)를 지원할 수 있다. 보수적 통합 전략(Conservative Aggregation Strategy)은 행위자가 부정확하게 추정된 행동 가치를 악용하는 현상을 방지하는 데 기여하지만, 추가적인 비평자 신경망은 계산 비용(Computational Cost), 메모리 요구량(Memory Requirement), 최적화 복잡성(Optimization Complexity)을 증가시킨다.

분포적 행위자-비평자 방법(Distributional Actor-Critic Methods)은 미래 반환값(Future Return)의 기대값(Expected Value)만을 추정하는 대신 반환값의 분포(Distribution)를 추정함으로써 기존의 비평자 아키텍처(Critic Architecture)를 확장한다. 이러한 분포는 발생 가능한 결과의 변동성(Outcome Variability)을 포착하며, 적절한 목적 함수와 결합될 경우 위험 민감형 정책 최적화(Risk-sensitive Policy Optimization)를 지원할 수 있다. 이러한 표현은 유사한 기대 보상(Expected Reward)을 가진 의사결정이 실질적으로 매우 다른 결과를 초래할 수 있는 불확실한 환경(Uncertain Environment)에서 특히 유용하다.

오프라인 행위자-비평자 학습(Offline Actor-Critic Learning)은 지속적인 환경 상호작용(Continuous Environmental Interaction) 없이 이전에 수집된 데이터세트(Previously Collected Dataset)를 활용하여 정책 최적화를 수행할 수 있도록 한다. 그러나 비평자는 학습 데이터(Training Data)에 충분히 포함되지 않은 행동에 비현실적으로 높은 가치(Unrealistically High Value)를 할당할 수 있다. 보수적 Q 학습(Conservative Q-Learning, CQL)과 행동 복제를 결합한 TD3(TD3 with Behavior Cloning, TD3+BC)와 같은 방법은 보수적 가치 추정(Conservative Value Estimation) 또는 정책 편차(Policy Deviation)에 대한 제약조건(Constraint)을 통해 이러한 문제를 해결한다.

순환 및 어텐션 기반 행위자-비평자 아키텍처(Recurrent and Attention-based Actor-Critic Architecture)는 강화학습을 부분 관측 환경(Partially Observable Environment)으로 확장한다. 순환 신경망(Recurrent Neural Network, RNN)과 트랜스포머(Transformer)는 과거 관측값(Historical Observation), 이전 행동(Previous Action), 맥락 정보(Contextual Information)를 정책 및 가치 표현(Policy and Value Representation)에 통합할 수 있다. 이러한 아키텍처는 순간적인 관측값(Instantaneous Observation)이 충분하지 않은 상황에서 의사결정 능력(Decision-making Capability)을 향상시키지만, 시퀀스 처리(Sequence Processing)는 추가적인 학습 및 추론 요구사항(Training and Inference Requirement)을 발생시킨다.

고급 행위자-비평자 방법은 로봇 조작(Robotic Manipulation), 자율 주행 및 항법(Autonomous Navigation), 이동 운동(Locomotion), 적응형 제조(Adaptive Manufacturing), 지능형 에너지 관리(Intelligent Energy Management) 등 다양한 분야에 적용될 수 있다. 연속적인 정책 출력(Continuous Policy Output)은 물리적 시스템(Physical System)의 정밀 제어(Precise Control)를 가능하게 하며, 비평자는 장기적인 운영 목적(Long-term Operational Objective)을 평가한다. 그럼에도 불구하고 학습된 정책(Learned Policy)을 실제 물리적 시스템에 배포하기 위해서는 독립적인 안전 제약조건(Independent Safety Constraint), 시뮬레이션-현실 전이 검증(Simulation-to-reality Validation), 강건한 복구 메커니즘(Robust Recovery Mechanism)이 필요하다.

고급 행위자-비평자 아키텍처의 효과는 정책 개선(Policy Improvement), 비평자 정확도(Critic Accuracy), 탐색(Exploration), 최적화 안정성(Optimization Stability) 사이의 균형에 의존한다. 어떠한 단일 알고리즘도 모든 환경에서 우수한 성능을 보장하지 않으므로 체계적인 평가(Systematic Evaluation)가 필수적이다. 이러한 방법은 계층적 강화학습(Hierarchical Reinforcement Learning, HRL), 다중 에이전트 협조(Multi-agent Coordination), 대규모 행동 학습(Large-scale Behavioral Learning), 새롭게 등장하는 기반 강화학습 시스템(Foundation Reinforcement Learning System)의 토대를 제공한다.

## 20.04 Multi Agent RL

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

다중 에이전트 강화학습(Multi-Agent Reinforcement Learning, MARL)은 여러 자율 에이전트(Autonomous Agent)가 동시에 상호작용(Interaction)하고 학습하며 의사결정(Decision-making)을 수행하는 환경으로 기존 강화학습(Reinforcement Learning)을 확장한다. 단일 에이전트 강화학습(Single-agent Reinforcement Learning)과 달리, 각 의사결정의 결과는 환경 동역학(Environmental Dynamics)뿐만 아니라 다른 에이전트의 행동(Behavior)에도 의존한다. 이러한 특성은 협조(Coordination), 경쟁(Competition), 통신(Communication), 집단적 적응(Collective Adaptation)과 관련된 추가적인 과제를 발생시킨다.

MARL의 수학적 기반(Mathematical Foundation)은 일반적으로 마르코프 의사결정 과정(Markov Decision Process, MDP)을 여러 상호작용하는 의사결정 주체로 일반화한 확률적 게임(Stochastic Game)을 통해 설명된다. 각 에이전트는 자신의 정책(Policy)에 따라 행동을 선택하며, 환경의 상태 전이(Environmental Transition)는 참여 에이전트들의 공동 행동(Joint Action)에 의존한다. 개별 보상 함수(Individual Reward Function)는 동일한 환경에서 에이전트들이 공동 목적(Shared Objective), 독립적 이익(Independent Interest), 또는 상충하는 전략적 목표(Conflicting Strategic Goal)를 추구하는지를 결정한다.

다중 에이전트 환경(Multi-agent Environment)은 협력적 환경(Cooperative Environment), 경쟁적 환경(Competitive Environment), 혼합 동기 환경(Mixed-motive Environment)으로 분류할 수 있다. 협력적 에이전트(Cooperative Agent)는 공동의 목적을 추구하며 집단 성능(Collective Performance)을 최대화하기 위해 행동을 조율한다. 경쟁적 에이전트(Competitive Agent)는 상대방과 비교하여 자신의 결과를 향상시키려고 하며, 혼합 동기 환경은 협력과 경쟁을 결합한다. 이러한 상호작용 구조(Interaction Structure)는 학습 목적(Learning Objective), 정책 설계(Policy Design), 균형 행동(Equilibrium Behavior)에 상당한 영향을 미친다.

환경의 비정상성(Environmental Nonstationarity)은 다중 에이전트 강화학습의 근본적인 과제이다. 개별 에이전트가 자신의 정책을 지속적으로 갱신함에 따라 다른 에이전트가 경험하는 실질적인 환경 동역학(Effective Environmental Dynamics)도 변화한다. 결과적으로 이전에 수집된 경험(Previously Collected Experience)은 현재의 상호작용을 충분히 대표하지 못할 수 있으며, 이는 가치 추정(Value Estimation), 정책 최적화(Policy Optimization), 수렴 분석(Convergence Analysis), 경험 재현 메커니즘(Experience Replay Mechanism)을 더욱 복잡하게 만든다.

독립적 Q 학습(Independent Q-Learning, IQL)은 각 에이전트가 다른 에이전트를 환경의 일부로 간주하면서 자신의 행동 가치 함수(Action-value Function)를 학습하는 비교적 단순한 접근 방식이다. 이러한 접근 방식은 구현 단순성(Implementation Simplicity)과 분산형 의사결정(Decentralized Decision-making)을 제공하지만, 비정상성(Nonstationarity)과 협조적 탐색(Coordinated Exploration) 문제를 해결하는 데 어려움을 겪는 경우가 많다. 따라서 독립적 학습(Independent Learning)은 복잡한 환경에서 불안정한 정책(Unstable Policy)이나 비효율적인 집단 행동(Inefficient Collective Behavior)을 생성할 수 있다.

중앙집중형 학습 및 분산형 실행(Centralized Training with Decentralized Execution, CTDE)은 학습 과정에서 에이전트가 추가적인 전역 정보(Global Information)에 접근할 수 있도록 함으로써 독립적 학습의 여러 한계를 해결한다. 중앙집중형 학습 메커니즘(Centralized Learning Mechanism)은 공동 관측값(Joint Observation), 공동 행동(Joint Action), 보상(Reward)을 평가할 수 있으며, 개별 에이전트는 배포 과정에서 지역적으로 이용 가능한 정보(Locally Available Information)를 활용하여 동작한다. 이러한 아키텍처(Architecture)는 실행 과정에서 중앙집중형 제어(Centralized Control)를 요구하지 않으면서 협조적 학습(Coordinated Learning)을 지원한다.

다중 에이전트 심층 결정론적 정책 경사(Multi-Agent Deep Deterministic Policy Gradient, MADDPG)는 행위자-비평자 학습(Actor-Critic Learning)을 여러 상호작용하는 에이전트가 존재하는 환경으로 확장한다. 각 에이전트는 개별 행위자(Individual Actor)와 학습 과정에서 다른 에이전트의 정보에 접근할 수 있는 비평자(Critic)를 유지한다. 중앙집중형 비평자(Centralized Critic)는 환경의 비정상성으로 인한 영향을 감소시키며, 분산형 행위자(Decentralized Actor)는 협력적 환경, 경쟁적 환경, 혼합 동기 환경에서 독립적인 실행(Independent Execution)을 지원한다.

가치 분해 신경망(Value Decomposition Networks, VDN)은 전역 팀 행동 가치 함수(Global Team Action-value Function)를 개별 에이전트 가치 함수(Individual Agent Value Function)의 합으로 표현함으로써 협력적 학습 문제(Cooperative Learning Problem)를 해결한다. 이러한 가치 분해(Value Decomposition)는 에이전트들이 공동 최적화 목적(Shared Optimization Objective)에 기여하면서 독립적으로 행동을 선택할 수 있도록 한다. 그러나 집단적 결과(Collective Outcome)가 에이전트 사이의 복잡한 비선형 상호작용(Nonlinear Interaction)에 의존하는 경우, 가산적 가치 표현(Additive Value Representation)은 충분하지 않을 수 있다.

QMIX는 개별 에이전트의 가치를 전역 행동 가치 추정치(Global Action-value Estimate)로 결합하는 신경망 기반 혼합 네트워크(Neural Mixing Network)를 도입함으로써 가치 분해 방법을 확장한다. 단조성 제약조건(Monotonicity Constraint)은 개별 행동 가치의 최대화(Maximization)가 공동 가치 함수(Joint Value Function)의 최대화와 일관성을 유지하도록 보장한다. 이러한 구조는 가산적 가치 분해(Additive Value Decomposition)와 비교하여 표현 유연성(Representational Flexibility)을 향상시키지만, 가능한 모든 형태의 협력적 상호작용(Cooperative Interaction)을 표현할 수 있는 것은 아니다.

반사실적 다중 에이전트 정책 경사(Counterfactual Multi-Agent Policy Gradients, COMA)는 개별 행동이 집단적 결과에 어떻게 기여하는지를 추정함으로써 기여도 할당 문제(Credit Assignment Problem)를 해결한다. 중앙집중형 비평자는 공동 행동을 평가하며, 반사실적 기준 함수(Counterfactual Baseline)는 다른 조건을 동일하게 유지하면서 특정 에이전트가 선택한 행동을 대안적 행동(Alternative Action)과 비교한다. 이러한 메커니즘은 에이전트들이 공동 보상(Shared Reward)을 받는 상황에서 더욱 유용한 정보를 제공하는 학습 신호(Learning Signal)를 생성한다.

다중 에이전트 근접 정책 최적화(Multi-Agent Proximal Policy Optimization, MAPPO)는 일반적으로 중앙집중형 가치 추정(Centralized Value Estimation)과 분산형 정책(Decentralized Policy)을 활용하여 PPO 기반 학습(PPO-based Learning)을 협력적 다중 에이전트 환경으로 확장한다. 절단 정책 목적 함수(Clipped Policy Objective)는 지나치게 큰 정책 갱신(Policy Update)을 억제하며, 이점 추정(Advantage Estimation)은 학습 안정성(Learning Stability)을 향상시킨다. MAPPO는 특히 유연한 협조(Flexible Coordination)가 요구되는 환경에서 가치 분해 방법(Value Decomposition Methods)에 대한 실용적인 대안을 제공한다.

통신 메커니즘(Communication Mechanism)은 에이전트들이 관측값(Observation), 의도(Intention), 학습된 표현(Learned Representation), 또는 작업 관련 정보(Task-related Information)를 교환할 수 있도록 한다. 미분 가능한 통신 아키텍처(Differentiable Communication Architecture)는 신경망(Neural Network)이 의사결정 정책(Decision-making Policy)과 함께 통신 프로토콜(Communication Protocol)을 공동으로 학습할 수 있도록 한다. 그러나 실제 배포(Practical Deployment)에서는 대역폭 제한(Bandwidth Limitation), 통신 지연(Communication Latency), 메시지 신뢰성(Message Reliability), 정보 보안(Information Security), 일시적인 통신 장애(Temporary Communication Failure)의 영향을 고려해야 한다.

그래프 신경망(Graph Neural Network, GNN)은 에이전트를 노드(Node)로, 에이전트 사이의 상호작용을 간선(Edge)으로 모델링함으로써 다중 에이전트 시스템(Multi-agent System)을 위한 확장 가능한 표현(Scalable Representation)을 제공한다. 메시지 전달 메커니즘(Message-passing Mechanism)은 에이전트들이 관련 이웃 에이전트(Relevant Neighbor)로부터 정보를 통합하고 변화하는 상호작용 구조에 적응할 수 있도록 한다. 어텐션 메커니즘(Attention Mechanism)은 중요한 관계에 추가적인 우선순위(Priority)를 부여할 수 있으며, 참여 에이전트의 수가 변화하는 동적 환경(Dynamic Environment)에서 협조를 지원한다.

확장성(Scalability)은 에이전트의 수가 증가함에 따라 공동 상태 공간(Joint State Space)과 공동 행동 공간(Joint Action Space)이 지수적으로 증가할 수 있기 때문에 여전히 중요한 과제로 남아 있다. 매개변수 공유(Parameter Sharing), 평균장 근사(Mean-field Approximation), 계층적 협조(Hierarchical Coordination), 국소적 상호작용 모델(Localized Interaction Model)은 계산 복잡성(Computational Complexity)을 감소시킬 수 있다. 이러한 접근 방식은 더 큰 규모의 에이전트 집단(Agent Population)을 지원하지만, 과도한 단순화(Excessive Simplification)는 중요한 개별 행동 특성을 충분히 반영하지 못하고 협조 품질(Coordination Quality)을 저하시킬 수 있다.

다중 에이전트 강화학습의 실용적인 응용 분야(Practical Applications)에는 자율 로봇 군집(Autonomous Robot Fleet), 창고 자동화(Warehouse Automation), 분산형 제조(Distributed Manufacturing), 교통 관리(Traffic Management), 지능형 에너지 네트워크(Intelligent Energy Network) 등이 포함된다. 에이전트들은 협조적 작업 할당(Coordinated Task Allocation), 충돌 회피(Collision Avoidance), 자원 공유(Resource Sharing), 적응형 일정 계획(Adaptive Scheduling)을 학습할 수 있다. 그럼에도 불구하고 실제 물리적 시스템에 배포(Physical Deployment)하기 위해서는 독립적인 안전 메커니즘(Independent Safety Mechanism), 통신 복원력(Communication Resilience), 광범위한 검증(Extensive Validation), 신뢰성 있는 복구 절차(Reliable Recovery Procedure)가 필요하다.

다중 에이전트 시스템의 평가(Evaluation)는 개별 반환값(Individual Return), 집단 보상(Collective Reward), 협조 효율성(Coordination Efficiency), 확장성(Scalability), 강건성(Robustness), 익숙하지 않은 에이전트에 대한 적응 능력(Adaptation to Unfamiliar Agents)을 종합적으로 고려해야 한다. 경쟁적 환경에서는 단일 고정 전략(Fixed Strategy)이 아니라 다양한 상대 에이전트(Diverse Opponent)를 대상으로 하는 추가적인 평가가 필요하다. 이러한 원리는 대규모 집단 지능(Large-scale Collective Intelligence), 분산형 자율 시스템(Distributed Autonomous System), 새롭게 등장하는 기반 강화학습 아키텍처(Foundation Reinforcement Learning Architecture)의 토대를 제공한다.

## 20.05 Foundation RL

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

기반 강화학습(Foundation Reinforcement Learning, Foundation RL)은 대규모 표현 학습(Large-scale Representation Learning), 행동 사전학습(Behavioral Pretraining), 강화학습(Reinforcement Learning)을 결합하는 인공지능(Artificial Intelligence)의 새로운 발전 방향을 나타낸다. 개별 작업을 위한 특화된 에이전트(Specialized Agent)를 개발하는 대신, 기반 강화학습은 제한적인 추가 학습(Additional Training)만으로 다양한 환경(Environment), 목적(Objective), 운영 조건(Operational Condition)에 적응할 수 있는 재사용 가능한 의사결정 모델(Reusable Decision-making Model)을 구축하는 것을 목표로 한다.

전통적인 강화학습 시스템(Traditional Reinforcement Learning System)은 일반적으로 반복적인 환경 상호작용(Environmental Interaction)을 통해 작업 특화 정책(Task-specific Policy)을 획득한다. 이러한 정책은 학습 환경(Training Environment) 내에서 높은 성능을 달성할 수 있지만, 환경 조건(Environmental Condition)이나 작업 요구사항(Task Requirement)이 변화하면 제한적인 일반화 능력(Generalization Capability)을 나타내는 경우가 많다. 기반 강화학습은 이질적인 작업(Heterogeneous Task)과 경험 분포(Experience Distribution)에 걸쳐 전이 가능한 표현(Transferable Representation)과 행동 지식(Behavioral Knowledge)을 학습함으로써 이러한 한계를 해결하고자 한다.

대규모 행동 사전학습(Large-scale Behavioral Pretraining)은 기반 강화학습의 핵심 구성 요소(Core Component)를 형성한다. 에이전트(Agent)는 관측값(Observation), 행동(Action), 보상(Reward), 맥락 정보(Contextual Information)를 포함하는 광범위한 궤적 데이터(Trajectory Data)로부터 학습한다. 이러한 데이터세트(Dataset)는 인간 시연(Human Demonstration), 이전에 학습된 정책(Previously Trained Policy), 시뮬레이션 환경(Simulated Environment), 실제 환경 상호작용(Real-world Interaction)으로부터 획득할 수 있다. 다양한 학습 경험(Training Experience)은 모델이 재사용 가능한 행동 패턴(Reusable Behavioral Pattern)과 의사결정 능력(Decision-making Capability)을 획득할 수 있도록 한다.

오프라인 강화학습(Offline Reinforcement Learning)은 지속적인 환경 상호작용(Continuous Environmental Interaction)을 요구하지 않으면서 범용 에이전트(General-purpose Agent)를 학습하기 위한 중요한 기반을 제공한다. 대규모 데이터세트(Large-scale Dataset)는 에이전트가 이전에 수집된 경험(Previously Collected Experience)으로부터 정책(Policy)과 가치 함수(Value Function)를 학습할 수 있도록 한다. 그러나 데이터세트 포괄 범위(Dataset Coverage), 행동 다양성(Behavioral Diversity), 보상 일관성(Reward Consistency), 분포 변화(Distributional Shift)는 사전학습된 강화학습 모델(Pretrained Reinforcement Learning Model)의 신뢰성(Reliability)과 일반화 능력에 상당한 영향을 미친다.

트랜스포머 아키텍처(Transformer Architecture)는 강화학습을 시퀀스 모델링 문제(Sequence Modeling Problem)로 표현할 수 있는 새로운 가능성을 제시하였다. 의사결정 트랜스포머(Decision Transformer) 모델은 과거 관측값(Historical Observation), 이전 행동(Previous Action), 목표 반환값(Desired Return)을 조건으로 행동을 생성한다. 기존의 시간차 갱신(Temporal Difference Update)을 명시적으로 수행하는 대신, 이러한 아키텍처는 지도학습 기반 시퀀스 예측(Supervised Sequence Prediction)을 통해 행동 궤적(Behavioral Trajectory)과 작업 결과(Task Outcome) 사이의 관계를 학습한다.

궤적 트랜스포머(Trajectory Transformer) 모델은 상태(State), 행동(Action), 보상(Reward)에 대한 결합 확률 분포(Joint Probability Distribution)를 학습함으로써 시퀀스 모델링(Sequence Modeling)을 확장한다. 이러한 표현은 발생 가능한 미래 궤적(Potential Future Trajectory)을 생성하고 평가함으로써 계획 수립(Planning)을 지원할 수 있다. 트랜스포머 기반 접근 방식(Transformer-based Approach)은 과거 정보(Historical Information)와 장거리 의존성(Long-range Dependency)을 통합하기 위한 유연한 메커니즘(Mechanism)을 제공하지만, 그 효과는 학습 데이터 품질(Training Data Quality)과 관측된 경험의 범위를 넘어서는 신뢰성 있는 예측(Reliable Prediction)에 의존한다.

범용 에이전트(Generalist Agent)는 행동 학습(Behavioral Learning)을 여러 작업(Multiple Tasks), 환경(Environment), 관측 모달리티(Observation Modality)로 확장한다. 통합 아키텍처(Unified Architecture)는 시각적 관측값(Visual Observation), 자연어 명령(Natural Language Instruction), 고유수용성 감각 측정값(Proprioceptive Measurement), 행동 시퀀스(Action Sequence)를 공유 표현 프레임워크(Shared Representational Framework) 내에서 처리할 수 있다. Gato와 같은 모델은 단일 신경망(Single Neural Network)을 통해 이질적인 행동(Heterogeneous Behavior)을 학습할 수 있는 가능성을 입증하지만, 범용 에이전트의 성능(Generalist Performance)은 여전히 작업에 따라 불균일하게 나타난다.

목표 조건부 강화학습(Goal-conditioned Reinforcement Learning)은 에이전트가 명시적으로 지정된 목적(Explicitly Specified Objective)에 따라 자신의 행동을 변경할 수 있도록 한다. 모든 작업에 대해 별도의 정책을 학습하는 대신, 목표 조건부 정책(Goal-conditioned Policy)은 목표 상태(Target State), 원하는 결과(Desired Outcome), 작업 설명(Task Description)을 입력 표현(Input Representation)에 통합한다. 이러한 메커니즘은 충분한 전이 가능 지식(Transferable Knowledge)이 확보된 경우 행동 재사용(Behavioral Reuse), 유연한 작업 실행(Flexible Task Execution), 이전에 경험하지 않은 목적에 대한 적응(Adaptation to Unseen Objectives)을 지원한다.

세계 모델(World Model)은 환경 동역학(Environmental Dynamics)의 내부 표현(Internal Representation)을 학습함으로써 상호 보완적인 능력(Complementary Capability)을 제공한다. 기반 강화학습 시스템은 예측 모델(Predictive Model)을 활용하여 미래 상태(Future State)를 예측하고, 행동 결과(Action Consequence)를 추정하며, 대안적 행동 궤적(Alternative Behavioral Trajectory)을 평가할 수 있다. 세계 모델과 정책 학습(Policy Learning)을 결합하면 표본 효율성(Sample Efficiency)과 계획 수립 능력(Planning Capability)을 향상시킬 수 있지만, 부정확한 예측(Inaccurate Prediction)이 누적되어 신뢰성이 낮은 의사결정(Unreliable Decision-making)을 초래할 수도 있다.

자기지도 강화학습(Self-supervised Reinforcement Learning)은 내재적 목적(Intrinsic Objective)을 통해 유용한 표현(Useful Representation)과 행동 기술(Behavioral Skill)을 발견함으로써 수동으로 설계된 작업 특화 보상(Manually Designed Task-specific Reward)에 대한 의존성을 감소시킨다. 탐색 보너스(Exploration Bonus), 정보 최대화(Information Maximization), 기술 발견(Skill Discovery)은 에이전트가 다양한 경험(Diverse Experience)을 획득하도록 유도한다. 이렇게 사전학습된 능력(Pretrained Capability)은 이후 적응(Adaptation), 미세조정(Fine-tuning), 계층적 기술 구성(Hierarchical Skill Composition)을 통해 후속 강화학습 작업(Downstream Reinforcement Learning Task)을 지원할 수 있다.

시각-언어-행동 모델(Vision-Language-Action Model, VLA)은 기반 모델 수준의 행동 학습(Foundation-level Behavioral Learning)을 다중 모달 의사결정(Multimodal Decision-making)과 체화 지능(Embodied Intelligence)으로 확장한다. 이러한 아키텍처는 시각적 인식(Visual Perception), 언어적 명령(Linguistic Instruction), 실행 가능한 행동(Executable Action)을 통합 모델(Unified Model) 내에서 연결한다. 많은 VLA 시스템이 주로 모방학습(Imitation Learning)을 활용하지만, 강화학습은 작업 성공(Task Success), 운영 효율성(Operational Efficiency), 장기적 행동 결과(Long-term Behavioral Outcome)를 최적화함으로써 이러한 학습 과정을 보완할 수 있다.

계층적 강화학습(Hierarchical Reinforcement Learning, HRL)은 복잡한 행동(Complex Behavior)을 재사용 가능한 기술(Reusable Skill), 중간 목적(Intermediate Objective), 상위 수준 의사결정 정책(Higher-level Decision Policy)으로 구성함으로써 기반 강화학습에 기여한다. 사전학습된 기술 라이브러리(Pretrained Skill Library)는 에이전트가 모든 행동을 개별적으로 학습하지 않고도 확장된 행동 시퀀스(Extended Behavioral Sequence)를 구성할 수 있도록 한다. 이러한 구성 방식은 장기 계획 수립(Long-horizon Planning)과 협조적인 물리적 행동(Coordinated Physical Action)이 요구되는 환경에서 시간적 추상화(Temporal Abstraction), 작업 간 전이(Task Transfer), 적응 능력(Adaptation Capability)을 향상시킬 수 있다.

인간 피드백 기반 강화학습(Reinforcement Learning from Human Feedback, RLHF)은 기반 모델(Foundation Model)을 인간의 선호도(Human Preference)와 운영 요구사항(Operational Requirement)에 적응시키기 위한 또 다른 메커니즘을 제공한다. 인간 평가(Human Evaluation)는 보상 모델 학습(Reward Model Training)을 지원할 수 있으며, 이후 학습된 피드백 신호(Learned Feedback Signal)를 활용하여 정책 최적화(Policy Optimization)를 수행한다. 그러나 불완전한 보상 모델(Imperfect Reward Model)은 의도하지 않은 행동(Unintended Behavior)을 유도할 수 있으므로 선호도 다양성(Preference Diversity), 보상 검증(Reward Validation), 독립적인 행동 평가(Independent Behavioral Evaluation)가 필수적이다.

기반 강화학습은 계산 확장성(Computational Scalability), 이질적인 행동 공간(Heterogeneous Action Space), 일관되지 않은 보상 정의(Inconsistent Reward Definition), 환경 간 일반화(Cross-environment Generalization)와 관련된 상당한 과제도 발생시킨다. 대규모 학습(Large-scale Training)을 위해서는 효율적인 경험 관리(Efficient Experience Management), 분산 최적화(Distributed Optimization), 표준화된 평가 프로토콜(Standardized Evaluation Protocol)이 필요하다. 모델 용량(Model Capacity)과 데이터세트 규모(Dataset Size)를 증가시키는 것만으로는 신뢰성 있는 적응(Reliable Adaptation), 인과적 이해(Causal Understanding), 익숙하지 않은 조건에서의 강건한 의사결정(Robust Decision-making)을 보장할 수 없다.

기반 강화학습의 산업적 응용 분야(Industrial Applications)에는 자율 이동 로봇(Autonomous Mobile Robot, AMR), 로봇 조작(Robotic Manipulation), 분산형 물류(Distributed Logistics), 적응형 제조(Adaptive Manufacturing), 지능형 인프라 관리(Intelligent Infrastructure Management) 등이 포함된다. 재사용 가능한 행동 모델(Reusable Behavioral Model)은 작업 특화 개발 비용(Task-specific Development Cost)을 감소시키고 다양한 운영 환경(Operational Environment)에서의 배포(Deployment)를 가속할 수 있다. 그럼에도 불구하고 실제 물리적 구현(Physical Implementation)을 위해서는 독립적인 안전 제약조건(Independent Safety Constraint), 불확실성 모니터링(Uncertainty Monitoring), 시뮬레이션-현실 전이 검증(Simulation-to-reality Validation), 신뢰성 있는 복구 메커니즘(Reliable Recovery Mechanism)이 필요하다.

궁극적으로 기반 강화학습은 강화학습을 특화된 정책 개발(Specialized Policy Development)에서 확장 가능하고 전이 가능한 행동 지능(Scalable and Transferable Behavioral Intelligence)으로 발전시키는 것을 목표로 한다. 이러한 접근 방식의 장기적 잠재력(Long-term Potential)은 표현 학습(Representation Learning), 세계 모델링(World Modeling), 정책 최적화(Policy Optimization), 다중 모달 추론(Multimodal Reasoning), 지속적 적응(Continuous Adaptation)의 통합에 의존한다. 기반 강화학습은 표준화된 알고리즘(Standardized Algorithm)이라기보다는 지속적으로 발전하는 연구 패러다임(Evolving Research Paradigm)이며, 그 일반화 능력(Generalization Capability)을 입증하기 위해서는 엄격한 실증적 검증(Rigorous Empirical Validation)이 필요하다.
