**Volume 00.02. Modern Deep Learning**

# 06. Reinforcement Learning

## 06.00 Markov Decision Processes

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

마르코프 결정 과정(Markov Decision Processes, MDPs)은 강화학습(Reinforcement Learning)의 기본적인 수학적 프레임워크(Mathematical Framework)를 제공하며, 지능형 에이전트(Intelligent Agent)가 불확실한 환경에서 순차적 의사결정(Sequential Decision-Making)을 수행할 수 있도록 한다. 사전에 정의된 입력과 출력 쌍에 의존하는 지도학습(Supervised Learning)과 달리, 강화학습은 에이전트와 환경 사이의 지속적인 상호작용(Interaction)을 포함한다. 에이전트는 단순히 즉각적인 예측을 최적화하는 것이 아니라 시간에 따른 누적 보상(Cumulative Reward)을 최대화하는 행동을 선택하도록 학습한다.

마르코프 결정 과정(MDP)은 상태 공간(State Space), 행동 공간(Action Space), 전이 확률 함수(Transition Probability Function), 보상 함수(Reward Function), 할인율(Discount Factor)로 구성된 튜플(Tuple)로 공식적으로 정의된다. 이러한 구성 요소들은 순차적 의사결정 문제의 구조와 동역학(Dynamics)을 종합적으로 설명한다. 이러한 수학적 정식화(Mathematical Formulation)를 통해 연구자들은 복잡한 환경을 체계적으로 표현하고, 불확실성(Uncertainty) 속에서도 효과적인 행동 전략(Behavioral Strategy)을 식별할 수 있는 알고리즘을 개발할 수 있다.

마르코프 속성(Markov Property)은 마르코프 결정 과정의 핵심적인 가정이다. 이는 다음 상태와 보상의 확률 분포(Probability Distribution)가 이전 상호작용의 전체 이력이 아니라 현재 상태(Current State)와 선택된 행동(Selected Action)에만 의존한다는 것을 의미한다. 이러한 속성은 현재 상태가 미래 환경의 행동을 예측하는 데 필요한 과거 정보를 충분히 표현하도록 함으로써 순차적 의사결정 과정을 단순화한다.

상태 공간(State Space)은 의사결정과 관련된 환경의 모든 가능한 구성을 나타낸다. 상태는 이산적 범주(Discrete Category), 연속적인 수치 변수(Continuous Numerical Variable) 또는 고차원 관측값(High-Dimensional Observation)으로 구성될 수 있다. 예를 들어 자율 로봇(Autonomous Robotics)에서 상태는 위치(Position), 방향(Orientation), 속도(Velocity), 배터리 용량(Battery Capacity), 주변 장애물(Surrounding Obstacle) 등의 정보를 포함할 수 있다. 효과적인 상태 표현(State Representation)은 마르코프 속성을 충족하고 신뢰성 있는 의사결정을 지원하는 데 필수적이다.

행동 공간(Action Space)은 에이전트가 환경 내에서 선택할 수 있는 의사결정의 집합을 정의한다. 이산 행동 공간(Discrete Action Space)은 유한한 수의 가능한 행동을 포함하는 반면, 연속 행동 공간(Continuous Action Space)은 수치적 범위 내에서 의사결정을 수행할 수 있도록 한다. 이동 로봇(Mobile Robot)은 이산적인 주행 명령(Navigation Command)을 선택하거나 조향각(Steering Angle)과 모터 속도(Motor Velocity)를 연속적으로 조정할 수 있다. 행동 공간의 차원성(Dimensionality)과 구조는 계산 복잡도(Computational Complexity) 및 학습 효율성(Learning Efficiency)에 직접적인 영향을 미친다.

전이 확률 함수(Transition Probability Function)는 에이전트가 특정 상태에서 행동을 실행한 이후 환경이 어떻게 변화하는지를 설명한다. 결정론적 환경(Deterministic Environment)은 예측 가능한 상태 전이(State Transition)를 생성하는 반면, 확률적 환경(Stochastic Environment)은 결과에 불확실성을 포함한다. 실제 시스템은 센서 잡음(Sensor Noise), 기계적 외란(Mechanical Disturbance), 환경 변화(Environmental Change), 다른 자율 시스템 또는 인간이 제어하는 개체와의 상호작용으로 인해 확률적 행동(Stochastic Behavior)을 나타내는 경우가 많다.

보상 함수(Reward Function)는 환경에서 발생한 결과가 얼마나 바람직한지를 전달하는 수치적 피드백(Numerical Feedback)을 제공한다. 양의 보상(Positive Reward)은 유익한 행동을 장려하는 반면, 음의 보상(Negative Reward)은 바람직하지 않은 행동이나 상태를 억제한다. 잘못 정의된 보상 함수는 의도하지 않은 전략을 유도할 수 있으므로 보상 설계(Reward Engineering)에는 신중한 고려가 필요하다. 산업 응용 분야(Industrial Application)에서는 일반적으로 생산성(Productivity), 에너지 소비(Energy Consumption), 운영 효율성(Operational Efficiency), 안전 관련 목표(Safety-Related Objective) 등을 보상 함수에 반영한다.

할인율(Discount Factor)은 즉각적인 보상(Immediate Reward)과 미래 보상(Future Reward)의 상대적 중요도를 결정한다. 할인율이 0에 가까울수록 단기적 의사결정(Short-Term Decision-Making)이 강조되며, 1에 가까울수록 장기적인 결과(Long-Term Consequence)의 중요성이 증가한다. 할인(Discounting)은 보상이 유계(Bounded)인 무한 시간 범위 문제(Infinite-Horizon Problem)에서 누적 수익이 수학적으로 명확하게 정의되도록 하는 역할도 수행한다. 적절한 할인율의 선택은 대상 응용 분야의 시간적 특성(Temporal Characteristic)에 따라 달라진다.

수익(Return)은 에이전트가 일련의 상호작용 과정에서 획득하는 누적 보상을 나타낸다. 할인 수익(Discounted Return)은 미래 보상에 할인율의 연속적인 거듭제곱을 가중치로 적용한 후 합산하여 계산한다. 강화학습은 일반적으로 개별 보상(Individual Reward)이 아니라 기대 수익(Expected Return)을 최대화하는 것을 목표로 한다. 이러한 정식화를 통해 에이전트는 더욱 가치 있는 장기적 결과를 달성하기 위해 일시적으로 즉각적인 이익을 희생하는 전략을 발견할 수 있다.

정책(Policy)은 에이전트가 현재 상태를 기반으로 행동을 선택하는 행동 전략을 정의한다. 결정론적 정책(Deterministic Policy)은 각 상태에 특정 행동을 할당하는 반면, 확률적 정책(Stochastic Policy)은 가능한 행동에 대한 확률 분포를 정의한다. 확률적 정책은 탐색(Exploration)을 지원하고 불확실성에 대응할 수 있도록 한다. 강화학습의 주요 목적은 주어진 환경 동역학(Environmental Dynamics)에서 기대 누적 보상(Expected Cumulative Reward)을 최대화하는 정책을 식별하는 것이다.

가치 함수(Value Function)는 특정 상태 또는 상태-행동 쌍(State-Action Pair)과 관련된 기대 장기 수익(Expected Long-Term Return)을 추정한다. 상태 가치 함수(State-Value Function)는 주어진 정책에 따라 특정 상태에 존재하는 것이 얼마나 바람직한지를 평가하며, 행동 가치 함수(Action-Value Function)는 특정 행동을 선택한 이후 해당 정책을 따르는 경우의 결과를 평가한다. 이러한 함수들은 행동 대안(Behavioral Alternative)을 비교하고 의사결정 전략(Decision-Making Strategy)을 개선하기 위한 정량적 기반(Quantitative Foundation)을 제공한다.

벨만 방정식(Bellman Equation)은 현재 가치(Current Value), 즉각적인 보상, 기대 미래 가치(Expected Future Value) 사이의 재귀적 관계(Recursive Relationship)를 정의한다. 이는 복잡한 순차적 의사결정 문제를 체계적으로 평가할 수 있는 상호 연결된 하위 문제(Subproblem)로 분해한다. 벨만 기대 방정식(Bellman Expectation Equation)은 특정 정책의 가치를 설명하는 반면, 벨만 최적 방정식(Bellman Optimality Equation)은 최적 가치 함수(Optimal Value Function)의 특성을 정의하고 최적 행동 전략(Optimal Behavioral Strategy)을 수학적으로 식별할 수 있도록 지원한다.

동적 계획법(Dynamic Programming)은 환경의 전이 확률과 보상 함수가 알려진 경우 마르코프 결정 과정을 해결하기 위한 전통적인 방법을 제공한다. 정책 반복법(Policy Iteration)은 정책 평가(Policy Evaluation)와 정책 개선(Policy Improvement)을 교대로 수행하는 반면, 가치 반복법(Value Iteration)은 벨만 최적 갱신(Bellman Optimality Update)을 반복적으로 적용한다. 이러한 방법들은 적절한 가정하에서 중요한 이론적 보장(Theoretical Guarantee)을 제공하지만, 상태 공간과 행동 공간의 규모가 커질수록 계산 요구량(Computational Requirement)이 상당히 증가한다.

실제 환경은 항상 완전한 상태 관측 가능성(Full State Observability)에 대한 가정을 충족하지는 않는다. 부분 관측 마르코프 결정 과정(Partially Observable Markov Decision Processes, POMDPs)은 실제 환경 상태(Underlying Environmental State)와 이용 가능한 관측값(Available Observation)을 구분함으로써 기존 마르코프 결정 과정의 프레임워크를 확장한다. 에이전트는 숨겨진 상태(Hidden State)를 추정하기 위해 신념 분포(Belief Distribution) 또는 학습된 내부 표현(Learned Internal Representation)을 유지할 수 있다. 이러한 확장은 로봇공학(Robotics), 자율 주행(Autonomous Navigation), 복잡한 산업 환경에서 특히 중요하다.

마르코프 결정 과정은 Q-학습(Q-Learning), 정책 경사 방법(Policy Gradient Method), 액터-크리틱 아키텍처(Actor-Critic Architecture), 모델 기반 강화학습(Model-Based Reinforcement Learning), 심층 강화학습(Deep Reinforcement Learning)의 개념적 기반을 확립한다. 현대적인 신경망(Neural Network)은 고차원 공간(High-Dimensional Space)에서 정책, 가치 함수 및 환경 동역학을 근사함으로써 이러한 프레임워크를 확장한다. 따라서 마르코프 결정 과정에 대한 이해는 적응적(Adaptive), 목표 지향적(Goal-Directed), 장기적 의사결정(Long-Term Decision-Making)이 가능한 자율 지능 시스템(Autonomous Intelligent System)을 개발하는 데 필수적이다.

## 06.01 Q Learning

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

Q-학습(Q-Learning)은 지능형 에이전트(Intelligent Agent)가 환경과의 상호작용을 통해 효과적인 의사결정 전략(Decision-Making Strategy)을 발견할 수 있도록 하는 기본적인 강화학습(Reinforcement Learning) 알고리즘이다. 1989년 크리스토퍼 왓킨스(Christopher Watkins)에 의해 처음 제안된 Q-학습은 환경 동역학(Environmental Dynamics)에 대한 사전 지식 없이 행동의 장기적 가치(Long-Term Value)를 추정하는 수학적 접근법을 제공한다. 이는 현대적인 가치 기반 강화학습(Value-Based Reinforcement Learning) 알고리즘의 중요한 기반을 형성한다.

Q-학습은 마르코프 결정 과정(Markov Decision Processes, MDPs)의 프레임워크 내에서 동작하며, 에이전트는 현재 상태(Current State)를 관측하고, 행동(Action)을 선택하며, 보상(Reward)을 획득한 후 다음 상태(Subsequent State)로 전이한다. 반복적인 상호작용을 통해 에이전트는 어떤 행동이 바람직한 장기적 결과(Long-Term Outcome)를 생성하는지 점진적으로 이해하게 된다. 지도학습(Supervised Learning)과 달리 에이전트는 각 상태에 대한 올바른 행동을 지정하는 명시적인 지시(Explicit Instruction)를 제공받지 않는다.

Q-학습의 핵심 개념은 일반적으로 Q(s, a)로 표현되는 행동 가치 함수(Action-Value Function)이다. 이 함수는 상태 s에서 행동 a를 실행한 후 특정 정책(Policy)을 따를 때 획득할 것으로 예상되는 누적 할인 보상(Cumulative Discounted Reward)을 추정한다. Q-학습은 특히 최적 행동 가치 함수(Optimal Action-Value Function)를 근사하는 것을 목표로 하며, 이는 최적의 미래 행동(Optimal Future Behavior)을 통해 각 상태-행동 쌍(State-Action Pair)에서 달성할 수 있는 최대 기대 수익(Maximum Expected Return)을 나타낸다.

전통적인 Q-학습은 가능한 모든 상태-행동 쌍에 대한 수치적 추정값(Numerical Estimate)을 포함하는 Q-테이블(Q-Table)을 유지한다. 일반적으로 각 행(Row)은 환경의 상태를 나타내며, 각 열(Column)은 선택 가능한 행동에 해당한다. 초기 값은 0 또는 다른 적절한 상수(Constant)로 설정할 수 있다. 에이전트가 경험(Experience)을 축적함에 따라 이러한 추정값은 관측된 보상(Observed Reward)과 개별 의사결정에서 예상되는 결과를 반영하도록 점진적으로 갱신된다.

Q-학습 갱신 규칙(Q-Learning Update Rule)은 벨만 최적 방정식(Bellman Optimality Equation)에서 유도되며, 즉각적인 보상(Immediate Reward)과 추정된 미래 수익(Estimated Future Return)을 모두 반영한다. 표준 갱신 규칙은 Q(s, a) ← Q(s, a) + α[r + γ max Q(s′, a′) − Q(s, a)]로 표현된다. 여기서 α는 학습률(Learning Rate), γ는 할인율(Discount Factor), r은 즉각적인 보상, s′는 다음 상태를 나타낸다. 최댓값(Maximum Value)은 해당 상태에서 선택 가능한 모든 행동을 대상으로 계산된다.

학습률(Learning Rate)은 새롭게 획득한 정보가 기존 Q-값 추정치(Q-Value Estimate)에 얼마나 강하게 영향을 미치는지를 결정한다. 높은 학습률은 에이전트가 빠르게 적응할 수 있도록 하지만, 환경의 보상에 잡음(Noise)이 포함된 경우 불안정성(Instability)을 유발할 수 있다. 낮은 학습률은 더욱 점진적인 갱신을 수행하며, 학습 속도(Learning Speed)를 희생하는 대신 안정성(Stability)을 향상시킬 수 있다. 적절한 학습률 스케줄링(Learning Rate Scheduling)은 적응성(Adaptability), 수렴성(Convergence), 강건성(Robustness) 사이의 균형을 유지하는 데 중요하다.

할인율(Discount Factor)은 즉각적인 보상과 미래 결과(Future Consequence)의 상대적인 중요도를 제어한다. 할인율이 0에 가까울수록 에이전트는 즉각적인 결과를 우선시하며, 1에 가까울수록 장기적 목표(Long-Term Objective)를 고려하도록 유도한다. 자율 시스템(Autonomous System)에서 적절한 할인(Discounting)은 에이전트가 단기적인 운영 비용(Operational Cost)과 임무 완료(Mission Completion), 자원 절약(Resource Conservation), 시스템 가용성(System Availability)과 같은 미래의 이점 사이에서 균형을 유지할 수 있도록 한다.

시간차 학습(Temporal Difference Learning, TD Learning)은 Q-학습 갱신 메커니즘(Update Mechanism)의 계산적 기반을 제공한다. 시간차 오차(Temporal Difference Error, TD Error)는 현재 Q-값 추정치와 즉각적인 보상 및 추정된 미래 가치(Estimated Future Value)를 기반으로 구성된 목표값(Target Value) 사이의 차이를 측정한다. 에이전트는 이러한 차이를 반복적으로 감소시킴으로써 전체 상호작용 시퀀스(Interaction Sequence)가 종료될 때까지 기다리지 않고 예측 성능을 개선한다. 이러한 메커니즘을 부트스트래핑(Bootstrapping)이라고 한다.

Q-학습은 경험을 수집하는 데 사용되는 정책과 실제로 학습되는 정책이 서로 다를 수 있기 때문에 비정책 강화학습(Off-Policy Reinforcement Learning) 알고리즘으로 분류된다. 에이전트는 확률적 행동 정책(Stochastic Behavior Policy)을 사용하여 환경을 탐색하면서 탐욕적 목표 정책(Greedy Target Policy)에 따라 Q-값을 갱신할 수 있다. 이러한 정책의 분리(Policy Separation)는 에이전트가 익숙하지 않은 행동을 탐색하는 동시에 탐색 행동(Exploratory Behavior)과 독립적으로 최적 전략(Optimal Strategy)을 점진적으로 추정할 수 있도록 한다.

탐색과 활용의 상충 관계(Exploration-Exploitation Trade-Off)는 Q-학습의 핵심적인 과제이다. 탐색(Exploration)은 에이전트가 익숙하지 않은 행동을 조사하고 잠재적으로 우수한 전략을 발견할 수 있도록 하는 반면, 활용(Exploitation)은 가장 높은 추정 가치(Estimated Value)와 관련된 행동을 선택한다. 과도한 탐색은 운영 효율성(Operational Efficiency)을 감소시킬 수 있으며, 과도한 활용은 더 나은 대안(Alternative)의 발견을 방해할 수 있다. 효과적인 학습을 위해서는 이러한 상충하는 목표 사이에서 적절한 균형을 유지해야 한다.

엡실론-탐욕 전략(Epsilon-Greedy Strategy)은 탐색과 활용을 관리하기 위해 널리 사용되는 메커니즘이다. 에이전트는 엡실론(Epsilon, ε)의 확률로 무작위 행동(Random Action)을 선택하고, 나머지 확률로 가장 높은 추정 Q-값을 가지는 행동을 선택한다. 학습 과정에서 에이전트의 지식이 향상됨에 따라 활용을 더욱 장려하기 위해 엡실론 값을 점진적으로 감소시킬 수 있다. 대안적인 탐색 메커니즘(Exploration Mechanism)으로는 소프트맥스 행동 선택(Softmax Action Selection)과 낙관적 가치 초기화(Optimistic Value Initialization) 등이 있다.

Q-학습은 특정한 수학적 조건(Mathematical Condition)에서 중요한 이론적 수렴 특성(Theoretical Convergence Property)을 가진다. 유한 정상 마르코프 결정 과정(Finite Stationary Markov Decision Process)에서 보상이 유계(Bounded)이고, 모든 상태-행동 쌍이 충분히 자주 방문되며, 학습률이 적절한 확률적 근사 조건(Stochastic Approximation Condition)을 충족하는 경우 테이블 기반 Q-학습(Tabular Q-Learning)은 최적 행동 가치 함수로 수렴할 수 있다. 그러나 이러한 이론적 보장(Theoretical Guarantee)은 일반적으로 임의의 비선형 함수 근사기(Nonlinear Function Approximator)나 변화하는 환경에 직접적으로 적용되지 않는다.

전통적인 Q-학습의 주요 한계는 테이블 기반 표현(Tabular Representation)의 확장성(Scalability)에 있다. 상태와 행동의 수가 증가함에 따라 Q-테이블은 훨씬 더 많은 메모리(Memory)와 계산 자원(Computational Resource)을 요구한다. 연속 상태 공간(Continuous State Space)과 고차원 감각 관측값(High-Dimensional Sensory Observation)은 모든 상태를 명시적으로 열거하는 것을 비현실적으로 만들 수 있다. 함수 근사(Function Approximation)는 관련된 상태들에 대해 일반화(Generalization)할 수 있는 매개변수화 모델(Parameterized Model)을 통해 Q-값을 추정함으로써 이러한 한계를 해결한다.

심층 Q-네트워크(Deep Q-Networks, DQNs)는 심층 신경망(Deep Neural Network)을 활용하여 행동 가치 함수를 근사함으로써 Q-학습을 확장한다. 경험 재현(Experience Replay)은 연속적인 학습 샘플(Training Sample) 사이의 상관관계(Correlation)를 감소시키며, 목표 네트워크(Target Network)는 학습 목표값(Learning Target)의 구성을 안정화하는 데 기여한다. 더블 DQN(Double DQN)과 듀얼링 DQN(Dueling DQN)과 같은 확장 기법은 각각 가치 과대 추정(Value Overestimation)과 비효율적인 가치 표현(Value Representation)에 관련된 추가적인 한계를 해결하며, 더욱 정교한 의사결정 응용 분야를 지원한다.

Q-학습은 로봇공학(Robotics), 자율 주행(Autonomous Navigation), 산업 스케줄링(Industrial Scheduling), 자원 할당(Resource Allocation), 적응 제어(Adaptive Control) 등 다양한 분야에서 실질적으로 활용된다. 예를 들어 이동 로봇(Mobile Robot)은 목적지에 도달했을 때 보상을 획득하고, 충돌(Collision)이나 과도한 에너지 소비(Excessive Energy Consumption)에 대해 페널티(Penalty)를 부여받음으로써 주행 전략(Navigation Strategy)을 학습할 수 있다. 그러나 안전 필수 시스템(Safety-Critical System)에 적용하기 위해서는 단순한 보상 최적화(Reward Optimization)를 넘어 추가적인 제약 조건(Constraint), 검증(Validation), 보호 메커니즘(Protective Mechanism)이 필요하다.

## 06.02 Policy Gradient

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

정책 경사 방법(Policy Gradient Method)은 지능형 에이전트(Intelligent Agent)의 행동 정책(Behavioral Policy)을 직접 최적화하는 강화학습(Reinforcement Learning) 알고리즘의 기본적인 유형이다. 행동 가치(Action Value)를 추정하고 이를 기반으로 정책을 도출하는 Q-학습(Q-Learning)과 같은 가치 기반 방법(Value-Based Method)과 달리, 정책 경사 방법은 정책을 명시적으로 매개변수화(Parameterization)하고 경사 기반 최적화(Gradient-Based Optimization)를 통해 기대 누적 보상(Expected Cumulative Reward)을 최대화하도록 매개변수를 조정한다.

매개변수화 정책(Parameterized Policy)은 현재 환경 상태(Environmental State)를 조건으로 선택 가능한 행동의 확률 분포(Probability Distribution)를 정의한다. 이러한 정책은 일반적으로 πθ(a\|s)로 표현되며, 여기서 θ는 학습 가능한 매개변수(Trainable Parameter), s는 현재 상태(Current State), a는 선택된 행동(Selected Action)을 나타낸다. 복잡한 정책을 표현하기 위해 신경망(Neural Network)이 자주 사용되며, 이를 통해 지능형 에이전트는 고차원 상태 공간(High-Dimensional State Space)과 행동 공간(Action Space)에서 효과적으로 동작할 수 있다.

정책 경사 학습(Policy Gradient Learning)의 주요 목적은 일반적으로 J(θ)로 표현되는 목적 함수(Objective Function)를 최대화하는 것이다. 이 목적 함수는 매개변수화 정책을 따름으로써 생성되는 기대 누적 수익(Expected Cumulative Return)을 나타낸다. 최적화 과정(Optimization Process)은 정책 매개변수에 대한 목적 함수의 경사(Gradient)를 계산하는 과정을 포함한다. 이후 경사 상승법(Gradient Ascent)을 통해 에이전트의 전반적인 성능을 향상시킬 것으로 예상되는 방향으로 매개변수를 조정한다.

정책 경사 정리(Policy Gradient Theorem)는 환경의 전이 동역학(Environmental Transition Dynamics)을 명시적으로 미분하지 않고 정책 경사를 추정할 수 있는 수학적 기반(Mathematical Foundation)을 확립한다. 이 정리는 행동 확률(Action Probability)과 해당 행동의 가치 사이의 관계를 통해 기대 수익(Expected Return)의 경사를 표현한다. 이러한 특성을 통해 에이전트는 기반이 되는 환경 동역학(Environmental Dynamics)을 알지 못하는 경우에도 표본화된 경험(Sampled Experience)을 활용하여 정책을 개선할 수 있다.

가능도 비율 방법(Likelihood Ratio Method)은 정책 경사 추정기(Policy Gradient Estimator)를 유도하기 위한 중요한 수학적 메커니즘을 제공한다. 행동 확률의 경사를 해당 확률의 로그(Logarithm)에 대한 경사로 표현함으로써 최적화 문제를 표본화된 궤적(Sampled Trajectory)으로부터 추정할 수 있는 기댓값(Expectation)의 형태로 변환한다. 바람직한 수익(Favorable Return)과 관련된 행동의 선택 확률은 증가하고, 바람직하지 않은 수익(Unfavorable Return)과 관련된 행동의 선택 확률은 감소할 수 있다.

REINFORCE는 가장 초기의 기본적인 정책 경사 알고리즘(Policy Gradient Algorithm) 중 하나이다. 이 알고리즘은 몬테카를로 샘플링(Monte Carlo Sampling)을 활용하여 하나의 에피소드(Episode) 전체에서 수행된 행동과 관련된 누적 수익(Cumulative Return)을 추정한다. 완전한 궤적(Complete Trajectory)을 수집한 후 관측된 수익(Observed Return)과 로그 행동 확률(Log Action Probability)의 경사를 사용하여 정책 매개변수를 갱신한다. 개념적으로는 단순하지만 REINFORCE는 높은 추정 분산(Estimation Variance) 문제를 겪는 경우가 많다.

분산 감소(Variance Reduction)는 실제 정책 경사 학습에서 필수적으로 고려해야 하는 요소이다. 환경의 상태 전이(State Transition), 행동 선택(Action Selection), 보상이 확률적(Stochastic)일 수 있기 때문에 독립적으로 표본화된 궤적(Independently Sampled Trajectory)은 상당히 다른 경사 추정값(Gradient Estimate)을 생성할 수 있다. 높은 분산(High Variance)은 수렴(Convergence)을 지연시키고 최적화의 안정성을 저하시킬 수 있다. 적절한 기준 함수(Baseline Function)를 도입하면 해당 함수가 선택된 행동과 독립적인 경우 편향(Bias)을 추가하지 않으면서 경사 분산(Gradient Variance)을 감소시킬 수 있다.

이점 함수(Advantage Function)는 주어진 상태에서 특정 행동이 현재 정책의 기대 성능(Expected Performance)과 비교하여 얼마나 우수하거나 열등한지를 측정한다. 일반적으로 A(s, a) = Q(s, a) − V(s)로 정의되며, 여기서 Q는 행동 가치 함수(Action-Value Function), V는 상태 가치 함수(State-Value Function)를 나타낸다. 이점 기반 정책 갱신(Advantage-Based Policy Update)은 상대적으로 유익한 행동과 바람직하지 않은 대안을 구분함으로써 더욱 유용한 학습 신호(Learning Signal)를 제공한다.

정책 경사 방법은 가능한 모든 행동을 명시적으로 평가하는 것이 계산적으로 비현실적인 연속 행동 공간(Continuous Action Space)에 특히 적합하다. 매개변수화 정책은 연속 제어 명령(Continuous Control Command)을 직접 생성하거나 수치적 행동 범위(Numerical Action Range)에 대한 확률 분포를 정의할 수 있다. 로봇공학(Robotics)에서 이러한 기능은 관절 토크(Joint Torque), 조향각(Steering Angle), 모터 속도(Motor Velocity), 조작 궤적(Manipulation Trajectory), 협응 물리 운동(Coordinated Physical Movement)과 관련된 응용 분야를 지원한다.

확률적 정책(Stochastic Policy)은 강화학습 과정에서 탐색(Exploration)과 활용(Exploitation) 사이의 균형을 유지하는 데 중요한 역할을 수행한다. 행동에 대한 확률 분포를 유지함으로써 에이전트는 대안적인 행동(Alternative Behavior)을 탐색하는 동시에 성공적인 의사결정의 가능성을 점진적으로 증가시킬 수 있다. 엔트로피 정규화(Entropy Regularization)는 충분한 정책 다양성(Policy Diversity)을 장려하고 최적이 아닐 수 있는 결정론적 전략(Deterministic Strategy)으로 조기에 수렴하는 현상(Premature Convergence)을 방지하는 데 기여한다.

결정론적 정책 경사 방법(Deterministic Policy Gradient Method)은 확률 분포 대신 특정 행동을 생성하는 정책으로 직접 정책 최적화(Direct Policy Optimization)를 확장한다. 이러한 방법은 추정된 행동 가치 함수를 통해 연속 행동(Continuous Action)과 정책 매개변수에 대한 경사를 계산한다. 결정론적 접근법(Deterministic Approach)은 특정 연속 제어 문제(Continuous Control Problem)에서 계산 효율성(Computational Efficiency)을 향상시킬 수 있지만, 일반적으로 탐색을 위해 추가적인 메커니즘이 필요하다.

전통적인 정책 경사 알고리즘은 현재 정책(Current Policy)에서 생성된 경험을 사용하여 신뢰성 있는 경사를 추정하는 온-정책 방식(On-Policy Method)으로 동작하는 경우가 많다. 정책 매개변수가 변경됨에 따라 이전에 수집된 궤적(Previously Collected Trajectory)은 이후의 갱신 과정에 적합하지 않을 수 있다. 오프-정책 정책 경사 방법(Off-Policy Policy Gradient Method)은 중요도 샘플링(Importance Sampling)과 특수화된 가치 추정기(Specialized Value Estimator) 등의 기법을 통해 이러한 한계를 해결하며, 샘플 효율성(Sample Efficiency)과 경험 활용도(Experience Utilization)를 향상시킬 수 있다.

상대적으로 작은 매개변수 갱신(Parameter Update)도 정책 행동(Policy Behavior)에 상당한 변화를 일으킬 수 있기 때문에 최적화 안정성(Optimization Stability)은 여전히 중요한 과제로 남아 있다. 신뢰 영역 정책 최적화(Trust Region Policy Optimization, TRPO)는 발산 제약 조건(Divergence Constraint)을 사용하여 정책의 변화를 제한하는 반면, 근접 정책 최적화(Proximal Policy Optimization, PPO)는 일반적으로 클리핑된 대리 목적 함수(Clipped Surrogate Objective)를 활용하여 과도하게 큰 갱신을 억제한다. 이러한 접근법은 전역 최적 정책(Globally Optimal Policy)을 보장하지는 않지만 실제 학습 안정성(Training Stability)을 향상시킨다.

정책 경사 방법은 지연 보상(Delayed Reward), 희소 피드백(Sparse Feedback), 시간적 기여도 할당(Temporal Credit Assignment)과 관련된 문제에도 직면한다. 성공적인 결과가 장시간의 행동 시퀀스(Action Sequence) 이후에 발생하는 경우, 이전의 어떤 의사결정이 해당 결과에 기여했는지를 식별하기 어렵다. 보상 형성(Reward Shaping), 이점 추정(Advantage Estimation), 효과적인 궤적 샘플링(Trajectory Sampling)은 학습 효율성(Learning Efficiency)을 향상시킬 수 있지만, 잘못 설계된 보상 신호(Reward Signal)는 의도하지 않은 행동(Unintended Behavior)을 유도할 수 있다.

현대적인 정책 경사 알고리즘은 액터-크리틱 아키텍처(Actor-Critic Architecture), 심층 정책 최적화(Deep Policy Optimization), 고급 강화학습 시스템(Advanced Reinforcement Learning System)의 개념적 기반(Conceptual Foundation)을 제공한다. 이러한 알고리즘의 응용 분야는 자율 로봇공학(Autonomous Robotics), 산업 제어(Industrial Control), 자원 관리(Resource Management), 게임 플레이 시스템(Game-Playing System), 언어 모델 정렬(Language Model Alignment) 등으로 확장된다. 행동 전략(Behavioral Strategy)을 직접 최적화함으로써 이러한 방법은 기존의 가치 기반 접근법(Value-Based Approach)만으로는 충분하지 않을 수 있는 복잡한 환경(Complex Environment)에서 적응적 의사결정(Adaptive Decision-Making)을 지원한다.

## 06.03 Actor Critic

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

액터-크리틱 방법(Actor-Critic Method)은 가치 기반 학습(Value-Based Learning)과 직접 정책 최적화(Direct Policy Optimization)를 결합한 강화학습(Reinforcement Learning) 알고리즘의 기본적인 유형이다. 주로 행동 가치(Action Value)를 추정하는 Q-학습(Q-Learning)이나 표본화된 수익(Sampled Return)을 활용하여 정책을 직접 최적화하는 전통적인 정책 경사 방법(Policy Gradient Method)과 달리, 액터-크리틱 아키텍처(Actor-Critic Architecture)는 두 가지 접근법을 통합하여 학습 효율성(Learning Efficiency)을 향상시키고, 추정 분산(Estimation Variance)을 감소시키며, 복잡한 의사결정(Decision-Making)을 지원한다.

액터-크리틱 아키텍처는 액터(Actor)와 크리틱(Critic)이라는 두 가지 상호 보완적인 구성 요소(Component)로 이루어진다. 액터는 환경 상태(Environmental State)에 대응하여 어떤 행동을 실행해야 하는지를 결정하는 반면, 크리틱은 이러한 의사결정의 기대 결과(Expected Consequence)를 평가한다. 지속적인 상호작용(Interaction)과 상호 개선(Mutual Improvement)을 통해 이러한 구성 요소들은 지능형 에이전트(Intelligent Agent)가 불확실한 환경 조건(Uncertain Environmental Condition)에서 점차 효과적인 행동 전략(Behavioral Strategy)을 개발할 수 있도록 한다.

액터는 환경 상태를 행동 또는 선택 가능한 행동에 대한 확률 분포(Probability Distribution)로 매핑(Mapping)하는 매개변수화 정책(Parameterized Policy)을 나타낸다. 액터의 매개변수(Parameter)는 기대 누적 보상(Expected Cumulative Reward)을 증가시키기 위해 경사 기반 최적화(Gradient-Based Optimization)를 통해 조정된다. 응용 분야에 따라 액터는 확률 분포에서 행동을 표본 추출하는 확률적 정책(Stochastic Policy) 또는 특정 제어 명령(Control Command)을 직접 생성하는 결정론적 정책(Deterministic Policy)을 구현할 수 있다.

크리틱은 현재 정책(Current Policy)에서 환경 상태 또는 상태-행동 쌍(State-Action Pair)과 관련된 가치를 추정한다. 일반적으로 상태 가치 함수(State-Value Function) V(s) 또는 행동 가치 함수(Action-Value Function) Q(s, a)를 활용하여 기대 미래 수익(Expected Future Return)을 평가한다. 크리틱은 행동을 직접 선택하는 대신 평가 피드백(Evaluative Feedback)을 제공함으로써 액터가 유익한 의사결정과 바람직하지 않은 대안(Alternative)을 구분하고 행동 정책(Behavioral Policy)을 개선할 수 있도록 지원한다.

시간차 학습(Temporal Difference Learning, TD Learning)은 크리틱을 학습시키기 위해 널리 사용되는 메커니즘이다. 시간차 오차(Temporal Difference Error, TD Error)는 δ = r + γV(s′) − V(s)로 표현할 수 있으며, 여기서 r은 즉각적인 보상(Immediate Reward), γ는 할인율(Discount Factor), s′는 다음 상태(Subsequent State)를 나타낸다. 이러한 오차는 현재 가치 추정값(Current Value Estimate)과 관측된 보상(Observed Reward) 및 추정된 미래 가치(Estimated Future Value)를 기반으로 구성된 학습 목표값(Learning Target) 사이의 차이를 측정한다.

크리틱은 가치 예측 오차(Value Prediction Error)를 최소화하도록 자신의 매개변수를 갱신하는 반면, 액터는 크리틱의 피드백(Feedback)을 활용하여 정책을 개선한다. 확률적 액터-크리틱 방법(Stochastic Actor-Critic Method)에서 양의 시간차 오차(Positive TD Error)는 일반적으로 선택된 행동의 확률을 증가시키도록 유도하며, 음의 시간차 오차(Negative TD Error)는 해당 확률을 감소시키도록 유도한다. 이러한 협조적 최적화(Coordinated Optimization)는 행동 의사결정(Behavioral Decision-Making)과 가치 추정(Value Estimation)을 동시에 개선할 수 있도록 한다.

이점 함수(Advantage Function)는 주어진 상태에서 특정 행동을 선택하는 상대적 이점(Relative Benefit)을 측정함으로써 현대적인 액터-크리틱 알고리즘에서 중요한 역할을 수행한다. 일반적으로 A(s, a) = Q(s, a) − V(s)로 정의된다. 현재 정책의 기대 성능(Expected Performance)을 기준으로 행동을 평가함으로써 이점 추정(Advantage Estimation)은 더욱 유용한 학습 신호(Learning Signal)를 제공하며, 정책 경사 갱신(Policy Gradient Update)과 관련된 분산(Variance)을 감소시킬 수 있다.

부트스트래핑(Bootstrapping)은 많은 액터-크리틱 방법을 전통적인 몬테카를로 정책 경사 알고리즘(Monte Carlo Policy Gradient Algorithm)과 구분하는 특징이다. 크리틱은 전체 에피소드(Episode)가 종료될 때까지 기다리는 대신 현재의 가치 예측값(Value Prediction)을 활용하여 미래 수익(Future Return)을 추정한다. 이러한 접근법은 더욱 빈번한 매개변수 갱신(Parameter Update)을 가능하게 하며 잠재적으로 학습 효율성을 향상시킨다. 그러나 부정확한 가치 추정값(Inaccurate Value Estimate)은 정책 최적화 과정(Policy Optimization Process)에 편향(Bias)을 발생시킬 수 있다.

편향과 분산 사이의 균형(Bias-Variance Trade-Off)은 액터-크리틱 학습에서 핵심적으로 고려해야 하는 요소이다. 몬테카를로 수익 추정(Monte Carlo Return Estimation)은 일반적으로 상대적으로 높은 분산을 나타내는 반면, 부트스트래핑 기반 가치 추정(Bootstrapped Value Estimation)은 체계적 편향(Systematic Bias)을 발생시킬 수 있다. 다단계 수익(Multi-Step Return)과 일반화 이점 추정(Generalized Advantage Estimation, GAE)은 이러한 특성 사이의 균형을 유지하기 위한 메커니즘을 제공하며, 개발자가 환경 복잡도(Environmental Complexity)와 보상 동역학(Reward Dynamics)에 따라 학습 행동을 조정할 수 있도록 한다.

액터-크리틱 방법은 온-정책(On-Policy) 또는 오프-정책(Off-Policy) 학습 전략을 활용하여 동작할 수 있다. 온-정책 접근법(On-Policy Approach)은 일반적으로 현재 정책에서 생성된 경험(Experience)을 활용하여 액터와 크리틱을 갱신한다. 오프-정책 접근법(Off-Policy Approach)은 서로 다른 행동 정책(Behavior Policy)에서 수집된 경험을 활용할 수 있으며, 경험 재현 메커니즘(Experience Replay Mechanism)을 사용하는 경우가 많다. 이러한 접근법은 샘플 효율성(Sample Efficiency)을 향상시킬 수 있지만, 분포 불일치(Distribution Mismatch)와 관련된 추가적인 문제를 발생시킨다.

이점 액터-크리틱(Advantage Actor-Critic, A2C)과 비동기 이점 액터-크리틱(Asynchronous Advantage Actor-Critic, A3C)은 기본적인 액터-크리틱 아키텍처의 중요한 확장 기법이다. A2C는 일반적으로 여러 환경에서 수집된 경험을 동기적으로 통합하는 반면, A3C는 독립적인 환경 인스턴스(Environment Instance)와 상호작용하는 비동기 작업자(Asynchronous Worker)를 활용한다. 병렬 경험 수집(Parallel Experience Collection)은 학습 처리량(Training Throughput)을 향상시키고, 행동 다양성(Behavioral Diversity)을 증가시키며, 연속적인 관측값(Consecutive Observation) 사이의 상관관계(Correlation)를 감소시킬 수 있다.

심층 결정론적 정책 경사(Deep Deterministic Policy Gradient, DDPG)는 결정론적 정책 최적화(Deterministic Policy Optimization)와 오프-정책 가치 추정(Off-Policy Value Estimation)을 통해 액터-크리틱 학습을 연속 행동 공간(Continuous Action Space)으로 확장한다. DDPG는 학습 안정성(Training Stability)을 향상시키기 위해 경험 재현(Experience Replay)과 목표 네트워크(Target Network)를 활용한다. 액터는 연속적인 행동(Continuous Action)을 생성하는 반면, 크리틱은 해당 행동의 기대 가치를 추정하고 결정론적 정책의 개선을 유도하는 행동 경사(Action Gradient)를 제공한다.

이중 지연 심층 결정론적 정책 경사(Twin Delayed Deep Deterministic Policy Gradient, TD3)는 가치 과대 추정(Value Overestimation)과 불안정한 정책 갱신(Unstable Policy Update)을 포함하여 DDPG와 관련된 여러 한계를 해결한다. TD3는 두 개의 크리틱 네트워크(Critic Network), 지연된 액터 갱신(Delayed Actor Update), 목표 정책 평활화(Target Policy Smoothing)를 적용한다. 소프트 액터-크리틱(Soft Actor-Critic, SAC)은 최대 엔트로피 강화학습(Maximum Entropy Reinforcement Learning)을 도입하여 기대 보상 최대화(Expected Reward Maximization)와 충분한 행동 다양성 사이에서 균형을 유지하는 정책을 장려한다.

액터-크리틱 아키텍처는 연속적인 의사결정(Continuous Decision-Making)을 포함하는 로봇공학(Robotics), 자율 주행(Autonomous Navigation), 산업 자동화(Industrial Automation), 적응 제어 시스템(Adaptive Control System)에 특히 적합하다. 예를 들어 로봇 매니퓰레이터(Robotic Manipulator)는 액터를 활용하여 관절 제어 명령(Joint Control Command)을 생성하고, 크리틱은 이러한 명령이 작업 완료(Task Completion)에 기여할 것으로 예상되는 정도를 평가할 수 있다. 그러나 실제 물리적 환경에 배포(Physical Deployment)하기 위해서는 추가적인 안전 제약 조건(Safety Constraint), 강건한 상태 추정(Robust State Estimation), 체계적인 운영 검증(Systematic Operational Validation)이 필요하다.

액터와 크리틱 네트워크의 동시 학습(Simultaneous Training)은 최적화 안정성(Optimization Stability), 학습률 선택(Learning Rate Selection), 보상 스케일링(Reward Scaling), 추정 정확도(Estimation Accuracy)와 관련된 문제를 발생시킨다. 부정확한 크리틱은 액터의 성능을 저하시키는 잘못된 경사(Misleading Gradient)를 제공할 수 있으며, 급격한 정책 변화(Rapid Policy Change)는 기존 가치 추정값을 무효화할 수 있다. 독립적인 최적화 스케줄(Separate Optimization Schedule), 목표 네트워크, 정규화 기법(Normalization Technique), 신중하게 설계된 학습 목적 함수(Training Objective)는 이러한 문제를 완화하는 데 기여할 수 있다.

현대적인 액터-크리틱 아키텍처는 고급 심층 강화학습(Advanced Deep Reinforcement Learning)과 대규모 자율 의사결정(Large-Scale Autonomous Decision-Making)의 개념적 기반(Conceptual Foundation)을 제공한다. 정책 최적화(Policy Optimization)와 가치 추정의 통합은 연속 로봇 제어(Continuous Robotic Control)부터 복잡한 자원 관리(Resource Management) 및 언어 모델 정렬(Language Model Alignment)에 이르기까지 다양한 응용 분야를 지원한다. 따라서 액터-크리틱 원리(Actor-Critic Principle)에 대한 이해는 효율적인 학습(Efficient Learning), 적응적 행동(Adaptive Behavior), 장기적 목표 최적화(Long-Term Objective Optimization)가 가능한 지능형 시스템(Intelligent System)을 개발하는 데 필수적이다.

## 06.04 Model Based RL

![](images/image5.png){width="7.268055555555556in" height="7.533333333333333in"}

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 기반 강화학습(Model-Based Reinforcement Learning, Model-Based RL)은 지능형 에이전트(Intelligent Agent)가 의사결정(Decision-Making)을 지원하기 위해 환경에 대한 명시적 모델(Explicit Model) 또는 학습된 모델(Learned Model)을 활용하는 강화학습 접근법의 한 유형이다. 직접적인 경험을 통해 정책(Policy)이나 가치 함수(Value Function)를 개선하는 모델 프리 강화학습(Model-Free Reinforcement Learning)과 달리, 모델 기반 방법은 에이전트가 행동을 실행하기 전에 미래 결과(Future Outcome)를 예측하고 잠재적인 행동(Potential Action)을 평가할 수 있도록 한다.

환경 모델(Environmental Model)은 에이전트의 행동에 환경이 어떻게 반응하는지를 설명한다. 마르코프 결정 과정(Markov Decision Processes, MDPs)의 프레임워크에서 이러한 모델은 일반적으로 전이 확률 함수(Transition Probability Function)와 보상 함수(Reward Function)를 포함한다. 전이 모델(Transition Model)은 현재 상태(Current State)와 선택된 행동(Selected Action)을 기반으로 다음 상태(Subsequent State)를 예측하며, 보상 모델(Reward Model)은 이러한 상태 전이(State Transition)와 관련된 즉각적인 보상(Immediate Reward)을 추정한다.

환경 모델은 사전 지식(Prior Knowledge)을 통해 제공되거나 관측된 상호작용(Observed Interaction)을 통해 학습될 수 있다. 공학적 응용 분야(Engineering Application)에서는 물리적 원리(Physical Principle)에서 유도된 수학적 방정식(Mathematical Equation)을 통해 시스템 동역학(System Dynamics)을 합리적인 정확도로 설명할 수 있다. 환경의 행동이 알려져 있지 않거나 지나치게 복잡한 경우, 기계학습(Machine Learning) 기법을 활용하여 수집된 상태, 행동, 보상 및 다음 상태 정보를 기반으로 예측 모델(Predictive Model)을 구축할 수 있다.

모델 학습(Model Learning)은 지도학습(Supervised Learning) 또는 확률적 모델링(Probabilistic Modeling) 기법을 통해 환경 동역학(Environmental Dynamics)을 추정하는 과정을 포함한다. 에이전트는 상호작용 데이터(Interaction Data)를 수집하고 예측된 결과(Predicted Outcome)와 관측된 결과(Observed Outcome) 사이의 차이를 최소화하도록 예측 모델을 학습시킨다. 신경망(Neural Network), 가우시안 프로세스(Gaussian Process), 앙상블 모델(Ensemble Model)은 비선형 동역학(Nonlinear Dynamics)을 표현하고, 불확실성(Uncertainty)에 대응하며, 이전에 관측되지 않은 상황에 대해 일반화(Generalization)하기 위해 자주 활용된다.

계획 수립(Planning)은 모델 기반 강화학습의 핵심적인 기능이다. 환경 모델을 통해 잠재적인 행동 시퀀스(Action Sequence)를 시뮬레이션(Simulation)함으로써 에이전트는 모든 행동을 물리적으로 실행하지 않고도 예상되는 결과(Expected Consequence)를 추정할 수 있다. 계획 알고리즘(Planning Algorithm)은 대안적인 궤적(Alternative Trajectory)을 평가하고 예측 누적 보상(Predicted Cumulative Reward)을 최대화하는 의사결정을 식별함으로써 지능형 시스템(Intelligent System)이 미래의 결과를 현재 행동에 반영할 수 있도록 한다.

모델 예측 제어(Model Predictive Control, MPC)는 모델 기반 강화학습과 전통적인 제어공학(Classical Control Engineering) 사이의 중요한 연결점을 제공한다. 각 의사결정 단계(Decision Step)에서 모델 예측 제어는 유한 예측 구간(Finite Prediction Horizon)에 걸쳐 미래 행동 시퀀스를 최적화한다. 첫 번째 행동만 실행한 후 갱신된 환경 관측값(Environmental Observation)을 활용하여 최적화 과정(Optimization Process)을 반복한다. 이러한 접근법은 에이전트가 변화하는 환경 조건(Changing Environmental Condition)에 지속적으로 적응할 수 있도록 한다.

예측 구간(Prediction Horizon)은 에이전트가 잠재적인 결과를 미래의 어느 시점까지 평가할 것인지를 결정한다. 긴 예측 구간(Long Prediction Horizon)은 지연 보상(Delayed Reward)과 복잡한 목표(Complex Objective)를 고려할 수 있도록 하지만, 계산 요구량(Computational Requirement)을 증가시키고 누적 예측 오차(Accumulated Prediction Error)의 영향을 확대한다. 짧은 예측 구간(Short Prediction Horizon)은 일반적으로 계산 효율성(Computational Efficiency)을 향상시키고 모델 불확실성(Model Uncertainty)의 영향을 감소시키지만, 효과적인 장기 행동 전략(Long-Term Behavioral Strategy)의 발견을 제한할 수 있다.

리처드 서튼(Richard Sutton)이 제안한 다이나 아키텍처(Dyna Architecture)는 직접 강화학습(Direct Reinforcement Learning), 환경 모델 학습(Environmental Model Learning), 계획 수립(Planning)을 통합하기 위한 기본적인 프레임워크를 제공한다. 에이전트는 실제 환경과의 상호작용을 통해 학습하는 동시에 시뮬레이션 경험(Simulated Experience)을 생성하는 모델을 구축한다. 이러한 추가적인 경험은 그에 상응하는 물리적 상호작용(Physical Interaction)을 수행하지 않고도 가치 추정값(Value Estimate)이나 정책을 개선하는 데 활용된다.

샘플 효율성(Sample Efficiency)은 모델 기반 강화학습의 주요 장점 중 하나이다. 학습된 환경 모델이 추가적인 학습 경험(Training Experience)을 생성할 수 있기 때문에 에이전트는 유사한 모델 프리 접근법(Model-Free Approach)보다 적은 실제 환경 상호작용(Real-World Interaction)을 필요로 할 수 있다. 이러한 특성은 물리적 실험(Physical Experimentation)에 많은 비용과 시간이 소요되거나 잠재적인 위험이 존재할 수 있는 로봇공학(Robotics) 및 산업 자동화(Industrial Automation) 분야에서 특히 중요하다.

모델 정확도(Model Accuracy)는 부정확한 예측이 비효율적이거나 안전하지 않은 의사결정을 유발할 수 있기 때문에 여전히 근본적인 과제로 남아 있다. 예측된 상태 전이에서 발생하는 작은 오차는 연속적인 시뮬레이션 단계(Simulation Step)에 걸쳐 누적될 수 있으며, 실제 환경 행동(Actual Environmental Behavior)과 크게 벗어나는 궤적을 생성할 수 있다. 일반적으로 누적 모델 오차(Compounding Model Error)라고 불리는 이러한 현상은 장기 예측 계획(Long-Horizon Planning)과 시뮬레이션 기반 정책 최적화(Simulated Policy Optimization)의 신뢰성(Reliability)을 제한한다.

모델 불확실성 추정(Model Uncertainty Estimation)은 에이전트가 신뢰할 수 있는 예측(Reliable Prediction)과 불충분한 학습 경험(Insufficient Training Experience)에 관련된 결과를 구분할 수 있도록 한다. 확률적 모델(Probabilistic Model)과 신경망 앙상블(Neural Network Ensemble)은 환경 동역학에 존재하는 불확실성을 표현할 수 있다. 계획 목적 함수(Planning Objective)에 불확실성을 반영함으로써 에이전트는 신뢰하기 어려운 예측에 대한 과도한 의존을 방지하고, 방향성 있는 탐색(Directed Exploration)을 지원하며, 익숙하지 않은 환경 조건에서 의사결정 성능을 향상시킬 수 있다.

세계 모델(World Model)은 복잡한 환경에 대한 압축된 내부 표현(Compact Internal Representation)을 학습함으로써 기존의 환경 모델링(Environmental Modeling)을 확장한다. 세계 모델은 고차원 감각 관측값(High-Dimensional Sensory Observation)의 모든 세부 정보를 예측하는 대신 잠재 표현 공간(Latent Representation Space) 내에서 미래의 행동을 추정할 수 있다. 이러한 접근법은 계산 복잡도(Computational Complexity)를 감소시키고 시각적 관측값(Visual Observation), 시간적 의존성(Temporal Dependency), 다중 모달 감각 정보(Multimodal Sensory Information)를 포함하는 환경에서 계획 수립을 지원한다.

PlaNet과 Dreamer와 같은 현대적인 알고리즘은 잠재 공간(Latent Space) 내에서 환경 동역학을 학습하는 접근법의 잠재력을 보여준다. PlaNet은 학습된 잠재 동역학 모델(Learned Latent Dynamics Model)을 활용하여 계획 수립을 수행하는 반면, Dreamer는 세계 모델에서 생성된 상상 궤적(Imagined Trajectory)을 통해 행동 정책(Behavioral Policy)을 개선한다. 이러한 접근법은 표현 학습(Representation Learning), 예측 모델링(Predictive Modeling), 강화학습을 통합하여 복잡한 순차적 의사결정(Sequential Decision-Making)을 지원한다.

하이브리드 강화학습 접근법(Hybrid Reinforcement Learning Approach)은 모델 기반 기법(Model-Based Technique)과 모델 프리 기법(Model-Free Technique)의 상호 보완적인 장점을 활용하기 위해 두 가지 접근법을 결합한다. 환경 모델은 실제 상호작용 데이터를 보완하는 짧은 시뮬레이션 궤적(Simulated Trajectory)을 생성할 수 있으며, 모델 프리 알고리즘(Model-Free Algorithm)은 두 가지 경험 데이터의 출처를 모두 활용하여 정책과 가치 함수를 최적화한다. 시뮬레이션 궤적의 길이를 제한하면 부정확한 환경 예측(Inaccurate Environmental Prediction)으로 인한 부정적인 영향을 감소시키는 데 도움이 된다.

모델 기반 강화학습은 자율 로봇공학(Autonomous Robotics), 차량 제어(Vehicle Control), 산업 공정 최적화(Industrial Process Optimization), 에너지 관리(Energy Management), 자원 할당(Resource Allocation) 등 다양한 분야에서 중요한 응용 가능성을 가진다. 자율 이동 로봇(Autonomous Mobile Robot, AMR)은 주행 명령(Navigation Command)을 선택하기 전에 미래 위치(Future Position), 에너지 소비(Energy Consumption), 장애물과의 상호작용(Obstacle Interaction)을 예측할 수 있다. 그러나 안전 필수 시스템(Safety-Critical System)에 배포하기 위해서는 독립적인 보호 메커니즘(Independent Protective Mechanism), 모델 검증(Model Validation), 운영 제약 조건(Operational Constraint)이 필요하다.

모델 기반 강화학습의 효과성(Effectiveness)은 모델 정확도, 계산 효율성, 계획 복잡도(Planning Complexity), 환경 불확실성(Environmental Uncertainty) 사이의 균형을 유지하는 데 달려 있다. 심층 신경망(Deep Neural Network)은 에이전트가 고차원 관측값(High-Dimensional Observation)으로부터 더욱 정교한 예측 모델을 구축할 수 있도록 한다. 환경에 대한 이해(Environmental Understanding)와 행동 최적화(Behavioral Optimization)를 통합함으로써 모델 기반 강화학습은 심층 강화학습(Deep Reinforcement Learning), 세계 모델(World Model), 자율 지능 시스템(Autonomous Intelligent System)의 중요한 기반을 확립한다.

## 06.05 Deep RL

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

심층 강화학습(Deep Reinforcement Learning, Deep RL)은 강화학습(Reinforcement Learning)의 원리와 심층 신경망(Deep Neural Network)을 통합하여 지능형 에이전트(Intelligent Agent)가 복잡한 의사결정 전략(Decision-Making Strategy)을 학습할 수 있도록 한다. 전통적인 강화학습 방법은 일반적으로 명시적 상태 표현(Explicit State Representation)과 테이블 기반 가치 함수(Tabular Value Function)에 의존하며, 이러한 방식은 고차원 환경(High-Dimensional Environment)에서 비현실적이다. 딥러닝(Deep Learning)은 확장 가능한 함수 근사(Scalable Function Approximation)와 자동 표현 학습(Automatic Representation Learning)을 통해 이러한 한계를 해결한다.

심층 강화학습은 마르코프 결정 과정(Markov Decision Processes, MDPs)의 수학적 프레임워크(Mathematical Framework) 내에서 동작하며, 에이전트는 순차적인 행동(Sequential Action)을 통해 환경과 상호작용하고 이에 상응하는 보상(Reward)을 획득한다. 심층 신경망은 정책(Policy), 가치 함수(Value Function) 또는 환경 동역학(Environmental Dynamics)을 근사함으로써 에이전트가 가능한 모든 상태를 명시적으로 열거하지 않고도 복잡한 관측값(Complex Observation)을 처리하고 행동 전략(Behavioral Strategy)을 최적화할 수 있도록 한다.

표현 학습(Representation Learning)은 심층 강화학습의 기본적인 기능이다. 신경망(Neural Network)은 카메라 이미지(Camera Image), 라이다 측정값(LiDAR Measurement), 다중 모달 감각 정보(Multimodal Sensory Information)와 같은 고차원 관측값(High-Dimensional Observation)을 내부 특징 표현(Internal Feature Representation)으로 변환한다. 이러한 표현은 의사결정과 관련된 정보를 포착하고 수동으로 설계된 특징(Manually Engineered Feature)에 대한 의존성을 감소시킴으로써 에이전트가 복잡한 환경 입력(Environmental Input)으로부터 직접 학습할 수 있도록 한다.

심층 Q-네트워크(Deep Q-Networks, DQNs)는 심층 강화학습의 발전 과정에서 중요한 이정표(Milestone)를 나타낸다. DQN은 기존의 Q-테이블(Q-Table)을 환경 관측값(Environmental Observation)으로부터 행동 가치(Action Value)를 추정하는 심층 신경망으로 대체한다. 아타리 비디오 게임(Atari Video Game)에 성공적으로 적용된 사례는 강화학습 에이전트가 수동으로 설계된 상태 특징(Handcrafted State Feature) 없이도 시각적 입력(Visual Input)으로부터 정교한 행동 전략을 직접 학습할 수 있음을 입증하였다.

경험 재현(Experience Replay)은 이전에 관측된 상태 전이(State Transition)를 재현 버퍼(Replay Buffer)에 저장하고 신경망 학습 과정에서 무작위로 표본 추출함으로써 학습 효율성(Learning Efficiency)을 향상시킨다. 이러한 메커니즘은 연속적인 경험 사이의 시간적 상관관계(Temporal Correlation)를 감소시키고 수집된 데이터의 반복적인 활용(Repeated Utilization)을 가능하게 한다. 목표 네트워크(Target Network)는 주 네트워크(Primary Network)의 매개변수 최적화(Parameter Optimization)가 진행되는 동안 상대적으로 일관된 가치 목표값(Value Target)을 제공함으로써 학습을 더욱 안정화한다.

심층 정책 경사 방법(Deep Policy Gradient Method)은 기대 누적 보상(Expected Cumulative Reward)을 최대화하기 위해 신경망 기반 정책(Neural Network Policy)을 직접 최적화한다. 이러한 방법은 연속 행동 공간(Continuous Action Space)과 복잡한 행동 전략을 포함하는 환경에 특히 적합하다. 근접 정책 최적화(Proximal Policy Optimization, PPO)와 같은 알고리즘은 제어된 정책 갱신(Controlled Policy Update)을 활용하여 학습 안정성(Training Stability)을 향상시키고 학습된 행동에 파괴적인 변화(Destructive Change)가 발생할 가능성을 감소시킨다.

심층 액터-크리틱 아키텍처(Deep Actor-Critic Architecture)는 신경망 기반 정책 최적화(Neural Network-Based Policy Optimization)와 학습된 가치 추정(Learned Value Estimation)을 결합한다. 액터(Actor)는 환경 관측값을 기반으로 행동을 생성하는 반면, 크리틱(Critic)은 해당 행동의 기대 장기적 결과(Expected Long-Term Consequence)를 평가한다. 심층 결정론적 정책 경사(Deep Deterministic Policy Gradient, DDPG), 이중 지연 심층 결정론적 정책 경사(Twin Delayed Deep Deterministic Policy Gradient, TD3), 소프트 액터-크리틱(Soft Actor-Critic, SAC)과 같은 알고리즘은 이러한 아키텍처를 확장하여 연속 제어(Continuous Control), 효율적인 경험 활용(Experience Utilization), 향상된 최적화 안정성(Optimization Stability)을 지원한다.

심층 모델 기반 강화학습(Deep Model-Based Reinforcement Learning)은 환경 동역학과 보상 결과(Reward Outcome)를 예측하는 신경망을 통합한다. 학습된 모델(Learned Model)은 에이전트가 물리적 행동(Physical Action)을 실행하기 전에 잠재적인 미래 궤적(Future Trajectory)을 시뮬레이션하고 대안적인 의사결정(Alternative Decision)을 평가할 수 있도록 한다. 현대적인 세계 모델 아키텍처(World Model Architecture)는 압축된 잠재 표현 공간(Compact Latent Representation Space) 내에서 예측 모델링(Predictive Modeling)과 행동 최적화(Behavioral Optimization)를 수행함으로써 이러한 접근법을 확장한다.

탐색(Exploration)은 복잡한 환경이 매우 많은 수의 가능한 행동 궤적(Behavioral Trajectory)을 포함할 수 있기 때문에 심층 강화학습의 근본적인 과제로 남아 있다. 환경 복잡도(Environmental Complexity)가 증가함에 따라 기존의 무작위 탐색(Random Exploration)은 점차 비효율적으로 변화한다. 내재적 동기(Intrinsic Motivation), 호기심 기반 학습(Curiosity-Driven Learning), 불확실성 기반 탐색(Uncertainty-Based Exploration), 엔트로피 정규화(Entropy Regularization)는 유용한 정보를 제공하는 경험(Informative Experience)과 잠재적으로 가치 있는 전략(Potentially Valuable Strategy)을 발견하기 위한 메커니즘을 제공한다.

시간적 기여도 할당(Temporal Credit Assignment)은 일련의 상호작용 과정에서 나중에 획득한 보상에 이전의 어떤 행동이 기여했는지를 결정하는 과정을 포함한다. 심층 강화학습 에이전트는 지연 보상(Delayed Reward)과 희소 피드백(Sparse Feedback)에 빈번하게 직면하므로 효과적인 기여도 할당이 특히 어렵다. 다단계 수익(Multi-Step Return), 이점 추정(Advantage Estimation), 계층적 학습(Hierarchical Learning), 신중하게 설계된 보상 구조(Reward Structure)는 장기간의 궤적에 걸쳐 학습 신호(Learning Signal)의 전파(Propagation)를 향상시킬 수 있다.

샘플 효율성(Sample Efficiency)은 심층 강화학습이 만족스러운 성능을 달성하기 위해 수백만 회의 환경 상호작용(Environmental Interaction)을 필요로 할 수 있기 때문에 중요한 실질적 고려 사항이다. 경험 재현(Experience Replay), 모델 기반 계획(Model-Based Planning), 오프라인 강화학습(Offline Reinforcement Learning), 전이 학습(Transfer Learning)은 새롭게 수집되는 경험에 대한 의존성을 감소시킬 수 있다. 이러한 접근법은 물리적 실험(Physical Experimentation)에 상당한 운영 비용(Operational Cost)이 소요되거나 안전 위험(Safety Risk)이 수반되는 경우에 특히 중요하다.

오프라인 심층 강화학습(Offline Deep Reinforcement Learning)은 에이전트가 학습 과정에서 환경과 지속적으로 상호작용하지 않고도 이전에 수집된 데이터세트(Previously Collected Dataset)로부터 행동 정책(Behavioral Policy)을 학습할 수 있도록 한다. 이러한 접근법은 제한 없는 탐색(Unrestricted Exploration)이 비현실적일 수 있는 산업 시스템(Industrial System)에서 특히 유용하다. 그러나 데이터 분포 변화(Distribution Shift)와 익숙하지 않은 행동에 대한 부정확한 가치 추정(Inaccurate Value Estimation) 문제를 해결하기 위해서는 특수화된 학습 목적 함수(Specialized Learning Objective)와 보수적 정책 최적화 기법(Conservative Policy Optimization Technique)이 필요하다.

시뮬레이션 환경(Simulation Environment)은 심층 강화학습 에이전트를 대규모로 학습시키기 위한 필수적인 인프라(Infrastructure)를 제공한다. 가상 환경(Virtual Environment)은 병렬 실험(Parallel Experimentation), 가속화된 경험 수집(Accelerated Experience Collection), 다양한 운영 조건(Operating Condition)에서의 체계적인 평가(Systematic Evaluation)를 가능하게 한다. 도메인 무작위화(Domain Randomization)와 시뮬레이션-현실 전이 기법(Simulation-to-Reality Transfer Technique)은 시뮬레이션 환경과 실제 물리적 환경(Physical Environment) 사이의 차이를 감소시키는 데 기여하지만, 실제 환경 검증(Real-World Validation)은 여전히 필요하다.

심층 강화학습은 최적화 불안정성(Optimization Instability), 보상 민감도(Reward Sensitivity), 계산 요구량(Computational Requirement), 제한적인 일반화(Limited Generalization)와 관련된 상당한 문제를 발생시킨다. 비선형 함수 근사(Nonlinear Function Approximation), 부트스트래핑(Bootstrapping), 오프-정책 학습(Off-Policy Learning)의 결합은 불안정한 가치 추정값(Unstable Value Estimate)을 생성할 수 있다. 따라서 신뢰성 있는 개발(Reliable Development)을 위해서는 체계적인 하이퍼파라미터 평가(Systematic Hyperparameter Evaluation), 재현 가능한 실험(Reproducible Experiment), 독립적인 성능 시험(Independent Performance Testing), 적절한 안전 메커니즘(Safety Mechanism)이 필요하다.

심층 강화학습의 실질적인 응용 분야(Practical Application)는 자율 로봇공학(Autonomous Robotics), 차량 제어(Vehicle Control), 산업 자동화(Industrial Automation), 자원 할당(Resource Allocation), 에너지 최적화(Energy Optimization), 지능형 게임 플레이 시스템(Intelligent Game-Playing System) 등으로 확장된다. 로봇공학(Robotics)에서 신경망 기반 정책은 주행 명령(Navigation Command), 조작 동작(Manipulation Movement), 협응 제어 행동(Coordinated Control Action)을 생성할 수 있다. 안전 필수 응용 분야(Safety-Critical Application)는 독립적인 제약 조건(Independent Constraint), 감독 제어(Supervisory Control), 엄격한 운영 검증(Rigorous Operational Validation)을 반드시 통합해야 한다.

심층 강화학습은 고급 자율 에이전트(Advanced Autonomous Agent), 체화 지능(Embodied Intelligence), 세계 모델(World Model), 파운데이션 모델 정렬(Foundation Model Alignment)의 중요한 기반을 확립한다. 표현 학습(Representation Learning), 순차적 의사결정(Sequential Decision-Making), 예측 모델링(Predictive Modeling), 행동 최적화(Behavioral Optimization)를 결합함으로써 지능형 시스템(Intelligent System)이 점차 정교한 능력을 개발할 수 있도록 한다. 심층 강화학습의 지속적인 발전은 학습 효율성(Learning Efficiency), 일반화 성능(Generalization), 신뢰성(Reliability), 복잡한 환경에 대한 안전한 적응(Safe Adaptation)을 향상시키는 데 달려 있다.
