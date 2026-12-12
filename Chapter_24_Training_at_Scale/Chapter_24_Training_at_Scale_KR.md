**Volume 00.02. Modern Deep Learning**

# 24. Training at Scale

## 24.00 Scaling Laws

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

스케일링 법칙(Scaling Laws)은 딥러닝 모델(Deep Learning Model)의 성능과 학습에 투입되는 자원 사이의 정량적 관계(Quantitative Relationship)를 설명한다. 이러한 자원에는 주로 모델 매개변수(Model Parameters), 학습 데이터(Training Data), 연산 능력(Computational Capacity)이 포함된다. 스케일링 법칙은 아키텍처 혁신(Architectural Innovation)에만 의존하는 것이 아니라, 적절한 조건에서 학습 자원을 체계적으로 증가시킴으로써 신경망(Neural Network)의 성능을 예측 가능한 방식으로 향상시킬 수 있음을 보여준다.

스케일링 법칙의 수학적 기반(Mathematical Foundation)은 일반적으로 멱법칙 관계(Power-Law Relationship)를 통해 표현된다. 학습 손실(Training Loss) 또는 검증 손실(Validation Loss)은 모델 크기(Model Size), 데이터셋 크기(Dataset Size), 연산량(Computational Expenditure)에 대한 멱함수(Power Function)의 형태로 감소하는 경우가 많다. 이에 대응하는 스케일링 지수(Scaling Exponent)는 추가적인 자원이 성능 향상으로 얼마나 효율적으로 전환되는지를 나타낸다. 이러한 관계는 보편적 법칙이라기보다는 경험적 관계(Empirical Relationship)이며, 그 유효성은 실험 조건(Experimental Conditions)에 따라 달라진다.

모델 스케일링(Model Scaling)은 신경망의 깊이(Network Depth), 은닉층의 너비(Hidden Layer Width), 임베딩 차원(Embedding Dimension), 어텐션 헤드(Attention Head)의 수를 증가시켜 학습 가능한 매개변수(Trainable Parameters)의 수를 확대하는 과정이다. 대규모 신경망은 일반적으로 더 높은 표현 능력(Representational Capacity)을 가지므로 학습 데이터에 포함된 복잡한 관계를 포착할 수 있다. 그러나 충분한 데이터나 적절한 최적화(Optimization) 없이 매개변수의 수만 증가시키는 것이 반드시 일반화(Generalization) 성능의 향상으로 이어지는 것은 아니다.

데이터 스케일링(Data Scaling)은 학습 샘플(Training Samples)의 양, 다양성, 품질을 증가시키는 데 중점을 둔다. 대규모 데이터셋(Large-Scale Dataset)은 신경망이 더욱 광범위한 패턴(Pattern), 의미적 관계(Semantic Relationship), 환경적 조건(Environmental Conditions), 통계적 변동(Statistical Variation)을 학습할 수 있도록 한다. 데이터 스케일링의 효과는 정보 밀도(Information Density), 샘플 독립성(Sample Independence), 데이터 중복(Data Duplication), 주석 품질(Annotation Quality), 학습 분포(Training Distribution)와 다운스트림 응용(Downstream Application) 사이의 관련성에 따라 달라진다.

연산 스케일링(Compute Scaling)은 신경망 학습에 사용할 수 있는 연산 자원(Computational Resources)을 증가시키는 것을 의미한다. 연산량은 일반적으로 부동소수점 연산(Floating-Point Operations), 가속기 사용 시간(Accelerator Hours), 전체 학습 시간(Total Training Time)으로 측정된다. 추가적인 연산 자원은 더 큰 모델, 더욱 방대한 데이터셋, 더 긴 학습 일정(Training Schedule)을 활용할 수 있도록 한다. 그러나 실제 성능 향상은 연산 자원이 얼마나 효율적으로 할당(Resource Allocation)되고 활용(Resource Utilization)되는지에 따라 결정된다.

모델 크기(Model Size), 데이터 규모(Data Volume), 연산량(Computational Expenditure) 사이의 상호작용은 연산 최적 학습(Compute-Optimal Training)의 기반을 형성한다. 제한된 연산 예산(Computational Budget)에서 지나치게 큰 모델은 충분한 학습 데이터를 처리하지 못할 수 있으며, 지나치게 작은 모델은 적절한 표현 능력을 확보하지 못할 수 있다. 연산 최적 스케일링(Compute-Optimal Scaling)은 주어진 자원 제약(Resource Constraints) 내에서 달성 가능한 검증 손실(Validation Loss)을 최소화하기 위해 이러한 변수 사이의 적절한 균형을 찾는 것을 목표로 한다.

2020년 카플란(Kaplan)과 동료 연구자들이 수행한 스케일링 법칙 연구(Scaling Law Research)는 언어 모델링 성능(Language Modeling Performance)과 학습 자원 사이에 체계적인 멱법칙 관계(Power-Law Relationship)가 존재함을 보여주었다. 연구 결과는 모델 용량(Model Capacity), 데이터셋 크기, 연산량을 증가시킴으로써 예측 가능한 성능 향상을 달성할 수 있음을 시사하였다. 이러한 연구는 대규모 신경망 개발(Large-Scale Neural Network Development)을 계획하고 추가적인 자원 투자의 효과를 추정하기 위한 경험적 기반(Empirical Foundation)을 제공하였다.

2022년에 발표된 친칠라 스케일링 연구(Chinchilla Scaling Study)는 연산 최적 언어 모델 학습(Compute-Optimal Language Model Training)에 관한 기존의 가정을 개선하였다. 연구 결과에 따르면 많은 대규모 언어 모델(Large Language Model, LLM)은 매개변수의 수에 비해 충분히 학습되지 않은 상태였다. 더 많은 학습 토큰(Training Tokens)을 처리하는 데 연산 자원을 할당함으로써, 상대적으로 작은 모델이 유사한 연산 예산에서 불충분한 데이터로 학습된 훨씬 큰 모델보다 우수한 성능을 달성할 수 있음을 보여주었다.

스케일링 법칙은 수확 체감(Diminishing Returns) 현상도 보여준다. 신경망의 규모가 커지고 학습 데이터셋이 확장됨에 따라 예측 손실(Prediction Loss)을 동일한 절대량만큼 감소시키기 위해서는 일반적으로 점점 더 많은 연산 자원이 필요하다. 이러한 관계는 추가적인 학습으로 얻을 수 있는 한계 편익(Marginal Benefit)을 하드웨어 비용(Hardware Cost), 에너지 소비(Energy Consumption), 운영 요구사항(Operational Requirements)과 비교하여 평가해야 한다는 점에서 중요한 경제적 고려사항(Economic Considerations)을 제시한다.

아키텍처 효율성(Architectural Efficiency)은 스케일링 법칙의 특성에 상당한 영향을 미친다. 밀집 신경망(Dense Neural Network)은 각 순전파(Forward Pass) 과정에서 대부분의 매개변수를 활성화하지만, 전문가 혼합 모델(Mixture of Experts, MoE)과 같은 희소 아키텍처(Sparse Architecture)는 일부 매개변수만 선택적으로 활성화한다. 희소 연산(Sparse Computation)은 토큰당 연산량(Computation per Token)을 비례적으로 증가시키지 않으면서 전체 모델 용량을 확대할 수 있지만, 라우팅 복잡성(Routing Complexity)과 통신 오버헤드(Communication Overhead)가 추가적인 제약으로 작용한다.

스케일링 특성(Scaling Behavior)은 언어 모델링(Language Modeling)에만 국한되지 않는다. 컴퓨터 비전(Computer Vision), 음성 인식(Speech Recognition), 멀티모달 학습(Multimodal Learning), 강화학습(Reinforcement Learning), 과학적 기계학습(Scientific Machine Learning)에서도 유사한 경험적 관계가 연구되어 왔다. 비전 트랜스포머(Vision Transformer, ViT)와 대규모 자기지도학습 모델(Large-Scale Self-Supervised Model)은 데이터와 모델 용량의 증가가 표현 품질(Representation Quality)을 향상시킬 수 있음을 보여준다. 다만 스케일링 지수는 아키텍처, 학습 목적(Objective), 응용 분야(Application Domain)에 따라 달라진다.

스케일링과 일반화(Generalization) 사이의 관계는 단순한 학습 손실(Training Loss)의 감소보다 복잡하다. 대규모 모델은 새로운 작업에서도 다운스트림 성능(Downstream Performance)을 향상시킬 수 있는 전이 가능한 표현(Transferable Representation)을 학습할 수 있다. 그러나 평균 예측 정확도(Average Predictive Accuracy)의 향상이 분포 변화(Distribution Shift), 적대적 입력(Adversarial Input), 희귀 사건(Rare Event), 체계적 편향(Systematic Bias)에 대한 강건성(Robustness)을 보장하지는 않는다. 따라서 일반화 성능은 관련된 다양한 운영 조건(Operating Conditions)에서 독립적으로 평가되어야 한다.

대규모 학습(Large-Scale Training)은 특정 자원 수준을 초과할 때 일부 작업의 성능이 급격하게 향상되는 창발적 능력(Emergent Capabilities)을 나타내기도 한다. 대표적인 사례로는 소수 샘플 학습(Few-Shot Learning), 문맥적 적응(Contextual Adaptation), 복잡한 추론 작업(Complex Reasoning Tasks) 등이 있다. 그러나 일부 외견상 불연속적인 성능 변화(Apparent Discontinuities)는 근본적인 지능의 급격한 변화보다는 평가 지표(Evaluation Metrics) 또는 성능 임계값(Performance Threshold)에 의해 발생할 수 있으므로 실험 결과를 신중하게 해석해야 한다.

실용적인 스케일링 전략(Practical Scaling Strategy)을 수립하기 위해서는 다양한 모델 크기, 데이터셋 규모, 연산 예산을 대상으로 통제된 실험(Controlled Experiment)을 수행해야 한다. 연구자들은 소규모 학습 실험에서 얻은 측정값을 기반으로 경험적 스케일링 곡선(Empirical Scaling Curve)을 적합시키고, 이를 활용하여 대규모 실험에 필요한 자원을 추정한다. 이러한 외삽(Extrapolation)은 개발 과정의 불확실성(Development Uncertainty)을 감소시키지만, 아키텍처, 데이터 분포(Data Distribution), 최적화 조건(Optimization Conditions)이 크게 변화하면 예측의 신뢰성이 낮아질 수 있다.

스케일링 법칙은 연산 인프라(Computational Infrastructure)의 물리적 한계(Physical Limitations)도 고려해야 한다. 메모리 용량(Memory Capacity), 가속기 활용률(Accelerator Utilization), 통신 대역폭(Communication Bandwidth), 동기화 오버헤드(Synchronization Overhead), 저장장치 처리량(Storage Throughput), 에너지 가용성(Energy Availability)은 실질적인 학습 비용(Effective Training Cost)에 영향을 미친다. 분산 학습(Distributed Training), 데이터 병렬화(Data Parallelism), 모델 병렬화(Model Parallelism)는 이러한 제약을 극복하기 위한 메커니즘을 제공하며, 이론적 스케일링 관계와 실질적인 대규모 엔지니어링(Large-Scale Engineering)을 연결한다.

궁극적으로 스케일링 법칙(Scaling Laws)은 효율적인 딥러닝 시스템(Deep Learning System)을 설계하고 파운데이션 모델(Foundation Model)의 개발을 계획하기 위한 정량적 프레임워크(Quantitative Framework)를 제공한다. 핵심적인 가치는 모델 용량(Model Capacity), 데이터 가용성(Data Availability), 연산 자원 투자(Computational Investment), 기대 성능(Expected Performance) 사이의 효과적인 관계를 식별하는 데 있다. 지속 가능한 기술 발전(Sustainable Progress)을 위해서는 자원 확장(Resource Expansion)과 아키텍처 혁신(Architectural Innovation), 데이터 품질(Data Quality), 최적화 효율성(Optimization Efficiency), 신뢰할 수 있는 평가(Reliable Evaluation) 사이의 균형을 확보해야 한다.

## 24.01 Distributed Training

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

분산 학습(Distributed Training)은 딥러닝 모델(Deep Learning Model)을 여러 처리 장치(Processing Devices) 또는 상호 연결된 컴퓨팅 노드(Computing Nodes)에서 학습할 수 있도록 하는 연산 접근 방식(Computational Approach)이다. 단일 가속기(Accelerator)에 의존하는 대신, 분산 학습은 연산 작업 부하(Computational Workload), 메모리 요구사항(Memory Requirements), 데이터 처리 책임(Data Processing Responsibilities)을 가용 자원(Available Resources)에 분산한다. 이러한 접근 방식은 대규모 신경망(Large-Scale Neural Network)과 현대적인 파운데이션 모델(Foundation Model)을 개발하는 데 필수적이다.

분산 학습의 주요 도입 배경은 개별 처리 장치의 연산 및 메모리 한계(Computational and Memory Limitations)에서 비롯된다. 신경망의 매개변수 수(Parameter Count), 학습 데이터 규모(Training Data Volume), 아키텍처 복잡성(Architectural Complexity)이 증가함에 따라 단일 장치 학습(Single-Device Training)은 점차 비현실적인 방식이 된다. 분산 컴퓨팅 환경(Distributed Computing Environment)은 이러한 높은 요구 수준의 작업 부하를 지원하는 데 필요한 통합 연산 능력(Aggregate Computational Capacity)과 메모리 자원(Memory Resources)을 제공한다.

분산 학습 환경(Distributed Training Environment)은 일반적으로 여러 개의 그래픽 처리 장치(Graphics Processing Unit, GPU), 텐서 처리 장치(Tensor Processing Unit, TPU), 특수 인공지능 가속기(Specialized Artificial Intelligence Accelerator)로 구성된다. 이러한 장치는 단일 서버(Single Server) 내부에서 작동하거나 상호 연결된 컴퓨팅 클러스터(Computing Cluster)에 걸쳐 작동할 수 있다. 분산 학습의 효과는 가속기 성능(Accelerator Performance), 메모리 대역폭(Memory Bandwidth), 네트워크 연결성(Network Connectivity), 작업 부하 조정(Workload Coordination)의 효율성에 따라 결정된다.

데이터 병렬화(Data Parallelism)는 가장 널리 채택되는 분산 학습 전략(Distributed Training Strategy) 중 하나이다. 동일한 신경망 복제본(Model Replica)이 여러 처리 장치에 유지되며, 각 장치는 서로 다른 학습 데이터의 부분집합(Subset)을 독립적으로 처리한다. 각 장치는 지역 기울기(Local Gradient)를 계산하고, 이후 이러한 기울기를 집계(Gradient Aggregation)하여 모델 매개변수(Model Parameters)를 일관되게 갱신한다. 이러한 접근 방식은 모델 자체를 분할하지 않고 학습 처리량(Training Throughput)을 증가시킨다.

모델 병렬화(Model Parallelism)는 신경망의 크기가 개별 가속기의 메모리 용량(Memory Capacity)을 초과하는 상황을 해결한다. 전체 모델을 복제하는 대신, 연산 구성요소(Computational Components)와 매개변수를 여러 장치에 분산한다. 각 장치는 신경망 연산의 일부를 수행하며, 순전파(Forward Propagation)와 역전파(Backward Propagation) 과정에서 다른 장치와 중간 활성값(Intermediate Activations) 및 기울기(Gradients)를 교환한다.

텐서 병렬화(Tensor Parallelism)는 개별 수학적 연산(Mathematical Operations)을 여러 가속기에 분할함으로써 모델 병렬화를 확장한다. 대규모 가중치 행렬(Weight Matrix), 어텐션 메커니즘(Attention Mechanism), 순방향 신경망 계층(Feedforward Layer)은 더 작은 연산 구성요소로 분할될 수 있다. 이러한 구성요소는 동시에 실행되며, 신경망 연산의 수학적 일관성(Mathematical Consistency)을 유지하면서 여러 장치가 메모리 및 연산 요구사항을 분담할 수 있도록 한다.

파이프라인 병렬화(Pipeline Parallelism)는 신경망을 순차적인 연산 단계(Sequential Computational Stages)로 분할하고 각 단계를 서로 다른 처리 장치에 할당한다. 학습 배치(Training Batch)는 더 작은 마이크로배치(Microbatch)로 분할되며, 조정된 방식으로 각 연산 단계를 통과한다. 여러 단계의 연산 작업을 중첩(Computational Overlapping)함으로써 파이프라인 병렬화는 가속기 활용률(Accelerator Utilization)을 향상시킨다. 그러나 파이프라인 버블(Pipeline Bubble)과 동기화 오버헤드(Synchronization Overhead)는 전체 효율성을 감소시킬 수 있다.

하이브리드 병렬화(Hybrid Parallelism)는 점차 복잡해지는 신경망 아키텍처(Neural Network Architecture)를 지원하기 위해 여러 분산 학습 전략을 결합한다. 대규모 학습 시스템(Large-Scale Training System)은 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism), 매개변수 샤딩(Parameter Sharding)을 통합 연산 프레임워크(Unified Computational Framework) 내에서 결합하는 경우가 많다. 최적의 구성(Optimal Configuration)은 모델 아키텍처, 가속기 메모리 용량, 통신 토폴로지(Communication Topology), 가용 연산 자원에 따라 달라진다.

통신 메커니즘(Communication Mechanism)은 분산 학습 프로세스(Distributed Training Process) 사이의 일관성(Consistency)을 유지하는 데 필수적이다. 올리듀스(All-Reduce), 올개더(All-Gather), 리듀스 스캐터(Reduce-Scatter), 브로드캐스트(Broadcast)와 같은 집단 통신 연산(Collective Communication Operations)은 장치 사이에서 기울기, 매개변수, 중간 연산 결과(Intermediate Computational Results)를 교환할 수 있도록 한다. 효율적인 통신 라이브러리(Communication Library)와 고대역폭 상호 연결망(High-Bandwidth Interconnect)은 동기화 비용(Synchronization Cost)을 감소시키고 분산 학습 시스템의 확장성(Scalability)을 향상시킨다.

동기식 분산 학습(Synchronous Distributed Training)은 참여 장치들이 지정된 동기화 지점(Synchronization Point)에서 매개변수 갱신(Parameter Update)을 조정하도록 요구한다. 개별 작업자(Worker)가 생성한 기울기는 모델 매개변수가 갱신되기 전에 집계된다. 이러한 접근 방식은 일관된 모델 상태(Model State)와 예측 가능한 최적화 동작(Optimization Behavior)을 유지하지만, 처리 속도가 느린 작업자가 전체 학습 프로세스를 지연시킬 수 있다. 이러한 성능 병목 현상(Performance Bottleneck)은 지연 작업자 문제(Straggler Problem)라고 한다.

비동기식 분산 학습(Asynchronous Distributed Training)은 모든 참여 장치의 작업 완료를 기다리지 않고 각 작업자가 독립적으로 기울기를 계산하고 매개변수 갱신을 제출할 수 있도록 한다. 이러한 접근 방식은 이기종 컴퓨팅 환경(Heterogeneous Computing Environment)에서 자원 활용률(Resource Utilization)을 향상시킬 수 있다. 그러나 지연된 갱신(Delayed Update)은 이전 모델 매개변수를 사용하여 기울기가 계산되는 기울기 노후화(Gradient Staleness) 문제를 발생시킬 수 있으며, 이는 최적화 안정성(Optimization Stability)과 수렴 특성(Convergence Behavior)에 영향을 미칠 수 있다.

메모리 최적화(Memory Optimization)는 분산 학습에서 핵심적인 역할을 수행한다. 모델 매개변수(Model Parameters), 기울기(Gradients), 옵티마이저 상태(Optimizer States), 중간 활성값(Intermediate Activations)은 상당한 가속기 메모리를 소비한다. 완전 샤딩 데이터 병렬화(Fully Sharded Data Parallelism, FSDP), 제로 중복 옵티마이저(Zero Redundancy Optimizer, ZeRO), 활성값 체크포인팅(Activation Checkpointing), 혼합 정밀도 학습(Mixed-Precision Training)과 같은 기술은 메모리 소비량을 감소시키거나 메모리 요구사항을 분산하여 더 큰 신경망을 효율적으로 학습할 수 있도록 한다.

분산 학습의 확장성(Distributed Training Scalability)은 가속비(Speedup), 스케일링 효율성(Scaling Efficiency), 연산 처리량(Computational Throughput), 가속기 활용률(Accelerator Utilization)과 같은 지표를 통해 평가된다. 강한 스케일링(Strong Scaling)은 고정된 작업 부하를 추가 장치에 분산할 때 발생하는 성능 향상을 측정하는 반면, 약한 스케일링(Weak Scaling)은 연산 자원의 증가에 비례하여 작업 부하가 증가할 때의 성능을 평가한다. 통신 오버헤드(Communication Overhead)는 일반적으로 완전한 선형 성능 향상(Linear Performance Improvement)을 제한한다.

대규모 분산 학습(Large-Scale Distributed Training)은 상당한 신뢰성 문제(Reliability Challenges)도 발생시킨다. 하드웨어 장애(Hardware Failure), 네트워크 중단(Network Interruption), 수치적 불안정성(Numerical Instability), 저장장치 병목 현상(Storage Bottleneck)은 연산 프로세스를 방해할 수 있다. 장애 허용 학습 프레임워크(Fault-Tolerant Training Framework)는 체크포인팅(Checkpointing), 자동 복구(Automated Recovery), 분산 상태 관리(Distributed State Management), 모니터링 메커니즘(Monitoring Mechanism)을 활용하여 장기간의 실험에서 학습 진행 상태를 보존하고 연산 손실(Computational Loss)을 최소화한다.

파이토치 분산 학습(PyTorch Distributed), 딥스피드(DeepSpeed), 메가트론-LM(Megatron-LM), JAX와 같은 현대적인 분산 학습 프레임워크(Distributed Training Framework)는 대규모 연산 작업 부하를 조정하기 위한 소프트웨어 추상화(Software Abstraction)를 제공한다. 이러한 프레임워크는 병렬 실행(Parallel Execution), 집단 통신(Collective Communication), 메모리 최적화(Memory Optimization), 분산 최적화 전략(Distributed Optimization Strategy)을 지원한다. 가속기 특화 라이브러리(Accelerator-Specific Library)와의 통합은 연구자들이 더욱 정교한 학습 파이프라인(Training Pipeline)을 개발할 수 있도록 한다.

궁극적으로 분산 학습(Distributed Training)은 현대적인 딥러닝(Deep Learning)을 개별 처리 장치의 한계를 넘어 확장하기 위한 연산 기반(Computational Foundation)을 확립한다. 분산 학습의 효과는 연산 작업 부하(Computational Workload), 메모리 소비량(Memory Consumption), 통신 오버헤드(Communication Overhead), 최적화 안정성(Optimization Stability), 인프라 신뢰성(Infrastructure Reliability) 사이의 균형에 따라 결정된다. 분산 알고리즘(Distributed Algorithm)과 가속기 아키텍처(Accelerator Architecture)의 지속적인 발전은 더욱 높은 능력을 갖춘 인공지능 시스템(Artificial Intelligence System)의 구현을 가능하게 한다.

## 24.02 Data Parallelism

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터 병렬화(Data Parallelism)는 동일한 신경망 복제본(Neural Network Replica)을 유지하면서 학습 데이터를 여러 처리 장치(Processing Devices)에 분산하여 연산 처리량(Computational Throughput)을 증가시키는 분산 학습 전략(Distributed Training Strategy)이다. 각 장치는 서로 다른 학습 데이터의 부분집합(Subset)을 독립적으로 처리하고, 조정된 매개변수 갱신(Parameter Update)에 기여한다. 이러한 접근 방식은 모델 아키텍처(Model Architecture)를 명시적으로 분할하지 않고도 대규모 딥러닝 시스템(Large-Scale Deep Learning System)이 여러 가속기(Accelerators)를 활용할 수 있도록 한다.

데이터 병렬화의 기본 원리(Fundamental Principle)는 순전파(Forward Propagation)와 역전파(Backward Propagation) 과정에서 개별 학습 샘플(Training Samples)이 가지는 독립성(Independence)에 기반한다. 전역 학습 배치(Global Training Batch)는 더 작은 지역 배치(Local Batch)로 분할되어 서로 다른 처리 장치에 할당된다. 각 장치는 할당된 샘플을 사용하여 예측값(Predictions)을 계산하고, 손실 함수(Loss Function)를 평가하며, 기울기(Gradients)를 계산한다. 이후 이러한 지역 기울기(Local Gradients)를 집계하여 일관된 전역 매개변수 갱신(Global Parameter Update)을 결정한다.

모델 복제(Model Replication)는 전통적인 데이터 병렬화(Conventional Data Parallelism)의 연산 기반(Computational Foundation)을 형성한다. 모든 참여 가속기는 학습 가능한 매개변수(Trainable Parameters)와 관련 최적화 상태(Optimization States)를 포함하는 동일한 신경망 복제본을 유지한다. 모든 복제본은 일반적으로 동기화된 매개변수 값(Synchronized Parameter Values)으로 학습을 시작하며, 전체 학습 과정에서 조정된 기울기 집계(Gradient Aggregation)와 매개변수 갱신을 통해 일관성(Consistency)을 유지한다.

기울기 집계(Gradient Aggregation)는 데이터 병렬 학습(Data-Parallel Training)의 핵심 연산이다. 지역 배치에 동일한 수의 샘플이 포함되어 있을 경우, 여러 장치에서 독립적으로 계산된 기울기를 평균화(Averaging)하여 전역 기울기(Global Gradient)를 얻을 수 있다. 배치 크기(Batch Size)가 서로 다른 경우에는 적절한 가중치 적용(Weighting)이 필요하다. 동일한 연산 조건(Computational Conditions)에서 집계된 기울기는 단일 장치에서 통합 배치(Combined Batch)를 처리하여 얻은 기울기와 일치한다.

동기식 데이터 병렬화(Synchronous Data Parallelism)는 조정된 매개변수 갱신을 수행하기 전에 모든 참여 작업자(Workers)가 지역 기울기 계산(Local Gradient Computation)을 완료하도록 요구한다. 이러한 동기화(Synchronization)는 장치 간 모델 매개변수의 일관성을 유지하고 비교적 예측 가능한 최적화 동작(Optimization Behavior)을 제공한다. 그러나 연산 성능(Computational Performance), 데이터 로딩 속도(Data Loading Speed), 통신 지연 시간(Communication Latency)의 차이로 인해 빠른 작업자가 느린 작업자의 처리를 기다리는 동안 유휴 상태(Idle State)에 머무를 수 있다.

집단 통신 연산(Collective Communication Operations)은 분산 컴퓨팅 환경(Distributed Computing Environment)에서 효율적인 기울기 동기화(Gradient Synchronization)를 가능하게 한다. 올리듀스(All-Reduce)는 참여 장치에서 생성된 기울기를 통합하고 집계된 결과를 모든 작업자에게 다시 분배한다. 링 기반 통신 알고리즘(Ring-Based Communication Algorithm)과 트리 기반 통신 알고리즘(Tree-Based Communication Algorithm)은 기반 네트워크 토폴로지(Network Topology)와 메시지 크기(Message Size)에 따라 대역폭 활용률(Bandwidth Utilization)을 향상시키고 통신 오버헤드(Communication Overhead)를 감소시키도록 이러한 데이터 교환을 구성한다.

전역 배치 크기(Global Batch Size)는 데이터 병렬 학습에서 중요한 변수(Variable)이다. 전역 배치 크기는 참여 작업자의 수(Number of Workers), 지역 배치 크기(Local Batch Size), 기울기 누적 단계 수(Gradient Accumulation Steps)에 의해 결정된다. 전역 배치 크기를 증가시키면 연산 처리량을 향상시킬 수 있지만, 기울기 분산(Gradient Variance), 최적화 동역학(Optimization Dynamics), 일반화 성능(Generalization Performance)에도 영향을 미칠 수 있다. 따라서 배치 크기 스케일링(Batch Size Scaling)은 학습률 일정(Learning Rate Schedule)과 신중하게 조정되어야 한다.

대규모 배치 최적화(Large-Batch Optimization)는 데이터 병렬 시스템(Data-Parallel System)을 확장할 때 추가적인 고려사항을 발생시킨다. 선형 학습률 스케일링(Linear Learning Rate Scaling), 학습률 웜업(Learning Rate Warmup), 적응형 최적화 기술(Adaptive Optimization Techniques)은 전역 배치 크기가 증가함에 따라 학습 안정성(Training Stability)을 유지하는 데 도움을 줄 수 있다. 그러나 이러한 전략이 모든 상황에서 효과적인 것은 아니며, 지나치게 큰 배치는 수렴 속도(Convergence Speed)의 비례적인 향상 없이 에포크당 매개변수 갱신 횟수(Parameter Updates per Epoch)를 감소시킬 수 있다.

기울기 누적(Gradient Accumulation)은 가속기 메모리 소비량(Accelerator Memory Consumption)을 비례적으로 증가시키지 않으면서 유효 전역 배치 크기(Effective Global Batch Size)를 확대하기 위한 메커니즘(Mechanism)을 제공한다. 각 작업자는 여러 지역 마이크로배치(Local Microbatches)를 처리하고, 동기화와 매개변수 갱신을 수행하기 전에 해당 기울기를 누적한다. 기울기 정규화(Gradient Normalization)와 동기화가 올바르게 구현된다면, 기울기 누적은 집단 통신 빈도(Collective Communication Frequency)를 감소시켜 연산 효율성(Computational Efficiency)을 향상시킬 수 있다.

데이터 분배(Data Distribution)와 샘플링 전략(Sampling Strategy)은 데이터 병렬화의 효과에 상당한 영향을 미친다. 분산 샘플러(Distributed Sampler)는 불필요한 데이터 중복(Data Duplication)을 감소시키고 균형 잡힌 연산 작업 부하(Balanced Computational Workload)를 유지하기 위해 학습 데이터셋(Training Dataset)을 여러 작업자에게 분할한다. 적절한 데이터 셔플링(Data Shuffling), 재현 가능한 난수 시드(Reproducible Random Seed), 조정된 에포크 관리(Coordinated Epoch Management)는 학습 샘플이 참여 장치에 일관되게 분배되도록 하면서 통계적 다양성(Statistical Diversity)을 유지하는 데 도움을 준다.

가속기의 수가 증가함에 따라 통신 오버헤드(Communication Overhead)는 점차 중요한 요소가 된다. 기울기 동기화는 상당한 양의 정보를 전송해야 하며, 특히 수십억 개의 매개변수를 포함하는 모델에서 이러한 요구사항이 증가한다. 통신 및 연산 중첩(Communication and Computation Overlapping)은 역전파가 계속 진행되는 동안 기울기 교환(Gradient Exchange)을 시작할 수 있도록 한다. 기울기 버킷팅(Gradient Bucketing)은 여러 개의 작은 기울기 텐서(Gradient Tensors)를 더 큰 통신 연산으로 통합하여 통신 효율성을 추가적으로 향상시킨다.

전통적인 데이터 병렬화(Conventional Data Parallelism)는 모든 참여 가속기에 모델 매개변수(Model Parameters), 기울기(Gradients), 옵티마이저 상태(Optimizer States)를 복제하여 상당한 메모리 중복(Memory Redundancy)을 발생시킨다. 완전 샤딩 데이터 병렬화(Fully Sharded Data Parallelism, FSDP)와 제로 중복 옵티마이저(Zero Redundancy Optimizer, ZeRO)는 특정 학습 상태(Training States)를 여러 작업자에게 분산함으로써 이러한 한계를 해결한다. 이러한 접근 방식은 장치당 메모리 요구사항(Per-Device Memory Requirements)을 감소시키지만, 모델 실행(Model Execution) 과정에서 추가적인 통신 연산을 발생시킨다.

데이터 병렬 확장성(Data-Parallel Scalability)은 연산 작업 부하(Computational Workload)와 통신 비용(Communication Cost) 사이의 관계에 따라 결정된다. 스케일링 효율성(Scaling Efficiency)은 실제 성능 향상이 이상적인 선형 가속(Linear Acceleration)에 얼마나 근접하는지를 측정한다. 높은 연산 집약도(Computational Intensity), 충분한 지역 배치 크기, 효율적인 통신 라이브러리(Communication Library), 고대역폭 상호 연결망(High-Bandwidth Interconnect)은 일반적으로 확장성을 향상시킨다. 그러나 동기화 오버헤드(Synchronization Overhead)와 입력 파이프라인의 한계(Input Pipeline Limitations)는 달성 가능한 가속 성능을 상당히 감소시킬 수 있다.

현대적인 딥러닝 프레임워크(Deep Learning Framework)는 데이터 병렬 학습을 위한 표준화된 구현 방식(Standardized Implementation)을 제공한다. 파이토치 분산 데이터 병렬화(PyTorch DistributedDataParallel, DDP), 텐서플로 분산 전략(TensorFlow Distributed Strategies), JAX, 딥스피드(DeepSpeed)는 여러 가속기와 컴퓨팅 노드(Computing Nodes)에 걸친 조정된 실행(Coordinated Execution)을 지원한다. 이러한 프레임워크는 기울기 동기화, 분산 샘플링(Distributed Sampling), 혼합 정밀도 연산(Mixed-Precision Computation), 메모리 최적화(Memory Optimization)를 통합하여 확장 가능한 학습 파이프라인(Scalable Training Pipeline)의 개발 복잡성을 감소시킨다.

데이터 병렬화는 대규모 파운데이션 모델 학습(Large-Scale Foundation Model Training)에서 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism), 전문가 병렬화(Expert Parallelism)와 결합되는 경우가 많다. 데이터 병렬화가 학습 샘플을 분산하는 반면, 이러한 상호 보완적 전략(Complementary Strategies)은 모델 매개변수, 연산 작업(Computational Operations), 특수화된 신경망 구성요소(Specialized Network Components)를 분산한다. 이러한 하이브리드 접근 방식(Hybrid Approach)은 개별 모델 복제본의 메모리 요구량이 단일 가속기의 메모리 용량(Memory Capacity)을 초과하는 경우에도 효율적인 자원 활용(Resource Utilization)을 가능하게 한다.

궁극적으로 데이터 병렬화(Data Parallelism)는 현대적인 딥러닝 시스템(Deep Learning System)의 학습 능력(Training Capacity)을 확대하기 위한 기본적인 메커니즘(Fundamental Mechanism)을 제공한다. 데이터 병렬화의 효과는 배치 크기(Batch Size), 기울기 동기화(Gradient Synchronization), 통신 효율성(Communication Efficiency), 메모리 소비량(Memory Consumption), 최적화 안정성(Optimization Stability) 사이의 균형에 따라 결정된다. 성공적인 구현을 위해서는 모델 수렴(Model Convergence)과 일반화(Generalization) 성능을 유지하면서 실질적인 학습 시간(Training Time) 단축을 달성할 수 있도록 알고리즘 설계(Algorithmic Design)와 인프라 설계(Infrastructure Design)를 상호 조정해야 한다.

## 24.03 Model Parallelism

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

모델 병렬화(Model Parallelism)는 개별 가속기(Accelerator)의 연산 및 메모리 한계(Computational and Memory Limitations)를 극복하기 위해 신경망(Neural Network)을 여러 처리 장치(Processing Devices)에 분할하는 분산 학습 전략(Distributed Training Strategy)이다. 전체 모델을 여러 장치에 복제하는 데이터 병렬화(Data Parallelism)와 달리, 모델 병렬화는 매개변수(Parameters), 계층(Layers), 수학적 연산(Mathematical Operations)을 분산한다. 이러한 접근 방식은 단일 장치의 용량(Single-Device Capacity)을 초과하는 자원 요구사항(Resource Requirements)을 가진 신경망의 학습을 가능하게 한다.

모델 병렬화의 근본적인 도입 배경은 현대적인 신경망의 규모(Size)와 복잡성(Complexity)이 지속적으로 증가하는 데 있다. 대규모 트랜스포머(Large-Scale Transformer), 멀티모달 파운데이션 모델(Multimodal Foundation Model), 생성형 인공지능 시스템(Generative Artificial Intelligence System)은 수십억 개에서 수조 개에 이르는 매개변수를 포함할 수 있다. 이러한 모델의 매개변수, 기울기(Gradients), 옵티마이저 상태(Optimizer States), 중간 활성값(Intermediate Activations)은 상당한 메모리 자원(Memory Resources)을 요구하며, 이를 단일 가속기에서 항상 수용할 수 있는 것은 아니다.

모델 분할(Model Partitioning)은 모델 병렬화의 연산 기반(Computational Foundation)을 형성한다. 신경망 구성요소(Neural Network Components)는 연산 요구사항(Computational Requirements), 메모리 소비량(Memory Consumption), 구조적 의존성(Structural Dependencies)에 따라 서로 다른 장치에 할당된다. 효과적인 분할은 장치 간 통신(Inter-Device Communication)을 최소화하면서 작업 부하(Workload)를 균등하게 분산하는 것을 목표로 한다. 부적절한 분할은 연산 병목 현상(Computational Bottleneck), 과도한 데이터 전송(Data Transfer), 비효율적인 가속기 활용(Accelerator Utilization)을 초래할 수 있다.

텐서 병렬화(Tensor Parallelism)는 개별 수학적 연산(Mathematical Operations)을 여러 처리 장치에 분산한다. 대규모 가중치 행렬(Weight Matrix)과 활성값 텐서(Activation Tensor)는 동시에 처리할 수 있는 더 작은 구성요소로 분할된다. 이러한 전략은 트랜스포머 아키텍처(Transformer Architecture) 내부의 행렬 곱셈(Matrix Multiplication), 어텐션 메커니즘(Attention Mechanism), 순방향 신경망(Feedforward Network)에 특히 효과적이다. 집단 통신 연산(Collective Communication Operations)은 부분 연산 결과(Partial Computational Results)를 결합하여 수학적 일관성(Mathematical Consistency)을 유지한다.

파이프라인 병렬화(Pipeline Parallelism)는 신경망을 순차적인 연산 단계(Sequential Computational Stages)로 분할하고, 각 단계를 서로 다른 가속기 또는 가속기 그룹(Accelerator Group)에 할당한다. 학습 배치(Training Batch)는 순전파(Forward Propagation)와 역전파(Backward Propagation) 과정에서 각 단계를 통과하는 마이크로배치(Microbatch)로 분할된다. 여러 마이크로배치가 서로 다른 연산 단계에서 동시에 처리될 수 있도록 함으로써, 파이프라인 병렬화는 모델의 메모리 요구사항(Memory Requirements)을 분산하면서 연산 자원 활용률(Computational Utilization)을 향상시킨다.

파이프라인 스케줄링(Pipeline Scheduling)은 분산된 연산 단계에서 순전파 연산(Forward Computation)과 역전파 연산(Backward Computation)이 어떻게 조정되는지를 결정한다. GPipe와 1회 순전파-1회 역전파 스케줄링(One-Forward-One-Backward Scheduling, 1F1B)과 같은 스케줄링 전략(Scheduling Strategy)은 파이프라인 버블(Pipeline Bubble)이라고 불리는 유휴 시간(Idle Period)을 감소시키는 것을 목표로 한다. 이러한 접근 방식의 효율성은 파이프라인 단계 수(Number of Pipeline Stages), 마이크로배치 구성(Microbatch Configuration), 활성값 메모리 요구사항(Activation Memory Requirements), 인접 단계 사이의 연산 균형(Computational Balance)에 따라 결정된다.

시퀀스 병렬화(Sequence Parallelism)는 신경망 입력(Neural Network Input)의 시퀀스 차원(Sequence Dimension)을 따라 연산과 중간 활성값(Intermediate Activations)을 분산한다. 이러한 접근 방식은 활성값 메모리(Activation Memory)가 중요한 제약사항이 될 수 있는 긴 시퀀스(Long Sequence)를 처리하는 트랜스포머 모델에 특히 유용하다. 정규화(Normalization)와 드롭아웃(Dropout) 등의 연산을 분산함으로써, 시퀀스 병렬화는 텐서 병렬화를 보완하고 여러 가속기에 걸친 중복 활성값 저장(Redundant Activation Storage)을 감소시킨다.

문맥 병렬화(Context Parallelism)는 어텐션 메커니즘과 관련된 연산을 포함하여 긴 입력 문맥(Long Input Context)을 여러 처리 장치에 분할함으로써 시퀀스 중심의 분산 방식(Sequence-Oriented Distribution)을 확장한다. 참여 장치들은 분산된 시퀀스 구간(Distributed Sequence Segments) 사이의 상호작용(Interaction)을 유지하는 데 필요한 정보를 교환한다. 이러한 전략은 장문맥 언어 모델링(Long-Context Language Modeling)과 멀티모달 처리(Multimodal Processing)를 지원하지만, 추가적인 통신 및 조정 요구사항(Communication and Coordination Requirements)을 발생시킨다.

전문가 병렬화(Expert Parallelism)는 특수화된 신경망 구성요소(Specialized Neural Network Components)가 여러 가속기에 분산되는 전문가 혼합 아키텍처(Mixture of Experts Architecture, MoE)에서 일반적으로 활용된다. 라우팅 메커니즘(Routing Mechanism)은 모든 가용 매개변수를 활성화하는 대신 입력 토큰(Input Token)을 선택된 전문가(Selected Experts)에 할당한다. 이러한 접근 방식은 토큰당 연산량(Computational Expenditure per Token)을 제어하면서 전체 모델 용량(Total Model Capacity)을 증가시킨다. 그러나 전문가 부하 균형(Expert Load Balancing)과 토큰 통신(Token Communication)은 여전히 중요한 해결 과제로 남아 있다.

매개변수 샤딩(Parameter Sharding)은 대규모 신경망의 메모리 요구사항을 분산하기 위한 또 다른 메커니즘을 제공한다. 완전 샤딩 데이터 병렬화(Fully Sharded Data Parallelism, FSDP)와 제로 중복 옵티마이저(Zero Redundancy Optimizer, ZeRO)와 같은 기술은 모델 매개변수(Model Parameters), 기울기(Gradients), 옵티마이저 상태(Optimizer States)를 참여 작업자(Workers)에 분할한다. 이러한 기술은 데이터 병렬 학습 전략(Data-Parallel Training Strategy)에서 비롯되었지만, 중복 메모리 소비(Redundant Memory Consumption)를 감소시키고 더 큰 학습 구성(Larger Training Configuration)을 가능하게 함으로써 모델 병렬화를 보완한다.

통신 효율성(Communication Efficiency)은 모델 병렬 성능(Model-Parallel Performance)을 결정하는 핵심 요소이다. 전통적인 데이터 병렬화(Conventional Data Parallelism)와 달리, 모델 병렬화는 순전파와 역전파 과정 모두에서 빈번한 통신을 요구한다. 중간 활성값, 부분 연산 결과, 기울기는 참여 장치 사이에서 교환되어야 한다. 올리듀스(All-Reduce), 올개더(All-Gather), 리듀스 스캐터(Reduce-Scatter), 올투올(All-to-All)과 같은 집단 통신 연산(Collective Communication Operations)은 이러한 분산 연산(Distributed Computation)을 지원한다.

하드웨어 토폴로지(Hardware Topology)는 모델 병렬화 전략(Model-Parallel Strategy)의 선택에 상당한 영향을 미친다. NVLink, NVSwitch, 인피니밴드(InfiniBand)와 같은 고대역폭 상호 연결망(High-Bandwidth Interconnect)은 가속기와 컴퓨팅 노드(Computing Nodes) 사이의 효율적인 통신을 지원한다. 텐서 병렬화는 일반적으로 긴밀하게 상호 연결된 장치(Tightly Interconnected Devices)에 적합한 반면, 파이프라인 병렬화는 연산 단계의 경계(Stage Boundaries)와 활성값 전송(Activation Transfer)이 신중하게 관리되는 경우 서로 분리된 노드 사이의 통신을 수용할 수 있다.

메모리 최적화(Memory Optimization)는 모델 병렬 학습(Model-Parallel Training)의 확장성(Scalability)을 추가적으로 향상시킨다. 혼합 정밀도 연산(Mixed-Precision Computation)은 수치 텐서(Numerical Tensor)의 저장 요구사항(Storage Requirements)을 감소시키며, 활성값 체크포인팅(Activation Checkpointing)은 추가적인 연산을 수행하는 대신 활성값 메모리 소비량을 감소시킨다. 옵티마이저 상태 샤딩(Optimizer State Sharding)과 메모리 오프로딩(Memory Offloading)은 추가적인 유연성(Flexibility)을 제공한다. 이러한 기술은 과도한 재연산(Recomputation), 통신 오버헤드(Communication Overhead), 저장장치 병목 현상(Storage Bottleneck)을 방지할 수 있도록 상호 조정되어야 한다.

하이브리드 병렬화(Hybrid Parallelism)는 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism), 문맥 병렬화(Context Parallelism), 전문가 병렬화(Expert Parallelism)를 통합 분산 학습 환경(Unified Distributed Training Environment) 내에서 결합한다. 이러한 다차원적 접근 방식(Multidimensional Approach)은 모델 특성(Model Characteristics)과 인프라 역량(Infrastructure Capabilities)에 따라 연산 작업 부하와 메모리 요구사항을 분산할 수 있도록 한다. 적절한 병렬화 차원(Parallelism Dimensions)을 선택하기 위해서는 하드웨어 토폴로지와 통신 비용(Communication Cost)을 신중하게 고려해야 한다.

메가트론-LM(Megatron-LM), 딥스피드(DeepSpeed), 파이토치 분산 학습(PyTorch Distributed), JAX와 같은 현대적인 딥러닝 프레임워크(Deep Learning Framework)는 정교한 모델 병렬 학습 전략(Model-Parallel Training Strategy)을 구현하기 위한 메커니즘을 제공한다. 이러한 프레임워크는 분산 텐서 연산(Distributed Tensor Operations), 파이프라인 스케줄링(Pipeline Scheduling), 매개변수 샤딩(Parameter Sharding), 집단 통신(Collective Communication)을 지원한다. 자동화된 분할(Automated Partitioning)과 컴파일러 기반 최적화(Compiler-Based Optimization)는 연산 효율성을 향상시키면서 구현 복잡성(Implementation Complexity)을 추가적으로 감소시킬 수 있다.

궁극적으로 모델 병렬화(Model Parallelism)는 개별 가속기의 용량을 초과하는 신경망을 학습하기 위한 필수적인 연산 기반(Computational Foundation)을 제공한다. 모델 병렬화의 효과는 모델 분할(Model Partitioning), 메모리 분산(Memory Distribution), 통신 효율성(Communication Efficiency), 작업 부하 스케줄링(Workload Scheduling), 최적화 안정성(Optimization Stability) 사이의 균형에 따라 결정된다. 데이터 병렬화(Data Parallelism) 및 대규모 컴퓨팅 인프라(Large-Scale Computing Infrastructure)와 결합된 모델 병렬화는 더욱 높은 능력을 갖춘 파운데이션 모델(Foundation Model)의 개발을 가능하게 한다.

## 24.04 Large Scale Infrastructure

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 인프라(Large-Scale Infrastructure)는 현대적인 딥러닝 모델(Deep Learning Model)을 학습하는 데 필요한 연산(Computation), 네트워킹(Networking), 저장장치(Storage), 운영 기반(Operational Foundation)을 제공한다. 신경망(Neural Network)이 수십억 개에서 수조 개의 매개변수(Parameters)로 확장됨에 따라 개별 컴퓨팅 장치(Computing Device)만으로는 자원 요구사항(Resource Requirements)을 충족하기 어려워진다. 대규모 인프라는 다수의 컴퓨팅 노드(Computing Nodes)와 특수 가속기(Specialized Accelerators)를 분산 학습 작업 부하(Distributed Training Workload)를 지원할 수 있는 조정된 환경(Coordinated Environment)으로 통합한다.

가속기 클러스터(Accelerator Cluster)는 대규모 인공지능 인프라(Large-Scale Artificial Intelligence Infrastructure)의 핵심 연산 구성요소(Computational Component)를 구성한다. 그래픽 처리 장치(Graphics Processing Unit, GPU), 텐서 처리 장치(Tensor Processing Unit, TPU), 특수 인공지능 가속기(Specialized Artificial Intelligence Accelerator)는 고도의 병렬 연산 능력(Parallel Computational Capability)을 제공한다. 이러한 장치는 현대적인 신경망 학습의 연산 요구사항에서 대부분을 차지하는 행렬 곱셈(Matrix Multiplication), 텐서 연산(Tensor Operations), 기울기 계산(Gradient Computation)을 가속한다.

컴퓨팅 노드(Computing Node)는 일반적으로 여러 가속기(Accelerators), 중앙 처리 장치(Central Processing Unit, CPU), 대용량 시스템 메모리(High-Capacity System Memory), 로컬 저장장치(Local Storage), 네트워크 인터페이스(Network Interface)를 통합한다. 중앙 처리 장치는 데이터 전처리(Data Preprocessing), 작업 부하 스케줄링(Workload Scheduling), 가속기 동작(Accelerator Operations)을 조정하며, 가속기는 연산 집약적인 신경망 연산(Computationally Intensive Neural Network Operations)을 수행한다. 효과적인 노드 아키텍처(Node Architecture)는 연산 성능(Computational Performance), 메모리 대역폭(Memory Bandwidth), 통신 능력(Communication Capability) 사이의 균형을 확보한다.

고대역폭 메모리(High-Bandwidth Memory, HBM)는 모델 매개변수(Model Parameters), 기울기(Gradients), 옵티마이저 상태(Optimizer States), 중간 활성값(Intermediate Activations)에 대한 신속한 접근을 제공함으로써 대규모 학습 인프라(Large-Scale Training Infrastructure)에서 핵심적인 역할을 수행한다. 현대적인 가속기는 연산 과정에서 데이터 이동 병목 현상(Data Movement Bottleneck)을 감소시키기 위해 고대역폭 메모리를 통합한다. 그러나 점차 대규모화되는 신경망을 학습하고 확장된 입력 시퀀스(Extended Input Sequence)를 처리할 때 메모리 용량(Memory Capacity)과 대역폭(Bandwidth)은 여전히 중요한 제약사항으로 작용한다.

고속 상호 연결망(High-Speed Interconnect)은 개별 컴퓨팅 노드 내부의 가속기 사이에서 효율적인 통신(Communication)을 가능하게 한다. NVLink와 NVSwitch 등의 기술은 집약적인 분산 텐서 연산(Distributed Tensor Operations)을 지원하는 고대역폭(High Bandwidth), 저지연(Low Latency) 통신 채널(Communication Channel)을 제공한다. 이러한 상호 연결망은 중간 연산 결과(Intermediate Computational Results)의 빈번한 교환이 요구되는 텐서 병렬화(Tensor Parallelism)와 매개변수 샤딩(Parameter Sharding)에서 특히 중요하다.

노드 간 네트워킹(Inter-Node Networking)은 여러 컴퓨팅 서버(Computing Servers)를 대규모 분산 학습 클러스터(Large-Scale Distributed Training Cluster)로 연결한다. 인피니밴드(InfiniBand)와 원격 직접 메모리 접근(Remote Direct Memory Access, RDMA)을 지원하는 고속 이더넷(High-Speed Ethernet) 등의 기술은 컴퓨팅 노드 사이의 효율적인 통신을 지원한다. 네트워크 토폴로지(Network Topology), 대역폭(Bandwidth), 지연 시간(Latency), 혼잡 관리(Congestion Management), 집단 통신 성능(Collective Communication Performance)은 분산 딥러닝 작업 부하(Distributed Deep Learning Workload)의 확장성(Scalability)에 직접적인 영향을 미친다.

저장장치 인프라(Storage Infrastructure)는 방대한 학습 데이터셋(Training Dataset)을 분산 연산 자원(Distributed Computational Resources)에 지속적으로 공급할 수 있어야 한다. 병렬 파일 시스템(Parallel File System), 분산 객체 저장소(Distributed Object Storage), 고성능 솔리드 스테이트 드라이브(High-Performance Solid-State Drive, SSD)는 확장 가능한 저장 용량(Scalable Storage Capacity)과 데이터 접근 능력(Data Access Capability)을 제공한다. 효율적인 데이터 캐싱(Data Caching), 사전 인출(Prefetching), 데이터셋 분할(Dataset Partitioning)은 입력 파이프라인 병목 현상(Input Pipeline Bottleneck)을 감소시키고 고가의 가속기가 학습 데이터를 기다리는 동안 유휴 상태(Idle State)에 머무르는 것을 방지한다.

자원 오케스트레이션(Resource Orchestration)은 여러 학습 작업 부하(Training Workloads)에 걸쳐 연산 인프라(Computational Infrastructure)의 할당과 활용을 조정한다. 쿠버네티스(Kubernetes)와 슬럼(Slurm) 등의 클러스터 관리 플랫폼(Cluster Management Platform)은 작업 스케줄링(Job Scheduling), 자원 할당(Resource Allocation), 작업 부하 우선순위 지정(Workload Prioritization), 실행 모니터링(Execution Monitoring)을 위한 메커니즘을 제공한다. 효과적인 오케스트레이션은 전체 인프라 활용률(Infrastructure Utilization)을 극대화하기 위해 가속기 가용성(Accelerator Availability), 메모리 요구사항(Memory Requirements), 네트워크 토폴로지, 작업 부하 의존성(Workload Dependencies)을 고려한다.

분산 학습 소프트웨어(Distributed Training Software)는 신경망 알고리즘(Neural Network Algorithm)과 기반 연산 인프라(Underlying Computational Infrastructure)를 연결한다. 파이토치 분산 학습(PyTorch Distributed), 딥스피드(DeepSpeed), 메가트론-LM(Megatron-LM), JAX와 같은 프레임워크는 여러 가속기와 컴퓨팅 노드에 걸친 조정된 실행(Coordinated Execution)을 지원한다. NCCL(NVIDIA Collective Communications Library)과 같은 통신 라이브러리(Communication Library)는 최적화된 집단 통신 연산(Optimized Collective Operations)을 제공하여 데이터 병렬화(Data Parallelism), 모델 병렬화(Model Parallelism), 하이브리드 병렬화(Hybrid Parallelism)의 효율적인 구현을 가능하게 한다.

연산 장치(Computational Device)의 수와 학습 기간(Training Duration)이 증가함에 따라 장애 허용성(Fault Tolerance)은 점차 중요한 요소가 된다. 하드웨어 장애(Hardware Failure), 네트워크 중단(Network Interruption), 소프트웨어 오류(Software Error), 저장장치 장애(Storage Failure)는 대규모 학습 프로세스(Large-Scale Training Process)를 방해할 수 있다. 분산 체크포인팅(Distributed Checkpointing), 자동 재시작 메커니즘(Automated Restart Mechanism), 중복 인프라(Redundant Infrastructure), 탄력적 자원 관리(Elastic Resource Management)는 학습 진행 상태(Training Progress)를 보존하고 예기치 않은 장애로 인해 발생하는 연산 비용(Computational Cost)을 감소시키는 데 도움을 준다.

인프라 모니터링(Infrastructure Monitoring)은 분산 학습 환경(Distributed Training Environment)의 운영 상태(Operational Condition)와 성능(Performance)에 대한 지속적인 가시성(Visibility)을 제공한다. 주요 지표(Metrics)에는 가속기 활용률(Accelerator Utilization), 메모리 소비량(Memory Consumption), 네트워크 처리량(Network Throughput), 통신 지연 시간(Communication Latency), 저장장치 성능(Storage Performance), 온도(Temperature), 전력 소비량(Power Consumption)이 포함된다. 관측 가능성 플랫폼(Observability Platform)은 엔지니어가 연산 병목 현상(Computational Bottleneck)을 식별하고, 하드웨어 장애를 진단하며, 자원 할당을 최적화할 수 있도록 한다.

에너지 관리(Energy Management)는 대규모 인공지능 인프라에서 근본적인 엔지니어링 과제(Engineering Challenge)를 구성한다. 가속기 클러스터는 장기간의 학습 작업(Training Operations)에서 상당한 전력(Electrical Power)을 소비하며, 이로 인해 높은 열부하(Thermal Load)가 발생한다. 효율적인 전력 분배(Power Distribution), 액체 냉각(Liquid Cooling), 열 모니터링(Thermal Monitoring), 에너지 인식 작업 부하 스케줄링(Energy-Aware Workload Scheduling)은 에너지 소비량(Energy Consumption)과 인프라 비용(Infrastructure Cost)을 감소시키면서 운영 안정성(Operational Stability)을 유지하는 데 기여한다.

클라우드 기반 인프라(Cloud-Based Infrastructure)와 온프레미스 인프라(On-Premises Infrastructure)는 대규모 딥러닝 개발(Large-Scale Deep Learning Development)을 위한 서로 다른 접근 방식을 제공한다. 클라우드 플랫폼(Cloud Platform)은 유연한 자원 프로비저닝(Resource Provisioning)과 광범위한 가속기 클러스터에 대한 접근성을 제공하는 반면, 온프레미스 환경은 하드웨어 구성(Hardware Configuration), 데이터 거버넌스(Data Governance), 장기적인 자원 할당(Long-Term Resource Allocation)에 대한 높은 제어 능력을 제공한다. 인프라 선택(Infrastructure Selection)은 작업 부하 특성(Workload Characteristics), 재정적 제약(Financial Constraints), 보안 요구사항(Security Requirements), 운영 역량(Operational Capabilities)에 따라 결정된다.

경제적 효율성(Economic Efficiency)은 대규모 학습 인프라를 설계하고 운영할 때 필수적인 고려사항이다. 총소유비용(Total Cost of Ownership, TCO)에는 가속기 구매(Accelerator Acquisition), 네트워킹 장비(Networking Equipment), 저장장치 시스템(Storage System), 전력(Electrical Power), 냉각 인프라(Cooling Infrastructure), 유지보수(Maintenance), 엔지니어링 인력(Engineering Personnel)이 포함된다. 학습 처리량(Training Throughput), 가속기 활용률(Accelerator Utilization), 스케일링 효율성(Scaling Efficiency), 처리된 토큰당 비용(Cost per Processed Token)을 평가하면 추가적인 인프라 투자(Infrastructure Investment)가 실질적인 편익을 창출하는지 판단할 수 있다.

보안(Security)과 재현성(Reproducibility)은 인프라 아키텍처(Infrastructure Architecture)에 통합되어야 한다. 접근 제어(Access Control), 네트워크 격리(Network Isolation), 암호화된 저장장치(Encrypted Storage), 소프트웨어 버전 관리(Software Version Management), 데이터셋 출처 관리(Dataset Provenance)는 연산 자원과 민감한 학습 정보(Sensitive Training Information)를 보호한다. 재현 가능한 실행 환경(Reproducible Execution Environment), 컨테이너화(Containerization), 체계적인 실험 추적(Systematic Experiment Tracking)은 연구자들이 분산 컴퓨팅 환경(Distributed Computing Environment) 전반에서 일관된 학습 조건(Consistent Training Conditions)을 유지할 수 있도록 한다.

궁극적으로 대규모 인프라(Large-Scale Infrastructure)는 더욱 높은 능력을 갖춘 인공지능 시스템(Artificial Intelligence System)을 학습하기 위한 물리적 및 운영적 기반(Physical and Operational Foundation)을 확립한다. 성공적인 인프라 설계(Infrastructure Design)를 위해서는 가속기 아키텍처(Accelerator Architecture), 메모리 시스템(Memory System), 통신 네트워크(Communication Network), 저장장치 성능(Storage Performance), 자원 오케스트레이션(Resource Orchestration), 신뢰성(Reliability), 에너지 효율성(Energy Efficiency)에 대한 통합적 최적화(Coordinated Optimization)가 필요하다. 이러한 역량은 파운데이션 모델 개발(Foundation Model Development)을 수조 매개변수 규모의 학습(Trillion-Parameter Training)으로 발전시키는 데 필수적이다.

## 24.05 Trillion Parameter Training

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

수조 매개변수 학습(Trillion-Parameter Training)은 신경망(Neural Network)이 약 1조 개 이상의 학습 가능한 매개변수(Trainable Parameters)를 포함하는 대규모 딥러닝(Large-Scale Deep Learning)의 발전된 단계를 의미한다. 이러한 규모의 모델은 광범위한 연산 자원(Computational Resources), 분산 메모리 시스템(Distributed Memory System), 고성능 통신 네트워크(High-Performance Communication Network), 정교한 최적화 전략(Optimization Strategy)을 요구한다. 이러한 모델의 개발에는 기계학습 알고리즘(Machine Learning Algorithm), 하드웨어 아키텍처(Hardware Architecture), 인프라 엔지니어링(Infrastructure Engineering)의 통합적인 발전이 필요하다.

수조 매개변수 학습의 근본적인 동기는 적절한 조건에서 모델 용량(Model Capacity), 학습 데이터(Training Data), 연산량(Computational Expenditure)의 증가가 예측 성능(Predictive Performance)을 향상시킬 수 있음을 제시하는 스케일링 법칙(Scaling Laws)에서 비롯된다. 초대규모 신경망(Extremely Large Neural Network)은 더욱 포괄적인 표현(Comprehensive Representation)을 학습하고 다양한 다운스트림 작업(Downstream Tasks)을 지원할 잠재력을 가진다. 그러나 매개변수 수(Parameter Count)만으로 우수한 추론(Reasoning), 일반화(Generalization), 운영 신뢰성(Operational Reliability)이 보장되는 것은 아니다.

밀집 아키텍처(Dense Architecture)와 희소 아키텍처(Sparse Architecture)는 수조 매개변수 모델 개발(Trillion-Parameter Model Development)을 위한 근본적으로 서로 다른 접근 방식을 나타낸다. 밀집 신경망(Dense Neural Network)은 각 순전파(Forward Pass) 과정에서 거의 모든 모델 매개변수를 활성화하므로 막대한 연산 요구사항(Computational Requirements)이 발생한다. 전문가 혼합 모델(Mixture of Experts, MoE)과 같은 희소 아키텍처는 개별 입력(Input)에 대해 일부 매개변수만 선택적으로 활성화함으로써 토큰당 연산량(Computation per Token)을 비례적으로 증가시키지 않으면서 전체 모델 용량을 확대할 수 있도록 한다.

메모리 관리(Memory Management)는 수조 매개변수 학습에서 가장 중요한 해결 과제(Challenges) 중 하나이다. 1조 개의 매개변수를 16비트 정밀도(16-Bit Precision)로 저장하는 데에만 약 2테라바이트(Terabytes)의 메모리가 필요하다. 기울기(Gradients), 옵티마이저 상태(Optimizer States), 마스터 가중치(Master Weights), 중간 활성값(Intermediate Activations)은 전체 메모리 요구사항(Total Memory Requirements)을 상당히 증가시킨다. 따라서 분산 메모리 할당(Distributed Memory Allocation)과 고급 메모리 최적화 기술(Advanced Memory Optimization Techniques)은 학습 아키텍처(Training Architecture)의 필수적인 구성요소가 된다.

하이브리드 병렬화(Hybrid Parallelism)는 수조 매개변수 규모의 신경망을 학습하기 위한 연산 기반(Computational Foundation)을 제공한다. 데이터 병렬화(Data Parallelism)는 학습 샘플(Training Samples)을 분산하고, 텐서 병렬화(Tensor Parallelism)는 수학적 연산(Mathematical Operations)을 분할하며, 파이프라인 병렬화(Pipeline Parallelism)는 순차적인 신경망 단계(Sequential Network Stages)를 분산한다. 전문가 병렬화(Expert Parallelism)와 문맥 병렬화(Context Parallelism)는 특수화된 구성요소(Specialized Components)와 긴 입력 시퀀스(Long Input Sequences)를 추가적으로 분산하여 수천 개의 가속기(Accelerators)에 걸친 조정된 실행(Coordinated Execution)을 가능하게 한다.

완전 샤딩 데이터 병렬화(Fully Sharded Data Parallelism, FSDP)와 제로 중복 옵티마이저(Zero Redundancy Optimizer, ZeRO)와 같은 매개변수 샤딩 기술(Parameter Sharding Techniques)은 분산 장치(Distributed Devices) 전반에서 중복 메모리 소비(Redundant Memory Consumption)를 감소시킨다. 이러한 접근 방식은 구성(Configuration)에 따라 매개변수, 기울기, 옵티마이저 상태를 참여 작업자(Workers) 사이에 분할한다. 동적 매개변수 수집(Dynamic Parameter Gathering)과 분산 기울기 리덕션(Distributed Gradient Reduction)은 개별 컴퓨팅 노드(Computing Node)의 메모리 용량(Memory Capacity)을 초과하는 모델의 실행을 가능하게 한다.

수조 매개변수 학습은 막대한 수의 부동소수점 연산(Floating-Point Operations, FLOPs)을 요구할 수 있으므로 연산 효율성(Computational Efficiency)이 특히 중요하다. BF16, FP16 또는 적절하게 지원되는 FP8 형식(Format)을 사용하는 혼합 정밀도 학습(Mixed-Precision Training)은 메모리 소비량(Memory Consumption)을 감소시키고 수학적 연산을 가속한다. 그러나 적절한 누적 연산 정밀도(Accumulation Precision), 정규화(Normalization), 기울기 관리(Gradient Management), 신중하게 설계된 최적화 절차(Optimization Procedures)를 통해 수치적 안정성(Numerical Stability)을 유지해야 한다.

분산 학습(Distributed Training)이 수천 개의 가속기로 확장됨에 따라 통신 효율성(Communication Efficiency)은 점차 핵심적인 요소가 된다. 매개변수, 기울기, 활성값(Activations), 전문가 라우팅 정보(Expert-Routing Information)의 빈번한 교환은 상당한 통신 오버헤드(Communication Overhead)를 발생시킬 수 있다. 고대역폭 상호 연결망(High-Bandwidth Interconnect), 토폴로지 인식 통신(Topology-Aware Communication), 최적화된 집단 통신 연산(Optimized Collective Operations), 연산과 통신의 중첩(Computation and Communication Overlapping)은 대규모 컴퓨팅 클러스터(Large-Scale Computing Cluster) 전반에서 적절한 스케일링 효율성(Scaling Efficiency)을 유지하는 데 도움을 준다.

학습 데이터 요구사항(Training Data Requirements)은 모델 용량(Model Capacity) 및 연산 예산(Computational Budget)과 신중하게 조정되어야 한다. 연산 최적 스케일링 원리(Compute-Optimal Scaling Principles)는 불충분한 데이터로 학습된 지나치게 큰 모델이 잠재적인 성능 수준에 도달하지 못할 수 있음을 나타낸다. 아키텍처와 학습 목적(Training Objectives)에 따라 수조 개의 토큰(Trillions of Tokens)을 포함하는 고품질 데이터셋(High-Quality Dataset)이 필요할 수 있다. 데이터 필터링(Data Filtering), 중복 제거(Deduplication), 데이터 오염 탐지(Contamination Detection), 도메인 균형 조정(Domain Balancing)은 학습 효과(Learning Effectiveness)에 직접적인 영향을 미친다.

최적화 안정성(Optimization Stability)은 극단적인 모델 규모(Extreme Model Scale)에서 추가적인 해결 과제를 발생시킨다. 대규모 전역 배치 크기(Large Global Batch Size), 기울기 변동(Gradient Fluctuation), 수치적 오버플로(Numerical Overflow), 불균형한 전문가 활용(Imbalanced Expert Utilization)은 수렴(Convergence)을 방해할 수 있다. 학습률 웜업(Learning Rate Warmup), 적응형 옵티마이저(Adaptive Optimizer), 기울기 클리핑(Gradient Clipping), 적절한 초기화(Initialization), 전문가 부하 균형 목적 함수(Expert Load-Balancing Objective)는 안정적인 학습 동역학(Training Dynamics)을 유지하는 데 도움을 준다. 발생하기 시작하는 수치적 및 통계적 이상 현상(Numerical and Statistical Abnormalities)을 탐지하기 위해서는 지속적인 모니터링(Continuous Monitoring)이 필요하다.

수천 개의 컴퓨팅 장치(Computing Devices)에 걸친 장기간의 학습은 하드웨어 및 소프트웨어 장애(Hardware and Software Failures)에 노출될 가능성을 증가시키므로 장애 허용성(Fault Tolerance)이 필수적이다. 분산 체크포인팅(Distributed Checkpointing)은 모델 매개변수, 옵티마이저 상태, 난수 생성기 상태(Random Number Generator States), 학습 진행 상태(Training Progress)를 보존한다. 자동 복구(Automated Recovery), 중복 저장장치(Redundant Storage), 비동기식 체크포인트 기록(Asynchronous Checkpoint Writing), 탄력적 실행 메커니즘(Elastic Execution Mechanism)은 시스템 중단 시간(Downtime)을 감소시키고 연산 비용이 높은 학습 작업의 불필요한 반복을 방지한다.

대규모 인프라(Large-Scale Infrastructure)는 가속기 클러스터(Accelerator Cluster), 고대역폭 메모리(High-Bandwidth Memory, HBM), 고속 네트워킹(High-Speed Networking), 분산 저장장치(Distributed Storage), 자원 오케스트레이션(Resource Orchestration)을 통합해야 한다. 전력 분배(Power Distribution), 냉각 시스템(Cooling System), 환경 모니터링(Environmental Monitoring)은 지속적인 연산 작업 부하(Sustained Computational Workload)를 지원해야 한다. 인프라 성능(Infrastructure Performance)은 가속기 활용률(Accelerator Utilization), 모델 부동소수점 연산 활용률(Model FLOP Utilization, MFU), 토큰 처리량(Token Throughput), 통신 효율성(Communication Efficiency), 목표 성능(Target Performance)에 도달하는 데 필요한 전체 시간을 통해 평가된다.

수조 매개변수 규모에서는 경제적 및 환경적 고려사항(Economic and Environmental Considerations)이 점차 중요해진다. 학습 비용(Training Expenditure)에는 가속기 구매 또는 임대(Accelerator Acquisition or Rental), 전력(Electrical Power), 냉각(Cooling), 네트워킹(Networking), 저장장치(Storage), 유지보수(Maintenance), 엔지니어링 자원(Engineering Resources)이 포함된다. 추가적인 매개변수로 얻을 수 있는 한계 성능 편익(Marginal Performance Benefit)은 이러한 비용과 비교하여 평가되어야 한다. 희소 아키텍처(Sparse Architecture), 효율적인 학습 알고리즘(Efficient Training Algorithm), 연산 최적 자원 할당(Compute-Optimal Resource Allocation)은 전체적인 지속 가능성(Sustainability)을 향상시킬 수 있다.

극단적인 모델 스케일링(Extreme Model Scaling)이 실질적인 능력(Meaningful Capabilities)을 창출하는지 판단하기 위해서는 학습 손실(Training Loss)과 전통적인 벤치마크 정확도(Benchmark Accuracy)를 넘어서는 평가(Evaluation)가 필요하다. 추론 성능(Reasoning Performance), 전이학습(Transfer Learning), 다국어 처리 능력(Multilingual Competence), 멀티모달 이해(Multimodal Understanding), 강건성(Robustness), 보정(Calibration), 안전성(Safety)은 체계적으로 평가되어야 한다. 실제 일반화(Genuine Generalization)를 암기(Memorization) 또는 벤치마크 특화 최적화(Benchmark-Specific Optimization)와 구별하기 위해서는 독립적인 평가 데이터셋(Independent Evaluation Dataset)과 데이터 오염 제어(Contamination Control)가 필요하다.

수조 매개변수 모델(Trillion-Parameter Model)은 학습 실현 가능성(Training Feasibility)이 실용적인 추론 효율성(Practical Inference Efficiency)을 자동으로 보장하지 않기 때문에 상당한 배포 과제(Deployment Challenges)도 발생시킨다. 모델 압축(Model Compression), 양자화(Quantization), 지식 증류(Knowledge Distillation), 희소 활성화(Sparse Activation), 분산 추론(Distributed Inference)은 운영 자원 요구사항(Operational Requirements)을 감소시킬 수 있다. 전체 매개변수(Total Parameters)와 활성 매개변수(Active Parameters) 사이의 구분은 메모리 소비량(Memory Consumption), 추론 지연 시간(Inference Latency), 처리량(Throughput), 배포 비용(Deployment Cost)을 평가할 때 특히 중요하다.

궁극적으로 수조 매개변수 학습(Trillion-Parameter Training)은 스케일링 법칙(Scaling Laws), 분산 학습(Distributed Learning), 고급 병렬화(Advanced Parallelism), 대규모 연산 인프라(Large-Scale Computational Infrastructure)의 융합(Convergence)을 나타낸다. 이러한 학습의 효과는 모델 용량(Model Capacity), 데이터 품질(Data Quality), 연산 효율성(Computational Efficiency), 통신 성능(Communication Performance), 최적화 안정성(Optimization Stability), 운영 신뢰성(Operational Reliability) 사이의 균형에 따라 결정된다. 지속 가능한 발전(Sustainable Progress)을 위해서는 단위 연산 자원 및 경제적 투자(Computational and Economic Investment)당 달성할 수 있는 지능(Intelligence)과 실용적 유용성(Practical Utility)을 지속적으로 향상시켜야 한다.
