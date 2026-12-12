**Volume 00.02. Modern Deep Learning**

# 05. Self Supervised Learning

## 05.00 Pretext Tasks

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

사전 과제(Pretext Task)는 수동으로 주석이 지정된 레이블(Manually Annotated Label) 없이 신경망(Neural Network)이 데이터로부터 의미 있는 표현(Representation)을 획득할 수 있도록 하는 자기지도학습(Self-Supervised Learning)의 핵심 구성 요소이다. 외부 지도 신호(External Supervision)에 의존하는 대신, 이러한 과제는 사용 가능한 데이터의 내재적 구조(Intrinsic Structure)로부터 직접 학습 목표(Learning Objective)를 생성한다. 모델은 자동으로 구성된 문제를 해결하면서 데이터에 내재된 패턴(Pattern), 관계(Relationship), 의미 정보(Semantic Information)를 발견하도록 학습한다.

사전 과제의 핵심 원리는 원시 데이터(Raw Data)가 유용한 지도 신호(Supervisory Signal)로 변환될 수 있는 상당한 양의 정보를 포함한다는 것이다. 이미지(Image)는 공간적 관계(Spatial Relationship)를 포함하고, 텍스트(Text)는 언어적 의존성(Linguistic Dependency)을 포함하며, 오디오(Audio)는 시간적 패턴(Temporal Pattern)을 포함하고, 비디오(Video)는 움직임 정보(Motion Information)를 포함한다. 자기지도학습은 이러한 내재적 특성을 활용하여 대규모 비레이블 데이터(Unlabeled Data)를 광범위한 인간의 개입 없이 구조화된 학습 기회로 변환한다.

일반적인 사전 과제 학습 파이프라인(Pretext Learning Pipeline)은 데이터 변환(Data Transformation), 자동 목표 생성(Automatic Target Generation), 특징 추출(Feature Extraction), 예측(Prediction), 손실 최적화(Loss Optimization)로 구성된다. 입력 샘플(Input Sample)은 사전에 정의된 변환에 따라 수정되며, 신경망은 원본 샘플 또는 변환 자체와 관련된 정보를 예측한다. 이 과정에서 발생하는 예측 오차(Prediction Error)는 학습 신호(Training Signal)를 제공하여 신경망이 학습하는 내부 표현(Internal Representation)을 점진적으로 개선한다.

컴퓨터 비전(Computer Vision)에서 대표적인 고전적 사전 과제 중 하나는 이미지 회전 예측(Image Rotation Prediction)이다. 원본 이미지를 특정 각도로 회전시키고, 신경망이 적용된 회전 각도를 식별하도록 학습한다. 이러한 과제를 성공적으로 수행하기 위해 모델은 객체 방향(Object Orientation), 공간적 구성(Spatial Organization), 구조적 특성(Structural Characteristic)을 인식해야 한다. 회전 예측 자체가 일반적으로 최종 응용 목적은 아니지만, 이를 통해 획득한 시각적 특징(Visual Feature)은 후속 인식 과제(Recognition Task)를 지원할 수 있다.

또 다른 대표적인 접근법은 공간적 문맥 예측(Spatial Context Prediction)으로, 이미지를 여러 영역으로 분할하고 모델이 선택된 패치(Patch)의 상대적 위치(Relative Position)를 예측하도록 한다. 관련 방법에는 무작위로 섞인 이미지 영역을 올바르게 재배치하는 이미지 직소 퍼즐(Image Jigsaw Puzzle) 해결 방식이 포함된다. 이러한 학습 목표는 신경망이 공간적 의존성(Spatial Dependency), 객체 경계(Object Boundary), 기하학적 구조(Geometric Structure), 시각적 장면(Visual Scene)을 구성하는 다양한 요소 간의 관계를 학습하도록 유도한다.

이미지 색상화(Image Colorization)는 사전 과제 학습의 또 다른 중요한 사례이다. 회색조 이미지(Grayscale Image)가 신경망에 입력되면, 신경망은 타당한 색상 정보(Color Information)를 복원하려고 시도한다. 성공적인 색상화를 위해서는 모델이 객체(Object), 재질(Material), 질감(Texture), 환경적 문맥(Environmental Context)을 인식해야 한다. 동일한 회색조 영역에 여러 색상이 유효할 수 있으므로, 학습 목표는 모든 예측에 유일한 정답이 존재한다고 가정하기보다는 불확실성(Uncertainty)을 고려해야 한다.

마스킹 예측(Masked Prediction)은 현대 자기지도학습의 주요 접근법으로 발전하였다. 입력 데이터의 일부를 의도적으로 숨기고, 모델이 나머지 관측 가능한 문맥(Visible Context)을 활용하여 누락된 정보(Missing Information)를 예측하도록 한다. 자연어 처리(Natural Language Processing)에서는 문장 내부의 마스킹된 토큰(Masked Token)을 예측하는 방식이 사용될 수 있다. 컴퓨터 비전에서는 마스킹된 이미지 패치(Masked Image Patch)를 복원하거나 예측함으로써 문맥적 표현(Contextual Representation)과 구조적 표현(Structural Representation)의 획득을 유도한다.

자기회귀 예측(Autoregressive Prediction)은 널리 채택되는 또 다른 자기지도학습 목표이다. 모델은 이전에 관측된 시퀀스(Sequence)의 요소들을 입력받아 다음 요소를 예측한다. 대규모 언어 모델(Large Language Model, LLM)은 이러한 원리를 활용하여 방대한 텍스트 데이터로부터 언어적 구조(Linguistic Structure), 문맥적 의존성(Contextual Dependency), 통계적 관계(Statistical Relationship)를 학습한다. 유사한 학습 목표는 오디오 신호(Audio Signal), 센서 측정값(Sensor Measurement), 비디오 시퀀스(Video Sequence), 기타 다양한 순차 데이터(Sequential Data)에도 적용될 수 있다.

사전 과제는 동일한 원본 샘플에 대한 서로 다른 관측값(Observation) 사이의 관계를 활용하여 구성할 수도 있다. 예를 들어, 하나의 이미지에 다양한 데이터 증강(Data Augmentation)을 적용한 여러 버전은 외형 변화에도 불구하고 일관된 표현(Consistent Representation)을 학습하도록 유도하는 지도 신호를 제공할 수 있다. 이러한 원리는 대조학습(Contrastive Learning)과 관련 비대조학습(Non-Contrastive Learning) 방법의 개념적 기반을 형성하며, 표현의 품질은 적절한 유사성(Similarity)과 차이점(Distinction)을 학습하는 능력에 따라 결정된다.

시간적 예측(Temporal Prediction)은 순차적 관측(Sequential Observation)과 물리적 시스템(Physical System)에서 특히 중요한 가치를 가진다. 신경망은 미래의 센서 측정값을 예측하거나, 비디오 프레임(Video Frame)의 시간적 순서(Chronological Order)를 식별하거나, 시퀀스 내부에서 누락된 관측값을 추정할 수 있다. 이러한 학습 목표는 시간적 의존성(Temporal Dependency), 움직임 특성(Motion Characteristic), 환경 동역학(Environmental Dynamics)의 학습을 유도한다. 그러나 예측 정확도(Prediction Accuracy)만으로 모델이 인과적 이해(Causal Understanding)를 획득했다고 보장할 수는 없다.

적절한 사전 과제의 선택은 학습된 표현(Learned Representation)의 유용성에 상당한 영향을 미친다. 지나치게 단순한 학습 목표는 신경망이 전이 가능한 특징(Transferable Feature)을 개발하지 않고 피상적 상관관계(Superficial Correlation)를 활용하도록 만들 수 있다. 반대로 지나치게 어렵거나 모호한 학습 목표는 불안정한 최적화(Unstable Optimization)를 초래할 수 있다. 효과적인 과제 설계(Task Design)는 예측 난이도(Predictive Difficulty), 정보 가용성(Information Availability), 의미적 관련성(Semantic Relevance), 다운스트림 응용(Downstream Application)과의 적합성 사이에서 균형을 유지해야 한다.

지름길 학습(Shortcut Learning)은 사전 과제 설계에서 중요한 해결 과제이다. 신경망은 의도된 내재적 구조를 학습하지 않고도 학습 손실(Training Loss)을 최소화할 수 있는 의도하지 않은 통계적 단서(Statistical Cue)를 발견할 수 있다. 예를 들어, 이미지 처리 과정에서 발생한 인공적 왜곡(Image Processing Artifact)이 적용된 변환의 종류를 드러낼 수 있다. 따라서 의도하지 않은 정보 누출(Information Leakage)을 줄이고 의미 있는 학습을 유도하기 위해서는 신중한 전처리(Preprocessing), 데이터 증강(Data Augmentation), 목표 구성(Target Construction), 실험적 검증(Experimental Validation)이 필요하다.

사전 과제 학습의 효과는 일반적으로 사전 과제 자체의 예측 정확도보다는 다운스트림 성능(Downstream Performance)을 통해 평가된다. 사전학습된 인코더(Pretrained Encoder)의 매개변수를 고정하고 선형 분류 계층(Linear Classification Layer)을 사용하여 평가하거나, 미세조정(Fine-Tuning)을 통해 매개변수를 새로운 과제에 적응시킬 수 있다. 다양한 다운스트림 과제(Downstream Task), 제한된 레이블 환경(Limited-Label Environment), 데이터 분포 변화(Distribution Shift)에서의 성능은 학습된 표현이 전이 가능하고 실질적으로 유용한지를 판단할 수 있는 근거를 제공한다.

로보틱스(Robotics)와 물리 인공지능(Physical AI)에서 사전 과제는 물리적 환경(Physical Environment)과의 상호작용을 통해 생성되는 연속적인 관측 데이터 스트림(Observation Data Stream)을 활용할 수 있다. 카메라 이미지(Camera Image), 라이다 측정값(LiDAR Measurement), 고유수용감각 신호(Proprioceptive Signal), 구동기 상태(Actuator State)는 공간적 예측(Spatial Prediction), 시간적 모델링(Temporal Modeling), 교차 모달 학습(Cross-Modal Learning)의 기회를 제공한다. 이러한 학습 목표는 적절한 검증을 전제로 수동 주석(Manual Annotation)에 대한 의존성을 줄이는 동시에 인지(Perception), 자율주행(Navigation), 조작(Manipulation), 예측 모델링(Predictive Modeling)을 지원할 수 있다.

궁극적으로 사전 과제는 풍부한 비레이블 데이터와 전이 가능한 기계 지능(Transferable Machine Intelligence)을 연결하는 가교 역할을 수행한다. 그 목적은 인위적으로 구성된 예측 문제(Prediction Problem)를 해결하는 것을 넘어 다양한 응용 분야를 지원할 수 있는 표현을 획득하는 데 있다. 사전 과제는 대조학습(Contrastive Learning), 자동 부호화(Autoencoding), DINO, SimSiam, 자기 증류(Self-Distillation), 대규모 자기지도학습(Large-Scale Self-Supervised Learning)의 개념적 기반을 제공하며, 현대 파운데이션 모델(Foundation Model) 개발의 필수적인 구성 요소를 형성한다.

## 05.01 Contrastive Learning

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

대조학습(Contrastive Learning)은 데이터 샘플(Data Sample) 간의 관계를 비교함으로써 신경망(Neural Network)이 의미 있는 표현(Representation)을 획득할 수 있도록 하는 자기지도학습(Self-Supervised Learning)의 핵심 접근법이다. 수동으로 주석이 지정된 레이블(Manually Annotated Label)에 의존하는 대신, 대조학습은 관측값(Observation) 사이의 유사성(Similarity)과 차이점(Difference)으로부터 지도 신호(Supervisory Signal)를 구성한다. 주요 목표는 의미적으로 관련된 샘플은 서로 가까워지고, 관련성이 없는 샘플은 더욱 명확하게 구분되도록 표현을 구성하는 것이다.

대조학습의 핵심 원리는 동일한 개체(Entity)에 대한 서로 다른 관측값이 중요한 의미적 특성(Semantic Characteristic)을 공유해야 한다는 가정에 기반한다. 예를 들어, 서로 다른 조명 조건(Lighting Condition), 관측 각도(Viewing Angle), 공간적 변환(Spatial Transformation)에서 획득한 동일 객체의 여러 이미지는 해당 객체의 정체성(Identity)에 관한 공통 정보를 유지해야 한다. 신경망은 이러한 의미 있는 특성을 보존하는 동시에 관련성이 낮은 변화에 대한 민감도(Sensitivity)를 감소시키도록 학습한다.

일반적인 대조학습 아키텍처(Contrastive Learning Architecture)는 데이터 증강 모듈(Data Augmentation Module), 특징 인코더(Feature Encoder), 투영 헤드(Projection Head), 대조 손실 함수(Contrastive Loss Function)로 구성된다. 데이터 증강 모듈은 입력 샘플에 대한 다양한 관측 형태(View)를 생성하며, 인코더는 이러한 관측 형태를 고차원 특징 표현(High-Dimensional Feature Representation)으로 변환한다. 투영 헤드는 이러한 특징을 임베딩 공간(Embedding Space)으로 매핑하며, 적절한 최적화 목표(Optimization Objective)를 통해 유사성과 차이점을 평가할 수 있도록 한다.

양성 쌍(Positive Pair)과 음성 쌍(Negative Pair)은 전통적인 대조학습의 핵심 개념이다. 양성 쌍은 일반적으로 동일한 이미지에 데이터 증강을 적용한 두 가지 버전과 같이 내재적인 의미적 관계(Semantic Relationship)를 공유하는 두 관측값으로 구성된다. 음성 쌍은 서로 다른 개체를 나타낸다고 가정되는 관측값으로 구성된다. 학습 과정에서 모델은 양성 쌍 사이의 유사성을 증가시키는 동시에 음성 쌍 사이의 유사성을 감소시킨다.

데이터 증강(Data Augmentation)은 학습된 표현(Learned Representation)의 특성을 결정하는 데 중요한 역할을 수행한다. 일반적인 이미지 증강 기법(Image Augmentation Technique)에는 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 색상 왜곡(Color Distortion), 가우시안 흐림(Gaussian Blurring), 기하학적 변환(Geometric Transformation)이 포함된다. 이러한 연산은 핵심적인 의미 정보를 보존하면서 다양한 관측값을 생성한다. 데이터 증강 전략(Augmentation Strategy)의 선택은 모델이 어떤 변화를 무시하고 어떤 특성을 유지하도록 학습할지를 결정한다.

유사도 측정(Similarity Measurement)은 학습된 표현을 비교하기 위한 수학적 기반(Mathematical Foundation)을 제공한다. 코사인 유사도(Cosine Similarity)는 임베딩 벡터(Embedding Vector)의 크기(Magnitude)와 독립적으로 방향적 정렬(Directional Alignment)을 평가할 수 있기 때문에 널리 사용된다. 내적 유사도(Dot Product Similarity)와 거리 기반 측정 지표(Distance-Based Metric)도 활용할 수 있다. 대조학습은 이러한 측정값을 최적화함으로써 의미 있는 관계를 기하학적으로 구분할 수 있는 구조화된 임베딩 공간(Structured Embedding Space)을 구성한다.

InfoNCE 손실(InfoNCE Loss)은 가장 널리 채택되는 대조학습 목표(Contrastive Learning Objective) 중 하나이다. 이 손실 함수는 기준 샘플(Anchor Sample)의 표현이 경쟁 관계에 있는 음성 샘플(Negative Sample)보다 대응하는 양성 샘플(Positive Sample)의 표현과 더욱 유사해지도록 유도한다. 온도 매개변수(Temperature Parameter)는 유사도 분포(Similarity Distribution)의 민감도를 제어하고 구분하기 어려운 샘플의 상대적 중요도에 영향을 미친다. 적절한 온도 매개변수의 선택은 최적화 안정성(Optimization Stability)과 표현 품질(Representation Quality)에 상당한 영향을 미칠 수 있다.

SimCLR은 시각적 대조학습(Visual Contrastive Learning)을 위한 대표적인 프레임워크(Framework)이다. 각 이미지에 독립적인 데이터 증강을 적용하여 두 가지 관측 형태를 생성하고, 이를 공유 신경망 인코더(Shared Neural Network Encoder)와 투영 헤드를 통해 처리한다. 학습 배치(Training Batch) 내부의 다른 샘플은 음성 샘플로 활용된다. SimCLR은 강력한 데이터 증강(Strong Data Augmentation), 비선형 투영 헤드(Nonlinear Projection Head), 충분히 큰 배치 크기(Batch Size), 장시간 학습(Extended Training)을 통해 높은 전이 가능성을 가진 시각적 표현(Transferable Visual Representation)을 생성할 수 있음을 보여주었다.

모멘텀 대조학습(Momentum Contrast, MoCo)은 지나치게 큰 학습 배치를 사용하지 않고도 대규모 음성 샘플 집합을 유지하는 과정에서 발생하는 어려움을 해결한다. 이를 위해 모멘텀 인코더(Momentum Encoder)와 동적으로 갱신되는 특징 표현 큐(Feature Representation Queue)를 도입한다. 모멘텀 인코더는 학습 과정에서 점진적으로 변화하면서 저장된 임베딩 사이의 일관성(Consistency)을 유지하도록 지원한다. 이러한 아키텍처는 보다 현실적인 연산 및 메모리 제약(Computational and Memory Constraint)하에서 효율적인 대조학습을 가능하게 한다.

대조 예측 부호화(Contrastive Predictive Coding, CPC)는 대조학습을 순차적 및 문맥적 표현 학습(Sequential and Contextual Representation Learning)으로 확장한다. 미래 관측값(Future Observation)의 모든 세부 정보를 복원하는 대신, 모델은 여러 경쟁 후보 중에서 올바른 미래 잠재 표현(Future Latent Representation)을 식별하도록 학습한다. 이러한 접근법은 순차 데이터(Sequential Data)로부터 예측 가능하고 유용한 정보 구조(Informative Structure)를 추출하도록 유도한다. 이는 음성 인식(Speech Recognition), 비디오 이해(Video Understanding), 시계열 분석(Time-Series Analysis), 로봇 센서 처리(Robotic Sensor Processing)에 적용될 수 있다.

멀티모달 대조학습(Multimodal Contrastive Learning)은 이러한 원리를 서로 다른 유형의 정보로 확장한다. 이미지(Image), 텍스트(Text), 오디오(Audio), 비디오(Video), 센서 측정값(Sensor Measurement)은 공유 임베딩 공간(Shared Embedding Space)으로 투영될 수 있다. 예를 들어, CLIP은 서로 일치하는 이미지와 텍스트 설명의 쌍(Matched Pair)과 일치하지 않는 쌍(Mismatched Pair)을 대조함으로써 이미지와 대응하는 텍스트 설명 사이의 연관성(Association)을 학습한다. 이러한 표현은 교차 모달 검색(Cross-Modal Retrieval), 제로샷 분류(Zero-Shot Classification), 의미 기반 검색(Semantic Search), 시각 정보와 언어 정보 사이의 유연한 상호작용을 가능하게 한다.

음성 샘플의 품질(Negative Sample Quality)은 대조학습의 성능에 상당한 영향을 미친다. 무작위로 선택된 음성 샘플(Random Negative Sample)은 쉽게 구분될 경우 충분한 학습 신호를 제공하지 못할 수 있는 반면, 구분하기 어려운 음성 샘플(Hard Negative)은 모델이 미세한 차이점(Subtle Difference)을 인식하도록 유도한다. 그러나 의미적으로 관련된 관측값이 관련성이 없는 것으로 잘못 처리될 경우 거짓 음성(False Negative)이 발생한다. 따라서 효과적인 샘플링 전략(Sampling Strategy)은 구별 능력(Discrimination), 의미적 일관성(Semantic Consistency), 연산 효율성(Computational Efficiency), 학습 안정성(Training Stability) 사이에서 균형을 유지해야 한다.

표현 붕괴(Representation Collapse)는 자기지도학습에서 중요하게 고려해야 하는 문제이다. 표현 붕괴는 신경망이 서로 다른 입력에 대해 동일하거나 거의 동일한 표현을 생성함으로써 의미 있는 구별 능력을 상실할 때 발생한다. 전통적인 대조학습 목표는 음성 샘플과의 비교(Negative Comparison)를 통해 이러한 현상을 억제한다. 대안적인 비대조학습(Non-Contrastive Learning) 접근법은 기울기 차단 연산(Stop-Gradient Operation), 비대칭 아키텍처(Asymmetric Architecture), 분산 정규화(Variance Regularization), 교사-학생 학습(Teacher-Student Learning)과 같은 메커니즘을 활용하여 유용한 정보가 포함된 표현(Informative Representation)을 유지한다.

로보틱스(Robotics)와 물리 인공지능(Physical AI)에서 대조학습은 시스템이 연속적인 멀티모달 관측 데이터 스트림(Multimodal Observation Data Stream)으로부터 표현을 획득할 수 있도록 한다. 시간적으로 동기화된 카메라 이미지(Synchronized Camera Image), 라이다 측정값(LiDAR Measurement), 고유수용감각 신호(Proprioceptive Signal), 로봇 상태(Robot State)는 자연스럽게 연관된 양성 샘플을 제공할 수 있다. 공간적 관계(Spatial Relationship), 시간적 관계(Temporal Relationship), 의미적 관계가 적절하게 보존된다면, 이러한 표현은 장소 인식(Place Recognition), 위치 추정(Localization), 센서 융합(Sensor Fusion), 객체 조작(Object Manipulation), 환경 이해(Environmental Understanding)를 지원할 수 있다.

궁극적으로 대조학습은 비레이블 관측값(Unlabeled Observation)을 전이 가능한 표현(Transferable Representation)으로 변환하는 강력한 메커니즘(Mechanism)을 제공한다. 그 효과는 데이터 증강 설계(Augmentation Design), 샘플 선택(Sample Selection), 아키텍처 선택(Architectural Choice), 최적화 목표(Optimization Objective), 다운스트림 평가(Downstream Evaluation)에 따라 결정된다. 대조학습은 자동 부호화(Autoencoding), 비대조학습(Non-Contrastive Learning), 자기 증류(Self-Distillation)와 함께 확장 가능한 자기지도학습(Scalable Self-Supervised Learning)과 현대 멀티모달 파운데이션 모델(Modern Multimodal Foundation Model)의 핵심 기반을 형성한다.

## 05.02 Autoencoding

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

자동 부호화(Autoencoding)는 신경망(Neural Network)이 입력 데이터를 복원함으로써 의미 있는 표현(Representation)을 학습하는 자기지도학습(Self-Supervised Learning)의 핵심 접근법이다. 외부에서 주석이 지정된 레이블(Externally Annotated Label)에 의존하는 대신, 오토인코더(Autoencoder)는 원본 입력 데이터를 복원 목표(Reconstruction Target)로 활용한다. 이러한 학습 메커니즘(Learning Mechanism)은 신경망이 대규모 비레이블 관측값(Unlabeled Observation)에 내재된 구조(Underlying Structure), 통계적 의존성(Statistical Dependency), 유용한 정보가 포함된 특징(Informative Feature)을 발견하도록 유도한다.

오토인코더의 기본 아키텍처(Basic Architecture)는 인코더(Encoder), 잠재 표현(Latent Representation), 디코더(Decoder)로 구성된다. 인코더는 고차원 입력 데이터(High-Dimensional Input Data)를 내부 표현(Internal Representation)으로 변환하며, 디코더는 이러한 표현으로부터 원본 입력 데이터를 복원하려고 시도한다. 학습 과정에서 신경망은 복원 오차(Reconstruction Error)를 최소화하도록 매개변수(Parameter)를 조정하며, 이를 통해 잠재 표현이 정확한 복원에 필요한 정보를 보존하도록 유도한다.

잠재 공간(Latent Space)은 오토인코더가 입력 관측값으로부터 추출한 정보를 구성하는 내부 특징 공간(Internal Feature Space)을 의미한다. 아키텍처와 학습 목표(Learning Objective)에 따라 잠재 표현은 기하학적 구조(Geometric Structure), 의미적 특성(Semantic Characteristic), 시간적 의존성(Temporal Dependency), 통계적 규칙성(Statistical Regularity)을 포착할 수 있다. 적절하게 설계된 잠재 공간은 차원 축소(Dimensionality Reduction), 특징 추출(Feature Extraction), 유사도 분석(Similarity Analysis), 후속 기계학습 응용(Machine Learning Application)을 지원할 수 있다.

병목 아키텍처(Bottleneck Architecture)는 유용한 정보가 포함된 표현 학습(Representation Learning)을 유도하는 고전적인 메커니즘이다. 잠재 표현의 차원(Dimensionality)이나 정보 용량(Information Capacity)을 제한함으로써 신경망이 원본 입력 데이터의 모든 세부 정보를 단순하게 보존하지 못하도록 한다. 대신 신경망은 복원에 필요한 중요한 특성을 우선적으로 학습해야 한다. 그러나 과도한 압축(Excessive Compression)은 유용한 정보를 제거할 수 있으며, 불충분한 압축(Insufficient Compression)은 단순한 항등 매핑(Identity Mapping)을 유도할 수 있다.

복원 손실(Reconstruction Loss)은 전통적인 오토인코더의 주요 최적화 목표(Optimization Objective)를 제공한다. 평균제곱오차(Mean Squared Error, MSE)는 연속적인 수치 데이터(Continuous Numerical Data)에 일반적으로 사용되며, 데이터에 대한 가정에 따라 평균절대오차(Mean Absolute Error, MAE)와 이진 교차 엔트로피(Binary Cross-Entropy, BCE)가 적합할 수 있다. 지각적 손실(Perceptual Loss)은 추가적으로 고수준 특징(Higher-Level Feature) 사이의 유사성을 평가할 수 있다. 복원 목표(Reconstruction Objective)의 선택은 학습된 표현(Learned Representation)의 특성에 상당한 영향을 미친다.

저완전 오토인코더(Undercomplete Autoencoder)는 원본 입력 데이터보다 낮은 차원의 잠재 표현을 사용하여 명시적인 정보 병목(Information Bottleneck)을 형성한다. 과완전 오토인코더(Overcomplete Autoencoder)는 입력 데이터와 동일하거나 더 높은 차원의 잠재 표현을 포함할 수 있다. 이러한 경우 단순 복제(Trivial Copying)를 억제하고 학습 데이터(Training Data)에 내재된 의미 있는 패턴(Meaningful Pattern)의 발견을 유도하기 위해 추가적인 제약 조건(Constraint)이나 정규화 메커니즘(Regularization Mechanism)이 필요하다.

잡음 제거 오토인코더(Denoising Autoencoder)는 입력 관측값을 인코딩하기 전에 의도적으로 손상시킴으로써 전통적인 자동 부호화를 확장한다. 신경망은 잡음이 포함되거나 불완전하거나 왜곡된 데이터(Corrupted Data)를 입력받고, 손상되지 않은 원본 입력 데이터(Uncorrupted Input)를 복원하려고 시도한다. 이러한 학습 전략(Training Strategy)은 관련성이 낮은 외란(Irrelevant Disturbance)에도 불구하고 유용한 정보를 유지하는 표현의 획득을 유도한다. 주요 응용 분야에는 이미지 복원(Image Restoration), 신호 처리(Signal Processing), 강건한 센서 해석(Robust Sensor Interpretation)이 포함된다.

희소 오토인코더(Sparse Autoencoder)는 개별 입력 샘플(Input Sample)에 대해 제한된 일부 잠재 특징(Latent Feature)만 활성화되도록 유도하는 제약 조건을 도입한다. 희소성(Sparsity)은 활성화 페널티(Activation Penalty), 정규화 목표(Regularization Objective), 명시적인 아키텍처 메커니즘(Architectural Mechanism)을 통해 구현할 수 있다. 이러한 제약 조건은 특화된 특징 표현(Specialized Feature Representation)의 학습을 촉진하고 해석 가능성(Interpretability)을 향상시킬 수 있지만, 의미 있거나 독립적으로 식별 가능한 특징의 출현(Emergence)이 자동으로 보장되는 것은 아니다.

수축 오토인코더(Contractive Autoencoder)는 입력 데이터의 작은 변화에 대해 부호화된 표현(Encoded Representation)이 지나치게 민감하게 반응하는 것을 제한함으로써 강건성(Robustness)을 향상시킨다. 이러한 목표는 일반적으로 인코더의 야코비안 행렬(Jacobian Matrix)에 대한 정규화를 통해 구현된다. 수축 오토인코더는 잠재 표현의 불필요한 변화(Unnecessary Variation)를 억제함으로써 중요한 구조를 포착하는 동시에 작은 입력 섭동(Input Perturbation)에 대한 민감도(Sensitivity)를 감소시키는 국소적으로 안정적인 특징(Locally Stable Feature)을 학습할 수 있다.

변분 오토인코더(Variational Autoencoder, VAE)는 결정론적 자동 부호화(Deterministic Autoencoding)를 생성 모델링(Generative Modeling)으로 확장하는 확률적 프레임워크(Probabilistic Framework)를 도입한다. 입력 데이터를 고정된 잠재 벡터(Latent Vector)로 직접 매핑하는 대신, 인코더는 잠재 확률 분포(Latent Probability Distribution)의 매개변수를 추정한다. 학습 목표는 복원 품질(Reconstruction Quality)과 분포 정규화(Distribution Regularization)를 결합하며, 일반적으로 쿨백-라이블러 발산(Kullback-Leibler Divergence, KL Divergence)을 활용하여 사전에 정의된 잠재 사전분포(Latent Prior)와의 적합성을 높이도록 유도한다.

마스킹 오토인코더(Masked Autoencoder, MAE)는 현대 자기지도 표현 학습(Self-Supervised Representation Learning)의 주요 발전을 나타낸다. 입력 데이터의 일부를 의도적으로 제거하거나 숨기고, 모델은 관측 가능한 정보(Visible Observation)를 활용하여 누락된 정보(Missing Information)를 복원한다. 비전 트랜스포머(Vision Transformer, ViT)에서는 이미지를 여러 패치(Patch)로 분할하고, 학습 과정에서 상당수의 패치를 마스킹(Masking)한다. 이러한 학습 목표는 수동으로 설계된 시각적 레이블(Manually Designed Visual Label)에 대한 의존성을 감소시키면서 문맥적 이해(Contextual Understanding)의 획득을 유도한다.

대조학습(Contrastive Learning)과 달리 전통적인 자동 부호화는 양성 샘플 쌍(Positive Sample Pair)과 음성 샘플 쌍(Negative Sample Pair) 사이의 명시적인 비교(Explicit Comparison)를 요구하지 않는다. 지도 신호(Supervisory Signal)는 주로 입력 데이터로부터 생성된 복원 목표에서 비롯된다. 그럼에도 불구하고 정확한 복원(Accurate Reconstruction)이 반드시 의미적 이해(Semantic Understanding)를 의미하는 것은 아니다. 모델은 다운스트림 인식 과제(Downstream Recognition Task)에 거의 기여하지 않는 질감(Texture), 국소적 세부 정보(Local Detail), 기타 저수준 특성(Low-Level Characteristic)을 우선적으로 학습할 수 있다.

자동 부호화는 비정상 관측값(Abnormal Observation)이 상대적으로 드문 환경에서 이상 탐지(Anomaly Detection)를 수행하는 데 특히 유용하다. 주로 정상 작동 조건(Normal Operating Condition)에서 학습된 오토인코더는 익숙하지 않은 패턴보다 익숙한 패턴을 더욱 정확하게 복원할 수 있다. 따라서 복원 오차는 이상 점수 산정(Anomaly Scoring)에 활용될 수 있다. 그러나 일부 비정상 샘플(Abnormal Sample) 역시 정확하게 복원될 수 있으므로, 신중한 임계값 보정(Threshold Calibration)과 보완적 탐지 메커니즘(Complementary Detection Mechanism)이 필요하다.

로보틱스(Robotics)와 물리 인공지능(Physical AI)에서 자동 부호화는 고차원 센서 관측값(High-Dimensional Sensory Observation)을 인지(Perception)와 의사결정(Decision-Making)에 적합한 압축된 표현(Compact Representation)으로 변환할 수 있다. 카메라 이미지(Camera Image), 라이다 포인트 클라우드(LiDAR Point Cloud), 음향 신호(Acoustic Signal), 고유수용감각 측정값(Proprioceptive Measurement)은 환경 모델링(Environmental Modeling), 예지 정비(Predictive Maintenance), 로봇 상태 추정(Robot State Estimation)을 지원하기 위해 부호화될 수 있다. 시간적 아키텍처(Temporal Architecture)와 멀티모달 아키텍처(Multimodal Architecture)는 센서 간의 관계와 연속적인 관측값 사이의 관계를 추가적으로 포착할 수 있다.

자동 부호화의 효과는 아키텍처 설계(Architecture Design), 잠재 공간 용량(Latent Capacity), 복원 목표, 정규화(Regularization), 학습 데이터 품질(Training Data Quality)에 따라 결정된다. 평가 과정에서는 복원 정확도(Reconstruction Accuracy)뿐만 아니라 다운스트림 성능(Downstream Performance), 강건성, 정보 보존(Information Preservation), 일반화(Generalization)를 종합적으로 고려해야 한다. 자동 부호화는 대조학습, 자기 증류(Self-Distillation), 마스킹 예측(Masked Prediction)과 함께 확장 가능한 자기지도학습(Scalable Self-Supervised Learning)과 현대 파운데이션 모델(Modern Foundation Model)의 핵심 기반을 형성한다.

## 05.03 DINO and SimSiam

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

DINO와 SimSiam은 수동으로 주석이 지정된 레이블(Manually Annotated Label)이나 명시적인 음성 샘플 쌍(Explicit Negative Sample Pair) 없이 신경망(Neural Network)이 의미 있는 시각적 표현(Visual Representation)을 획득할 수 있도록 하는 대표적인 자기지도학습(Self-Supervised Learning) 프레임워크(Framework)이다. 전통적인 대조학습(Contrastive Learning)과 달리 이러한 접근법은 동일한 입력 데이터에 서로 다른 데이터 증강을 적용한 관측값 사이의 일관성(Consistency)을 강조한다. 이러한 아키텍처는 신중하게 설계된 예측 및 최적화 메커니즘(Prediction and Optimization Mechanism)을 통해 유용한 정보가 포함된 표현이 형성될 수 있음을 보여준다.

두 프레임워크의 기본 원리는 동일한 이미지에 대한 서로 다른 관측 형태(View)가 서로 호환되는 의미적 표현(Semantic Representation)을 생성해야 한다는 것이다. 무작위 자르기(Random Cropping), 색상 변환(Color Transformation), 수평 반전(Horizontal Flipping), 기타 데이터 증강 기법(Data Augmentation Technique)은 관련 시각 정보를 보존하면서 다양한 관측값을 생성한다. 이러한 관측값 사이의 일치성(Agreement)을 강화함으로써 신경망은 입력 데이터의 외형에서 발생하는 관련성이 낮은 변화에 대해 상대적으로 불변성(Invariance)을 유지하는 표현을 학습한다.

레이블 없는 자기 증류(Self-Distillation with No Labels)를 의미하는 DINO는 자기지도 표현 학습(Self-Supervised Representation Learning)을 위한 교사-학생 아키텍처(Teacher-Student Architecture)를 도입한다. 두 신경망은 동일한 입력 이미지에 데이터 증강을 적용한 관측 형태를 처리하며, 학생 신경망(Student Network)은 교사 신경망(Teacher Network)이 생성한 출력 분포(Output Distribution)를 재현하도록 학습한다. 전통적인 지식 증류(Knowledge Distillation)와 달리 교사 신경망의 매개변수(Parameter)는 지속적으로 변화하는 학생 신경망으로부터 파생되므로 독립적인 지도 사전학습(Supervised Pretraining)이 필요하지 않다.

DINO의 교사 신경망은 학생 신경망 매개변수의 지수 이동 평균(Exponential Moving Average, EMA)을 통해 갱신된다. 학생 신경망은 역전파(Backpropagation)와 경사 하강법(Gradient Descent)을 통해 최적화되는 반면, 교사 신경망은 직접적인 기울기 갱신(Gradient Update)을 받지 않고 점진적으로 변화한다. 이러한 모멘텀 기반 메커니즘(Momentum-Based Mechanism)은 상대적으로 안정적인 학습 목표(Learning Target)를 제공하고 지도 신호(Supervisory Signal)의 급격한 변동을 감소시켜 전체 학습 과정에서 일관된 표현 학습(Representation Learning)을 지원한다.

다중 자르기 증강(Multi-Crop Augmentation)은 DINO 프레임워크의 중요한 구성 요소이다. 각각의 입력 이미지는 서로 다른 공간 해상도(Spatial Resolution)를 가진 여러 전역 관측 형태(Global View)와 지역 관측 형태(Local View)로 변환된다. 교사 신경망은 일반적으로 전역 관측 형태를 처리하는 반면, 학생 신경망은 전역 및 지역 관측 형태를 모두 처리한다. 이러한 구성은 학생 신경망이 부분적 관측(Partial Observation)과 보다 광범위한 시각적 문맥(Visual Context) 사이의 관계를 형성하도록 유도하여 공간적으로 의미 있는 표현(Spatially Meaningful Representation)의 획득을 지원한다.

DINO는 표현 붕괴(Representation Collapse)를 억제하기 위해 중심화(Centering)와 첨예화(Sharpening) 메커니즘을 활용한다. 중심화는 교사 신경망 출력의 평균값에 대한 지속적인 추정치(Running Estimate)를 사용하여 출력을 조정함으로써 특정 출력 차원(Output Dimension)이 지배적으로 나타나는 현상을 감소시킨다. 첨예화는 낮은 온도의 소프트맥스 연산(Low-Temperature Softmax Operation)을 사용하여 더욱 집중된 목표 분포(Target Distribution)를 생성한다. 이러한 메커니즘은 출력 다양성(Output Diversity)과 예측 신뢰도(Prediction Confidence) 사이의 균형을 유지하여 유용한 정보가 포함된 학습 신호(Informative Learning Signal)를 보존하도록 지원한다.

DINO의 최적화 목표(Optimization Objective)는 서로 다른 데이터 증강 관측 형태에 대한 교사 신경망과 학생 신경망의 출력 분포 사이의 교차 엔트로피(Cross-Entropy)를 최소화하는 것이다. 교사 신경망의 분포는 학습 목표로 사용되며, 학생 신경망은 다른 관측값으로부터 해당 분포를 재현하려고 시도한다. 반복적인 최적화(Iterative Optimization)를 통해 학생 신경망은 명시적인 음성 쌍(Negative Pair)을 구성하거나 사전에 정의된 의미적 범주(Semantic Category)를 요구하지 않고 서로 다른 시각적 관점(Visual Perspective)을 호환 가능한 표현과 연관시키도록 학습한다.

DINO는 비전 트랜스포머(Vision Transformer, ViT)와 결합되었을 때 특히 중요한 특성을 보여주었다. 사전학습된 모델(Pretrained Model)이 생성하는 자기 어텐션 맵(Self-Attention Map)은 의미 있는 공간적 구성(Spatial Organization)을 나타내고 전경 객체(Foreground Object)와 관련된 영역을 강조할 수 있다. 이러한 특성은 명시적인 분할 지도 신호(Segmentation Supervision) 없이도 나타날 수 있다. 그러나 어텐션 맵을 정확한 객체 마스크(Object Mask)나 모델의 의사결정(Model Decision)에 대한 확정적인 설명으로 자동 해석해서는 안 된다.

단순 샴 표현 학습(Simple Siamese Representation Learning)을 의미하는 SimSiam은 명시적인 음성 샘플(Explicit Negative Sample), 대규모 학습 배치(Large Training Batch), 모멘텀 인코더(Momentum Encoder) 없이 자기지도학습을 수행할 수 있는 비교적 단순한 아키텍처를 도입한다. 이 아키텍처는 독립적인 데이터 증강을 적용한 두 관측 형태를 공유 인코더(Shared Encoder)와 투영 신경망(Projection Network)을 통해 처리한다. 예측 헤드(Prediction Head)는 한 분기(Branch)의 표현을 다른 분기의 투영된 표현(Projected Representation)과 일치하도록 변환한다.

기울기 차단 연산(Stop-Gradient Operation)은 SimSiam을 특징짓는 핵심 구성 요소이다. 최적화 과정에서 각 방향의 비교에 사용되는 목표 표현(Target Representation)은 상수(Constant)로 처리되며, 이를 통해 해당 목표 분기(Target Branch)로 기울기가 전파되는 것을 방지한다. 예측 분기(Prediction Branch)는 역전파를 통해 지속적으로 학습할 수 있다. 이러한 비대칭적 기울기 흐름(Asymmetric Gradient Flow)은 예측 헤드와 결합하여 기존 SimSiam 학습 구성(Training Configuration)에서 자명한 해(Trivial Solution)가 발생하는 것을 방지하는 데 중요한 역할을 수행한다.

SimSiam은 일반적으로 대칭적 음의 코사인 유사도 목표(Symmetric Negative Cosine Similarity Objective)를 활용한다. 첫 번째 데이터 증강 관측 형태로부터 생성된 예측값은 두 번째 관측 형태의 투영된 표현과 비교되며, 반대 방향의 비교도 수행된다. 두 방향의 비교(Directional Comparison)는 모두 전체 학습 손실(Total Training Loss)에 기여하지만, 기울기 차단 연산은 각각의 목표 표현에 독립적으로 적용된다. 이러한 최적화 목표는 서로 다른 관측값 사이의 일치성을 강화하도록 유도한다.

표현 붕괴(Representation Collapse)는 DINO와 SimSiam이 공통적으로 해결하고자 하는 핵심 과제이다. 표현 붕괴는 신경망이 서로 다른 입력 샘플(Input Sample)에 대해 동일하거나 충분한 다양성을 갖지 못한 표현을 생성할 때 발생한다. DINO는 교사 신경망의 모멘텀(Teacher Momentum), 중심화, 첨예화를 통해 이러한 문제를 해결하는 반면, SimSiam은 주로 아키텍처 비대칭성(Architectural Asymmetry)과 기울기 차단에 의존한다. 이러한 메커니즘은 효과적인 학습을 위해 명시적인 음성 비교(Negative Comparison)가 항상 필요한 것은 아님을 보여준다.

DINO와 SimSiam 사이의 아키텍처 차이(Architectural Difference)는 연산 요구사항(Computational Requirement)과 실제 응용 분야(Practical Application)에 영향을 미친다. DINO는 학생 신경망과 교사 신경망의 매개변수 집합(Parameter Set)을 별도로 유지하고 일반적으로 여러 이미지 자르기 영역(Image Crop)을 처리하므로 추가적인 연산 오버헤드(Computational Overhead)가 발생한다. SimSiam은 공유 신경망 매개변수(Shared Network Parameter)와 보다 단순한 이중 관측 학습 구성(Two-View Training Configuration)을 사용한다. 그럼에도 불구하고 실제 학습 효율성(Training Efficiency)은 백본 아키텍처(Backbone Architecture), 입력 해상도(Input Resolution), 하드웨어 자원(Hardware Resource), 구현 방식(Implementation Choice)에 따라 결정된다.

DINO와 SimSiam을 통해 학습된 표현의 품질(Representation Quality)은 학습 손실만이 아니라 다운스트림 과제(Downstream Task)를 통해 평가해야 한다. 선형 탐색 평가(Linear Probing), 최근접 이웃 분류(Nearest-Neighbor Classification), 미세조정(Fine-Tuning), 객체 탐지(Object Detection), 의미론적 분할(Semantic Segmentation)은 상호 보완적인 평가 방법(Evaluation Method)을 제공한다. 강건성 시험(Robustness Testing)과 제한된 레이블 실험(Limited-Label Experiment)을 통해 학습된 표현이 익숙하지 않은 환경(Unfamiliar Environment), 시각적 조건(Visual Condition), 응용 도메인(Application Domain)에서도 유용성을 유지하는지 추가적으로 판단할 수 있다.

로보틱스(Robotics)와 물리 인공지능(Physical AI)에서 DINO와 SimSiam은 대규모 비레이블 시각적 관측값(Unlabeled Visual Observation)으로부터 표현을 학습하는 데 활용될 수 있다. 자율주행(Autonomous Navigation), 산업 검사(Industrial Inspection), 객체 조작(Object Manipulation) 과정에서 획득한 이미지는 자기지도 사전학습(Self-Supervised Pretraining)의 기회를 제공한다. 적절한 데이터 증강 전략(Augmentation Strategy)은 과제와 관련된 기하학적 정보(Geometric Information)와 공간적 정보(Spatial Information)를 보존해야 하며, 특히 학습된 표현이 위치 추정(Localization), 파지(Grasping), 안전 필수 인지(Safety-Critical Perception)를 지원하는 경우 이러한 정보의 보존이 중요하다.

궁극적으로 DINO와 SimSiam은 표현 일관성(Representation Consistency), 아키텍처 비대칭성(Architectural Asymmetry), 신중하게 제어된 최적화 동역학(Optimization Dynamics)을 통해 효과적인 자기지도학습이 구현될 수 있음을 보여준다. 이러한 프레임워크의 발전은 표현 학습을 전통적인 대조학습 목표(Contrastive Objective)와 복원 기반 접근법(Reconstruction-Based Approach)을 넘어 더욱 확장한다. DINO와 SimSiam은 자기 증류(Self-Distillation), 확장 가능한 시각적 사전학습(Scalable Visual Pretraining), 현대 비전 파운데이션 모델(Modern Vision Foundation Model) 개발을 위한 중요한 개념적 기반(Conceptual Foundation)을 형성한다.

## 05.04 Self Distillation

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

자기 증류(Self-Distillation)는 신경망(Neural Network)이 자기 자신 또는 동일한 모델의 다른 버전에서 생성된 목표값(Target)으로부터 지식을 획득하는 자기지도학습(Self-Supervised Learning)의 중요한 접근법이다. 일반적으로 독립적으로 사전학습된 교사 모델(Pretrained Teacher Model)에서 학생 모델(Student Model)로 정보를 전달하는 전통적인 지식 증류(Knowledge Distillation)와 달리, 자기 증류는 학습 시스템(Learning System) 내부에서 지도 신호(Supervisory Signal)를 구성함으로써 외부 주석(External Annotation)에 대한 의존성을 감소시킨다.

자기 증류의 기본 원리는 모델이 서로 다른 조건에서 생성한 자체 예측값(Own Prediction)으로부터 학습함으로써 표현(Representation)을 개선할 수 있다는 것이다. 이러한 조건에는 서로 다른 입력 변환(Input Transformation), 신경망 계층(Network Layer), 매개변수 구성(Parameter Configuration), 학습 단계(Training Stage)가 포함될 수 있다. 자기 증류는 이러한 예측값 사이의 일관성(Consistency)을 강화함으로써 안정적이고 전이 가능한 표현(Stable and Transferable Representation)의 획득을 촉진하는 동시에 관련성이 낮은 변화에 대한 민감도(Sensitivity)를 감소시킨다.

일반적인 자기 증류 아키텍처(Self-Distillation Architecture)는 학생 신경망(Student Network), 교사 신경망(Teacher Network), 목표 생성 메커니즘(Target Generation Mechanism), 증류 목표(Distillation Objective)로 구성된다. 교사 신경망은 목표 표현(Target Representation) 또는 확률 분포(Probability Distribution)를 생성하며, 학생 신경망은 다른 관측값(Alternative Observation)으로부터 이러한 목표를 재현하려고 시도한다. 두 신경망은 동일한 아키텍처(Identical Architecture)를 공유할 수 있지만, 상호 보완적인 학습 동역학(Learning Dynamics)을 제공하기 위해 매개변수(Parameter)와 최적화 메커니즘(Optimization Mechanism)은 서로 다를 수 있다.

모멘텀 기반 교사 갱신(Momentum-Based Teacher Updating)은 현대 자기 증류 프레임워크(Self-Distillation Framework)에서 널리 채택되는 메커니즘이다. 교사 신경망의 매개변수는 직접적인 경사 하강법(Gradient Descent)이 아니라 학생 신경망 매개변수의 지수 이동 평균(Exponential Moving Average, EMA)을 통해 갱신된다. 이러한 메커니즘은 교사 신경망이 연속적인 학습 반복(Training Iteration) 과정에서 축적된 정보를 통합할 수 있도록 하며, 상대적으로 안정적인 지도 신호를 생성하고 단기적인 최적화 변동(Optimization Fluctuation)에 대한 민감도를 감소시킨다.

연성 목표값(Soft Target)은 분포 기반 자기 증류(Distribution-Based Self-Distillation)의 중요한 구성 요소이다. 각각의 입력 데이터를 사전에 정의된 단일 범주(Predefined Category)에 할당하는 대신, 교사 신경망은 출력 차원(Output Dimension) 전반에 걸친 확률 분포를 생성한다. 이러한 분포는 경성 레이블(Hard Label)에 포함되지 않은 관계 정보를 전달할 수 있다. 그러나 자기지도학습 환경(Self-Supervised Setting)에서 개별 출력 차원이 반드시 사전에 정의된 의미적 클래스(Semantic Class)나 독립적으로 해석 가능한 개념(Interpretable Concept)에 대응하는 것은 아니다.

온도 스케일링(Temperature Scaling)은 증류 과정에서 생성되는 확률 분포의 집중도(Concentration)를 제어한다. 일반적으로 높은 온도(High Temperature)는 더욱 완만한 분포(Smooth Distribution)를 생성하는 반면, 낮은 온도(Low Temperature)는 더욱 뚜렷하고 집중된 예측값(Concentrated Prediction)을 생성한다. 적절한 온도 선택(Temperature Selection)은 학습 목표(Learning Objective)와 아키텍처 구성(Architectural Configuration)에 따라 결정된다. 지나치게 균일하거나 집중된 목표 분포(Target Distribution)는 지도 정보(Supervisory Information)의 다양성과 유용성을 감소시킬 수 있다.

증류 손실(Distillation Loss)은 학생 신경망의 예측값과 교사 신경망이 생성한 목표값 사이의 불일치(Discrepancy)를 측정한다. 출력값이 확률 분포를 나타내는 경우 교차 엔트로피(Cross-Entropy)와 쿨백-라이블러 발산(Kullback-Leibler Divergence, KL Divergence)이 일반적으로 사용되며, 연속적인 특징 표현(Continuous Feature Representation)을 비교하기 위해서는 코사인 유사도(Cosine Similarity)와 평균제곱오차(Mean Squared Error, MSE)를 활용할 수 있다. 손실 함수(Loss Function)의 선택은 지식이 전달되는 방식과 교사 신경망 표현의 어떤 특성이 보존되는지에 영향을 미친다.

기울기 차단 연산(Stop-Gradient Operation)은 교사 신경망이 생성한 목표값을 통해 기울기(Gradient)가 직접 전파되는 것을 방지하기 위해 자주 사용된다. 개별 최적화 단계(Optimization Step)에서 이러한 목표값을 고정된 값으로 처리함으로써 학생 신경망은 동일한 손실 함수를 통해 목표값을 동시에 변경하지 않고 해당 목표값을 재현하도록 학습한다. 이러한 비대칭 최적화 메커니즘(Asymmetric Optimization Mechanism)은 안정적인 학습 동역학에 기여할 수 있지만, 추가적인 아키텍처 제약 조건(Architectural Constraint)이나 통계적 제약 조건(Statistical Constraint)이 필요할 수 있다.

표현 붕괴(Representation Collapse)는 학생 신경망과 교사 신경망의 예측값 사이의 일치성(Agreement)이 자명한 상수 출력(Trivial Constant Output)을 통해서도 달성될 수 있기 때문에 자기 증류에서 여전히 중요한 해결 과제로 남아 있다. 따라서 효과적인 프레임워크는 모멘텀 갱신(Momentum Updating), 중심화(Centering), 첨예화(Sharpening), 예측 헤드(Prediction Head), 특징 다양성 정규화(Feature Diversity Regularization)와 같은 메커니즘을 도입한다. 이러한 메커니즘은 퇴화된 해(Degenerate Solution)의 발생을 억제하고 서로 다른 관측값 사이의 의미 있는 차이점(Meaningful Distinction)을 보존하도록 지원한다.

DINO는 수동으로 주석이 지정된 레이블(Manually Annotated Label) 없이 자기 증류를 수행하는 대표적인 구현 사례이다. 교사 신경망은 이미지의 전역 관측 형태(Global View)를 처리하는 반면, 학생 신경망은 전역 관측 형태와 지역 관측 형태(Local View)를 모두 활용하여 학습한다. 교사 신경망은 모멘텀 평균화(Momentum Averaging)를 통해 갱신되며, 출력 분포는 중심화와 첨예화를 통해 제어된다. 이러한 구성은 명시적인 음성 쌍(Explicit Negative Pair) 없이 의미적 관계(Semantic Relationship)와 공간적 관계(Spatial Relationship)를 포착하는 시각적 표현(Visual Representation)의 학습을 유도한다.

자체 잠재 표현 부트스트래핑(Bootstrap Your Own Latent, BYOL)은 자기 증류와 밀접하게 관련된 또 다른 대표적인 접근법이다. 온라인 신경망(Online Network)은 다른 데이터 증강 관측 형태(Augmented View)로부터 모멘텀 기반으로 갱신되는 목표 신경망(Target Network)이 생성한 잠재 표현(Latent Representation)을 예측한다. 분포 기반 증류(Distribution-Based Distillation)와 달리 BYOL은 주로 연속적인 특징 표현을 기반으로 동작하며, 명시적인 음성 샘플 비교(Explicit Negative Sample Comparison) 없이도 유용한 표현이 형성될 수 있음을 보여준다.

자기 증류는 서로 다른 계층(Layer)이나 예측 헤드(Prediction Head) 사이의 상호작용을 통해 단일 신경망(Single Neural Network) 내부에서도 수행될 수 있다. 심층 계층(Deeper Layer)은 중간 계층(Intermediate Layer)에 지도 정보를 제공하여 초기 계층의 표현(Earlier Representation)이 과제 관련 지식(Task-Relevant Knowledge)을 보존하도록 유도할 수 있다. 이러한 방법은 특징 일관성(Feature Consistency)을 개선하고 경우에 따라 예측 정확도(Prediction Accuracy)를 향상시킬 수 있지만, 그 효과는 신경망 아키텍처(Network Architecture), 학습 목표, 내부 목표값(Internal Target)의 품질에 따라 결정된다.

반복적 자기 증류(Iterative Self-Distillation)는 연속적인 학습 세대(Training Generation)에 걸쳐 지식 전달(Knowledge Transfer)을 확장한다. 이전에 학습된 모델(Previously Trained Model)은 동일한 아키텍처 또는 수정된 구성(Modified Configuration)을 사용할 수 있는 다른 모델을 위해 지도 목표값(Supervisory Target)을 생성한다. 이러한 과정을 반복하면 경우에 따라 일반화(Generalization)와 표현 품질(Representation Quality)을 향상시킬 수 있다. 그러나 부정확한 예측(Inaccurate Prediction), 체계적 편향(Systematic Bias), 부적절하게 보정된 신뢰도(Poorly Calibrated Confidence) 역시 연속적인 학습 세대에 걸쳐 전파될 수 있다.

로보틱스(Robotics)와 물리 인공지능(Physical AI)에서 자기 증류는 대규모 비레이블 관측값(Unlabeled Observation)을 활용하여 전이 가능한 인지 모델(Transferable Perception Model)을 개발할 수 있다. 카메라 이미지(Camera Image), 라이다 측정값(LiDAR Measurement), 동기화된 센서 관측값(Synchronized Sensor Observation)은 물리적 환경(Physical Environment)에 대한 다양한 관측 형태를 제공할 수 있다. 신중하게 구성된 교사 목표값(Teacher Target)은 과제 관련 기하학적 정보(Task-Relevant Geometric Information)를 보존하면서 위치 추정(Localization), 객체 인식(Object Recognition), 환경 이해(Environmental Understanding), 멀티모달 표현 학습(Multimodal Representation Learning)을 지원할 수 있다.

자기 증류의 효과는 교사 신경망과 학생 신경망의 예측값 사이의 일치성만이 아니라 다운스트림 성능(Downstream Performance), 특징 다양성(Feature Diversity), 강건성(Robustness), 보정(Calibration), 일반화(Generalization)를 통해 평가해야 한다. 궁극적으로 자기 증류는 비레이블 데이터(Unlabeled Data)로부터 지식을 추출하기 위한 대안적 메커니즘(Alternative Mechanism)을 제공함으로써 대조학습(Contrastive Learning)과 자동 부호화(Autoencoding)를 보완하며, 확장 가능한 자기지도학습(Scalable Self-Supervised Learning)과 현대 파운데이션 모델(Modern Foundation Model)의 중요한 기반을 형성한다.

## 05.05 SSL at Scale

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

대규모 자기지도학습(Self-Supervised Learning at Scale)은 신경망(Neural Network)이 방대한 비레이블 데이터(Unlabeled Data)로부터 범용 표현(General-Purpose Representation)을 획득할 수 있도록 하는 현대 딥러닝(Modern Deep Learning)의 근본적인 전환을 나타낸다. 수동으로 주석이 지정된 데이터셋(Manually Annotated Dataset)에 의존하는 대신, 대규모 자기지도학습은 데이터 자체로부터 파생된 지도 신호(Supervisory Signal)를 활용한다. 이러한 접근법은 다양한 응용 도메인(Application Domain)에서 높은 전이 가능성을 가진 파운데이션 모델(Foundation Model)을 개발하기 위한 중요한 기반을 제공한다.

자기지도학습의 확장성(Scalability)은 자연적으로 이용 가능한 데이터의 풍부함에서 비롯된다. 이미지(Image), 텍스트 문서(Text Document), 오디오 녹음(Audio Recording), 비디오 시퀀스(Video Sequence), 센서 측정값(Sensor Measurement), 기계 생성 관측값(Machine-Generated Observation)은 방대한 학습 자원(Training Resource)을 제공할 수 있다. 자기지도학습 프레임워크(Self-Supervised Learning Framework)는 학습 목표(Learning Objective)를 자동으로 구성함으로써 전통적인 지도학습(Supervised Learning)과 관련된 주석 병목 현상(Annotation Bottleneck)을 감소시키고 훨씬 더 큰 규모의 데이터셋을 활용한 학습을 가능하게 한다.

대규모 자기지도학습은 일반적으로 사전 과제(Pretext Task), 대조학습(Contrastive Learning), 자동 부호화(Autoencoding), 마스킹 예측(Masked Prediction), 자기 증류(Self-Distillation)를 고용량 신경망 아키텍처(High-Capacity Neural Network Architecture)와 결합한다. 이러한 접근법은 다양한 형태의 지도 정보(Supervisory Information)를 생성하는 동시에 전이 가능한 표현(Transferable Representation)의 획득을 유도한다. 학습 목표의 선택은 데이터 모달리티(Data Modality), 연산 자원(Computational Resource), 아키텍처 특성(Architectural Characteristic), 다운스트림 요구사항(Downstream Requirement)에 따라 결정된다.

스케일링 법칙(Scaling Law)은 모델 용량(Model Capacity), 학습 데이터셋 크기(Training Dataset Size), 연산 자원, 예측 성능(Predictive Performance) 사이의 관계를 이해하기 위한 중요한 프레임워크(Framework)를 제공한다. 적절한 조건에서 이러한 자원을 증가시키면 학습 결과(Learning Outcome)가 체계적으로 향상될 수 있다. 그러나 스케일링 특성(Scaling Behavior)은 아키텍처, 학습 목표, 데이터 분포(Data Distribution), 평가 지표(Evaluation Metric)에 따라 달라지며, 일반화(Generalization) 성능의 무제한적인 향상을 보장하지는 않는다.

자기지도학습이 수십억 개의 학습 샘플(Training Sample) 규모로 확장됨에 따라 데이터 품질(Data Quality)은 더욱 중요해진다. 중복 관측값(Duplicate Observation), 손상된 파일(Corrupted File), 관련성이 낮은 콘텐츠(Irrelevant Content), 체계적 편향(Systematic Bias), 불충분한 도메인 다양성(Domain Diversity)은 대규모 학습의 효과를 감소시킬 수 있다. 따라서 데이터 필터링(Data Filtering), 중복 제거(Deduplication), 품질 평가(Quality Assessment), 균형 샘플링(Balanced Sampling)은 확장 가능한 데이터 엔지니어링(Data Engineering)과 표현 학습 파이프라인(Representation Learning Pipeline)의 필수적인 구성 요소이다.

모델 아키텍처(Model Architecture)는 자기지도학습의 확장성에 상당한 영향을 미친다. 트랜스포머 기반 아키텍처(Transformer-Based Architecture)는 순차적 정보(Sequential Information), 공간적 정보(Spatial Information), 멀티모달 정보(Multimodal Information)를 처리하기 위한 유연한 메커니즘(Mechanism)을 제공하기 때문에 특히 중요해졌다. 비전 트랜스포머(Vision Transformer, ViT), 언어 트랜스포머(Language Transformer), 멀티모달 인코더(Multimodal Encoder)는 모델 용량이 증가함에 따라 더욱 복잡한 표현을 학습할 수 있지만, 대규모 아키텍처는 상당한 연산 및 메모리 요구사항(Computational and Memory Requirement)을 발생시킨다.

분산 학습(Distributed Training)은 대규모 자기지도학습의 연산 기반(Computational Foundation)을 제공한다. 여러 그래픽 처리 장치(Graphics Processing Unit, GPU) 또는 특화된 인공지능 가속기(AI Accelerator)가 협력하여 방대한 데이터셋을 처리하고 수십억 개의 매개변수(Parameter)를 포함하는 모델을 최적화한다. 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 파이프라인 병렬화(Pipeline Parallelism), 완전 샤딩 학습(Fully Sharded Training)은 상호 연결된 처리 장치(Interconnected Processing Device)에 연산 작업 부하(Computational Workload)와 메모리 요구사항을 분산함으로써 개별 하드웨어의 한계(Hardware Limitation)를 넘어서는 학습을 가능하게 한다.

대규모 배치 학습(Large-Batch Training)은 추가적인 샘플이 더 많은 음성 비교(Negative Comparison)를 제공할 수 있기 때문에 전통적인 대조학습에서 특히 중요하다. 그러나 배치 크기(Batch Size)의 증가는 최적화 동역학(Optimization Dynamics), 통신 오버헤드(Communication Overhead), 메모리 소비량(Memory Consumption)과 관련된 문제를 발생시킨다. 모멘텀 인코더(Momentum Encoder), 특징 큐(Feature Queue), 분산 임베딩 교환(Distributed Embedding Exchange), 비대조학습 목표(Non-Contrastive Objective)는 대규모 배치에만 의존하지 않고 확장성을 향상시키기 위한 대안적 메커니즘(Alternative Mechanism)을 제공한다.

마스킹 예측(Masked Prediction)과 자동 부호화(Autoencoding)는 연산 효율적인 자기지도학습(Computationally Efficient Self-Supervised Learning)을 위한 추가적인 기회를 제공한다. 마스킹 오토인코더(Masked Autoencoder, MAE)는 학습 과정에서 관측 가능한 이미지 패치(Visible Image Patch)만 처리함으로써 인코더의 연산량(Encoder Computation)을 감소시킬 수 있으며, 자기회귀 언어 모델(Autoregressive Language Model)은 순차적 토큰(Sequential Token)으로부터 지도 목표값(Supervisory Target)을 생성한다. 이러한 학습 목표는 명시적인 음성 샘플링(Explicit Negative Sampling) 없이 대규모 사전학습(Pretraining)을 지원하지만, 연산 특성(Computational Characteristic)은 아키텍처와 복원 전략(Reconstruction Strategy)에 따라 달라진다.

DINO와 그 후속 발전 모델과 같은 자기 증류 프레임워크(Self-Distillation Framework)는 수동으로 주석이 지정된 의미적 범주(Manually Annotated Semantic Category) 없이 대규모 시각적 표현 학습(Large-Scale Visual Representation Learning)을 수행할 수 있는 가능성을 보여준다. 모멘텀 기반 교사 신경망(Momentum-Based Teacher Network), 다중 자르기 증강(Multi-Crop Augmentation), 신중하게 제어된 목표 분포(Target Distribution)는 전이 가능한 시각적 특징(Transferable Visual Feature)의 획득을 지원한다. 이러한 프레임워크를 확장하기 위해서는 효과적인 데이터 선별(Data Curation), 안정적인 최적화(Stable Optimization), 분산 연산(Distributed Computation), 표현 붕괴 방지(Representation Collapse Prevention)가 필요하다.

멀티모달 자기지도학습(Multimodal Self-Supervised Learning)은 확장 가능한 표현 학습(Scalable Representation Learning)을 이미지, 언어(Language), 오디오, 비디오, 물리적 센서 관측값(Physical Sensor Observation)으로 확장한다. 자연적으로 연관된 관측값(Naturally Associated Observation)은 교차 모달 지도 신호(Cross-Modal Supervisory Signal)를 제공하여 서로 다른 모달리티(Modality)가 호환 가능한 표현 공간(Compatible Representation Space) 내에서 구성될 수 있도록 한다. 이러한 학습 메커니즘은 의미 기반 검색(Semantic Retrieval), 시각-언어 이해(Vision-Language Understanding), 멀티모달 추론(Multimodal Reasoning), 이종 정보 소스(Heterogeneous Information Source) 간의 지식 전달(Knowledge Transfer)을 지원한다.

모델 크기(Model Size)와 연산 규모(Computational Scale)가 증가함에 따라 학습 안정성(Training Stability)은 핵심적인 엔지니어링 고려사항(Engineering Consideration)이 된다. 학습률 스케줄링(Learning Rate Scheduling), 기울기 클리핑(Gradient Clipping), 정규화(Normalization), 혼합 정밀도 학습(Mixed-Precision Training), 수치적 안정성 모니터링(Numerical Stability Monitoring)은 신뢰할 수 있는 최적화(Reliable Optimization)를 유지하도록 지원한다. 하드웨어 장애(Hardware Failure)나 불안정한 학습 동역학(Unstable Learning Dynamics)은 상당한 연산 자원의 손실(Computational Loss)을 초래할 수 있으므로 체크포인트 관리(Checkpoint Management), 분산 장애 복구(Distributed Fault Recovery), 재현 가능한 학습 구성(Reproducible Training Configuration) 역시 중요하다.

대규모 자기지도학습은 에너지 소비량(Energy Consumption), 인프라 비용(Infrastructure Cost), 연산 효율성(Computational Efficiency) 문제도 해결해야 한다. 모델 용량과 학습 기간(Training Duration)의 증가가 반드시 실제 성능(Practical Performance)의 비례적인 향상을 가져오는 것은 아니다. 효율적인 아키텍처(Efficient Architecture), 최적화된 어텐션 메커니즘(Optimized Attention Mechanism), 선택적 데이터 샘플링(Selective Data Sampling), 연산 자원 인식형 학습 전략(Compute-Aware Training Strategy)은 유용한 표현 품질(Representation Quality)을 유지하면서 자원 활용도(Resource Utilization)를 향상시킬 수 있다.

대규모 평가(Evaluation at Scale)는 사전학습 손실(Pretraining Loss)을 넘어서는 종합적인 평가(Comprehensive Assessment)를 요구한다. 선형 탐색 평가(Linear Probing), 미세조정(Fine-Tuning), 제로샷 평가(Zero-Shot Evaluation), 퓨샷 학습(Few-Shot Learning), 교차 도메인 전이 실험(Cross-Domain Transfer Experiment)은 표현 품질에 대한 상호 보완적인 측정 방법을 제공한다. 또한 성능 향상이 암기(Memorization)나 특정 벤치마크에 특화된 최적화(Benchmark-Specific Optimization)가 아니라 실질적인 일반화(Genuine Generalization)를 반영하는지 판단하기 위해 강건성(Robustness), 공정성(Fairness), 데이터 분포 변화(Distribution Shift), 데이터 오염(Data Contamination)을 검토해야 한다.

로보틱스(Robotics)와 물리 인공지능(Physical AI)에서 확장 가능한 자기지도학습(Scalable Self-Supervised Learning)은 카메라 이미지(Camera Image), 라이다 측정값(LiDAR Measurement), 고유수용감각 신호(Proprioceptive Signal), 구동기 상태(Actuator State), 환경 상호작용(Environmental Interaction)으로 구성된 방대한 데이터 스트림(Data Stream)을 활용할 수 있다. 대규모 사전학습(Large-Scale Pretraining)은 전이 가능한 인지 모델(Transferable Perception Model), 공간적 표현(Spatial Representation), 예측형 세계 모델(Predictive World Model)을 지원할 수 있다. 그러나 물리적 환경에서의 배포(Physical Deployment)를 위해서는 기하학적 일관성(Geometric Consistency), 시간적 정확성(Temporal Accuracy), 운영 강건성(Operational Robustness), 안전성(Safety)에 대한 추가적인 검증(Validation)이 필요하다.

궁극적으로 대규모 자기지도학습(Self-Supervised Learning at Scale)은 자동화된 지도 신호(Automated Supervision), 방대한 데이터셋(Massive Dataset), 고용량 신경망 아키텍처(High-Capacity Neural Architecture), 분산 컴퓨팅(Distributed Computing)을 통합된 학습 패러다임(Unified Learning Paradigm)으로 결합한다. 그 효과는 데이터 품질, 모델 용량, 연산 효율성, 다운스트림 일반화(Downstream Generalization) 사이의 균형을 유지하는 능력에 따라 결정된다. 확장 가능한 자기지도학습은 대조학습, 자동 부호화, 자기 증류와 함께 점차 더욱 범용적인 인공지능 시스템(Versatile AI System)을 개발하기 위한 기반을 형성한다.
