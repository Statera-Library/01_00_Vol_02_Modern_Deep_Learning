**Volume 00.02. Modern Deep Learning**

# 04. Semi Supervised Learning

## 04.00 Weak Supervision

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

약한 지도학습(Weak Supervision)은 불완전하거나 부정확하고, 잡음이 포함되어 있거나 간접적으로 생성된 지도 정보(Supervisory Information)를 활용하여 모델이 학습할 수 있도록 하는 기계학습(Machine Learning) 패러다임이다. 정확하게 주석이 지정된 학습 데이터셋(Training Dataset)에 의존하는 기존의 지도학습(Supervised Learning)과 달리, 약한 지도학습은 다양한 대체 지식 소스를 활용하여 데이터 준비 비용을 절감한다. 특히 대규모 원시 데이터(Raw Data)를 확보할 수 있지만 신뢰할 수 있는 인간의 주석(Human Annotation)을 얻기 어렵거나 비용이 많이 드는 환경에서 매우 유용하다.

약한 지도학습의 근본적인 동기는 데이터 가용성(Data Availability)과 주석 처리 역량(Annotation Capacity) 사이의 불균형이 지속적으로 증가하는 데서 비롯된다. 현대의 디지털 시스템(Digital System)은 이미지, 비디오, 문서, 센서 측정값(Sensor Measurement), 운영 기록(Operational Record)을 지속적으로 생성한다. 그러나 이러한 자원에 수동으로 레이블을 지정하려면 상당한 시간과 비용, 도메인 전문 지식(Domain Expertise)이 필요하다. 약한 지도학습은 불완전한 정보를 유용한 학습 신호(Training Signal)로 변환하여 확장 가능한 기계학습(Scalable Machine Learning)을 지원함으로써 이러한 한계를 해결한다.

약한 지도학습은 일반적으로 불완전 지도(Incomplete Supervision), 불명확 지도(Inexact Supervision), 부정확 지도(Inaccurate Supervision)로 분류된다. 불완전 지도는 전체 학습 샘플 중 일부에만 레이블(Label)이 존재하는 경우를 의미한다. 불명확 지도는 목표 예측 작업(Prediction Task)에서 요구하는 수준보다 더 포괄적인 수준의 주석을 제공하는 방식이다. 부정확 지도는 오류나 불일치가 포함될 수 있는 레이블을 활용하는 방식이다. 이러한 범주들은 실제 기계학습 환경에서 동시에 존재하는 경우가 많다.

불완전 지도(Incomplete Supervision)는 제한된 레이블 데이터(Labeled Data)와 대규모 비레이블 데이터(Unlabeled Data)를 결합하는 준지도학습(Semi-Supervised Learning)과 밀접한 관련이 있다. 학습 시스템(Learning System)은 비레이블 샘플에 내재된 구조를 발견하는 동시에, 사용 가능한 주석을 활용하여 의미 있는 결정 경계(Decision Boundary)를 형성한다. 이러한 접근 방식은 레이블 데이터셋과 비레이블 데이터셋이 서로 호환되는 통계적 특성(Statistical Characteristics)을 공유할 때 일반화 성능(Generalization Performance)을 향상시킬 수 있다.

불명확 지도(Inexact Supervision)는 사용 가능한 주석이 세부적인 목표 정보가 아닌 일반적인 특성만을 설명하는 경우에 발생한다. 예를 들어, 특정 이미지에 차량이 포함되어 있다는 레이블은 존재하지만 차량의 정확한 위치나 분할 경계(Segmentation Boundary)는 지정되지 않을 수 있다. 마찬가지로 산업 검사 보고서(Industrial Inspection Report)는 특정 부품에 결함이 존재한다는 사실을 나타내지만 결함이 발생한 영역을 명시하지 않을 수 있다. 모델은 이러한 거친 수준의 지도 신호(Coarse Supervisory Signal)로부터 세밀한 정보(Fine-Grained Information)를 추론해야 한다.

부정확 지도(Inaccurate Supervision)는 학습 레이블에 불확실성(Uncertainty), 인간의 실수(Human Error), 측정 오류(Measurement Error), 체계적 편향(Systematic Bias)이 포함된 상황을 다룬다. 이러한 부정확성은 크라우드소싱 주석(Crowdsourced Annotation), 자동 분류(Automated Classification), 과거 데이터베이스(Historical Database), 센서 기반 모니터링 시스템(Sensor-Based Monitoring System)에서 빈번하게 발생한다. 강건한 학습 알고리즘(Robust Learning Algorithm)은 신뢰도 추정(Confidence Estimation), 잡음 모델링(Noise Modeling), 특수한 최적화 전략(Optimization Strategy)을 통해 의미 있는 패턴과 신뢰할 수 없는 주석을 구분하고자 한다.

프로그래밍 기반 레이블링(Programmatic Labeling)은 약한 지도학습의 중요한 구현 방식이다. 개별 샘플에 수동으로 주석을 지정하는 대신, 도메인 전문가(Domain Expert)는 휴리스틱(Heuristic), 비즈니스 규칙(Business Rule), 통계적 관계(Statistical Relationship), 물리적 제약조건(Physical Constraint)을 표현하는 레이블링 함수(Labeling Function)를 개발한다. 이러한 함수는 대규모 데이터셋에 임시 레이블(Provisional Label)을 자동으로 할당하며, 충분한 근거가 없는 경우 레이블 할당을 보류할 수 있다. 이러한 메커니즘은 도메인 지식을 재사용 가능한 계산적 지도 정보(Computational Supervision)로 변환한다.

여러 레이블링 함수(Labeling Function)는 각각 문제의 제한된 관점만을 반영하기 때문에 서로 상충하는 예측(Conflicting Prediction)을 생성할 수 있다. 레이블 집계 기법(Label Aggregation Method)은 이러한 출력값을 결합하여 서로 다른 목표 클래스(Target Class)에 대한 확률을 추정한다. 확률적 레이블 모델(Probabilistic Label Model)은 충분한 정보와 적절한 통계적 가정(Statistical Assumption)이 제공되는 경우, 각 정보 소스의 신뢰도(Source Reliability) 차이와 레이블링 함수 사이의 의존 관계(Dependency)를 고려할 수 있다.

원격 지도학습(Distant Supervision)은 원시 데이터를 데이터베이스(Database), 지식 그래프(Knowledge Graph), 메타데이터(Metadata), 운영 기록(Operational Record)과 같은 기존 지식 소스(Knowledge Source)에 연결하여 학습 주석을 생성한다. 예를 들어, 유지보수 이력(Maintenance History)은 장비 고장 예측(Equipment Failure Prediction)을 위한 근사 레이블(Approximate Label)을 제공할 수 있으며, 제품 설명(Product Description)은 문서 분류(Document Classification)를 지원할 수 있다. 이러한 연관 관계가 완벽하지 않더라도 모든 데이터를 수동으로 주석 처리하지 않고 대규모 데이터셋을 구축할 수 있다.

다중 인스턴스 학습(Multiple Instance Learning)은 약한 지도 정보를 활용하는 또 다른 메커니즘이다. 학습 샘플은 백(Bag)이라고 불리는 그룹으로 구성되며, 개별 인스턴스(Instance)가 아닌 전체 그룹에 주석이 할당된다. 결함 검출(Defect Detection)에서는 여러 이미지 중 적어도 하나에 이상 현상(Abnormality)이 포함되어 있을 경우 해당 이미지 그룹 전체에 결함 레이블(Defect Label)을 지정할 수 있다. 모델은 사용 가능한 그룹 수준 지도(Group-Level Supervision)를 충족하면서 관련 인스턴스를 식별하는 방법을 학습한다.

현대의 딥러닝 아키텍처(Deep Learning Architecture)는 신뢰할 수 있는 주석과 불확실한 레이블을 결합하는 특수한 학습 목적함수(Training Objective)를 통해 약한 지도학습을 통합할 수 있다. 신뢰도 가중 손실함수(Confidence-Weighted Loss Function)는 잠재적으로 부정확한 지도 신호의 영향을 감소시키며, 확률적 목표값(Probabilistic Target)은 최적화 과정에서 불확실성을 유지한다. 강건한 손실함수(Robust Loss Function)와 정규화 기법(Regularization Technique)은 신경망(Neural Network)이 주석 오류를 암기하는 경향을 추가적으로 억제할 수 있다.

약한 지도학습은 준지도학습 파이프라인(Semi-Supervised Learning Pipeline)에서 의사 레이블링(Pseudo-Labeling)과 일관성 정규화(Consistency Regularization)를 보완하기도 한다. 학습된 모델이 생성한 예측값은 기존의 비레이블 샘플에 대한 임시 주석으로 활용될 수 있으며, 일관성 제약조건(Consistency Constraint)은 의미 있는 입력 변환(Input Transformation)이 적용되더라도 안정적인 예측을 유지하도록 유도한다. 이러한 메커니즘을 외부의 약한 레이블(Weak Label)과 결합하면 학습 범위(Training Coverage)를 확대할 수 있지만, 잘못된 예측이 기존 오류를 강화할 가능성도 존재한다.

산업 인공지능(Industrial Artificial Intelligence)은 약한 지도학습의 특히 중요한 응용 분야를 제공한다. 제조 시스템(Manufacturing System), 자율 로봇(Autonomous Robot), 예지보전 플랫폼(Predictive Maintenance Platform)은 방대한 운영 데이터셋을 생성하지만 세부적인 주석이 부족한 경우가 많다. 공학적 사양(Engineering Specification), 경보 이력(Alarm History), 검사 결과(Inspection Result), 물리 모델(Physical Model)은 근사적인 지도 신호를 제공하여 결함 인식(Defect Recognition), 이상 탐지(Anomaly Detection), 장비 상태 모니터링(Equipment Condition Monitoring)을 지원할 수 있다.

약한 지도학습은 다양한 장점에도 불구하고 레이블 잡음(Label Noise), 체계적 편향(Systematic Bias), 클래스 불균형(Class Imbalance), 데이터 분포 변화(Distribution Shift)와 관련된 중요한 문제를 발생시킨다. 지도 정보 소스가 상관된 오류(Correlated Error)를 반복적으로 생성하는 경우, 약한 레이블이 지정된 데이터의 양을 증가시키더라도 반드시 모델 성능이 향상되는 것은 아니다. 독립적인 검증 데이터셋(Independent Validation Dataset), 불확실성 보정(Uncertainty Calibration), 정보 소스 신뢰도 분석(Source Reliability Analysis), 인간의 검증(Human Verification)은 모델의 동작을 평가하는 데 여전히 필수적이다.

따라서 약한 지도학습의 효과는 예측 성능(Predictive Performance)과 주석 효율성(Annotation Efficiency)을 모두 고려하여 측정해야 한다. 평가 과정에서는 정밀도(Precision), 재현율(Recall), 일반화 능력(Generalization), 계산 오버헤드(Computational Overhead), 지도 신호를 구축하는 데 필요한 인간의 노력(Human Effort)을 종합적으로 고려해야 한다. 완전 지도학습 기준 모델(Fully Supervised Baseline)과의 비교는 추가적인 약한 레이블 데이터가 실제 배포 환경(Realistic Deployment Environment)에서 의미 있는 성능 향상을 제공하는지 판단하는 데 도움이 된다.

기반 모델(Foundation Model)과 멀티모달 인공지능(Multimodal Artificial Intelligence)이 지속적으로 발전함에 따라 약한 지도학습은 자동화된 데이터셋 생성(Automated Dataset Generation)과 지식 통합(Knowledge Integration)에서 더욱 중요해지고 있다. 사전학습 모델(Pretrained Model), 언어 기반 명령(Language-Based Instruction), 시뮬레이션 환경(Simulation Environment), 교차 모달 관계(Cross-Modal Relationship)는 추가적인 지도 정보를 제공할 수 있다. 핵심적인 목표는 불확실성에 대한 인식(Uncertainty Awareness)과 인간의 감독(Human Oversight)을 유지하면서 불완전하지만 풍부하게 존재하는 지식을 신뢰할 수 있는 학습 신호(Learning Signal)로 변환하는 것이다.

## 04.01 Pseudo Labeling

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

의사 레이블링(Pseudo-Labeling)은 기계학습 모델(Machine Learning Model)이 자체적으로 생성한 예측값이나 다른 모델에서 생성된 예측값을 기반으로 인공 레이블(Artificial Label)을 생성하여 비레이블 데이터(Unlabeled Data)를 활용할 수 있도록 하는 준지도학습(Semi-Supervised Learning) 기법이다. 수동으로 주석이 지정된 데이터셋에만 의존하는 대신, 의사 레이블링은 기존의 비레이블 샘플을 추가적인 학습 샘플(Training Sample)로 변환한다. 이러한 접근 방식은 학습 효율성(Learning Efficiency)을 향상시키고 비용이 많이 드는 인간의 주석(Human Annotation)에 대한 의존도를 감소시킬 수 있다.

의사 레이블링의 기본 원리는 충분히 학습된 모델이 일부 비레이블 샘플에 대해 신뢰할 수 있는 예측값을 생성할 수 있다는 가정에 기반한다. 이러한 예측값은 임시 지도 신호(Provisional Supervisory Signal)로 취급되며 이후의 학습 과정(Training Process)에 통합된다. 유효 학습 데이터셋(Effective Training Dataset)을 확장함으로써 모델은 더욱 대표성 있는 패턴(Representative Pattern)을 발견하고 이전에 관찰하지 못한 데이터에 대한 일반화 능력(Generalization Capability)을 향상시킬 수 있다.

일반적인 의사 레이블링 파이프라인(Pseudo-Labeling Pipeline)은 비교적 적은 수의 정확하게 레이블이 지정된 샘플을 활용한 지도학습(Supervised Learning)으로 시작된다. 학습된 모델은 더욱 큰 규모의 비레이블 데이터를 처리하고 각 샘플에 대한 예측값을 생성한다. 사전에 정의된 신뢰성 기준(Reliability Criteria)을 충족하는 예측값은 의사 레이블(Pseudo-Label)로 선택되어 기존 레이블 데이터셋(Labeled Dataset)과 결합된다. 이후 모델은 확장된 학습 샘플 집합을 활용하여 재학습(Retraining) 또는 미세조정(Fine-Tuning)을 수행한다.

신뢰도 추정(Confidence Estimation)은 의사 레이블의 신뢰성(Reliability)을 결정하는 데 핵심적인 역할을 수행한다. 분류 모델(Classification Model)은 일반적으로 각 목표 클래스(Target Class)에 대한 예측 가능성을 나타내는 확률 분포(Probability Distribution)를 생성한다. 최대 예측 확률(Maximum Predicted Probability)이 사전에 정의된 신뢰도 임계값(Confidence Threshold)을 초과하면 해당 클래스를 의사 레이블로 채택할 수 있다. 충분한 신뢰도를 확보하지 못한 예측값은 일반적으로 학습 과정에서 제외되거나 상대적으로 낮은 중요도가 부여된다.

적절한 신뢰도 임계값(Confidence Threshold)의 선택은 의사 레이블링의 효과에 상당한 영향을 미친다. 높은 임계값은 일반적으로 잘못된 의사 레이블의 수를 감소시키지만 유용한 정보를 포함하는 많은 학습 샘플을 제외할 수 있다. 낮은 임계값은 데이터셋의 포괄 범위(Dataset Coverage)를 확대하지만 상당한 레이블 잡음(Label Noise)을 유발할 가능성이 있다. 적응형 임계값 설정 전략(Adaptive Thresholding Strategy)은 모델 성능(Model Performance), 클래스 분포(Class Distribution), 학습 진행 상태(Training Progress)에 따라 이러한 상충하는 목표 사이의 균형을 유지하고자 한다.

의사 레이블은 경성 레이블(Hard Label) 또는 연성 레이블(Soft Label)로 표현될 수 있다. 경성 의사 레이블링(Hard Pseudo-Labeling)은 선택된 각 샘플에 하나의 예측 클래스(Predicted Class)를 할당하고 해당 예측값을 기존의 일반적인 주석과 유사하게 취급한다. 연성 의사 레이블링(Soft Pseudo-Labeling)은 여러 클래스에 대한 예측 확률 분포(Predicted Probability Distribution)를 유지한다. 연성 레이블은 모델 불확실성(Model Uncertainty)과 대안 클래스(Alternative Class) 사이의 관계에 관한 정보를 보존하여 최적화(Optimization) 과정에서 더욱 풍부한 지도 신호를 제공할 수 있다.

의사 레이블링의 수학적 기반(Mathematical Foundation)은 지도학습 목적함수(Supervised Learning Objective)와 의사 지도학습 목적함수(Pseudo-Supervised Learning Objective)를 결합하는 것이다. 지도학습 손실(Supervised Loss)은 검증된 주석을 기준으로 예측 오류(Prediction Error)를 측정하며, 의사 지도학습 손실(Pseudo-Supervised Loss)은 자동으로 생성된 레이블을 기준으로 예측값을 평가한다. 가중 계수(Weighting Coefficient)는 이러한 목적함수들의 상대적인 기여도를 결정한다. 학습 과정에서 생성된 의사 레이블의 신뢰성이 향상됨에 따라 해당 계수를 점진적으로 증가시킬 수 있다.

반복적 의사 레이블링(Iterative Pseudo-Labeling)은 점진적으로 개선되는 모델이 생성한 예측값을 활용하여 학습 데이터셋을 반복적으로 갱신한다. 각 학습 주기(Training Cycle)가 완료되면 모델은 비레이블 샘플을 재평가하고 의사 레이블 할당(Pseudo-Label Assignment)을 위한 추가 후보를 식별한다. 새로운 예측값을 확보하면 이전에 생성된 레이블도 수정할 수 있다. 이러한 반복 과정(Iterative Process)은 학습 범위(Training Coverage)를 확대할 수 있지만 초기 예측값에 체계적 오류(Systematic Error)가 포함되어 있는 경우 성능 향상이 보장되지는 않는다.

교사-학생 아키텍처(Teacher-Student Architecture)는 현대 딥러닝 시스템(Deep Learning System)에서 의사 레이블링을 구현하기 위한 중요한 프레임워크(Framework)를 제공한다. 교사 모델(Teacher Model)은 비레이블 샘플에 대한 의사 레이블을 생성하며, 학생 모델(Student Model)은 검증된 주석과 교사 모델이 생성한 예측값을 모두 활용하여 학습한다. 교사 모델은 별도로 사전학습된 모델(Pretrained Model)이거나 학생 모델을 갱신한 형태일 수 있다. 학생 모델 매개변수(Parameter)의 지수 이동 평균(Exponential Moving Average)을 활용하면 더욱 안정적인 교사 모델의 예측값을 생성하는 데 도움이 된다.

의사 레이블링과 관련된 주요 문제 중 하나는 확증 편향(Confirmation Bias)으로, 모델이 이후의 학습 과정에서 자체적으로 생성한 잘못된 예측값을 강화하는 현상을 의미한다. 잘못된 의사 레이블은 학습된 표현(Learned Representation)에 점진적으로 내재화되어 예측 성능(Predictive Performance)의 체계적인 저하를 유발할 수 있다. 신뢰도 필터링(Confidence Filtering), 불확실성 추정(Uncertainty Estimation), 앙상블 예측(Ensemble Prediction), 주기적인 인간의 검증(Human Verification)은 이러한 오류의 누적을 감소시키는 데 도움이 된다.

클래스 불균형(Class Imbalance)은 모델이 빈번하게 나타나는 클래스에 대해 상대적으로 높은 신뢰도의 예측값을 생성하는 경향이 있기 때문에 추가적인 어려움을 발생시킨다. 결과적으로 의사 레이블링은 소수 클래스(Minority Class)를 충분히 고려하지 못하면서 다수 클래스(Majority Class)를 불균형하게 확장할 수 있다. 클래스별 신뢰도 임계값(Class-Specific Confidence Threshold), 분포 정렬(Distribution Alignment), 균형 샘플링(Balanced Sampling), 적응형 손실 가중치(Adaptive Loss Weighting)는 더욱 대표성 있는 학습 데이터 분포(Training Distribution)를 유지하고 과소 대표된 범주(Underrepresented Category)에 대한 인식 성능을 향상시키는 데 도움이 된다.

의사 레이블링은 일관성 정규화(Consistency Regularization) 및 데이터 증강(Data Augmentation)과 빈번하게 결합된다. 픽스매치(FixMatch)와 같은 기법은 약한 데이터 증강(Weak Augmentation)이 적용된 비레이블 샘플로부터 의사 레이블을 생성하고, 강한 데이터 증강(Strong Augmentation)이 적용된 상황에서도 동일한 예측값을 재현하도록 모델을 학습시킨다. 이러한 접근 방식은 비레이블 데이터를 활용하는 동시에 예측 안정성(Prediction Stability)을 향상시키도록 유도한다. 그 효과는 적용된 변환(Transformation)이 원본 샘플의 의미적 정보(Semantic Meaning)를 보존하는지에 따라 달라진다.

의사 레이블링의 산업적 응용(Industrial Application)에는 시각 검사(Visual Inspection), 자율주행(Autonomous Driving), 로봇 인지(Robotic Perception), 의료 영상 분석(Medical Image Analysis), 예지보전(Predictive Maintenance) 등이 포함된다. 이러한 환경에서는 방대한 데이터셋이 생성되지만 충분한 전문가 주석(Expert Annotation)을 확보하지 못하는 경우가 많다. 자동으로 생성된 레이블(Automatically Generated Label)은 실제 운영 환경에 배포(Operational Deployment)하기 전에 신뢰성이 독립적으로 검증된다는 전제하에 객체 검출(Object Detection), 의미론적 분할(Semantic Segmentation), 결함 분류(Defect Classification), 장비 상태 인식(Equipment Condition Recognition)을 지원할 수 있다.

의사 레이블링의 효과는 독립적으로 주석이 지정된 검증 데이터셋(Validation Dataset)과 테스트 데이터셋(Test Dataset)을 활용하여 평가해야 한다. 관련 평가 지표(Evaluation Metric)에는 예측 정확도(Predictive Accuracy), 정밀도(Precision), 재현율(Recall), 의사 레이블의 정확성(Pseudo-Label Correctness), 채택률(Acceptance Rate), 클래스 포괄 범위(Class Coverage), 주석 비용 절감(Annotation Cost Reduction)이 포함된다. 또한 익숙하지 않은 샘플에 대해 겉보기에는 높은 신뢰도를 나타내면서도 잘못된 예측값이 생성될 수 있으므로, 레이블 데이터셋과 비레이블 데이터셋 사이의 데이터 분포 변화(Distribution Shift)도 검토해야 한다.

기반 모델(Foundation Model)과 멀티모달 학습 시스템(Multimodal Learning System)이 지속적으로 발전함에 따라 의사 레이블링은 기존의 분류(Classification) 작업을 넘어 복잡한 인지(Perception) 및 추론(Reasoning) 작업으로 확장되고 있다. 비전-언어 모델(Vision-Language Model), 사전학습 신경망(Pretrained Neural Network), 교차 모달 예측 시스템(Cross-Modal Prediction System)은 대규모 데이터셋에 대한 의미론적 주석(Semantic Annotation)을 생성할 수 있다. 장기적인 목표는 신뢰성(Reliability), 불확실성에 대한 인식(Uncertainty Awareness), 인간의 감독(Human Oversight)을 유지하면서 비레이블 정보를 지속적으로 활용할 수 있는 확장 가능한 학습 파이프라인(Scalable Learning Pipeline)을 구축하는 것이다.

## 04.02 Consistency Regularization

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

일관성 정규화(Consistency Regularization)는 입력 데이터(Input Data) 또는 내부 표현(Internal Representation)에 의미 있는 교란(Perturbation)이 발생하더라도 기계학습 모델(Machine Learning Model)이 안정적인 예측값을 생성하도록 유도하는 준지도학습(Semi-Supervised Learning)의 핵심 기법이다. 기본적인 가정은 샘플의 의미적 정보(Semantic Meaning)를 보존하는 작은 변형이 예측 출력값(Predicted Output)을 크게 변화시키지 않아야 한다는 것이다. 이러한 원리는 모델이 비레이블 데이터(Unlabeled Data)로부터 유용한 학습 신호(Learning Signal)를 추출할 수 있도록 한다.

일관성 정규화의 이론적 기반(Theoretical Foundation)은 기계학습의 평활성 가정(Smoothness Assumption)과 밀접한 관련이 있다. 이러한 가정에 따르면 데이터 분포(Data Distribution) 내의 의미 있는 영역에서 서로 가까이 위치한 샘플들은 일반적으로 유사한 예측값을 가져야 한다. 일관성 정규화는 국소적으로 평활한 예측 함수(Locally Smooth Prediction Function)를 형성하도록 유도함으로써 더욱 신뢰할 수 있는 결정 경계(Decision Boundary)를 구축하고, 사용 가능한 레이블 샘플을 넘어 일반화 능력(Generalization Capability)을 향상시키는 데 도움이 된다.

기존의 지도학습(Supervised Learning)은 모델 출력값(Model Output)과 검증된 목표 레이블(Target Label) 사이의 예측 오류(Prediction Error)를 최소화한다. 일관성 정규화는 서로 다른 교란 조건에서 생성된 예측값 사이의 불일치(Discrepancy)를 측정하는 추가적인 학습 목적함수(Learning Objective)를 도입한다. 이러한 목적함수는 반드시 실제 정답 주석(Ground-Truth Annotation)을 요구하지 않으므로, 비레이블 샘플이 최적화 과정(Optimization Process)에 직접적으로 기여할 수 있도록 하면서 기존의 지도학습을 보완한다.

일관성 정규화의 수학적 정식화(Mathematical Formulation)는 일반적으로 지도학습 손실(Supervised Loss)과 비지도 일관성 손실(Unsupervised Consistency Loss)을 결합한다. 지도학습 구성요소는 알려진 레이블을 기준으로 예측 정확도(Prediction Accuracy)를 측정하며, 일관성 구성요소는 동일한 샘플에 서로 다른 교란을 적용하여 생성된 예측값 사이의 차이에 페널티(Penalty)를 부여한다. 가중 계수(Weighting Coefficient)는 이러한 목적함수들의 상대적인 중요도를 제어하며, 전체 학습 과정에서 동적으로 조정될 수 있다.

입력 교란(Input Perturbation)은 일관성 정규화를 구현하기 위해 가장 널리 사용되는 메커니즘 중 하나이다. 이미지에는 자르기(Cropping), 회전(Rotation), 색상 조정(Color Adjustment), 잡음 주입(Noise Injection) 등이 적용될 수 있으며, 오디오 신호(Audio Signal)에는 시간 이동(Temporal Shifting)이나 제어된 주파수 변형(Frequency Modification)이 적용될 수 있다. 이러한 변환은 모델이 원본 데이터에 포함된 피상적이거나 불안정한 특징(Superficial or Unstable Feature)에 지나치게 의존하지 않고 본질적인 의미적 특성(Essential Semantic Characteristic)을 인식하도록 유도한다.

모델 교란(Model Perturbation)은 동일한 입력 샘플로부터 다양한 예측값을 생성하기 위한 대안적인 메커니즘을 제공한다. 드롭아웃(Dropout), 확률적 깊이(Stochastic Depth), 매개변수 교란(Parameter Perturbation)과 같은 기법은 신경망 연산(Neural Network Computation)에 제어된 무작위성(Controlled Randomness)을 도입한다. 일관성 제약조건(Consistency Constraint)은 이러한 내부적인 변화에도 불구하고 예측값이 안정적으로 유지되도록 유도한다. 이러한 접근 방식은 개별 신경망 구성요소(Network Component)에 대한 민감도를 감소시키고 학습된 표현(Learned Representation)의 강건성(Robustness)을 향상시킬 수 있다.

적절한 일관성 손실함수(Consistency Loss Function)의 선택은 학습 동작(Training Behavior)에 상당한 영향을 미친다. 평균제곱오차(Mean Squared Error)는 예측 확률 분포(Predicted Probability Distribution) 사이의 수치적 차이를 측정하며, 쿨백-라이블러 발산(Kullback-Leibler Divergence)은 확률 분포 사이의 불일치를 측정한다. 교차 엔트로피(Cross-Entropy)는 고정된 목표 예측값(Target Prediction)과의 일치성을 강제하는 데에도 활용될 수 있다. 적절한 수학적 정식화는 예측 작업(Prediction Task), 목표 표현(Target Representation), 지도 신호(Supervisory Signal)의 신뢰성에 따라 달라진다.

파이 모델(Pi Model)은 일관성 정규화를 신경망에 적용한 초기 구현 방식 중 하나이다. 동일한 입력 샘플에 독립적인 확률적 교란(Stochastic Perturbation)을 적용하여 여러 차례 처리하고, 그 결과로 생성된 예측값들이 서로 일치하도록 유도한다. 지도 분류(Supervised Classification)와 예측 일관성(Prediction Consistency)을 통합함으로써 모델은 레이블 샘플(Labeled Sample)과 비레이블 샘플(Unlabeled Sample)을 모두 활용할 수 있다. 그러나 학습 초기 단계에서 발생하는 불안정한 예측값은 학습 목표값(Learning Target)의 신뢰성을 제한할 수 있다.

시간적 앙상블링(Temporal Ensembling)은 연속적인 학습 에포크(Training Epoch) 동안 생성된 과거 예측값(Historical Prediction)을 누적함으로써 일관성 정규화를 확장한다. 현재 모델에서 생성된 예측값에만 의존하는 대신, 알고리즘은 지수 평균화(Exponential Averaging)를 통해 더욱 안정적인 목표 분포(Target Distribution)를 구축한다. 이러한 메커니즘은 일시적인 예측 변동(Prediction Fluctuation)의 영향을 감소시키고 더욱 평활한 지도 신호를 제공하지만, 예측값을 저장하기 위해 추가적인 메모리 요구사항(Memory Requirement)이 발생한다.

평균 교사 프레임워크(Mean Teacher Framework)는 별도의 학생 모델(Student Model)과 교사 모델(Teacher Model)을 유지함으로써 목표값의 안정성(Target Stability)을 향상시킨다. 학생 모델은 경사 기반 학습(Gradient-Based Learning)을 통해 최적화되며, 교사 모델의 매개변수는 학생 모델 매개변수의 지수 이동 평균(Exponential Moving Average)을 활용하여 갱신된다. 서로 다른 교란 조건에서 생성된 두 모델의 예측값 사이에 일관성이 강제된다. 이러한 아키텍처(Architecture)는 모든 학습 샘플에 대한 과거 예측값을 유지하지 않고도 더욱 신뢰할 수 있는 학습 목표값을 제공할 수 있다.

가상 적대적 학습(Virtual Adversarial Training)은 제한된 국소 영역(Restricted Neighborhood) 내에서 모델의 예측 확률 분포 변화를 최대화하도록 정교하게 구성된 교란을 도입한다. 이후 모델은 이러한 교란에 저항하고 일관된 예측값을 유지하도록 최적화된다. 일반적인 무작위 잡음 주입(Random Noise Injection)과 달리, 이러한 기법은 국소적인 예측 민감도(Local Prediction Sensitivity)가 가장 높은 방향을 대상으로 한다. 이를 통해 더욱 평활한 결정 함수(Decision Function)를 형성하고 관측된 샘플 주변에서 모델의 강건성을 향상시키도록 유도한다.

현대의 준지도학습 프레임워크(Semi-Supervised Learning Framework)는 일관성 정규화와 의사 레이블링(Pseudo-Labeling)을 빈번하게 결합한다. 픽스매치(FixMatch)는 약한 데이터 증강(Weak Augmentation)이 적용된 샘플로부터 높은 신뢰도의 의사 레이블(Pseudo-Label)을 생성하고, 강한 데이터 증강(Strong Augmentation)이 적용된 조건에서도 모델이 이러한 레이블을 재현하도록 요구한다. 이러한 통합 방식은 예측 신뢰성(Prediction Reliability)과 변환 불변성(Transformation Invariance)을 결합하여 비레이블 데이터를 효과적으로 활용할 수 있도록 한다. 신뢰도 필터링(Confidence Filtering)은 학습 과정에서 신뢰할 수 없는 목표값의 영향을 제한하는 데 도움이 된다.

일관성 정규화의 중요한 과제 중 하나는 작업 관련 정보(Task-Relevant Information)를 보존하는 교란을 선택하는 것이다. 지나치게 강한 변환은 본질적인 특징(Essential Feature)을 제거하거나 올바른 목표 레이블을 변경할 수 있다. 객체 검출(Object Detection)과 의미론적 분할(Semantic Segmentation)과 같은 공간적 예측 작업(Spatial Prediction Task)에서는 기하학적 변환(Geometric Transformation)에 대응하여 목표 좌표(Target Coordinate)를 조정해야 할 수 있다. 따라서 일관성은 무조건적인 출력 일치(Output Agreement)가 아니라 적절한 불변성(Invariance) 또는 등변성(Equivariance)을 반영해야 한다.

일관성 정규화의 산업적 응용(Industrial Application)에는 자율주행(Autonomous Driving), 로봇 인지(Robotic Perception), 시각 검사(Visual Inspection), 의료 영상(Medical Imaging), 예지보전(Predictive Maintenance) 등이 포함된다. 이러한 환경에서는 조명(Illumination), 센서 잡음(Sensor Noise), 관측 각도(Viewing Angle), 운영 조건(Operating Condition)의 변화가 빈번하게 발생한다. 신중하게 설계된 일관성 제약조건은 실제 환경 변화(Environmental Variation)에 대한 예측 안정성(Prediction Stability)을 향상시키는 동시에 대규모 수동 주석(Manual Annotation)에 대한 의존도를 감소시키고 더욱 신뢰할 수 있는 시스템 배포(Deployment)를 지원할 수 있다.

일관성 정규화의 효과는 독립적인 검증(Independent Validation), 강건성 테스트(Robustness Testing), 지도학습 기준 모델(Supervised Learning Baseline)과의 비교를 통해 평가해야 한다. 과도한 일관성 제약조건은 특히 데이터 분포 변화(Distribution Shift)가 발생하는 상황에서 잘못된 예측값을 강화하거나 유용한 정보가 부족한 출력값(Uninformative Output)을 생성할 수 있다. 기반 모델(Foundation Model)과 멀티모달 시스템(Multimodal System)이 발전함에 따라 일관성 정규화는 의미 있는 표현(Meaningful Representation)과 신뢰할 수 있는 예측값을 유지하면서 비레이블 정보를 활용할 수 있는 확장 가능한 메커니즘(Scalable Mechanism)을 제공한다.

## 04.03 Graph Based SSL

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

그래프 기반 준지도학습(Graph-Based Semi-Supervised Learning, Graph-Based SSL)은 레이블 샘플(Labeled Sample)과 비레이블 샘플(Unlabeled Sample) 사이의 관계를 활용하여 예측 성능(Predictive Performance)을 향상시키는 기계학습(Machine Learning) 접근 방식이다. 개별 관측값을 독립적인 개체로 취급하는 대신, 이러한 패러다임은 데이터를 그래프 구조(Graph Structure) 내에서 상호 연결된 노드(Node)로 표현한다. 노드 사이의 관계는 지식 전파(Knowledge Propagation)와 일반화(Generalization)를 지원하는 추가적인 지도 정보(Supervisory Information)를 제공한다.

그래프 기반 준지도학습의 기본 원리는 강하게 연결되어 있거나 통계적으로 유사한 샘플들이 서로 관련된 의미적 특성(Semantic Characteristic)을 공유할 가능성이 높다는 가정에 기반한다. 이러한 원리는 일반적으로 평활성 가정(Smoothness Assumption) 및 매니폴드 가정(Manifold Assumption)과 관련된다. 그래프 기반 기법(Graph-Based Method)은 데이터에 내재된 기하학적 구조(Geometric Structure)를 활용함으로써 기존의 비레이블 관측값에 대한 의미 있는 레이블을 추론할 수 있다.

그래프 표현(Graph Representation)은 노드(Node)와 에지(Edge)로 구성되며, 노드는 개별 데이터 샘플을 나타내고 에지는 노드 사이의 관계를 설명한다. 응용 분야에 따라 노드는 이미지(Image), 문서(Document), 센서 측정값(Sensor Measurement), 사용자(User), 물리적 객체(Physical Object)를 나타낼 수 있다. 에지는 특징 유사도(Feature Similarity), 공간적 근접성(Spatial Proximity), 시간적 관계(Temporal Relationship), 의미적 연관성(Semantic Association)을 표현할 수 있다. 에지 가중치(Edge Weight)는 이러한 관계의 강도 또는 중요도를 정량화한다.

그래프 구축(Graph Construction)은 그래프의 품질이 정보 전파(Information Propagation)의 효과에 직접적인 영향을 미치기 때문에 그래프 기반 준지도학습에서 매우 중요한 단계이다. 일반적인 그래프 구축 기법에는 K-최근접 이웃 그래프(K-Nearest Neighbor Graph), 반경 기반 이웃 그래프(Radius-Based Neighborhood Graph), 유사도 가중 그래프(Similarity-Weighted Graph)가 포함된다. 유클리드 거리(Euclidean Distance)와 코사인 유사도(Cosine Similarity) 같은 거리 및 유사도 측정 지표는 샘플 사이의 의미 있는 관계를 식별하는 데 빈번하게 사용된다.

인접 행렬(Adjacency Matrix)은 그래프 노드 사이의 연결성(Connectivity)을 수학적으로 표현한다. 행렬의 각 원소(Matrix Element)는 두 노드 사이에 관계가 존재하는지를 나타내며, 해당 에지의 가중치를 포함할 수도 있다. 차수 행렬(Degree Matrix)은 각 노드와 연결된 전체 에지 가중치의 합을 나타낸다. 이러한 행렬들은 그래프의 구조적 특성(Structural Property)을 표현하는 그래프 라플라시안(Graph Laplacian)을 구축하는 데 활용된다.

그래프 라플라시안 정규화(Graph Laplacian Regularization)는 인접 노드 사이의 관계가 의미 있는 의미론적 유사성(Semantic Similarity)을 나타낼 때 해당 노드들이 유사한 예측값을 생성하도록 유도한다. 학습 목적함수(Learning Objective)는 일반적으로 지도학습 예측 오류(Supervised Prediction Error)와 그래프 기반 평활성 페널티(Graph-Based Smoothness Penalty)를 결합한다. 이러한 목적함수를 최소화함으로써 모델은 알려진 레이블을 보존하는 동시에 데이터 매니폴드(Data Manifold) 내에서 서로 연결된 영역에 대해 일관된 예측값을 생성하도록 유도된다.

레이블 전파(Label Propagation)는 그래프 기반 준지도학습에서 사용되는 대표적인 고전적 알고리즘(Classical Algorithm) 중 하나이다. 초기에는 검증된 레이블(Verified Label)이 제한된 일부 그래프 노드에 할당되며, 나머지 노드들은 비레이블 상태로 유지된다. 이후 레이블 정보(Label Information)는 그래프 연결의 가중치에 따라 반복적으로 전파된다. 이러한 반복적 전파(Iterative Propagation)를 통해 비레이블 노드는 자신이 속할 가능성이 있는 클래스에 대해 점차 더 많은 정보를 반영하는 클래스 소속도 추정값(Class Membership Estimate)을 확보하게 된다.

레이블 확산(Label Spreading)은 정규화된 그래프 구조(Normalized Graph Structure)를 도입하고 최적화(Optimization) 과정에서 초기 레이블 할당(Initial Label Assignment)을 조정할 수 있도록 함으로써 기존의 레이블 전파를 확장한다. 모든 초기 레이블을 엄격하게 유지하는 접근 방식과 달리, 레이블 확산은 기존 지도 정보와 이웃 관계(Neighborhood Relationship) 사이의 균형을 유지할 수 있다. 이러한 유연성(Flexibility)은 사용 가능한 레이블에 잡음(Noise), 불확실성(Uncertainty), 경미한 불일치(Inconsistency)가 포함된 경우 모델의 강건성(Robustness)을 향상시킬 수 있다.

그래프 신경망(Graph Neural Network, GNN)은 그래프 구조와 학습 가능한 신경망 아키텍처(Trainable Neural Architecture)를 통합함으로써 그래프 기반 준지도학습의 역량을 크게 확장하였다. 이러한 신경망은 단순히 레이블 정보만을 전파하는 대신, 연속적인 연산 계층(Computational Layer)을 통해 노드 특징(Node Feature)을 전파하고 변환한다. 그 결과로 생성되는 표현(Representation)은 개별 노드의 특성과 인접 노드(Neighboring Node)로부터 획득한 문맥 정보(Contextual Information)를 모두 포함한다.

그래프 합성곱 신경망(Graph Convolutional Network, GCN)은 개별 노드의 특징과 인접 노드로부터 획득한 정보를 결합하여 이웃 정보 집계(Neighborhood Aggregation)를 수행한다. 준지도학습 과정에서 분류 손실(Classification Loss)은 일반적으로 레이블이 지정된 노드를 활용하여 계산되며, 비레이블 노드는 그래프 기반 메시지 전달(Graph-Based Message Passing)을 통해 학습에 기여한다. 이러한 메커니즘은 모든 관측값에 명시적인 주석(Explicit Annotation)을 지정하지 않고도 지도 정보가 전체 그래프의 표현 학습(Representation Learning)에 영향을 미칠 수 있도록 한다.

그래프 어텐션 신경망(Graph Attention Network, GAT)은 정보 집계(Information Aggregation) 과정에서 인접 노드의 상대적 중요도를 결정하는 적응형 어텐션 메커니즘(Adaptive Attention Mechanism)을 도입한다. 모든 그래프 연결에 고정된 중요도를 할당하는 대신, 이러한 아키텍처는 관계별 어텐션 가중치(Relationship-Specific Attention Weight)를 학습한다. 이러한 역량은 그래프의 이웃 영역에 이질적인 정보(Heterogeneous Information), 관련성이 낮은 연결(Irrelevant Connection), 다양한 수준의 의미론적 유사성이 포함된 경우 표현 학습 성능을 향상시킬 수 있다.

그래프 기반 준지도학습은 전이적 학습(Transductive Learning) 또는 귀납적 학습(Inductive Learning) 환경에서 수행될 수 있다. 전이적 학습은 사용 가능한 그래프에 이미 포함된 비레이블 노드에 대한 레이블 예측에 중점을 둔다. 귀납적 학습은 이전에 관찰하지 못한 새로운 노드(Unseen Node) 또는 완전히 새로운 그래프(New Graph)를 처리할 수 있는 일반화 가능한 집계 함수(Generalizable Aggregation Function)를 개발한다. 귀납적 접근 방식은 동적이고 지속적으로 변화하는 환경(Dynamic and Continuously Evolving Environment)에서 특히 유용하다.

그래프 기반 준지도학습은 다양한 장점에도 불구하고 그래프 구축 품질(Graph Construction Quality), 계산 확장성(Computational Scalability), 부적절한 정보 전파(Inappropriate Information Propagation)와 관련된 문제에 직면한다. 잘못된 연결은 오해를 유발하는 지도 신호(Misleading Supervisory Signal)를 전파할 수 있으며, 과도한 메시지 전달은 과도 평활화(Over-Smoothing)를 발생시킬 수 있다. 과도 평활화는 연속적인 신경망 계층을 거치면서 노드 표현이 점차 서로 유사해져 노드 간 판별 능력(Discriminative Capability)이 감소하는 현상을 의미한다.

그래프 기반 준지도학습의 산업적 응용(Industrial Application)에는 로봇 인지(Robotic Perception), 자율주행 및 항법(Autonomous Navigation), 제조 검사(Manufacturing Inspection), 예지보전(Predictive Maintenance), 산업 네트워크 모니터링(Industrial Network Monitoring) 등이 포함된다. 장비 사이의 물리적 관계(Physical Relationship), 객체 사이의 공간적 연결(Spatial Connection), 센서 관측값 사이의 시간적 의존성(Temporal Dependency)은 그래프 구조로 표현될 수 있다. 이러한 관계는 검증된 주석이 제한적인 상황에서 추가적인 학습 신호(Learning Signal)를 제공한다.

현대의 그래프 기반 학습 프레임워크(Graph-Based Learning Framework)는 사전학습 표현(Pretrained Representation), 의사 레이블링(Pseudo-Labeling), 일관성 정규화(Consistency Regularization), 멀티모달 정보(Multimodal Information)를 점차 통합하고 있다. 고품질 임베딩(High-Quality Embedding)은 그래프 구축의 품질을 향상시킬 수 있으며, 신뢰도 인식 기반 전파(Confidence-Aware Propagation)는 신뢰할 수 없는 예측값의 영향을 감소시킬 수 있다. 그럼에도 불구하고 그래프 연결성이 반드시 의미적 일관성(Semantic Consistency)이나 정확한 레이블 전파를 보장하지는 않으므로 독립적인 검증(Independent Validation)은 여전히 필수적이다.

그래프 기반 준지도학습의 장기적인 중요성은 구조적 관계(Structural Relationship)를 계산 가능한 학습 자원(Computational Learning Resource)으로 변환하는 능력에 있다. 인공지능 시스템(Artificial Intelligence System)이 상호 연결된 물리적 환경(Physical Environment), 디지털 환경(Digital Environment), 사회적 환경(Social Environment)과 점차 활발하게 상호작용함에 따라 관계 정보(Relational Information)는 기존의 지도학습을 보완하는 중요한 요소가 된다. 미래의 시스템은 확장 가능하고 문맥을 인식하는 지능(Scalable and Context-Aware Intelligence)을 지원하기 위해 적응형 그래프 구축(Adaptive Graph Construction), 신경망 메시지 전달(Neural Message Passing), 기반 모델(Foundation Model)을 결합할 수 있다.

## 04.04 Hybrid Methods

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

준지도학습(Semi-Supervised Learning)에서의 하이브리드 기법(Hybrid Method)은 여러 학습 메커니즘(Learning Mechanism)을 결합하여 레이블 데이터(Labeled Data), 비레이블 데이터(Unlabeled Data), 대체 지도 정보(Alternative Supervisory Information)를 통합된 학습 프레임워크(Unified Training Framework) 내에서 활용하는 접근 방식이다. 단일 학습 전략(Learning Strategy)에만 의존하는 대신, 하이브리드 접근 방식은 상호 보완적인 기법을 통합하여 예측 정확도(Predictive Accuracy), 일반화 능력(Generalization), 강건성(Robustness)을 향상시킨다. 이러한 기법은 신뢰할 수 있는 주석(Annotation)이 제한적이거나 확보 비용이 높은 환경에서 특히 유용하다.

하이브리드 준지도학습(Hybrid Semi-Supervised Learning)의 근본적인 동기는 개별 학습 기법의 한계에서 비롯된다. 의사 레이블링(Pseudo-Labeling)은 잘못된 예측값을 강화할 수 있으며, 일관성 정규화(Consistency Regularization)는 바람직하지 않은 모델 동작(Model Behavior)을 유지할 수 있고, 그래프 기반 학습(Graph-Based Learning)은 부적절한 연결을 통해 잘못된 정보를 전파할 수 있다. 이러한 접근 방식을 결합하면 각각의 약점을 완화하는 동시에 상호 보완적인 지도 정보 소스(Supervisory Information Source)를 활용할 수 있다.

일반적인 하이브리드 학습 프레임워크(Hybrid Learning Framework)는 지도학습 목적함수(Supervised Learning Objective)와 여러 비지도학습 목적함수(Unsupervised Learning Objective) 또는 약한 지도학습 목적함수(Weakly Supervised Learning Objective)를 통합한다. 지도학습 구성요소(Supervised Component)는 입력 샘플(Input Sample)과 검증된 목표 레이블(Verified Target Label) 사이의 신뢰할 수 있는 관계를 형성한다. 추가적인 구성요소는 예측 일관성(Prediction Consistency)을 유도하고 구조적 관계(Structural Relationship)를 활용하며 자동으로 생성된 주석(Automatically Generated Annotation)을 통합한다. 가중 계수(Weighting Coefficient)는 최적화(Optimization) 과정에서 이러한 목적함수들의 상대적인 영향력을 결정한다.

의사 레이블링(Pseudo-Labeling)과 일관성 정규화(Consistency Regularization)의 통합은 가장 널리 채택되는 하이브리드 전략(Hybrid Strategy) 중 하나이다. 의사 레이블링은 비레이블 샘플(Unlabeled Sample)에 대한 임시 목표값(Provisional Target)을 생성하며, 일관성 정규화는 의미 있는 교란(Perturbation)이 적용된 조건에서도 모델이 이러한 목표값을 재현하도록 유도한다. 이러한 결합 방식은 신경망(Neural Network)이 비레이블 데이터를 활용하는 동시에 입력 특성(Input Characteristic)의 변화에도 안정적으로 유지되는 표현(Representation)을 학습할 수 있도록 한다.

믹스매치(MixMatch)는 레이블 추정(Label Guessing), 엔트로피 최소화(Entropy Minimization), 일관성 정규화(Consistency Regularization), 데이터 증강(Data Augmentation)을 결합하는 하이브리드 준지도학습의 대표적인 사례이다. 비레이블 샘플에 여러 형태의 데이터 증강을 적용하여 얻은 예측값을 평균화(Averaging)하고 확률 분포 첨예화(Sharpening)를 수행하여 목표 분포(Target Distribution)를 생성한다. 이후 믹스업(MixUp) 기법은 레이블 샘플과 비레이블 샘플을 혼합하여 더욱 평활한 결정 경계(Decision Boundary)를 형성하고 일반화 능력을 향상시키도록 유도한다.

리믹스매치(ReMixMatch)는 분포 정렬(Distribution Alignment)과 증강 앵커링(Augmentation Anchoring)을 도입하여 믹스매치의 원리를 확장한다. 분포 정렬은 비레이블 샘플에 대한 예측값을 추정된 목표 클래스 분포(Target Class Distribution)에 가까워지도록 조정하며, 증강 앵커링은 서로 다른 데이터 증강이 적용된 입력값에 대해 일관된 예측값을 생성하도록 유도한다. 이러한 메커니즘은 가정된 클래스 분포(Class Distribution)가 적절하다는 전제하에 레이블 데이터가 부족한 환경에서 학습 효율성(Learning Efficiency)을 향상시킬 수 있다.

픽스매치(FixMatch)는 신뢰도 기반 의사 레이블링(Confidence-Based Pseudo-Labeling)과 일관성 정규화를 통합하여 하이브리드 준지도학습을 단순화한다. 모델은 약한 데이터 증강(Weak Augmentation)이 적용된 비레이블 샘플로부터 예측값을 생성하고, 사전에 정의된 신뢰도 임계값(Confidence Threshold)을 초과하는 예측값을 선택한다. 이후 동일한 샘플에 강한 데이터 증강(Strong Augmentation)을 적용한 입력값에 대해 선택된 의사 레이블을 목표값으로 사용하여 학습을 수행한다. 이를 통해 계산 효율성(Computational Efficiency)이 높고 효과적인 학습 프레임워크를 구축할 수 있다.

플렉스매치(FlexMatch)는 커리큘럼 의사 레이블링(Curriculum Pseudo-Labeling)을 통해 신뢰도 기반 하이브리드 학습을 확장한다. 모든 클래스에 동일한 신뢰도 임계값을 적용하는 대신, 이러한 프레임워크는 모델의 학습 진행 상태(Learning Progress)에 따라 클래스별 임계값(Class-Specific Threshold)을 동적으로 조정한다. 이러한 전략은 학습하기 어려운 클래스(Difficult Class)에 속하는 비레이블 샘플의 활용도를 증가시키는 동시에 고정된 신뢰도 임계값(Fixed Confidence Threshold)과 클래스별 불균등한 학습 속도(Uneven Learning Rate)에서 발생하는 한계를 완화할 수 있다.

그래프 기반 하이브리드 기법(Graph-Based Hybrid Method)은 관계 학습(Relational Learning)을 의사 레이블링 및 일관성 제약조건(Consistency Constraint)과 결합한다. 그래프 구조(Graph Structure)는 샘플 사이의 유사성(Similarity)과 의존성(Dependency)을 표현하며, 신경망은 특징 표현(Feature Representation)과 임시 예측값(Provisional Prediction)을 생성한다. 레이블 전파(Label Propagation)는 이웃 정보(Neighborhood Information)를 활용하여 이러한 예측값을 개선할 수 있다. 그러나 잘못된 레이블이 서로 연결된 영역으로 확산되는 것을 방지하기 위해서는 신뢰도 인식 메커니즘(Confidence-Aware Mechanism)이 필요하다.

교사-학생 아키텍처(Teacher-Student Architecture)는 하이브리드 학습을 위한 또 다른 중요한 기반을 제공한다. 교사 모델(Teacher Model)은 사전학습된 지식(Pretrained Knowledge), 과거 매개변수의 평균값(Historical Parameter Average), 앙상블 예측(Ensemble Prediction)을 활용하여 지도 목표값(Supervisory Target)을 생성한다. 학생 모델(Student Model)은 일관성 제약조건을 충족하면서 검증된 주석과 교사 모델이 생성한 목표값을 활용하여 학습한다. 이러한 역할 분리(Role Separation)는 목표값의 안정성(Target Stability)을 향상시키고 신경망 최적화 과정에서 발생하는 일시적인 변동(Temporary Fluctuation)에 대한 민감도를 감소시킬 수 있다.

약한 지도학습(Weak Supervision) 역시 도메인별 규칙(Domain-Specific Rule), 레이블링 함수(Labeling Function), 운영 기록(Operational Record), 물리적 제약조건(Physical Constraint)을 통해 하이브리드 준지도학습에 통합될 수 있다. 이러한 정보 소스는 모델이 생성한 예측값을 보완하는 근사 주석(Approximate Annotation)을 제공한다. 확률적 집계(Probabilistic Aggregation)와 신뢰도 가중 최적화(Confidence-Weighted Optimization)는 서로 상충하는 지도 신호(Conflicting Supervisory Signal)를 관리하는 데 도움이 되며, 특히 개별 정보 소스가 서로 다른 수준의 신뢰성(Reliability)을 나타내는 환경에서 유용하다.

자기지도 표현 학습(Self-Supervised Representation Learning)은 모델이 준지도학습 이전 또는 학습 과정에서 의미 있는 특징(Meaningful Feature)을 획득할 수 있도록 함으로써 하이브리드 기법을 더욱 강화한다. 대조 학습(Contrastive Learning), 마스킹 예측(Masked Prediction), 재구성 목적함수(Reconstruction Objective)는 대규모 비레이블 데이터셋으로부터 구조적 정보(Structural Information)를 추출할 수 있다. 이러한 표현은 의사 레이블 생성(Pseudo-Label Generation), 그래프 구축(Graph Construction), 이후의 작업별 지도 최적화(Task-Specific Supervised Optimization)를 위한 더욱 견고한 기반을 제공한다.

하이브리드 학습의 중요한 과제 중 하나는 전체 학습 과정에서 여러 최적화 목적함수(Optimization Objective) 사이의 균형을 유지하는 것이다. 신뢰할 수 없는 의사 레이블에 지나치게 의존하면 확증 편향(Confirmation Bias)이 발생할 수 있으며, 과도하게 제한적인 일관성 제약조건은 샘플 사이의 유용한 차이점을 억제할 수 있다. 적응형 손실 가중치(Adaptive Loss Weighting), 커리큘럼 학습(Curriculum Learning), 경사 균형화(Gradient Balancing), 불확실성 추정(Uncertainty Estimation)은 상호 보완적인 목적함수들을 조율하고 안정적인 학습 동역학(Training Dynamics)을 유지하는 데 도움이 된다.

하이브리드 준지도학습의 산업적 응용(Industrial Application)에는 자율주행(Autonomous Driving), 로봇 인지(Robotic Perception), 제조 검사(Manufacturing Inspection), 예지보전(Predictive Maintenance), 의료 영상 분석(Medical Image Analysis) 등이 포함된다. 이러한 환경에서는 제한된 전문가 주석(Expert Annotation)과 방대한 센서 데이터(Sensor Data), 공학적 지식(Engineering Knowledge)이 함께 사용되는 경우가 많다. 하이브리드 프레임워크는 이러한 이질적인 정보 소스(Heterogeneous Information Source)를 통합하여 변화하는 운영 조건(Operational Condition)에서 학습 효율성과 적응성(Adaptability)을 향상시킬 수 있다.

하이브리드 기법의 효과는 독립적인 검증(Independent Validation), 절제 연구(Ablation Study), 개별 학습 전략과의 비교를 통해 평가해야 한다. 평가 과정에서는 예측 성능(Predictive Performance), 주석 효율성(Annotation Efficiency), 계산 요구사항(Computational Requirement), 강건성(Robustness), 불확실성 보정(Uncertainty Calibration)을 종합적으로 고려해야 한다. 기반 모델(Foundation Model)과 멀티모달 시스템(Multimodal System)이 지속적으로 발전함에 따라 하이브리드 학습은 신뢰할 수 있고 확장 가능한 인공지능(Scalable Artificial Intelligence)을 유지하면서 다양한 지도 신호를 통합하기 위한 유망한 프레임워크를 제공한다.

## 04.05 Industrial SSL

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

산업용 준지도학습(Industrial Semi-Supervised Learning, Industrial SSL)은 대규모 운영 데이터(Operational Data)를 확보할 수 있지만 정확하게 레이블이 지정된 샘플이 제한적인 실제 산업 환경(Industrial Environment)에 준지도학습(Semi-Supervised Learning) 기법을 적용하는 접근 방식이다. 제조 시설(Manufacturing Facility), 자율 로봇(Autonomous Robot), 운송 시스템(Transportation System), 산업 모니터링 플랫폼(Industrial Monitoring Platform)은 이질적인 데이터(Heterogeneous Data)를 지속적으로 생성하며, 이러한 데이터는 모든 샘플에 대한 수동 주석(Manual Annotation) 없이도 지능형 의사결정(Intelligent Decision-Making)을 지원할 수 있다.

산업용 준지도학습의 근본적인 동기는 신뢰할 수 있는 주석(Annotation)을 확보하는 데 필요한 높은 비용과 복잡성에서 비롯된다. 산업 데이터(Industrial Data)는 전문적인 공학 지식(Engineering Knowledge), 전문 검사(Professional Inspection), 상세한 고장 분석(Failure Analysis)을 요구하는 경우가 많다. 또한 장비 고장(Equipment Failure), 제조 결함(Manufacturing Defect), 위험 운영 조건(Hazardous Operating Condition)과 같은 중요한 사건(Critical Event)은 상대적으로 발생 빈도가 낮기 때문에 균형 잡힌 레이블 데이터셋(Balanced Labeled Dataset)을 구축하기 어렵다.

산업용 준지도학습은 제한된 검증 주석(Verified Annotation)과 대규모 비레이블 운영 데이터(Unlabeled Operational Data)를 결합하여 모델 성능(Model Performance)과 적응성(Adaptability)을 향상시킨다. 레이블 샘플(Labeled Sample)은 관측값(Observation)과 목표 상태(Target Condition) 사이의 초기 관계를 형성하며, 비레이블 샘플(Unlabeled Sample)은 데이터에 내재된 통계적 구조(Statistical Structure)와 운영상의 변동성(Operational Variation)을 드러낸다. 이러한 결합 방식은 서로 다른 장비(Machine), 생산 라인(Production Line), 환경 조건(Environmental Condition)에 대한 일반화 능력(Generalization Capability)을 향상시킬 수 있다.

산업 데이터는 카메라(Camera), 라이다(LiDAR), 열화상 시스템(Thermal Imaging System), 진동 센서(Vibration Sensor), 음향 센서(Acoustic Sensor), 프로그래머블 로직 컨트롤러(Programmable Logic Controller, PLC), 산업 통신 네트워크(Industrial Communication Network)를 포함한 다양한 이질적 정보 소스(Heterogeneous Information Source)로부터 생성되는 경우가 많다. 이러한 정보 소스는 물리적 프로세스(Physical Process)에 대한 상호 보완적인 정보를 수집한다. 준지도학습은 세부적인 주석을 확보할 수 없는 상황에서도 센서 모달리티(Sensor Modality) 사이의 관계를 활용하여 의미 있는 표현(Meaningful Representation)을 학습할 수 있다.

시각적 품질 검사(Visual Quality Inspection)는 산업용 준지도학습의 가장 중요한 응용 분야 중 하나이다. 제조 시스템(Manufacturing System)은 정상 제품(Normal Product)과 간헐적으로 발생하는 결함(Defect)을 포함한 대규모 이미지 데이터셋(Image Dataset)을 생성한다. 검증된 검사 결과(Verified Inspection Result)를 활용하여 초기 학습을 수행한 모델은 추가적인 이미지에 대한 의사 레이블(Pseudo-Label)을 생성할 수 있다. 일관성 정규화(Consistency Regularization)는 조명(Illumination), 관측 각도(Viewing Angle), 표면 특성(Surface Characteristic)의 변화에 대한 인식 안정성(Recognition Stability)을 더욱 향상시킬 수 있다.

산업용 이상 탐지(Industrial Anomaly Detection)는 비정상 운영 조건(Abnormal Operating Condition)이 일반적으로 정상 운영 조건(Normal Operating Condition)보다 발생 빈도가 낮기 때문에 준지도학습을 효과적으로 활용할 수 있다. 모델은 제한된 검증 이상 샘플(Verified Abnormal Sample)을 학습에 통합하면서 대규모 운영 데이터로부터 대표성 있는 패턴(Representative Pattern)을 학습할 수 있다. 표현 학습(Representation Learning), 신뢰도 추정(Confidence Estimation), 약한 지도학습(Weak Supervision)을 결합하면 이전에 관찰하지 못한 결함(Unseen Defect)과 비정상적인 시스템 동작(Unusual System Behavior)에 대한 식별 능력을 향상시킬 수 있다.

예지보전 시스템(Predictive Maintenance System)은 장비 성능 저하(Equipment Degradation), 부품 마모(Component Wear), 새롭게 나타나는 고장 패턴(Emerging Failure Pattern)을 분석하기 위해 준지도학습을 활용한다. 과거 유지보수 기록(Historical Maintenance Record)은 부분적인 지도 정보(Partial Supervisory Information)를 제공하며, 연속적인 센서 측정값(Continuous Sensor Measurement)은 운영 동작(Operational Behavior)의 변화를 수집한다. 모델은 이러한 정보 소스를 결합하여 장비 건전성(Equipment Health)을 추정하고 비정상 상태(Abnormal Condition)를 인식하며, 심각한 고장(Critical Failure)이 발생하기 전에 유지보수 계획(Maintenance Planning)을 수립하도록 지원할 수 있다.

자율 이동 로봇(Autonomous Mobile Robot, AMR)은 환경 데이터(Environmental Data)와 운영 데이터를 지속적으로 수집함으로써 산업용 준지도학습의 이점을 활용할 수 있다. 카메라, 라이다, 관성 센서(Inertial Sensor), 항법 시스템(Navigation System)은 일상적인 임무(Routine Mission)를 수행하는 동안 방대한 관측 데이터를 생성한다. 준지도 인지 모델(Semi-Supervised Perception Model)은 이러한 관측 데이터를 활용하여 수동 주석 요구사항(Manual Annotation Requirement)을 감소시키는 동시에 장애물 인식(Obstacle Recognition), 의미론적 매핑(Semantic Mapping), 지형 분류(Terrain Classification), 환경 이해(Environmental Understanding) 능력을 향상시킬 수 있다.

그래프 기반 준지도학습(Graph-Based Semi-Supervised Learning)은 산업 시스템의 관계를 모델링(Industrial Relationship Modeling)하기 위한 추가적인 기회를 제공한다. 장비, 생산 스테이션(Production Station), 센서, 로봇 시스템(Robotic System)은 산업 그래프(Industrial Graph) 내에서 상호 연결된 노드(Interconnected Node)로 표현될 수 있다. 물리적 연결(Physical Connection), 통신 의존성(Communication Dependency), 운영 유사성(Operational Similarity)은 의미 있는 관계 정보를 제공한다. 그래프 신경망(Graph Neural Network, GNN)은 이러한 구조를 활용하여 고장 진단(Fault Diagnosis)과 분산형 상태 모니터링(Distributed Condition Monitoring)을 지원할 수 있다.

약한 지도학습(Weak Supervision)은 공학적 사양(Engineering Specification), 물리적 제약조건(Physical Constraint), 경보 이력(Alarm History), 운영 규칙(Operational Rule)을 통합함으로써 산업용 준지도학습에서 중요한 역할을 수행한다. 이러한 정보 소스는 레이블이 지정되지 않은 샘플에 대한 근사 레이블(Approximate Label)을 생성할 수 있다. 도메인 지식(Domain Knowledge)과 모델이 생성한 예측값(Model-Generated Prediction)을 결합하면 더욱 풍부한 정보를 포함하는 지도 신호(Supervisory Signal)를 구축하는 데 도움이 된다. 그러나 서로 상충하거나 부정확한 규칙에 대해서는 신중한 신뢰성 평가(Reliability Assessment)가 필요하다.

디지털 트윈(Digital Twin)과 시뮬레이션 환경(Simulation Environment)은 산업용 준지도학습을 위한 상호 보완적인 자원을 제공한다. 장비와 생산 프로세스(Production Process)의 가상 표현(Virtual Representation)은 레이블이 자동으로 할당된 합성 관측값(Synthetic Observation)을 생성할 수 있다. 이러한 합성 데이터셋(Synthetic Dataset)은 제한된 실제 환경의 레이블 샘플(Real-World Labeled Sample) 및 대규모 비레이블 운영 데이터와 결합될 수 있다. 도메인 적응(Domain Adaptation) 기법은 시뮬레이션 환경과 실제 물리적 환경(Physical Environment) 사이의 불일치(Discrepancy)를 감소시키는 데 도움이 된다.

교사-학생 아키텍처(Teacher-Student Architecture)는 효율적인 엣지 배포(Edge Deployment)가 요구되는 산업 응용 분야에서 특히 유용하다. 높은 연산 능력을 갖춘 교사 모델(Teacher Model)은 중앙 집중형 컴퓨팅 인프라(Centralized Computing Infrastructure)를 활용하여 지도 목표값(Supervisory Target)을 생성할 수 있으며, 상대적으로 작은 학생 모델(Student Model)은 검증된 주석과 생성된 예측값을 활용하여 학습한다. 이러한 접근 방식은 준지도학습과 지식 증류(Knowledge Distillation)를 결합하여 컴퓨팅 자원이 제한된 산업용 장치(Resource-Constrained Industrial Device)와 임베디드 로봇 플랫폼(Embedded Robotic Platform)을 지원한다.

산업 시스템 배포(Industrial Deployment)는 데이터 분포 변화(Distribution Shift), 센서 성능 저하(Sensor Degradation), 장비 변경(Equipment Modification), 운영 요구사항(Operational Requirement)의 변화와 관련된 문제를 발생시킨다. 특정 조건에서 학습된 모델은 생산 프로세스나 환경 특성(Environmental Characteristic)이 변화할 때 신뢰성이 저하될 수 있다. 지속적인 모니터링(Continuous Monitoring), 불확실성 추정(Uncertainty Estimation), 선택적 의사 레이블링(Selective Pseudo-Labeling), 제어된 모델 적응(Controlled Model Adaptation)은 신뢰할 수 없는 예측값이 이후의 학습 주기(Learning Cycle)를 오염시키는 것을 방지하기 위해 필요하다.

인간 참여형 학습(Human-in-the-Loop Learning)은 산업용 준지도학습 시스템의 신뢰성을 유지하기 위한 중요한 메커니즘을 제공한다. 낮은 신뢰도(Low Confidence), 상충하는 예측값(Conflicting Prediction), 익숙하지 않은 운영 조건(Unfamiliar Operating Condition)과 관련된 샘플은 전문가 검증(Expert Verification)을 위해 선택될 수 있다. 능동 학습(Active Learning) 전략은 정보 가치가 높은 샘플(Informative Sample)에 대한 주석 작업의 우선순위를 결정하며, 준지도학습은 나머지 비레이블 데이터를 활용함으로써 산업용 모델 개발(Industrial Model Development)의 전반적인 효율성을 향상시킨다.

산업용 준지도학습은 실제 운영 조건(Realistic Operating Condition)을 반영하는 독립적으로 검증된 데이터셋(Independently Verified Dataset)을 활용하여 평가해야 한다. 평가 과정에서는 예측 정확도(Predictive Accuracy), 결함 검출 재현율(Defect Recall), 오경보율(False Alarm Rate), 주석 효율성(Annotation Efficiency), 연산 지연시간(Computational Latency), 데이터 분포 변화에 대한 강건성(Robustness)을 종합적으로 고려해야 한다. 안전 필수 응용 분야(Safety-Critical Application)에서는 실제 배포 이전에 엄격한 검증(Rigorous Validation), 추적 가능한 모델 갱신(Traceable Model Update), 적절한 운영 안전장치(Operational Safeguard)가 추가적으로 요구된다.

산업 인공지능(Industrial Artificial Intelligence)이 자율형 공장(Autonomous Factory), 지능형 로봇공학(Intelligent Robotics), 상호 연결된 사이버 물리 시스템(Interconnected Cyber-Physical System, CPS)으로 발전함에 따라 준지도학습은 확장 가능한 지능(Scalable Intelligence)을 구현하는 데 더욱 중요한 역할을 수행하게 될 것이다. 기반 모델(Foundation Model), 멀티모달 표현(Multimodal Representation), 디지털 트윈(Digital Twin), 지속 학습 파이프라인(Continuous Learning Pipeline)은 신뢰성(Reliability), 안전성(Safety), 인간의 감독(Human Oversight)을 유지하면서 축적된 운영 데이터를 재사용 가능한 지식(Reusable Knowledge)으로 변환하는 데 기여할 수 있다.
