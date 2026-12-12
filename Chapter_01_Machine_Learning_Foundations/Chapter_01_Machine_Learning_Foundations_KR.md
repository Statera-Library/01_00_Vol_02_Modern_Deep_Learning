**Volume 00.02. Modern Deep Learning**

# 01. Machine Learning Foundations

## 01.00 Statistical Learning

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

통계적 학습(Statistical Learning)은 수학적 및 통계적 방법(Mathematical and Statistical Methods)을 통해 관측 데이터(Observed Data)에 내재된 의미 있는 패턴(Pattern), 관계(Relationship), 구조(Structure)를 발견하는 데 초점을 맞추는 기계 학습(Machine Learning)의 핵심 학문 분야이다. 명시적으로 프로그래밍된 규칙에 의존하는 대신, 통계적 학습은 컴퓨팅 시스템(Computing System)이 경험적 관측(Empirical Observation)을 기반으로 모델을 구축할 수 있도록 한다. 주요 목적은 불확실성(Uncertainty)이 존재하는 조건에서 신뢰할 수 있는 예측(Prediction)을 수행하고 지식(Knowledge)을 추출하는 것이다.

통계적 학습의 이론적 기반(Theoretical Foundation)은 관측 데이터가 근본적인 확률 분포(Probability Distribution)에 의해 생성된다는 가정에 기초한다. 이러한 확률 분포는 일반적으로 알려져 있지 않지만, 학습 알고리즘(Learning Algorithm)은 이용 가능한 표본(Sample)을 사용하여 그 특성을 근사(Approximation)하고자 한다. 결과적으로 생성되는 모델의 품질은 관측 데이터의 양(Quantity), 다양성(Diversity), 대표성(Representativeness)뿐만 아니라 학습 과정에 포함된 가정(Assumption)에 의해서도 결정된다.

통계적 학습 문제는 일반적으로 입력 변수(Input Variable), 출력 변수(Output Variable), 그리고 이들을 연결하는 알려지지 않은 관계(Unknown Relationship)로 구성된다. 입력 변수는 관측 가능한 특성(Characteristic)이나 특징(Feature)을 나타내며, 출력 변수는 시스템이 예측하고자 하는 수량(Quantity) 또는 범주(Category)를 나타낸다. 학습 알고리즘은 이러한 관계를 근사하는 수학적 함수(Mathematical Function)를 추정함으로써 시스템이 이전에 관측하지 못한 데이터에 대해서도 예측을 생성할 수 있도록 한다.

통계적 학습은 예측(Prediction)과 추론(Inference)을 두 가지 주요 목적으로 구분한다. 예측은 알려지지 않은 결과(Unknown Outcome)를 높은 정확도(Accuracy)로 추정하는 데 중점을 두는 반면, 추론은 변수 간의 관계를 이해하고 관측된 행동(Observed Behavior)과 연관된 요인(Factor)을 식별하는 데 초점을 맞춘다. 높은 정확도를 갖는 예측 모델(Predictive Model)이 반드시 해석 가능한 설명(Interpretable Explanation)을 제공하는 것은 아니며, 통계적 연관성(Statistical Association)만으로는 변수 간의 인과관계(Causal Relationship)를 확립할 수 없다.

확률 이론(Probability Theory)은 통계적 학습 시스템 내부의 불확실성을 표현하기 위한 수학적 프레임워크(Mathematical Framework)를 제공한다. 확률 분포는 서로 다른 관측값이 발생할 가능성을 설명하며, 조건부 확률(Conditional Probability)은 변수 간의 관계를 특성화한다. 기댓값(Expectation), 분산(Variance), 공분산(Covariance), 가능도(Likelihood)와 같은 개념은 학습 알고리즘이 불확실성을 정량화(Quantification)하고 불완전하거나 잡음(Noise)이 포함된 정보로부터 근본적인 패턴을 추정할 수 있도록 한다.

통계적 학습 방법은 일반적으로 모수적 접근법(Parametric Approach)과 비모수적 접근법(Nonparametric Approach)으로 분류할 수 있다. 모수적 방법(Parametric Method)은 유한한 수의 매개변수(Parameter)로 특성화되는 사전 정의된 함수 구조(Functional Structure)를 가정한다. 선형 회귀(Linear Regression)와 로지스틱 회귀(Logistic Regression)가 대표적인 사례이다. 이러한 방법은 추정(Estimation)과 해석(Interpretation)을 단순화하지만, 구조적 가정(Structural Assumption)이 근본적인 데이터 생성 과정(Data-Generating Process)을 적절하게 표현하지 못하는 경우 체계적 오차(Systematic Error)를 발생시킬 수 있다.

비모수적 방법(Nonparametric Method)은 학습 대상 관계의 함수 형태(Functional Form)에 상대적으로 적은 제약 조건(Constraint)을 부과한다. 최근접 이웃 알고리즘(Nearest-Neighbor Algorithm), 커널 방법(Kernel Method), 일부 트리 기반 모델(Tree-Based Model)과 같은 기술은 고정된 수학적 구조를 가정하지 않고도 복잡한 패턴을 포착할 수 있다. 이러한 유연성(Flexibility)은 예측 성능(Predictive Performance)을 향상시킬 수 있지만, 신뢰할 수 있는 통계적 추정(Statistical Estimation)을 달성하기 위해 더 큰 데이터셋(Dataset)과 더 많은 컴퓨팅 자원(Computational Resource)이 필요할 수 있다.

가설 공간(Hypothesis Space)의 개념은 통계적 학습 이론(Statistical Learning Theory)의 핵심이다. 가설 공간은 학습 알고리즘이 모델을 구축할 때 선택할 수 있는 후보 함수(Candidate Function)의 집합을 의미한다. 가설 공간의 구조는 시스템이 표현할 수 있는 관계의 유형을 결정한다. 제한적인 가설 공간은 복잡한 패턴을 충분히 포착하지 못할 수 있는 반면, 지나치게 유연한 가설 공간은 모델이 관련 없는 변동(Irrelevant Variation)과 무작위 잡음(Random Noise)까지 학습하도록 만들 수 있다.

손실 함수(Loss Function)는 모델의 예측값과 관측된 결과 사이의 불일치(Discrepancy)를 정량적으로 측정하는 수단을 제공한다. 평균 제곱 오차(Mean Squared Error)는 회귀 문제(Regression Problem)에서 일반적으로 사용되며, 교차 엔트로피 손실(Cross-Entropy Loss)은 확률적 분류(Probabilistic Classification)에서 널리 사용된다. 학습 알고리즘은 적절한 손실 함수를 최소화함으로써 모델 매개변수를 조정하고 예측 동작(Predictive Behavior)을 개선한다. 손실 함수의 선택은 해당 응용 분야의 통계적 가정(Statistical Assumption)과 실질적인 목표(Practical Objective)를 반영한다.

경험적 위험 최소화(Empirical Risk Minimization)는 통계적 학습과 계산적 최적화(Computational Optimization)를 연결하는 기본 원리이다. 경험적 위험(Empirical Risk)은 이용 가능한 학습 관측 데이터에 대해 계산된 평균 손실(Average Loss)을 나타내며, 기대 위험(Expected Risk)은 근본적인 데이터 분포(Data Distribution)에 대한 평균 손실을 나타낸다. 실제 확률 분포(True Distribution)는 일반적으로 알려져 있지 않기 때문에 학습 알고리즘은 기대 위험의 근사값으로서 경험적 위험을 최소화하며, 이 과정에서 추가적인 제약 조건이 적용되기도 한다.

모델 복잡도(Model Complexity)와 예측 신뢰성(Predictive Reliability) 사이의 관계 역시 중요한 고려 사항이다. 통계적 학습 이론은 모델의 표현 용량(Expressive Capacity)이 관측된 학습 사례를 넘어 일반화(Generalization)할 수 있는 능력에 어떠한 영향을 미치는지 연구한다. 바프니크--체르보넨키스 차원(Vapnik--Chervonenkis Dimension, VC Dimension)과 라데마허 복잡도(Rademacher Complexity)와 같은 개념은 모델 용량(Model Capacity)에 대한 이론적 측정 기준을 제공하며, 데이터와 가설 공간에 대한 다양한 가정하에서 학습 동작(Learning Behavior)을 분석할 수 있도록 지원한다.

정규화(Regularization)는 모델 복잡도를 제어하기 위해 학습 과정에 추가적인 제약 조건이나 선호 조건(Preference)을 도입한다. L1 정규화(L1 Regularization)와 L2 정규화(L2 Regularization)와 같은 기술은 특정 매개변수 구성(Parameter Configuration)에 페널티(Penalty)를 부과함으로써 최적화 목적 함수(Optimization Objective Function)를 수정한다. 이러한 메커니즘(Mechanism)은 모델이 개별 관측값에 지나치게 적응하는 대신 더욱 안정적인 통계적 관계(Statistical Relationship)를 발견하도록 유도한다. 따라서 정규화는 최적화(Optimization)와 일반화 사이의 중요한 연결 고리를 제공한다.

현대 딥러닝(Modern Deep Learning)은 계층적 표현(Hierarchical Representation)을 자동으로 발견할 수 있는 높은 표현력을 갖춘 신경망(Neural Network)을 통해 통계적 학습을 확장한다. 심층 신경망(Deep Neural Network)은 수백만 개 또는 수십억 개의 매개변수를 포함할 수 있지만, 그 학습 목적(Learning Objective)은 여전히 통계적 추정 및 경험적 위험 최소화와 밀접하게 연결되어 있다. 아키텍처 설계(Architectural Design), 최적화 동역학(Optimization Dynamics), 학습 데이터(Training Data), 암묵적 정규화(Implicit Regularization)는 종합적으로 심층 신경망의 일반화 능력(Generalization Capability)에 영향을 미친다.

통계적 학습은 또한 실제 환경의 인공지능 시스템(Real-World AI System)에서 발생하는 분포 변화(Distribution Shift), 표본 추출 편향(Sampling Bias), 불확실성을 이해하기 위한 이론적 기반을 제공한다. 특정 통계적 분포(Statistical Distribution)에서 학습된 모델은 익숙하지 않은 환경에 배포(Deployment)될 경우 상당한 성능 저하(Performance Degradation)를 경험할 수 있다. 따라서 신뢰할 수 있는 기계 학습(Reliable Machine Learning)을 구현하기 위해서는 데이터 품질(Data Quality), 분포적 가정(Distributional Assumption), 불확실성 추정(Uncertainty Estimation), 그리고 유한한 관측 데이터(Finite Observation)로부터 추출된 지식의 한계(Limitation of Knowledge)에 지속적으로 주의를 기울여야 한다.

## 01.01 Bias and Variance

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

편향(Bias)과 분산(Variance)은 기계 학습 모델(Machine Learning Model)에서 발생하는 예측 오차(Prediction Error)의 두 가지 주요 원인을 설명하는 통계적 학습(Statistical Learning)의 기본 개념이다. 이러한 개념은 모델 복잡도(Model Complexity), 학습 데이터(Training Data), 학습 알고리즘(Learning Algorithm)이 예측 성능(Predictive Performance)에 어떠한 영향을 미치는지 이해하기 위한 이론적 프레임워크(Theoretical Framework)를 제공한다. 편향과 분산 사이의 관계는 이전에 관측하지 못한 데이터에 대해서도 신뢰성 있게 동작해야 하는 모델을 설계할 때 특히 중요하다.

편향(Bias)은 학습 알고리즘의 가정(Assumption)과 근사(Approximation)에 의해 발생하는 체계적 오차(Systematic Error)를 나타낸다. 높은 편향(High Bias)을 갖는 모델은 데이터에 내재된 근본적인 관계를 지나치게 단순화하는 경향이 있으며, 이로 인해 중요한 패턴(Pattern)을 포착하지 못한다. 예를 들어, 높은 비선형성(Nonlinearity)을 갖는 현상에 선형 회귀 모델(Linear Regression Model)을 적용하면 해당 모델의 수학적 구조(Mathematical Structure)가 실제 관계를 충분히 표현하지 못하기 때문에 지속적으로 부정확한 예측을 생성할 수 있다.

분산(Variance)은 학습 데이터셋(Training Dataset)의 변화에 대한 학습 알고리즘의 민감도(Sensitivity)를 나타낸다. 높은 분산(High Variance)을 갖는 모델은 동일한 확률 분포(Probability Distribution)에서 추출된 서로 다른 표본(Sample)을 사용하여 학습할 경우 상당히 다른 예측 결과를 생성할 수 있다. 이러한 모델은 무작위 변동(Random Fluctuation), 측정 오차(Measurement Error), 관련 없는 통계적 패턴(Statistical Pattern)을 포함하여 개별 학습 데이터셋의 특정 특성에 지나치게 적응하는 경향이 있다.

편향--분산 분해(Bias--Variance Decomposition)는 제곱 오차 손실(Squared-Error Loss)에서 발생하는 예측 오차에 대한 수학적 설명을 제공한다. 고정된 입력(Fixed Input)에 대한 기대 예측 오차(Expected Prediction Error)는 편향의 제곱(Squared Bias), 분산(Variance), 제거 불가능한 잡음(Irreducible Noise)으로 분해할 수 있다. 편향의 제곱은 실제 회귀 함수(True Regression Function)로부터 발생하는 체계적 편차(Systematic Deviation)를 측정하며, 분산은 독립적으로 표본을 추출한 학습 데이터셋에 따른 예측 결과의 변동을 측정한다.

제거 불가능한 잡음(Irreducible Noise)은 데이터 생성 과정(Data-Generating Process)에 내재되어 있으며, 학습 알고리즘의 개선만으로는 제거할 수 없는 불확실성(Uncertainty)을 나타낸다. 이러한 불확실성은 측정 한계(Measurement Limitation), 관측되지 않은 변수(Unobserved Variable), 환경적 외란(Environmental Disturbance), 또는 근본적으로 확률적인 과정(Stochastic Process)에서 발생할 수 있다. 최적의 예측 모델(Optimal Predictive Model)이라 하더라도 동일한 입력 정보(Input Information)에 의존하는 경우 제거 불가능한 잡음을 완전히 제거할 수는 없다.

편향--분산 상충 관계(Bias--Variance Trade-off)는 전통적으로 모델 복잡도와 일반화 성능(Generalization Performance) 사이의 관계를 설명한다. 모델 복잡도를 증가시키면 일반적으로 더욱 정교한 관계를 표현할 수 있으므로 근사 편향(Approximation Bias)이 감소한다. 그러나 높은 유연성(Flexibility)은 모델이 개별 학습 관측값에 더욱 민감하게 반응하도록 만들어 분산을 증가시킬 수 있다. 효과적인 학습(Effective Learning)을 위해서는 이러한 상충하는 경향 사이에서 적절한 균형(Balance)을 확보해야 한다.

과소적합(Underfitting)은 모델이 데이터에 내재된 의미 있는 관계를 포착하기 위한 충분한 표현 용량(Expressive Capacity)을 갖추지 못하거나 적절하게 학습되지 않았을 때 발생한다. 이러한 모델은 일반적으로 높은 편향과 상대적으로 낮은 분산(Low Variance)을 나타내지만, 다른 조합도 발생할 수 있다. 과소적합은 학습 데이터셋과 테스트 데이터셋(Testing Dataset) 모두에서 낮은 성능을 나타내는 경우가 많으며, 이는 학습 과정(Learning Process)이 충분한 예측 정보(Predictive Information)를 추출하지 못했음을 의미한다.

과적합(Overfitting)은 모델이 관측하지 못한 표본에서도 유효하게 유지되는 관계를 발견하는 대신 학습 관측값에 지나치게 적응할 때 발생한다. 과적합된 모델(Overfitted Model)은 매우 낮은 학습 오차(Training Error)를 달성하면서도 상당히 높은 테스트 오차(Testing Error)를 나타낼 수 있다. 높은 분산은 과적합과 빈번하게 연관되며, 특히 이용 가능한 학습 데이터의 양(Quantity)과 품질(Quality)에 비해 모델의 유연성이 지나치게 높은 경우 이러한 현상이 두드러진다.

학습 데이터셋의 크기(Size)와 다양성(Diversity)은 편향과 분산 사이의 관계에 상당한 영향을 미친다. 대표성을 갖는 관측값(Representative Observation)의 수를 증가시키면 일반적으로 추정 불확실성(Estimation Uncertainty)이 감소하고 학습된 관계의 안정성(Stability)이 향상된다. 그러나 추가적인 데이터가 부적절한 모델 가정(Model Assumption), 체계적 측정 오차(Systematic Measurement Error), 또는 관련 입력 변수(Input Variable)의 불충분한 표현으로 인해 발생하는 편향까지 반드시 제거할 수 있는 것은 아니다.

모델 용량(Model Capacity)은 학습 아키텍처(Learning Architecture)가 표현할 수 있는 수학적 함수(Mathematical Function)의 범위를 의미한다. 단순한 모델(Simple Model)은 제한적인 표현 용량을 가지며 상당한 근사 편향을 발생시킬 수 있다. 심층 신경망(Deep Neural Network)을 포함한 더욱 정교한 아키텍처는 높은 비선형성을 갖는 관계를 표현할 수 있다. 그러나 이러한 모델의 실질적 복잡도(Effective Complexity)는 아키텍처 제약 조건(Architectural Constraint), 매개변수 구성(Parameter Configuration), 최적화 동역학(Optimization Dynamics)에 의해 결정된다.

정규화(Regularization)는 모델의 표현력(Model Expressiveness)을 불필요하게 제한하지 않으면서 분산을 제어하기 위한 실질적인 메커니즘(Mechanism)을 제공한다. L1 정규화(L1 Regularization)와 L2 정규화(L2 Regularization)는 학습 목적 함수(Learning Objective)에 페널티(Penalty)를 도입하여 바람직하지 않은 매개변수 구성을 억제한다. 드롭아웃(Dropout), 데이터 증강(Data Augmentation), 조기 종료(Early Stopping)를 포함한 다른 기술 역시 개별 학습 관측값에 대한 과도한 적응을 제한함으로써 일반화 성능을 향상시킬 수 있다.

앙상블 학습(Ensemble Learning)은 편향과 분산을 관리하기 위한 또 다른 중요한 접근법을 제공한다. 배깅(Bagging)은 서로 다른 표본을 사용하여 학습된 여러 모델의 예측 결과를 결합하며, 각 모델의 예측 오차가 완전한 상관관계(Perfect Correlation)를 갖지 않을 때 분산을 감소시킨다. 부스팅(Boosting)은 이전 모델의 예측 오차를 보완하는 모델을 순차적으로 구축함으로써 체계적 편향(Systematic Bias)을 감소시킬 수 있다. 다만 그 효과는 모델 용량, 잡음 수준(Noise Level), 학습 구성(Training Configuration)에 따라 달라진다.

현대 딥러닝(Modern Deep Learning)은 이중 하강(Double Descent)과 같은 현상을 통해 편향--분산 상충 관계에 대한 전통적인 해석에 새로운 문제를 제기한다. 특정 학습 시스템(Learning System)에서는 테스트 오차가 처음에는 감소하다가 보간 임계점(Interpolation Threshold) 부근에서 다시 증가하며, 이후 모델 용량이 더욱 증가함에 따라 다시 감소하는 현상이 나타난다. 이러한 동작은 매개변수 수(Parameter Count)의 증가가 반드시 일반화 오차(Generalization Error)의 증가로 이어지는 것은 아니라는 사실을 보여준다.

과매개변수화 신경망(Overparameterized Neural Network)의 일반화 동작(Generalization Behavior)은 암묵적 정규화(Implicit Regularization), 아키텍처의 귀납적 편향(Architectural Inductive Bias), 최적화 알고리즘(Optimization Algorithm), 학습 데이터의 통계적 특성(Statistical Property)에 의해 영향을 받는다. 경사 기반 최적화(Gradient-Based Optimization)는 유사한 학습 손실(Training Loss)을 달성하는 수많은 매개변수 구성 중에서 특정 해(Solution)를 선호할 수 있다. 따라서 매개변수의 수만으로는 실질적인 모델 복잡도를 완전하게 측정할 수 없다.

편향과 분산의 실질적인 분석을 위해서는 독립적인 검증 데이터셋(Independent Validation Dataset), 교차 검증(Cross-Validation), 학습 곡선(Learning Curve), 반복 학습 실험(Repeated Training Experiment)을 활용한 체계적인 평가(Systematic Evaluation)가 필요하다. 높은 학습 오차와 검증 오차(Validation Error)는 과도한 편향을 나타낼 수 있으며, 상당한 성능 격차(Performance Gap)는 과도한 분산의 가능성을 시사할 수 있다. 이러한 관측 결과는 근본적인 오차 구성 요소(Error Component)에 대한 확정적인 측정값이라기보다는 진단적 근거(Diagnostic Evidence)를 제공한다.

편향과 분산에 대한 이해는 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing), 자율 로보틱스(Autonomous Robotics), 산업 응용 분야(Industrial Application) 전반에서 신뢰할 수 있는 인공지능 시스템(Artificial Intelligence System)을 개발하기 위해 필수적이다. 엔지니어는 데이터 품질(Data Quality), 모델 아키텍처(Model Architecture), 최적화(Optimization), 배포 환경 조건(Deployment Condition) 사이의 상호작용(Interaction)을 고려해야 한다. 이러한 요소를 효과적으로 관리하면 강건한 일반화(Robust Generalization), 안정적인 예측(Stable Prediction), 불확실성하에서의 신뢰성 있는 동작(Reliable Operation)을 실현할 수 있다.

## 01.02 Training and Testing

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

학습(Training)과 테스트(Testing)는 컴퓨팅 모델(Computational Model)이 관측 데이터(Observed Data)로부터 지식(Knowledge)을 획득하고, 이전에 관측하지 못한 데이터에 대한 일반화 능력(Generalization Capability)을 입증할 수 있도록 하는 기계 학습(Machine Learning)의 기본 과정이다. 학습은 모델 매개변수(Model Parameter)를 조정하여 의미 있는 통계적 관계(Statistical Relationship)를 발견하는 데 초점을 맞추는 반면, 테스트는 학습된 관계가 모델 개발(Model Development)에 사용된 데이터의 범위를 넘어 유효하게 유지되는지를 평가한다.

학습 과정(Training Process)은 문제 영역(Problem Domain)을 대표하는 관측값(Observation)을 포함한 데이터셋(Dataset)에서 시작된다. 지도 학습(Supervised Learning)에서 이러한 관측값은 입력 특징(Input Feature)과 이에 대응하는 목표값(Target Value) 또는 레이블(Label)로 구성된다. 학습 알고리즘(Learning Algorithm)은 이러한 사례를 처리하여 입력과 출력 사이의 관계를 식별하고, 근본적인 데이터 생성 과정(Data-Generating Process)을 근사하는 수학적 표현(Mathematical Representation)을 점진적으로 구축한다.

모델 학습(Model Training)은 목적 함수(Objective Function)가 예측 결과(Predicted Outcome)와 기대 결과(Expected Outcome) 사이의 불일치(Discrepancy)를 측정하는 최적화 문제(Optimization Problem)로 정식화된다. 학습 알고리즘은 반복적인 계산 절차(Iterative Computational Procedure)를 통해 내부 매개변수(Internal Parameter)를 조정함으로써 이러한 목적 함수를 최소화하고자 한다. 딥러닝(Deep Learning)에서는 연속적인 학습 반복(Training Iteration)에 걸쳐 신경망의 가중치(Weight)와 편향(Bias)을 갱신하기 위해 경사 기반 최적화 방법(Gradient-Based Optimization Method)이 일반적으로 사용된다.

학습 반복(Training Iteration)은 일반적으로 관측값의 부분집합(Subset)을 처리하고, 예측(Prediction)을 생성하며, 해당 손실(Loss)을 계산하고, 모델 매개변수를 갱신하는 과정으로 구성된다. 이러한 부분집합을 미니배치(Mini-Batch)라고 하며, 전체 학습 데이터셋(Training Dataset)을 한 번 완전히 처리하는 과정을 에포크(Epoch)라고 한다. 반복적인 학습 에포크(Training Epoch)는 모델이 내부 표현(Internal Representation)을 개선할 수 있도록 하지만, 추가적인 학습이 반드시 일반화 성능(Generalization Performance)을 향상시키는 것은 아니다.

학습의 근본적인 목적은 단순히 이용 가능한 관측값에 대한 오차(Error)를 최소화하는 것이 아니라 미래 데이터(Future Data)에도 적용할 수 있는 통계적 관계를 발견하는 것이다. 개별 학습 사례(Training Example)를 암기하는 모델은 전이 가능한 지식(Transferable Knowledge)을 획득하지 않고도 매우 낮은 학습 오차(Training Error)를 달성할 수 있다. 이러한 암기(Memorization)와 일반화(Generalization) 사이의 구분은 기계 학습 시스템(Machine Learning System)의 한계를 이해하는 데 필수적이다.

테스트(Testing)는 학습된 모델(Trained Model)의 예측 능력(Predictive Capability)을 평가하기 위한 독립적인 메커니즘(Independent Mechanism)을 제공한다. 테스트 데이터셋(Testing Dataset)은 매개변수 추정(Parameter Estimation)이나 모델 선택(Model Selection)에 사용되지 않은 관측값을 포함한다. 엔지니어는 학습된 모델을 이러한 관측값에 적용함으로써 유사한 운영 조건(Operating Condition)에서의 기대 성능(Expected Performance)을 추정하고, 학습 과정에서 명확하게 드러나지 않았던 잠재적 취약점(Potential Weakness)을 식별할 수 있다.

학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Testing Dataset)을 분리하는 것은 기계 학습 개발(Machine Learning Development)의 표준적인 방법이다. 학습 데이터(Training Data)는 모델 매개변수를 추정하는 데 사용되며, 검증 데이터(Validation Data)는 하이퍼파라미터 선택(Hyperparameter Selection)과 아키텍처 결정(Architectural Decision)을 지원하고, 테스트 데이터(Testing Data)는 최종적인 독립 성능 평가(Independent Performance Assessment)를 제공한다. 이러한 역할을 명확하게 구분하면 예측 정확도(Predictive Accuracy)를 지나치게 낙관적으로 추정할 위험을 감소시킬 수 있다.

데이터셋 분할(Dataset Partitioning)은 이용 가능한 관측값의 통계적 특성(Statistical Characteristic)과 구조적 의존성(Structural Dependency)을 고려해야 한다. 무작위 분할(Random Splitting)은 관측값이 충분히 독립적이며 동일한 모집단(Population)을 대표하는 경우에 적합하다. 층화 표본 추출(Stratified Sampling)은 클래스 분포(Class Distribution)를 유지하는 데 도움을 주며, 관측값이 공통된 출처를 공유하거나 시간적 의존성(Temporal Dependency)을 나타내는 경우에는 그룹 기반 분할(Group-Based Splitting)과 시간 순서 기반 분할(Chronological Splitting)이 필요하다.

데이터 누출(Data Leakage)은 학습 과정에서 이용할 수 없어야 하는 정보가 모델 개발에 영향을 미칠 때 발생한다. 데이터 누출은 중복 관측값(Duplicated Observation), 부적절한 전처리(Inappropriate Preprocessing), 미래 정보(Future Information), 또는 학습 표본과 테스트 표본 사이의 중복(Overlap)으로 인해 발생할 수 있다. 이러한 문제를 방지하기 위해 데이터 정규화(Normalization), 특징 선택(Feature Selection), 결측값 추정(Missing-Value Estimation)과 같은 전처리 작업(Preprocessing Operation)은 오직 학습 데이터만을 사용하여 필요한 통계량과 매개변수를 추정해야 한다.

하이퍼파라미터(Hyperparameter)는 일반적인 매개변수 최적화(Parameter Optimization)를 통해 직접 추정되지는 않지만 학습 과정에 영향을 미치는 구성 설정(Configuration Setting)을 의미한다. 학습률(Learning Rate), 배치 크기(Batch Size), 신경망 깊이(Network Depth), 정규화 강도(Regularization Strength), 학습 기간(Training Duration)이 대표적인 사례이다. 최종 평가(Final Evaluation)의 통계적 독립성(Statistical Independence)을 유지하기 위해 이러한 설정은 테스트 결과(Testing Result)가 아닌 검증 성능(Validation Performance)을 기반으로 선택해야 한다.

학습 곡선(Learning Curve)은 전체 학습 과정에서 모델의 동작(Model Behavior)을 이해하기 위한 중요한 통찰(Insight)을 제공한다. 엔지니어는 연속적인 에포크에 걸쳐 학습 손실(Training Loss)과 검증 손실(Validation Loss)을 모니터링함으로써 수렴 문제(Convergence Problem), 과소적합(Underfitting), 과적합(Overfitting)을 식별할 수 있다. 학습 손실이 감소하는 동시에 검증 손실이 증가하는 현상은 모델이 일반화 성능을 개선하는 대신 학습 관측값에 지나치게 적응하고 있음을 나타낼 수 있다.

교차 검증(Cross-Validation)은 이용 가능한 데이터가 제한적인 경우 모델 성능(Model Performance)을 추정하기 위한 체계적인 접근법(Systematic Approach)을 제공한다. K-겹 교차 검증(K-Fold Cross-Validation)에서는 데이터셋을 여러 부분집합으로 분할하고, 이러한 부분집합의 서로 다른 조합을 사용하여 모델을 반복적으로 학습하고 평가한다. 결과적으로 얻어진 성능 측정값(Performance Measurement)을 종합하면 예측 안정성(Predictive Stability)과 데이터 분할 변화에 대한 민감도(Sensitivity)에 관한 정보를 획득할 수 있다.

학습 및 테스트 절차(Training and Testing Procedure)는 개발 환경(Development Environment)과 배포 환경(Deployment Environment) 사이에서 발생할 수 있는 분포 변화(Distribution Shift)의 가능성도 고려해야 한다. 통제된 조건(Controlled Condition)에서 수집된 관측값만을 사용하여 평가된 모델은 익숙하지 않은 환경적 특성(Environmental Characteristic)에 노출될 경우 낮은 성능을 나타낼 수 있다. 따라서 강건한 평가(Robust Evaluation)를 위해서는 운영 환경의 변동성(Operational Variability), 측정 불확실성(Measurement Uncertainty), 실제적인 고장 조건(Realistic Failure Condition)을 반영하는 대표성 있는 데이터셋(Representative Dataset)이 필요하다.

재현성(Reproducibility)은 현대 기계 학습 실험(Modern Machine Learning Experimentation)에서 또 다른 중요한 고려 사항이다. 무작위 초기화(Random Initialization), 데이터셋 셔플링(Dataset Shuffling), 확률적 최적화(Stochastic Optimization), 하드웨어 의존적 수치 연산(Hardware-Dependent Numerical Operation)은 학습 결과(Training Outcome)에 영향을 미칠 수 있다. 데이터셋 버전(Dataset Version), 난수 시드(Random Seed), 모델 구성(Model Configuration), 소프트웨어 의존성(Software Dependency), 컴퓨팅 환경(Computational Environment)을 기록하면 체계적인 비교(Systematic Comparison)가 가능해지고 신뢰할 수 있는 실험적 검증(Experimental Verification)을 지원할 수 있다.

현대 딥러닝(Modern Deep Learning)에서 학습은 상당한 컴퓨팅 자원(Computational Resource)을 요구하는 경우가 많으며, 특히 모델이 수백만 개 또는 수십억 개의 매개변수를 포함하는 경우 이러한 요구 사항이 더욱 증가한다. 분산 컴퓨팅(Distributed Computing), 혼합 정밀도 연산(Mixed-Precision Arithmetic), 하드웨어 가속(Hardware Acceleration)은 학습 효율성(Training Efficiency)을 향상시키며, 체크포인팅(Checkpointing)은 중간 모델 상태(Intermediate Model State)를 보존한다. 테스트는 일반적으로 모델 매개변수가 고정되어 있고 경사 계산(Gradient Calculation)이 필요하지 않기 때문에 학습보다 적은 계산 연산(Computational Operation)을 요구한다.

학습과 테스트는 함께 신뢰할 수 있는 인공지능 시스템(Reliable Artificial Intelligence System)을 구축하기 위한 실험적 기반(Experimental Foundation)을 확립한다. 효과적인 모델 개발(Effective Model Development)을 위해서는 신중한 데이터셋 관리(Dataset Management), 독립적 평가(Independent Evaluation), 적절한 최적화 전략(Optimization Strategy), 그리고 통계적 가정(Statistical Assumption)에 대한 지속적인 주의가 필요하다. 성공적인 테스트가 발생 가능한 모든 조건에서 신뢰성 있는 동작(Reliable Behavior)을 보장할 수는 없지만, 체계적인 학습과 평가(Disciplined Training and Evaluation)는 학습된 모델의 신뢰도(Credibility)와 실질적인 활용성(Practical Usefulness)을 크게 향상시킨다.

## 01.03 Optimization Foundations

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

최적화(Optimization)는 기계 학습 모델(Machine Learning Model)이 관측 데이터(Observed Data)로부터 효과적인 매개변수 구성(Parameter Configuration)을 발견할 수 있도록 하는 기본적인 수학적 학문 분야(Mathematical Discipline)이다. 최적화는 학습 알고리즘(Learning Algorithm)이 초기 모델 가정(Initial Model Assumption)을 예측 능력(Predictive Capability)으로 변환하는 데 필요한 계산적 메커니즘(Computational Mechanism)을 제공한다. 현대 딥러닝(Modern Deep Learning)에서 최적화는 수백만 개 또는 수십억 개의 조정 가능한 매개변수(Adjustable Parameter)를 포함하는 복잡한 신경망(Neural Network)을 학습하는 데 필수적이다.

기계 학습에서 최적화의 주요 목적은 사전에 정의된 목적 함수(Objective Function)를 최소화(Minimization)하거나 최대화(Maximization)하는 모델 매개변수(Model Parameter)를 식별하는 것이다. 이러한 함수는 학습 시스템(Learning System)이 달성하고자 하는 동작(Desired Behavior)을 수학적으로 표현한다. 지도 학습(Supervised Learning)에서 목적 함수는 일반적으로 예측 오차(Prediction Error)를 측정하는 반면, 다른 학습 패러다임(Learning Paradigm)에서는 재구성 정확도(Reconstruction Accuracy), 통계적 가능도(Statistical Likelihood), 또는 누적 보상(Cumulative Reward)을 포함할 수 있다.

목적 함수는 일반적으로 손실 함수(Loss Function)와 필요한 경우 추가적인 정규화 항(Regularization Term)으로 구성된다. 손실 함수는 예측 결과(Predicted Outcome)와 관측 결과(Observed Outcome) 사이의 불일치(Discrepancy)를 정량화하는 반면, 정규화(Regularization)는 모델 복잡도(Model Complexity)에 영향을 미치는 선호 조건(Preference)이나 제약 조건(Constraint)을 도입한다. 이러한 구성 요소는 함께 학습 알고리즘이 매개변수 공간(Parameter Space) 내에서 적절한 해(Solution)를 탐색하도록 유도하는 수학적 기준(Mathematical Criterion)을 정의한다.

매개변수 공간(Parameter Space)은 모델의 조정 가능한 매개변수가 가질 수 있는 모든 구성의 집합(Collection)을 의미한다. 각각의 매개변수 구성은 특정 목적 함수 값(Objective Function Value)에 대응하며, 최적화 지형(Optimization Landscape)이라고 알려진 수학적 구조(Mathematical Structure)를 형성한다. 단순한 모델(Simple Model)은 상대적으로 매끄러운 최적화 지형을 나타낼 수 있는 반면, 심층 신경망(Deep Neural Network)은 복잡한 기하학적 특성(Geometric Property)을 갖는 고차원(High-Dimensional) 및 비볼록(Nonconvex) 최적화 지형을 형성하는 경우가 많다.

경사(Gradient)는 미분 가능한 목적 함수(Differentiable Objective Function)의 국소적 동작(Local Behavior)에 관한 핵심 정보를 제공한다. 경사는 모델 매개변수에 대해 목적 함수가 가장 가파르게 증가하는 방향(Direction of Steepest Increase)을 나타낸다. 최적화 알고리즘(Optimization Algorithm)은 이러한 방향의 반대 방향으로 이동함으로써 목적 함수 값을 감소시키고자 한다. 이러한 원리는 경사 하강법(Gradient Descent)과 다양한 현대 학습 알고리즘(Modern Learning Algorithm)의 수학적 기반(Mathematical Foundation)을 확립한다.

경사 하강법(Gradient Descent)은 계산된 경사와 사전에 정의된 학습률(Learning Rate)을 사용하여 모델 매개변수를 갱신하는 반복적 최적화 방법(Iterative Optimization Method)이다. 학습률은 각 매개변수 조정(Parameter Adjustment)의 크기를 결정한다. 지나치게 높은 학습률은 불안정성(Instability)이나 발산(Divergence)을 발생시킬 수 있는 반면, 지나치게 낮은 학습률은 느린 수렴(Slow Convergence)과 이용 가능한 컴퓨팅 자원(Computational Resource)의 비효율적인 활용(Inefficient Utilization)을 초래할 수 있다.

볼록 최적화(Convex Optimization)는 최적화 동작(Optimization Behavior)을 이해하기 위한 중요한 이론적 기반(Theoretical Foundation)을 제공한다. 볼록 실행 가능 영역(Convex Feasible Region)에서 정의된 볼록 목적 함수(Convex Objective Function)는 모든 국소 최솟값(Local Minimum)이 전역 최솟값(Global Minimum)이기도 하다는 특성을 갖는다. 따라서 적절한 수학적 조건(Mathematical Condition)하에서 최적화 알고리즘은 전역 최적해(Globally Optimal Solution)를 식별할 수 있다. 제곱 오차 손실(Squared-Error Loss)을 사용하는 선형 회귀(Linear Regression)가 대표적인 사례이다.

비볼록 최적화(Nonconvex Optimization)는 목적 함수가 여러 국소 최솟값(Local Minimum), 안장점(Saddle Point), 그리고 상당히 다른 곡률(Curvature)을 갖는 영역을 포함할 수 있기 때문에 추가적인 어려움을 발생시킨다. 심층 신경망은 일반적으로 이러한 범주에 속한다. 전역 최적성(Global Optimality)에 대한 이론적 보장(Theoretical Guarantee)을 확립하는 것은 어렵지만, 실제 최적화 알고리즘(Practical Optimization Algorithm)은 효과적인 예측 성능(Predictive Performance)을 달성하는 매개변수 구성을 빈번하게 발견한다.

정지점(Stationary Point)은 미분 가능한 목적 함수의 경사가 0이 되는 매개변수 공간 내의 위치를 의미한다. 이러한 지점은 국소 최솟값(Local Minimum), 국소 최댓값(Local Maximum), 또는 안장점(Saddle Point)에 해당할 수 있다. 고차원 최적화 문제(High-Dimensional Optimization Problem)에서는 안장점과 거의 평탄한 영역(Nearly Flat Region)이 학습 동역학(Training Dynamics)에 상당한 영향을 미칠 수 있다. 이러한 기하학적 특성을 이해하면 최적화 과정이 느려지거나 일시적으로 불안정해지는 이유를 설명하는 데 도움이 된다.

확률적 최적화(Stochastic Optimization)는 대규모 학습 데이터셋(Large Training Dataset) 전체에 대한 경사를 계산할 때 발생하는 계산적 한계(Computational Limitation)를 해결한다. 확률적 방법(Stochastic Method)은 매개변수를 갱신할 때마다 모든 관측값을 처리하는 대신 무작위로 선택된 표본(Randomly Selected Sample)이나 미니배치(Mini-Batch)를 사용하여 경사를 추정한다. 이러한 추정값은 통계적 잡음(Statistical Noise)을 발생시키지만, 계산 요구량(Computational Requirement)을 크게 감소시키며 학습된 모델의 일반화 동작(Generalization Behavior)에도 영향을 미칠 수 있다.

모멘텀 기반 최적화(Momentum-Based Optimization)는 이전 경사(Previous Gradient)로부터 획득한 정보를 반영하여 매개변수 갱신(Parameter Update)을 개선한다. 이러한 메커니즘은 일관된 하강 방향(Consistent Descent Direction)으로의 이동을 가속하는 동시에 불균일한 곡률(Uneven Curvature)을 갖는 영역에서 발생하는 진동(Oscillation)을 감소시킬 수 있다. 적응형 최적화 방법(Adaptive Optimization Method)은 누적된 경사 통계량(Accumulated Gradient Statistics)에 따라 갱신 크기(Update Magnitude)를 추가적으로 조정함으로써 서로 다른 모델 매개변수에 대해 더욱 유연한 학습 동작(Flexible Learning Behavior)을 가능하게 한다.

수렴(Convergence)은 최적화 알고리즘이 안정적인 해(Stable Solution) 또는 지정된 수학적 조건(Specified Mathematical Condition)을 향해 진행하는 과정을 설명한다. 문제 정식화(Problem Formulation)에 따라 수렴은 목적 함수 값의 감소(Decreasing Objective Value), 경사 크기의 감소(Diminishing Gradient Magnitude), 또는 점차 안정화되는 매개변수 구성(Stable Parameter Configuration)을 포함할 수 있다. 그러나 수치적 수렴(Numerical Convergence)이 반드시 전역 최적성을 확립하거나 이전에 관측하지 못한 데이터에 대한 만족스러운 성능(Satisfactory Performance)을 보장하는 것은 아니다.

최적화 성능(Optimization Performance)은 수치적 조건화(Numerical Conditioning), 매개변수 초기화(Parameter Initialization), 입력 특징의 스케일링(Input Feature Scaling)과 밀접하게 연결되어 있다. 조건이 좋지 않은 문제(Poorly Conditioned Problem)는 개별 매개변수 방향(Parameter Direction)에 따라 상당히 다른 곡률을 나타낼 수 있으며, 이로 인해 일관된 최적화 진행이 어려워질 수 있다. 적절한 초기화(Initialization), 특징 정규화(Feature Normalization), 수치적 안정화 기술(Numerical Stabilization Technique)은 경사 전파(Gradient Propagation)를 개선하고 더욱 효율적인 최적화를 가능하게 한다.

최적화 오차(Optimization Error)와 일반화 오차(Generalization Error) 사이의 구분은 기계 학습에서 특히 중요하다. 최적화 오차는 학습된 해가 달성 가능한 최소 학습 목적 함수 값(Minimum Achievable Training Objective)으로부터 얼마나 떨어져 있는지를 측정하는 반면, 일반화는 이전에 관측하지 못한 데이터(Unseen Observation)에 대한 성능과 관련된다. 학습 손실(Training Loss)을 성공적으로 최소화하더라도 반드시 통계적으로 신뢰할 수 있는 모델(Statistically Reliable Model)이 생성되는 것은 아니며, 특히 학습 데이터가 제한적이거나 대표성이 부족한 경우 이러한 문제가 더욱 두드러진다.

현대 딥러닝 최적화(Modern Deep Learning Optimization)는 계산 효율성(Computational Efficiency), 메모리 사용량(Memory Consumption), 수치 정밀도(Numerical Precision), 분산 실행(Distributed Execution)과 관련된 문제도 해결해야 한다. 대규모 학습 시스템(Large-Scale Training System)은 하드웨어 가속(Hardware Acceleration), 혼합 정밀도 연산(Mixed-Precision Computation), 경사 누적(Gradient Accumulation), 분산 경사 동기화(Distributed Gradient Synchronization)를 활용한다. 이러한 기술은 방대한 데이터셋과 복잡한 아키텍처(Complex Architecture)에 대한 최적화를 가능하게 하는 동시에 추가적인 공학적 및 수치적 고려 사항(Engineering and Numerical Consideration)을 발생시킨다.

최적화는 통계적 학습 이론(Statistical Learning Theory), 수치 수학(Numerical Mathematics), 실질적인 인공지능 공학(Practical Artificial Intelligence Engineering) 사이의 핵심적인 연결 고리를 확립한다. 효과적인 최적화(Effective Optimization)를 위해서는 적절한 목적 함수, 적합한 모델 아키텍처(Model Architecture), 안정적인 매개변수 갱신(Stable Parameter Update), 대표성 있는 학습 데이터(Representative Training Data)가 필요하다. 이러한 기초 개념을 이해하는 것은 학습 동작(Training Behavior)을 분석하고 신뢰성(Reliability)과 확장성(Scalability)을 갖춘 기계 학습 시스템(Machine Learning System)을 개발하는 데 필수적이다.

## 01.04 Generalization

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

일반화(Generalization)는 학습된 모델(Trained Model)이 학습 과정에서 접하지 못한 관측값(Observation)에 대해서도 효과적으로 동작할 수 있는 능력을 설명하는 기계 학습(Machine Learning)의 기본적인 특성이다. 일반화 능력을 갖춘 모델(Generalizable Model)은 이용 가능한 사례를 단순히 암기(Memorization)하는 대신 새로운 데이터에도 적용할 수 있는 근본적인 통계적 관계(Statistical Relationship)를 발견한다. 이러한 능력은 통제된 개발 환경(Controlled Development Environment)을 넘어 인공지능 시스템(Artificial Intelligence System)이 갖는 실질적인 활용성(Practical Usefulness)을 결정한다.

일반화의 이론적 기반(Theoretical Foundation)은 경험적 관측(Empirical Observation)과 근본적인 확률 분포(Probability Distribution) 사이의 관계를 연구하는 통계적 학습 이론(Statistical Learning Theory)에서 비롯된다. 학습 데이터(Training Data)는 잠재적으로 복잡한 확률 분포에서 추출된 유한한 표본(Finite Sample)의 집합만을 나타낸다. 따라서 학습 알고리즘(Learning Algorithm)은 개별 관측값에 지나치게 의존하지 않으면서 의미 있는 규칙성(Regularity)을 포착할 수 있는 수학적 표현(Mathematical Representation)을 구축해야 한다.

일반화 오차(Generalization Error)는 목표 확률 분포(Target Probability Distribution)에서 추출된 새로운 관측값에 대한 학습된 모델의 기대 예측 손실(Expected Prediction Loss)을 나타낸다. 반면, 학습 오차(Training Error)는 매개변수 추정(Parameter Estimation)에 사용된 관측값에 대한 예측 성능(Predictive Performance)을 측정한다. 기대 예측 손실과 경험적 학습 손실(Empirical Training Loss) 사이의 차이는 일반적으로 일반화 격차(Generalization Gap)라고 하며, 학습(Learning)과 예측 신뢰성(Predictive Reliability) 사이의 관계를 나타내는 중요한 지표(Indicator)를 제공한다.

과적합(Overfitting)은 효과적인 일반화(Effective Generalization)를 방해하는 주요 장애 요소이다. 과적합은 모델이 무작위 잡음(Random Noise), 측정 부정확성(Measurement Inaccuracy), 통계적으로 유의하지 않은 패턴(Statistically Insignificant Pattern)을 포함하여 학습 데이터셋(Training Dataset)의 특정 특성에 지나치게 적응할 때 발생한다. 과적합된 모델(Overfitted Model)은 매우 낮은 학습 오차를 달성할 수 있지만, 동일한 우연적 특성(Incidental Characteristic)을 포함하지 않는 익숙하지 않은 관측값에 노출되면 성능이 크게 저하될 수 있다.

과소적합(Underfitting)은 일반화의 또 다른 한계이며, 모델이 이용 가능한 데이터에 내재된 의미 있는 관계를 포착하지 못할 때 발생한다. 불충분한 모델 용량(Insufficient Model Capacity), 부적절한 아키텍처 가정(Inappropriate Architectural Assumption), 불충분한 최적화(Inadequate Optimization)가 이러한 상태의 원인이 될 수 있다. 과적합과 달리 과소적합은 일반적으로 학습 데이터셋과 검증 데이터셋(Validation Dataset) 모두에서 상대적으로 높은 오차를 발생시키며, 이는 모델이 충분한 예측 지식(Predictive Knowledge)을 획득하지 못했음을 나타낸다.

모델 복잡도(Model Complexity)와 일반화 사이의 관계는 전통적으로 편향--분산 상충 관계(Bias--Variance Trade-off)를 통해 설명된다. 모델 복잡도를 증가시키면 체계적 근사 오차(Systematic Approximation Error)를 감소시킬 수 있지만, 동시에 학습 데이터의 변화에 대한 민감도(Sensitivity)가 증가할 가능성이 있다. 효과적인 일반화를 위해서는 적절한 아키텍처 선택(Architectural Choice), 대표성 있는 데이터셋(Representative Dataset), 정규화 메커니즘(Regularization Mechanism), 적합한 최적화 전략(Optimization Strategy)을 통해 이러한 상충하는 영향을 관리해야 한다.

통계적 학습 이론은 지정된 가정(Specified Assumption)하에서 일반화를 분석하기 위한 수학적 프레임워크(Mathematical Framework)를 제공한다. 바프니크--체르보넨키스 차원(Vapnik--Chervonenkis Dimension, VC Dimension), 라데마허 복잡도(Rademacher Complexity), 확률적으로 근사적으로 올바른 학습(Probably Approximately Correct Learning, PAC Learning)과 같은 개념은 가설 공간 용량(Hypothesis Space Capacity), 표본 크기(Sample Size), 예측 신뢰성 사이의 관계를 특성화한다. 일반화 경계(Generalization Bound)는 기대 성능(Expected Performance)에 대한 이론적 한계를 설명하지만, 현대 심층 신경망(Modern Deep Neural Network)에 대해서는 이러한 경계가 상대적으로 느슨할 수 있다.

정규화(Regularization)는 학습 과정에 제약 조건(Constraint)이나 선호 조건(Preference)을 도입함으로써 일반화 성능을 향상시키는 데 필수적인 역할을 수행한다. L1 페널티(L1 Penalty)와 L2 페널티(L2 Penalty)를 포함한 명시적 정규화 방법(Explicit Regularization Method)은 바람직하지 않은 매개변수 구성(Parameter Configuration)을 억제하며, 드롭아웃(Dropout)과 조기 종료(Early Stopping)는 학습 관측값에 대한 과도한 적응(Excessive Adaptation)을 감소시킬 수 있다. 이러한 메커니즘은 학습된 모델의 실질적 복잡도(Effective Complexity)에 영향을 미치고 더욱 안정적인 통계적 관계를 발견하도록 유도한다.

데이터 품질(Data Quality), 다양성(Diversity), 대표성(Representativeness)은 기계 학습 시스템(Machine Learning System)의 일반화 능력(Generalization Capability)에 상당한 영향을 미친다. 관측값에 체계적 편향(Systematic Bias), 중복 정보(Redundant Information), 관련 운영 조건(Operating Condition)에 대한 불충분한 포괄성(Insufficient Coverage)이 포함되어 있는 경우 대규모 데이터셋(Large Dataset)이 반드시 신뢰할 수 있는 예측을 보장하는 것은 아니다. 대표성 있는 학습 데이터(Representative Training Data)는 오해를 유발하는 통계적 의존성(Statistical Dependency)과 측정 오차(Measurement Error)를 최소화하면서 목표 환경(Target Environment)의 의미 있는 변화를 포착해야 한다.

데이터 증강(Data Augmentation)은 기존 학습 관측값에 통제된 변형(Controlled Variation)을 도입함으로써 일반화 성능을 향상시킨다. 이미지 회전(Image Rotation), 잘라내기(Cropping), 색상 조정(Color Adjustment), 잡음 주입(Noise Injection)과 같은 변환(Transformation)은 관련 환경 변화(Environmental Change)에도 안정적으로 유지되는 표현(Representation)을 모델이 학습하도록 유도할 수 있다. 그러나 데이터 증강 전략(Data Augmentation Strategy)은 부적절한 학습 가정(Learning Assumption)이 도입되는 것을 방지하기 위해 의미 있는 의미론적 정보(Semantic Information)를 보존하고 실제적인 변동(Realistic Variation)을 반영해야 한다.

귀납적 편향(Inductive Bias)은 학습 알고리즘이 유한한 관측값의 범위를 넘어 일반화할 수 있도록 하는 가정과 구조적 선호 조건(Structural Preference)을 설명한다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 지역성(Spatial Locality)과 평행 이동 관련 특성(Translation-Related Property)을 반영하는 반면, 트랜스포머 아키텍처(Transformer Architecture)는 문맥적 관계(Contextual Relationship)를 모델링하기 위해 어텐션 메커니즘(Attention Mechanism)을 사용한다. 적절한 귀납적 편향은 모델이 해당 응용 영역(Application Domain)의 특성에 부합하는 구조를 발견하도록 유도함으로써 학습 효율성(Learning Efficiency)을 향상시킬 수 있다.

현대 딥러닝(Modern Deep Learning)은 높은 수준으로 과매개변수화된 신경망(Highly Overparameterized Neural Network)이 학습 데이터셋을 암기할 수 있는 충분한 용량을 갖추고 있음에도 불구하고 우수한 일반화 성능(Strong Generalization)을 달성할 수 있음을 보여준다. 이중 하강(Double Descent)과 같은 현상은 모델 복잡도와 예측 성능에 관한 전통적인 가정에 새로운 문제를 제기한다. 아키텍처 제약 조건(Architectural Constraint), 암묵적 정규화(Implicit Regularization), 최적화 동역학(Optimization Dynamics), 학습 데이터의 통계적 구조(Statistical Structure)는 학습 과정에서 어떠한 해(Solution)가 발견되는지에 종합적으로 영향을 미친다.

분포 변화(Distribution Shift)는 기계 학습 모델이 기존 개발 환경(Original Development Environment)의 범위를 벗어나 동작할 때 발생하는 중요한 과제이다. 입력 분포(Input Distribution), 목표 분포(Target Distribution), 또는 입력과 출력 사이의 관계 변화는 예측 신뢰성을 감소시킬 수 있다. 따라서 분포 외 일반화(Out-of-Distribution Generalization, OOD Generalization)는 학습된 표현(Learned Representation)이 익숙하지 않은 조건(Unfamiliar Condition)에서도 유용하게 유지되는지를 연구한다. 그러나 임의의 환경 변화(Arbitrary Environmental Change) 전반에 걸쳐 신뢰할 수 있는 성능을 보장할 수는 없다.

전이 학습(Transfer Learning)과 도메인 적응(Domain Adaptation)은 서로 관련된 작업(Task)과 환경(Environment)에 걸쳐 일반화 능력을 확장하기 위한 실질적인 메커니즘을 제공한다. 사전 학습된 모델(Pretrained Model)은 원천 데이터셋(Source Dataset)으로부터 표현을 획득하며, 이러한 표현은 이후 목표 응용 분야(Target Application)에 맞게 적응될 수 있다. 이러한 접근법의 효과는 원천 도메인(Source Domain)과 목표 도메인(Target Domain) 사이의 호환성(Compatibility), 사전 학습된 표현(Pretrained Representation)의 품질, 대표성 있는 적응 데이터(Representative Adaptation Data)의 가용성(Availability)에 따라 달라진다.

일반화 평가(Generalization Assessment)를 위해서는 의도된 배포 조건(Intended Deployment Condition)을 정확하게 반영하는 독립적인 검증 및 테스트 절차(Independent Validation and Testing Procedure)가 필요하다. 교차 검증(Cross-Validation), 외부 테스트 데이터셋(External Test Dataset), 시간적 평가(Temporal Evaluation), 강건성 테스트(Robustness Testing)는 예측 신뢰성에 대한 상호 보완적인 관점(Complementary Perspective)을 제공한다. 다양한 환경 조건(Environmental Condition)과 모집단 하위 집단(Population Subgroup)에 걸쳐 성능을 평가하면 종합 성능 측정값(Aggregate Performance Measurement)만으로는 드러나지 않을 수 있는 잠재적 취약점(Hidden Weakness)을 식별하는 데 도움이 된다.

일반화는 궁극적으로 통계적 학습(Statistical Learning), 모델 최적화(Model Optimization), 신뢰할 수 있는 실제 환경 지능(Reliable Real-World Intelligence) 사이의 연결 고리를 확립한다. 자율 로보틱스(Autonomous Robotics), 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing), 산업 자동화(Industrial Automation)에서 모델은 학습 과정에서 모든 경우를 빠짐없이 표현할 수 없는 조건에서도 동작해야 한다. 신뢰할 수 있는 일반화(Reliable Generalization)를 구현하기 위해서는 데이터 포괄성(Data Coverage), 아키텍처 설계(Architectural Design), 최적화(Optimization), 불확실성 추정(Uncertainty Estimation), 지속적인 성능 모니터링(Continuous Performance Monitoring)에 대한 종합적이고 유기적인 고려가 필요하다.

## 01.05 Evaluation Methods

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

평가 방법(Evaluation Method)은 학습된 모델(Trained Model)의 효과성(Effectiveness), 신뢰성(Reliability), 일반화 능력(Generalization Capability)을 측정하기 위한 체계적인 메커니즘(Systematic Mechanism)을 제공하므로 기계 학습(Machine Learning)의 핵심 요소이다. 평가는 학습 성능(Training Performance)에만 의존하는 대신 학습된 통계적 관계(Statistical Relationship)가 독립적인 관측값(Independent Observation)에서도 유효하게 유지되는지를 검토한다. 적절한 평가는 합리적인 모델 선택(Model Selection)과 신뢰할 수 있는 배포(Reliable Deployment)를 지원한다.

평가 과정(Evaluation Process)은 기계 학습 시스템(Machine Learning System)의 의도된 응용 분야(Intended Application)를 반영하는 측정 가능한 목표(Measurable Objective)를 정의하는 것에서 시작된다. 예측 정확도(Predictive Accuracy)만으로는 실질적인 효과성(Practical Effectiveness)을 충분히 표현하지 못할 수 있으므로 서로 다른 작업(Task)은 서로 다른 평가 기준(Evaluation Criterion)을 요구한다. 따라서 분류(Classification), 회귀(Regression), 군집화(Clustering), 강화 학습(Reinforcement Learning)은 각각의 수학적 목표(Mathematical Objective)와 운영 요구 사항(Operational Requirement)에 부합하는 서로 다른 성능 측정 기준(Performance Measurement)을 사용한다.

분류 정확도(Classification Accuracy)는 평가된 전체 표본(Total Evaluated Sample) 중에서 올바르게 분류된 관측값(Correctly Classified Observation)의 비율을 측정한다. 정확도(Accuracy)는 예측 성능(Predictive Performance)을 직관적으로 나타내는 지표를 제공하지만, 클래스 분포(Class Distribution)가 심각하게 불균형한 경우에는 오해를 유발할 수 있다. 다수 클래스(Majority Class)를 지속적으로 예측하는 모델은 높은 정확도를 달성하면서도 발생 빈도가 낮지만 운영상 중요한 사건(Operationally Important Event)을 인식하지 못할 수 있다.

혼동 행렬(Confusion Matrix)은 예측 레이블(Predicted Label)과 실제 레이블(Actual Label)을 비교함으로써 분류 결과(Classification Outcome)에 대한 구조화된 표현(Structured Representation)을 제공한다. 이진 분류(Binary Classification)에서는 참 양성(True Positive, TP), 참 음성(True Negative, TN), 거짓 양성(False Positive, FP), 거짓 음성(False Negative, FN)을 구분한다. 이러한 범주는 서로 다른 유형의 예측 오차(Prediction Error)를 보여주며, 특정 응용 분야의 요구 사항(Application Requirement)을 반영하는 더욱 유용한 평가 지표(Evaluation Metric)를 계산하기 위한 기반을 확립한다.

정밀도(Precision)는 양성으로 예측된 관측값(Predicted Positive Observation) 중에서 실제로 양성인 관측값의 비율을 측정하는 반면, 재현율(Recall)은 실제 양성 관측값(Actual Positive Observation) 중에서 올바르게 식별된 관측값의 비율을 측정한다. 이러한 지표는 분류 성능(Classification Performance)의 서로 다른 측면을 강조한다. F1 점수(F1 Score)는 정밀도와 재현율을 조화 평균(Harmonic Mean)을 통해 결합함으로써 거짓 양성과 거짓 음성이 모두 중요한 경우 균형 잡힌 성능 측정값(Balanced Performance Measurement)을 제공한다.

수신자 조작 특성 곡선(Receiver Operating Characteristic Curve, ROC Curve)은 참 양성률(True Positive Rate, TPR)과 거짓 양성률(False Positive Rate, FPR)을 비교함으로써 서로 다른 결정 임계값(Decision Threshold)에 걸친 이진 분류 성능을 평가한다. ROC 곡선 아래 면적(Area Under the ROC Curve, ROC-AUC)은 양성 관측값과 음성 관측값을 구별하는 모델의 능력을 종합적으로 나타낸다. 정밀도--재현율 곡선(Precision--Recall Curve, PR Curve)은 상호 보완적인 정보(Complementary Information)를 제공하며, 양성 관측값의 발생 빈도가 상대적으로 낮은 경우 특히 유용하다.

회귀 평가 방법(Regression Evaluation Method)은 예측된 수치값(Predicted Numerical Value)과 관측된 목표값(Observed Target Value) 사이의 차이를 정량화한다. 평균 절대 오차(Mean Absolute Error, MAE)는 예측 오차의 평균 크기를 측정하는 반면, 평균 제곱 오차(Mean Squared Error, MSE)는 더 큰 편차(Deviation)에 더 높은 페널티(Penalty)를 부과한다. 평균 제곱근 오차(Root Mean Squared Error, RMSE)는 예측 오차를 원래 목표 변수의 단위(Original Target Unit)로 표현하며, 결정 계수(Coefficient of Determination, R²)는 평균값 기반 기준 예측(Mean-Based Reference Prediction)과 비교하여 모델의 성능을 측정한다.

확률적 평가(Probabilistic Evaluation)는 예측 확률(Predicted Probability)이 관측된 결과(Observed Outcome)를 정확하게 표현하는지를 검토한다. 로그 손실(Logarithmic Loss)과 브라이어 점수(Brier Score)는 확률적 예측(Probabilistic Prediction)을 평가하며, 보정 분석(Calibration Analysis)은 예측 신뢰도(Predicted Confidence)가 경험적 사건 발생 빈도(Empirical Event Frequency)와 일치하는지를 조사한다. 적절하게 보정된 모델(Well-Calibrated Model)은 불확실성 추정값(Uncertainty Estimate)을 제공하며, 이러한 정보는 안전 필수 시스템(Safety-Critical System)과 불확실한 조건에서의 의사결정(Decision-Making under Uncertainty)에 특히 중요하다.

비지도 학습 평가(Unsupervised Learning Evaluation)는 정답 레이블(Ground-Truth Label)을 이용할 수 없는 경우가 있으므로 추가적인 어려움을 수반한다. 군집화 방법(Clustering Method)은 군집 응집도(Cluster Cohesion)와 군집 분리도(Cluster Separation)를 검토하는 실루엣 계수(Silhouette Coefficient), 데이비스--볼딘 지수(Davies--Bouldin Index)와 같은 내부 평가 지표(Internal Evaluation Metric)를 사용하여 평가할 수 있다. 신뢰할 수 있는 참조 레이블(Reference Label)이 존재하는 경우에는 조정 랜드 지수(Adjusted Rand Index, ARI)와 정규화 상호 정보량(Normalized Mutual Information, NMI)을 포함한 외부 평가 지표(External Evaluation Metric)를 활용할 수 있다.

교차 검증(Cross-Validation)은 서로 다른 데이터셋 분할(Dataset Partition)에 걸쳐 예측 성능을 추정하기 위한 체계적인 메커니즘을 제공한다. K-겹 교차 검증(K-Fold Cross-Validation)에서는 이용 가능한 관측값을 여러 부분집합(Subset)으로 분할하고, 각각의 부분집합을 순차적으로 검증 데이터(Validation Data)로 사용하면서 나머지 부분집합을 학습에 활용한다. 각 폴드(Fold)에서 획득한 성능 측정값을 종합하면 단일 데이터 분할(Single Data Partition)에 대한 의존성을 감소시키고 평가 변동성(Evaluation Variability)에 관한 정보를 획득할 수 있다.

통계적 평가(Statistical Evaluation)는 유한한 테스트 데이터셋(Finite Testing Dataset)과 확률적 학습 절차(Stochastic Training Procedure)에 관련된 불확실성을 고려해야 한다. 신뢰 구간(Confidence Interval), 부트스트랩 재표본 추출(Bootstrap Resampling), 반복 실험(Repeated Experiment)은 측정된 성능의 변동성(Variability)을 정량화하는 데 도움을 준다. 경쟁 모델(Competing Model)을 비교할 때 적절한 통계적 검정(Statistical Test)과 대응 평가 절차(Paired Evaluation Procedure)를 활용하면 관측된 성능 차이(Performance Difference)가 의미 있는 차이인지, 아니면 무작위 변동(Random Variation)에 기인한 것인지를 판단하는 데 도움이 된다.

강건성 평가(Robustness Evaluation)는 기계 학습 모델이 입력 조건(Input Condition)의 변화에도 허용 가능한 성능(Acceptable Performance)을 유지하는지를 조사한다. 이러한 변화에는 측정 잡음(Measurement Noise), 정보 누락(Missing Information), 환경적 외란(Environmental Disturbance), 센서 성능 저하(Sensor Degradation), 분포 변화(Distribution Shift)가 포함될 수 있다. 스트레스 테스트(Stress Testing)와 통제된 교란 실험(Controlled Perturbation Experiment)은 대표성을 갖지만 상대적으로 안정적인 데이터셋을 사용하는 기존 평가 방법(Conventional Evaluation Method)으로는 식별하지 못할 수 있는 취약점(Vulnerability)을 드러낸다.

공정성 평가(Fairness Evaluation)는 관련 모집단 집단(Population Group)이나 운영 범주(Operational Category)에 따라 예측 성능에 상당한 차이가 발생하는지를 검토한다. 종합 성능 측정값(Aggregate Performance Measurement)은 특정 관측값의 부분집합에 영향을 미치는 체계적 취약점(Systematic Weakness)을 감출 수 있다. 집단별 정확도(Group-Specific Accuracy), 오차율(Error Rate), 보정 측정값(Calibration Measurement)은 모델 신뢰성(Model Reliability)에 대한 추가적인 관점을 제공한다. 다만 적절한 공정성 기준(Fairness Criterion)은 응용 분야의 맥락(Application Context)과 근본적인 목표(Underlying Objective)에 따라 달라진다.

현대 딥러닝 평가(Modern Deep Learning Evaluation)는 예측 성능을 넘어 계산 효율성(Computational Efficiency)과 자원 소비량(Resource Consumption)까지 포함한다. 추론 지연 시간(Inference Latency), 처리량(Throughput), 메모리 사용량(Memory Utilization), 에너지 소비량(Energy Consumption), 모델 크기(Model Size)는 실질적인 배포 가능성(Practical Deployment Feasibility)에 영향을 미친다. 이러한 측정 기준은 컴퓨팅 자원(Computational Resource)과 실시간 운영 요구 사항(Real-Time Operational Requirement)이 상당한 제약 조건(Constraint)을 부과하는 엣지 인공지능(Edge AI), 자율 로보틱스(Autonomous Robotics), 임베디드 시스템(Embedded System)에서 특히 중요하다.

벤치마크 데이터셋(Benchmark Dataset)은 기계 학습 아키텍처(Machine Learning Architecture), 최적화 방법(Optimization Method), 학습 전략(Training Strategy)을 비교하기 위한 표준화된 환경(Standardized Environment)을 제공한다. 그러나 기존 벤치마크에 반복적으로 적응하는 과정은 벤치마크 과적합(Benchmark Overfitting)과 지나치게 낙관적인 성능 추정(Overly Optimistic Performance Estimation)을 초래할 수 있다. 따라서 보고된 성능 향상이 일반화 능력의 의미 있는 발전을 나타내는지를 확인하기 위해서는 독립적인 데이터셋(Independent Dataset), 외부 검증(External Validation), 실제적인 배포 시나리오(Realistic Deployment Scenario)가 필요하다.

평가 방법은 궁극적으로 신뢰할 수 있는 인공지능 시스템(Trustworthy Artificial Intelligence System)을 구축하기 위한 실험적 기반(Experimental Foundation)을 확립한다. 효과적인 평가(Effective Evaluation)를 위해서는 통계적 정확도(Statistical Accuracy), 불확실성(Uncertainty), 강건성(Robustness), 공정성(Fairness), 계산 효율성(Computational Efficiency), 운영 적합성(Operational Relevance)에 대한 종합적이고 유기적인 고려가 필요하다. 배포 이후의 지속적인 성능 모니터링(Continuous Performance Monitoring)은 데이터 드리프트(Data Drift)와 새롭게 발생하는 실패 패턴(Emerging Failure Pattern)의 탐지를 추가적으로 지원함으로써 전체 기계 학습 수명 주기(Machine Learning Lifecycle)에 걸친 체계적인 개선(Systematic Improvement)을 가능하게 한다.
