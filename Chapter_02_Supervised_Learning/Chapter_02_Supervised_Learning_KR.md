**Volume 00.02. Modern Deep Learning**

# 02. Supervised Learning

## 02.00 Classification

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

분류(Classification)는 지도 학습(Supervised Learning)의 가장 기본적인 작업 중 하나로, 기계 학습 모델(Machine Learning Model)이 레이블이 지정된 학습 사례를 기반으로 입력 데이터를 사전에 정의된 범주(Category)에 할당하도록 학습하는 과정이다. 연속적인 수치 값을 예측하는 회귀(Regression)와 달리, 분류는 특정 클래스를 나타내는 이산적 출력(Discrete Output)을 생성한다. 주요 목적은 서로 다른 범주를 구별하는 패턴을 발견하고, 이러한 패턴을 이전에 관찰하지 않은 데이터에 일반화(Generalization)하는 것이다.

분류 과정은 입력 특징(Input Feature)과 이에 대응하는 목표 레이블(Target Label)을 포함하는 레이블 데이터셋(Labeled Dataset)에서 시작된다. 입력 특징은 관측 데이터에서 추출된 측정 가능한 특성을 나타내며, 목표 레이블은 올바른 범주를 나타낸다. 학습 과정에서 모델은 예측 레이블(Predicted Label)과 실제 레이블(Actual Label) 사이의 차이를 최소화하도록 내부 매개변수(Internal Parameter)를 조정하면서 입력 특징 공간(Feature Space)과 출력 레이블 공간(Label Space) 사이의 매핑(Mapping)을 학습한다.

분류 문제는 이진 분류(Binary Classification), 다중 클래스 분류(Multiclass Classification), 다중 레이블 분류(Multilabel Classification)로 구분할 수 있다. 이진 분류는 정상 제품과 불량 제품처럼 두 가지 가능한 범주를 구별한다. 다중 클래스 분류는 관측 데이터를 상호 배타적인(Mutually Exclusive) 여러 범주 중 하나에 할당하는 반면, 다중 레이블 분류는 하나의 관측 데이터에 여러 범주가 동시에 연관될 수 있도록 한다.

분류의 핵심 개념 중 하나는 결정 경계(Decision Boundary)이며, 이는 서로 다른 클래스에 해당하는 특징 공간(Feature Space)의 영역을 분리한다. 단순한 분류 알고리즘(Classification Algorithm)은 선형 결정 경계(Linear Decision Boundary)를 구성하는 반면, 더욱 발전된 모델은 복잡한 비선형 결정 경계(Nonlinear Decision Boundary)를 생성한다. 이러한 경계의 기하학적 구조는 기반 데이터 분포(Data Distribution), 특징 표현(Feature Representation), 모델 아키텍처(Model Architecture), 학습 과정에서 사용되는 최적화 전략(Optimization Strategy)에 따라 달라진다.

로지스틱 회귀(Logistic Regression)는 관측 데이터가 특정 클래스에 속할 확률을 추정하는 전통적인 분류 알고리즘이다. 이진 분류에서는 시그모이드 함수(Sigmoid Function)가 입력 특징의 선형 결합(Linear Combination)을 0과 1 사이의 확률로 변환한다. 다중 클래스 문제에서는 다항 로지스틱 회귀(Multinomial Logistic Regression)가 일반적으로 소프트맥스 함수(Softmax Function)를 사용하여 상호 배타적인 범주 전체에 걸쳐 정규화된 확률 분포(Normalized Probability Distribution)를 생성한다.

확률적 분류(Probabilistic Classification)는 불확실성(Uncertainty)이 존재하는 상황에서 의사결정(Decision-Making)을 수행하기 위한 수학적 프레임워크(Mathematical Framework)를 제공한다. 확률적 모델(Probabilistic Model)은 단순히 범주형 예측(Categorical Prediction)을 생성하는 대신 가능한 결과와 관련된 조건부 확률(Conditional Probability)을 추정한다. 이후 결정 규칙(Decision Rule)은 이러한 확률, 결정 임계값(Decision Threshold), 오분류 비용(Misclassification Cost)에 따라 적절한 범주를 선택한다. 이러한 접근 방식은 잘못된 예측이 서로 다른 수준의 결과를 초래하는 경우 특히 유용하다.

전통적인 기계 학습(Traditional Machine Learning)은 서로 다른 계산적 특성과 통계적 특성을 가진 다양한 분류 알고리즘을 제공한다. 결정 트리(Decision Tree)는 계층적 결정 규칙(Hierarchical Decision Rule)을 구성하고, 서포트 벡터 머신(Support Vector Machine, SVM)은 최대 마진(Maximum Margin)을 갖는 분리 경계를 식별하며, 최근접 이웃 방법(Nearest-Neighbor Method)은 국소적 유사성(Local Similarity)에 따라 관측 데이터를 분류한다. 앙상블 방법(Ensemble Method)은 여러 예측 모델(Predictive Model)을 결합하여 분류 정확도(Classification Accuracy), 안정성(Stability), 일반화 성능(Generalization Performance)을 향상시킨다.

딥러닝(Deep Learning)은 계층적 표현 학습(Hierarchical Representation Learning)을 통해 분류 능력을 확장한다. 심층 신경망(Deep Neural Network)은 수작업으로 설계된 특징(Manually Engineered Feature)에만 의존하는 대신 원시 데이터(Raw Data)에서 관련 표현(Representation)을 자동으로 발견한다. 신경망의 초기 계층(Early Layer)은 일반적으로 기본적인 패턴을 포착하며, 더욱 깊은 계층(Deeper Layer)은 이러한 패턴을 점차 추상적인 표현(Abstract Representation)으로 통합하여 다양한 응용 분야에서 복잡한 분류 결정을 지원한다.

합성곱 신경망(Convolutional Neural Network, CNN)은 합성곱 연산(Convolution Operation)을 통해 공간적 특징(Spatial Feature)을 학습함으로써 이미지 분류(Image Classification) 기술을 크게 발전시켰다. 이러한 신경망은 시각 정보(Visual Information)를 경계선(Edge), 질감(Texture), 형태(Shape), 의미론적 객체(Semantic Object)에 대한 표현으로 점진적으로 변환한다. 트랜스포머 아키텍처(Transformer Architecture)는 어텐션 메커니즘(Attention Mechanism)을 통해 입력 요소 사이의 관계를 모델링함으로써 분류 능력을 더욱 확장하며, 이미지, 텍스트, 오디오 및 멀티모달 정보(Multimodal Information)를 포함하는 다양한 응용 분야를 지원한다.

분류 모델의 학습 목표(Training Objective)는 일반적으로 교차 엔트로피 손실(Cross-Entropy Loss)을 사용하여 정의된다. 이러한 손실 함수(Loss Function)는 예측 확률 분포(Predicted Probability Distribution)와 실제 목표 레이블 사이의 차이를 측정하며, 잘못된 예측, 특히 높은 신뢰도(Confidence)로 수행된 잘못된 예측에 불이익(Penalty)을 부여한다. 최적화 알고리즘(Optimization Algorithm)은 손실을 감소시키기 위해 모델 매개변수(Model Parameter)를 갱신하며, 역전파(Backpropagation)는 심층 신경망 아키텍처 전체에서 효율적인 기울기 계산(Gradient Computation)을 가능하게 한다.

분류 성능(Classification Performance)은 학습 데이터(Training Data)의 품질(Quality)과 대표성(Representativeness)에 크게 의존한다. 잘못된 데이터 주석(Annotation), 불충분한 표본(Sample), 중복된 관측 데이터, 편향된 데이터 분포(Biased Data Distribution)는 예측 신뢰성(Predictive Reliability)을 크게 저하시킬 수 있다. 효과적인 데이터 준비(Data Preparation)에는 레이블 검증(Label Verification), 특징 정규화(Feature Normalization), 적절한 데이터 증강(Data Augmentation), 대표성을 갖춘 데이터셋 분할(Dataset Partitioning)이 포함되며, 이를 통해 정보 누출(Information Leakage)을 방지하고 의미 있는 성능 평가를 지원한다.

클래스 불균형(Class Imbalance)은 특정 범주가 다른 범주보다 훨씬 빈번하게 나타날 때 발생하는 중요한 문제이다. 불균형 데이터(Imbalanced Data)로 학습된 모델은 높은 전체 정확도(Overall Accuracy)를 달성하면서도 중요한 소수 클래스(Minority Class)를 인식하지 못할 수 있다. 과표본추출(Oversampling), 과소표본추출(Undersampling), 클래스 가중치 손실 함수(Class-Weighted Loss Function), 초점 손실(Focal Loss)과 같은 기법은 모델 학습 과정에서 충분히 표현되지 않은 범주의 상대적인 영향력을 증가시킴으로써 이러한 문제를 완화할 수 있다.

분류 모델의 평가(Evaluation)에는 예측 성능의 다양한 측면을 반영하는 평가 지표(Evaluation Metric)가 필요하다. 정확도(Accuracy)는 올바른 예측의 비율을 측정하며, 정밀도(Precision)는 양성 예측(Positive Prediction)의 신뢰성을 평가하고, 재현율(Recall)은 실제 양성 표본(Positive Sample)을 식별하는 능력을 측정한다. F1 점수(F1 Score)는 정밀도와 재현율 사이의 균형을 나타내며, 혼동 행렬(Confusion Matrix)은 올바른 예측과 오분류 패턴(Misclassification Pattern)에 대한 상세한 표현을 제공한다.

신뢰할 수 있는 분류를 위해서는 학습 환경(Training Environment)을 넘어서는 일반화 능력(Generalization Capability)도 필요하다. 과적합(Overfitting)은 모델이 다른 환경에도 적용할 수 있는 관계를 학습하는 대신 학습 데이터에 특화된 패턴을 암기할 때 발생한다. 정규화(Regularization), 교차 검증(Cross-Validation), 조기 종료(Early Stopping), 독립적 테스트(Independent Testing)는 이러한 위험을 감소시키는 데 도움이 된다. 또한 확률 보정(Probability Calibration)과 불확실성 추정(Uncertainty Estimation)은 분류 모델이 익숙하지 않거나 모호한 관측 데이터를 접할 때 신뢰할 수 있는 의사결정을 지원한다.

산업 및 로봇 응용 분야(Industrial and Robotic Application)에서 분류는 자동화 검사(Automated Inspection), 장비 고장 진단(Equipment Fault Diagnosis), 환경 인식(Environmental Perception), 지능형 의사결정(Intelligent Decision-Making)을 가능하게 한다. 현대적인 시스템은 제한된 레이블 데이터(Labeled Data)로 분류 성능을 향상시키기 위해 사전 학습된 기반 모델(Pretrained Foundation Model), 전이 학습(Transfer Learning), 멀티모달 표현(Multimodal Representation)을 점차 통합하고 있다. 이러한 시스템의 실질적인 효과는 예측 정확도(Predictive Accuracy), 계산 효율성(Computational Efficiency), 강건성(Robustness), 변화하는 운영 조건(Operational Condition)에서의 지속적인 모니터링(Continuous Monitoring)에 따라 결정된다.

## 02.01 Regression

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

회귀(Regression)는 입력 데이터(Input Data)로부터 연속적인 수치 값(Continuous Numerical Value)을 예측하는 데 중점을 두는 지도 학습(Supervised Learning)의 기본적인 작업이다. 관측 데이터를 사전에 정의된 범주에 할당하는 분류(Classification)와 달리, 회귀는 독립 변수(Independent Variable)와 종속 변수(Dependent Variable) 사이의 정량적 관계(Quantitative Relationship)를 추정한다. 주요 목적은 이전에 관찰하지 않은 데이터에 대해서도 수치적 결과를 정확하게 예측할 수 있는 수학적 또는 계산적 모델(Mathematical or Computational Model)을 구축하는 것이다.

회귀 모델(Regression Model)은 입력 특징(Input Feature)과 이에 대응하는 수치적 목표 값(Numerical Target Value)을 포함하는 레이블 데이터셋(Labeled Dataset)으로부터 학습한다. 입력 특징은 관측 대상 시스템의 측정 가능한 특성을 설명하며, 목표 값은 예측하고자 하는 물리량 또는 수치적 값을 나타낸다. 학습 과정에서 모델은 예측 값(Predicted Value)과 실제 값(Actual Value) 사이의 차이를 최소화하도록 내부 매개변수(Internal Parameter)를 조정함으로써 입력과 출력 사이의 근본적인 관계를 근사화(Approximation)한다.

선형 회귀(Linear Regression)는 가장 단순하면서도 널리 사용되는 회귀 알고리즘(Regression Algorithm) 중 하나이다. 선형 회귀는 종속 변수의 기댓값(Expected Value)이 독립 변수의 선형 결합(Linear Combination)과 절편(Intercept)으로 표현될 수 있다고 가정한다. 모델 매개변수(Model Parameter)는 일반적으로 보통 최소제곱법(Ordinary Least Squares, OLS)을 사용하여 추정되며, 이 방법은 전체 학습 데이터셋(Training Dataset)에서 예측 값과 관측 값 사이의 차이를 제곱한 값의 합을 최소화한다.

다중 선형 회귀(Multiple Linear Regression)는 여러 독립 변수를 예측 과정에 포함함으로써 단순 선형 회귀(Simple Linear Regression)를 확장한다. 각각의 회귀 계수(Regression Coefficient)는 다른 특징을 일정하게 유지한 상태에서 해당 특징이 미치는 추정된 기여도를 나타낸다. 이러한 접근 방식은 변수 사이의 관계를 분석하기 위한 해석 가능한 프레임워크(Interpretable Framework)를 제공하지만, 특징 사이에 상관관계(Correlation)가 존재하는 경우 개별 회귀 계수의 추정 결과가 불안정해질 수 있다.

다항 회귀(Polynomial Regression)는 입력 특징에 대한 고차 변환(Higher-Order Transformation)을 도입함으로써 선형 모델링(Linear Modeling)을 확장한다. 결과적으로 입력과 출력 사이의 관계는 비선형(Nonlinear)이 되지만, 모델 자체는 회귀 계수에 대해서 여전히 선형성을 유지한다. 다항 회귀는 단순 선형 회귀로 표현할 수 없는 곡선 형태의 관계를 포착할 수 있지만, 지나치게 높은 다항식 차수(Polynomial Degree)는 과적합(Overfitting)을 발생시키고 일반화 성능(Generalization Performance)을 저하시킬 수 있다.

정규화 회귀(Regularized Regression)는 학습 목표(Training Objective)에 추가적인 페널티(Penalty)를 도입하여 모델 복잡도(Model Complexity)를 제어한다. 릿지 회귀(Ridge Regression)는 지나치게 큰 회귀 계수를 억제하기 위해 L2 정규화(L2 Regularization)를 적용하는 반면, 라쏘 회귀(Lasso Regression)는 희소 매개변수 표현(Sparse Parameter Representation)을 유도하기 위해 L1 정규화(L1 Regularization)를 사용한다. 엘라스틱 넷(Elastic Net)은 두 가지 접근 방식을 결합하여 고차원 데이터셋(High-Dimensional Dataset)에서 모델 복잡도를 제어하고 특징 선택(Feature Selection)을 수행하기 위한 유연한 메커니즘을 제공한다.

회귀 모델은 일반적으로 수치적 예측 오차(Numerical Prediction Error)를 정량화하는 손실 함수(Loss Function)를 사용하여 학습된다. 평균 제곱 오차(Mean Squared Error, MSE)는 오차를 제곱하기 때문에 큰 편차에 더 강한 페널티를 부여하는 반면, 평균 절대 오차(Mean Absolute Error, MAE)는 각각의 편차에 비례하는 페널티를 부여한다. 후버 손실(Huber Loss)은 이차 함수와 선형 함수의 특성을 결합하여 작은 예측 오차에 대한 민감도(Sensitivity)와 비정상적으로 큰 잔차(Residual)에 대한 강건성(Robustness) 사이의 절충점을 제공한다.

전통적인 기계 학습(Traditional Machine Learning)은 기존의 통계적 모델(Statistical Model)을 넘어 다양한 비선형 회귀 방법(Nonlinear Regression Method)을 제공한다. 결정 트리 회귀(Decision Tree Regression)는 특징 공간(Feature Space)을 여러 영역으로 분할하고 각각의 영역에서 수치적 예측을 생성한다. 랜덤 포레스트 회귀(Random Forest Regression)는 여러 결정 트리의 예측 결과를 통합하며, 그래디언트 부스팅(Gradient Boosting)은 예측 오차를 감소시키는 모델을 순차적으로 구축한다. 서포트 벡터 회귀(Support Vector Regression, SVR)는 마진 최적화(Margin Optimization)를 기반으로 하는 또 다른 접근 방식을 제공한다.

딥러닝(Deep Learning)은 다층 신경망 아키텍처(Multilayer Neural Network Architecture)를 통해 회귀 능력을 크게 확장한다. 심층 신경망(Deep Neural Network, DNN)은 사전에 정의된 수학적 관계를 가정하는 대신 학습 데이터로부터 복잡한 비선형 매핑(Nonlinear Mapping)을 직접 학습한다. 은닉 계층(Hidden Layer)은 입력 특징을 의미 있는 표현(Representation)으로 점진적으로 변환하며, 출력 계층(Output Layer)은 목표 변수(Target Variable)와 응용 분야의 요구사항(Application Requirement)에 적합한 연속적인 수치 예측을 생성한다.

신경망 기반 회귀 모델(Neural Regression Model)의 최적화(Optimization)는 일반적으로 기울기 기반 학습 알고리즘(Gradient-Based Learning Algorithm)을 사용하여 수행된다. 순전파(Forward Propagation) 과정에서 신경망은 예측 수치 값을 계산하고, 손실 함수는 예측 오차를 측정한다. 역전파(Backpropagation)는 신경망 전체에 걸쳐 기울기(Gradient)를 계산하며, 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 아담(Adam) 같은 최적화 알고리즘(Optimization Algorithm)이 만족할 만한 성능에 도달할 때까지 모델 매개변수를 반복적으로 갱신할 수 있도록 한다.

회귀 성능(Regression Performance)은 수치적 예측 정확도(Numerical Prediction Accuracy)의 특성을 나타내는 평가 지표(Evaluation Metric)를 사용하여 평가된다. 평균 절대 오차(Mean Absolute Error, MAE)는 절대 편차의 평균을 측정하며, 평균 제곱근 오차(Root Mean Squared Error, RMSE)는 제곱된 예측 오차의 평균에 제곱근을 적용하여 원래 목표 변수의 단위로 오차의 크기를 표현한다. 일반적으로 R-제곱(R-Squared, R²)이라고 알려진 결정 계수(Coefficient of Determination)는 평균값을 일정하게 예측하는 기준 모델(Constant Mean Predictor)에 대한 상대적인 성능을 측정하며, 예측이 특히 부정확한 경우 음수 값을 가질 수도 있다.

신뢰할 수 있는 회귀(Regression)를 위해서는 관측 값과 예측 값 사이의 차이를 나타내는 잔차(Residual)에 대한 신중한 분석이 필요하다. 잔차 패턴(Residual Pattern)은 체계적인 예측 편향(Systematic Prediction Bias), 비선형 관계(Nonlinear Relationship), 불균등한 오차 분산(Unequal Error Variance), 누락된 설명 변수(Missing Explanatory Variable)를 발견하는 데 도움이 된다. 데이터 전처리(Data Preprocessing), 특징 스케일링(Feature Scaling), 정규화(Regularization), 독립적 검증(Independent Validation)은 모델 신뢰성(Model Reliability)을 향상시키지만, 회귀 모델은 관측된 조건의 범위를 벗어나 외삽(Extrapolation)을 수행할 때 여전히 낮은 성능을 나타낼 수 있다.

확률적 회귀(Probabilistic Regression)는 수치적 결과와 관련된 불확실성(Uncertainty)을 추정함으로써 기존의 점 예측(Point Prediction)을 확장한다. 확률적 모델(Probabilistic Model)은 단일 기댓값만을 생성하는 대신 예측 분포(Predictive Distribution), 예측 구간(Prediction Interval), 조건부 분위수(Conditional Quantile)를 생성할 수 있다. 가우시안 프로세스 회귀(Gaussian Process Regression), 베이지안 신경망(Bayesian Neural Network), 분위수 회귀(Quantile Regression)는 불확실성을 표현하고 위험 인식 기반 의사결정(Risk-Aware Decision-Making)을 지원하기 위한 서로 다른 메커니즘을 제공한다.

산업 및 피지컬 AI 응용 분야(Industrial and Physical AI Application)에서 회귀는 장비 수명 추정(Equipment Lifetime Estimation), 에너지 소비량 예측(Energy Consumption Forecasting), 배터리 상태 추정(Battery State Estimation), 로봇 위치 예측(Robotic Position Prediction), 예지 보전(Predictive Maintenance)을 가능하게 한다. 현대적인 회귀 시스템(Modern Regression System)은 멀티모달 센서 정보(Multimodal Sensor Information), 사전 학습된 표현(Pretrained Representation), 도메인 특화 물리적 제약 조건(Domain-Specific Physical Constraint)을 점차 통합하고 있다. 이러한 시스템의 효과는 예측 정확도(Prediction Accuracy), 불확실성 인식(Uncertainty Awareness), 계산 효율성(Computational Efficiency), 변화하는 운영 조건(Operational Condition)에서의 강건성(Robustness)에 따라 결정된다.

## 02.02 Decision Trees

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

결정 트리(Decision Tree)는 계층적 의사결정 구조(Hierarchical Decision-Making Structure)를 통해 분류(Classification)와 회귀(Regression)를 수행하는 기본적인 지도 학습 모델(Supervised Learning Model)이다. 결정 트리는 입력 데이터를 점진적으로 더 작고 동질적인 부분집합(Subset)으로 분할하는 일련의 조건부 규칙(Conditional Rule)을 통해 예측 관계를 표현한다. 많은 수학적 모델(Mathematical Model)과 달리, 결정 트리는 개별 입력 특징(Input Feature)이 예측 결과(Predictive Outcome)에 어떻게 기여하는지를 직관적으로 표현한다.

결정 트리는 루트 노드(Root Node), 내부 결정 노드(Internal Decision Node), 분기(Branch), 리프 노드(Leaf Node)로 구성된다. 루트 노드는 전체 학습 데이터셋(Training Dataset)을 나타내며, 내부 노드는 입력 특징과 관련된 특정 조건을 평가한다. 분기는 이러한 평가에서 발생할 수 있는 결과를 나타내고, 리프 노드는 최종 예측(Final Prediction)을 제공한다. 루트 노드에서 리프 노드까지 이어지는 각각의 경로(Path)는 개별 관측 데이터에 적용할 수 있는 일련의 결정 규칙(Decision Rule)을 정의한다.

결정 트리의 구축 과정은 일반적으로 재귀적 분할(Recursive Partitioning)을 포함하며, 이 과정에서 학습 데이터셋은 선택된 특징 조건에 따라 반복적으로 분할된다. 각각의 내부 노드에서 학습 알고리즘(Learning Algorithm)은 분할된 부분집합의 동질성(Homogeneity)을 향상시키는 분할 조건(Split Condition)을 탐색한다. 이러한 과정은 사전에 정의된 종료 조건(Stopping Condition)이 충족될 때까지 계속되며, 특징과 목표 변수(Target Variable) 사이의 관계를 포착하는 계층적 모델(Hierarchical Model)을 생성한다.

분류 트리(Classification Tree)는 일반적으로 후보 분할(Candidate Split)의 효과를 평가하기 위해 불순도 측정 지표(Impurity Measure)를 사용한다. 지니 불순도(Gini Impurity)는 노드 내부의 클래스 분포(Class Distribution)에 따라 레이블을 무작위로 할당할 때 관측 데이터가 잘못 분류될 확률을 측정한다. 엔트로피(Entropy)는 확률 분포(Probability Distribution) 내부의 불확실성(Uncertainty)을 측정하며, 정보 이득(Information Gain)은 데이터셋을 더욱 동질적인 부분집합으로 분할함으로써 달성되는 엔트로피 감소량을 정량화한다.

회귀 트리(Regression Tree)는 유사한 계층적 원리(Hierarchical Principle)에 따라 작동하지만, 범주형 출력(Categorical Output) 대신 연속적인 수치 예측(Continuous Numerical Prediction)을 생성한다. 후보 분할은 일반적으로 제곱 오차 감소(Squared Error Reduction) 또는 절대 오차 감소(Absolute Error Reduction)와 같은 기준을 사용하여 평가된다. 각각의 리프 노드는 특징 공간(Feature Space)의 특정 영역을 나타내며, 일반적으로 해당 학습 관측 데이터와 관련된 목표 값(Target Value)의 평균(Mean) 또는 중앙값(Median)을 계산하여 수치적 예측을 생성한다.

결정 트리 알고리즘(Decision Tree Algorithm)은 주로 분할 기준(Splitting Criterion), 분기 구조(Branching Structure), 복잡도 제어 메커니즘(Complexity Control Mechanism)에서 차이를 나타낸다. ID3는 정보 이득(Information Gain)을 사용하며, C4.5는 이득 비율(Gain Ratio)을 도입하고 연속형 특징(Continuous Feature)과 결측값(Missing Value)에 대한 처리 능력을 개선함으로써 이러한 접근 방식을 확장한다. 일반적으로 CART라고 알려진 분류 및 회귀 트리(Classification and Regression Trees)는 이진 결정 트리(Binary Decision Tree)를 구축하며, 적절한 최적화 기준(Optimization Criterion)을 통해 분류와 회귀를 모두 지원한다.

학습 과정(Training Process)은 일반적으로 탐욕적 최적화 전략(Greedy Optimization Strategy)을 따르며, 가능한 모든 트리 구조(Tree Structure)를 완전하게 탐색하지 않고 각각의 노드에서 국소적으로 최적인 분할(Locally Optimal Split)을 선택한다. 이러한 접근 방식은 계산 복잡도(Computational Complexity)를 크게 감소시키지만, 전역적으로 최적인 결정 트리(Globally Optimal Decision Tree)를 보장하지는 않는다. 따라서 학습 데이터의 작은 변화도 서로 다른 트리 구조를 생성할 수 있으며, 특히 여러 후보 분할이 유사한 수준의 개선 효과를 제공할 때 이러한 현상이 두드러진다.

과적합(Overfitting)은 결정 트리 학습(Decision Tree Learning)의 주요 한계 중 하나이다. 지나치게 깊은 트리(Deep Tree)는 일반화 가능한 패턴(Generalizable Pattern)을 학습하는 대신 학습 데이터셋 내부의 잡음(Noise), 이상치(Outlier), 우연한 관계(Accidental Relationship)를 포착할 수 있다. 이러한 모델은 높은 학습 정확도(Training Accuracy)를 달성하는 경우가 많지만, 이전에 관찰하지 않은 데이터에서는 낮은 성능을 나타낸다. 최대 트리 깊이(Maximum Tree Depth), 최소 리프 크기(Minimum Leaf Size), 최소 불순도 감소량(Minimum Impurity Reduction)을 제어하면 불필요한 모델 복잡도(Model Complexity)를 제한하는 데 도움이 된다.

트리 가지치기(Tree Pruning)는 예측 가치(Predictive Value)가 충분하지 않은 분기를 제거함으로써 일반화 성능(Generalization Performance)을 향상시키는 또 다른 메커니즘을 제공한다. 사전 가지치기(Pre-Pruning)는 사전에 정의된 종료 기준(Stopping Criterion)을 통해 학습 과정에서 트리의 성장을 제한하는 반면, 사후 가지치기(Post-Pruning)는 이미 구축된 트리를 단순화한다. 비용 복잡도 가지치기(Cost-Complexity Pruning)는 예측 오차(Predictive Error)와 구조적 복잡도(Structural Complexity) 사이의 균형을 유지함으로써 검증(Validation)을 통해 더욱 작고 잠재적으로 신뢰할 수 있는 모델을 선택할 수 있도록 한다.

결정 트리의 주요 장점 중 하나는 해석 가능성(Interpretability)이다. 개별 예측(Individual Prediction)은 결정 경로(Decision Path)를 따라 평가된 일련의 특징 조건(Feature Condition)을 분석함으로써 설명할 수 있다. 특징 중요도 측정 지표(Feature Importance Measure)는 예측 성능(Predictive Performance)에 대한 개별 변수의 기여도를 추가적으로 추정할 수 있다. 그러나 불순도 기반 특징 중요도(Impurity-Based Feature Importance)는 가능한 분할 지점(Split Point)이 많은 특징에 더 높은 중요도를 부여하는 경향이 있으며, 이를 인과관계(Causal Relationship)의 증거로 해석해서는 안 된다.

결정 트리는 수치형 특징(Numerical Feature)과 범주형 특징(Categorical Feature)을 모두 처리할 수 있지만, 범주형 데이터 인코딩(Categorical Encoding)에 대한 요구사항은 구현 방식(Implementation)에 따라 달라진다. 분할 결정은 수치적 거리(Numerical Distance)보다는 주로 특징 값의 순서(Feature Ordering)와 임계값 비교(Threshold Comparison)에 의존하기 때문에 일반적으로 특징 정규화(Feature Normalization)가 필요하지 않다. 일부 구현 방식은 대체 분할(Surrogate Split) 또는 학습된 라우팅 전략(Learned Routing Strategy)을 통해 결측값도 지원하므로, 이질적인 산업 데이터셋(Heterogeneous Industrial Dataset)에 대한 적용 가능성을 향상시킨다.

이러한 장점에도 불구하고 개별 결정 트리(Individual Decision Tree)는 중요한 통계적 한계(Statistical Limitation)를 나타낸다. 결정 트리의 계층적 구조는 학습 표본(Training Sample)의 변화에 매우 민감할 수 있으며, 이는 상대적으로 높은 분산(Variance)을 초래한다. 또한 일반적인 축 정렬 결정 경계(Axis-Aligned Decision Boundary)는 복잡한 기하학적 관계(Geometric Relationship)를 근사하기 위해 많은 분할을 필요로 할 수 있다. 회귀 트리는 구간별 상수 예측(Piecewise Constant Prediction)을 생성하며, 일반적으로 관측된 학습 데이터 범위를 벗어나는 추세를 효과적으로 외삽(Extrapolation)할 수 없다.

앙상블 학습(Ensemble Learning)은 여러 트리 기반 모델(Tree-Based Model)을 결합함으로써 개별 결정 트리의 여러 한계를 해결한다. 랜덤 포레스트(Random Forest)는 부트스트랩 표본추출(Bootstrap Sampling)과 무작위 특징 선택(Randomized Feature Selection)을 통해 분산을 감소시키는 반면, 그래디언트 부스팅(Gradient Boosting)은 기존 앙상블(Ensemble)의 예측 성능을 향상시키는 트리를 순차적으로 구축한다. XGBoost, LightGBM, CatBoost와 같은 현대적인 구현 방식은 구조화 데이터(Structured Data)와 표 형식 데이터(Tabular Data)를 사용하는 기계 학습 문제에 효율적이고 높은 경쟁력을 갖춘 해결책을 제공한다.

결정 트리 모델의 평가(Evaluation)에는 독립적인 검증 데이터셋(Independent Validation Dataset)과 예측 작업(Prediction Task)에 적합한 성능 평가 지표(Performance Metric)가 필요하다. 분류 트리는 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1 Score)를 사용하여 평가할 수 있으며, 회귀 트리는 수치적 오차 지표(Numerical Error Metric)를 사용하여 평가된다. 교차 검증(Cross-Validation)과 하이퍼파라미터 최적화(Hyperparameter Optimization)는 예측 정확도(Predictive Accuracy), 구조적 단순성(Structural Simplicity), 계산 요구사항(Computational Requirement), 일반화 능력(Generalization Capability) 사이의 균형을 유지하면서 적절한 트리 구성(Tree Configuration)을 식별하는 데 도움이 된다.

산업 및 피지컬 AI 응용 분야(Industrial and Physical AI Application)에서 결정 트리는 장비 고장 진단(Equipment Fault Diagnosis), 제조 품질 검사(Manufacturing Quality Inspection), 예지 보전(Predictive Maintenance), 운영 위험 평가(Operational Risk Assessment), 로봇 의사결정 지원(Robotic Decision Support)을 가능하게 한다. 결정 트리의 계산 효율성(Computational Efficiency)과 투명한 의사결정 구조(Transparent Decision Structure)는 제한된 자원을 사용하는 엣지 시스템(Resource-Constrained Edge System)에서 특히 유용하다. 현대적인 AI 아키텍처(Modern AI Architecture)는 트리 기반 모델을 신경망 표현(Neural Representation) 및 멀티모달 센서 특징(Multimodal Sensor Feature)과 결합하여 상호 보완적인 예측 능력(Complementary Predictive Capability)을 확보할 수 있다.

## 02.03 Ensemble Methods

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

앙상블 방법(Ensemble Method)은 여러 개별 모델(Individual Model)의 예측 결과를 결합하여 더욱 정확하고 안정적이며 신뢰할 수 있는 예측 시스템(Predictive System)을 구축하는 지도 학습 기법(Supervised Learning Technique)이다. 앙상블 학습(Ensemble Learning)은 단일 학습 알고리즘(Learning Algorithm)에 의존하는 대신 여러 모델의 상호 보완적인 강점(Complementary Strength)을 활용한다. 근본적인 목적은 기반 데이터 분포(Data Distribution)의 서로 다른 측면을 포착하는 다양한 가설(Hypothesis)을 결합하여 예측 오차(Prediction Error)를 감소시키는 것이다.

앙상블 학습의 효과는 일반적으로 기본 학습기(Base Learner)라고 불리는 구성 모델의 다양성(Diversity)과 예측 능력(Predictive Capability)에 크게 의존한다. 개별 모델이 서로 다른 예측 오차를 생성하는 경우, 이러한 모델의 출력(Output)을 결합하면 개별 모델의 약점이 미치는 영향을 감소시킬 수 있다. 그러나 모든 모델이 높은 상관관계(Correlation)를 갖는 오차를 생성한다면, 결과적으로 구성된 앙상블은 단일 예측 모델(Single Predictive Model)에 비해 제한적인 성능 향상만을 제공할 수 있다.

앙상블 방법은 통계적 학습(Statistical Learning)의 편향-분산 절충 관계(Bias-Variance Trade-off)와 밀접하게 관련되어 있다. 높은 편향(High Bias)을 가진 모델은 중요한 관계를 포착하지 못할 수 있으며, 높은 분산(High Variance)을 가진 모델은 학습 데이터(Training Data)에 지나치게 민감해질 수 있다. 다양한 앙상블 전략(Ensemble Strategy)은 모델 평균화(Model Averaging), 순차적 오차 보정(Sequential Error Correction), 학습 기반 예측 통합(Learned Prediction Aggregation)을 통해 이러한 한계를 해결함으로써 적절한 조건에서 일반화 성능(Generalization Performance)을 향상시킨다.

일반적으로 배깅(Bagging)이라고 알려진 부트스트랩 집계(Bootstrap Aggregating)는 원본 데이터셋(Original Dataset)에서 관측 데이터를 복원 추출(Sampling with Replacement) 방식으로 무작위 표본추출하여 여러 학습 데이터셋(Training Dataset)을 구성한다. 독립적인 기본 학습기는 이러한 부트스트랩 표본(Bootstrap Sample)을 사용하여 학습되며, 이후 각각의 예측 결과가 통합된다. 분류(Classification)에서는 일반적으로 다수결 투표(Majority Voting)를 사용하며, 회귀(Regression)에서는 수치적 평균화(Numerical Averaging)를 사용한다. 배깅은 특히 불안정한 학습 알고리즘(Unstable Learning Algorithm)의 분산을 감소시키는 데 효과적이다.

랜덤 포레스트(Random Forest)는 결정 트리 구축(Decision Tree Construction) 과정에 추가적인 무작위성(Randomness)을 도입함으로써 배깅을 확장한다. 각각의 트리는 부트스트랩 표본을 사용하여 학습되며, 개별 분할 노드(Splitting Node)에서는 후보 특징(Candidate Feature)이 무작위로 선택된다. 이러한 메커니즘(Mechanism)은 트리 사이의 상관관계를 감소시키고 앙상블 다양성(Ensemble Diversity)을 향상시킨다. 랜덤 포레스트는 다양한 분류 및 회귀 문제에서 우수한 예측 성능(Predictive Performance), 계산 확장성(Computational Scalability), 실용적인 강건성(Robustness)을 제공한다.

부스팅(Boosting)은 기본 학습기를 독립적으로 학습하는 대신 순차적으로 학습하는 또 다른 주요 앙상블 전략이다. 각각의 후속 모델(Successive Model)은 이전에 관찰된 오차를 해결함으로써 기존 앙상블의 예측 성능을 향상시키려고 한다. 최종 예측(Final Prediction)은 여러 학습기의 기여도(Contribution)를 결합하며, 이를 통해 상대적으로 단순한 예측 모델을 복잡한 관계(Complex Relationship)를 표현할 수 있는 더욱 강력한 시스템으로 변환한다.

일반적으로 에이다부스트(AdaBoost)라고 알려진 적응형 부스팅(Adaptive Boosting)은 분류 결과(Classification Outcome)에 따라 학습 관측 데이터의 중요도(Importance)를 조정한다. 잘못 분류된 관측 데이터(Misclassified Observation)에는 상대적으로 높은 가중치(Weight)가 부여되며, 이를 통해 후속 학습기(Subsequent Learner)가 분류하기 어려운 사례(Difficult Example)에 집중하도록 유도한다. 개별 학습기는 추정된 성능(Estimated Performance)에 따라 최종 예측에 기여한다. 그러나 잘못된 레이블이 지정된 관측 데이터(Mislabeled Observation)와 이상치(Outlier)에 대한 지나친 민감도(Sensitivity)는 모델의 강건성을 저하시킬 수 있다.

그래디언트 부스팅(Gradient Boosting)은 앙상블 구축 과정을 함수 공간(Function Space)에서 수행되는 반복적 최적화 과정(Iterative Optimization Process)으로 정식화한다. 각각의 새로운 학습기는 현재 예측값에서 평가된 미분 가능한 손실 함수(Differentiable Loss Function)의 음의 기울기(Negative Gradient)를 근사한다. 그래디언트 부스팅은 보정 모델(Corrective Model)을 점진적으로 추가함으로써 전체 학습 목표(Training Objective)를 최소화한다. 학습률(Learning Rate), 트리 깊이(Tree Depth), 정규화 매개변수(Regularization Parameter)는 예측 정확도(Predictive Accuracy)와 모델 복잡도(Model Complexity) 사이의 균형을 제어한다.

XGBoost, LightGBM, CatBoost를 포함하는 현대적인 그래디언트 부스팅 프레임워크(Modern Gradient Boosting Framework)는 특화된 계산 기법(Computational Technique)과 통계적 기법(Statistical Technique)을 통해 기존의 부스팅을 확장한다. XGBoost는 정규화된 목적 함수(Regularized Objective Function)와 효율적인 트리 구축 방식을 통합하는 반면, LightGBM은 히스토그램 기반 학습(Histogram-Based Learning)과 리프 중심 성장(Leaf-Wise Growth) 방식을 사용한다. CatBoost는 예측 편이(Prediction Shift)와 목표값 누출(Target Leakage)을 완화하기 위해 순서 기반 부스팅(Ordered Boosting)과 특화된 범주형 특징 처리(Categorical Feature Processing) 방식을 도입한다.

투표(Voting)와 평균화(Averaging)는 독립적으로 학습된 여러 모델의 예측 결과를 결합하기 위한 단순하고 직관적인 메커니즘이다. 경성 투표(Hard Voting)는 가장 많은 개별 예측을 받은 범주를 선택하는 반면, 연성 투표(Soft Voting)는 추정된 클래스 확률(Class Probability)을 통합한다. 회귀 앙상블(Regression Ensemble)은 일반적으로 산술 평균(Arithmetic Averaging) 또는 가중 평균(Weighted Averaging)을 사용한다. 구성 모델이 서로 다른 수준의 예측 신뢰성(Predictive Reliability)을 나타내는 경우, 적절한 가중치 부여(Weighting)를 통해 성능을 향상시킬 수 있다.

스태킹(Stacking)은 보조 학습 모델(Secondary Learning Model)이 여러 기본 학습기에 의해 생성된 예측 결과를 결합하는 계층적 앙상블 아키텍처(Hierarchical Ensemble Architecture)를 도입한다. 일반적으로 메타 학습기(Meta-Learner)라고 불리는 보조 모델은 상호 보완적인 예측 정보(Complementary Predictive Information)를 통합하는 방법을 학습한다. 메타 학습기의 학습 과정에서는 정보 누출(Information Leakage)을 방지하고 원본 학습 관측 데이터에 대한 과적합(Overfitting) 위험을 감소시키기 위해 일반적으로 폴드 외부 예측(Out-of-Fold Prediction)을 사용한다.

심층 앙상블(Deep Ensemble)은 독립적으로 학습된 여러 딥러닝 모델(Deep Learning Model)을 결합함으로써 앙상블 학습 원리를 현대적인 신경망 아키텍처(Neural Network Architecture)로 확장한다. 모델 다양성(Model Diversity)은 서로 다른 매개변수 초기화(Parameter Initialization), 학습 표본(Training Sample), 신경망 아키텍처, 최적화 구성(Optimization Configuration)으로부터 발생할 수 있다. 신경망 예측(Neural Prediction)을 통합하면 예측 정확도와 불확실성 추정(Uncertainty Estimation) 성능을 향상시킬 수 있지만, 학습(Training)과 추론(Inference) 과정에서 추가적인 계산 자원(Computational Resource)이 필요하다.

앙상블 모델(Ensemble Model)의 평가(Evaluation)에는 예측 성능, 계산 복잡도(Computational Complexity), 일반화 능력(Generalization Capability)에 대한 신중한 고려가 필요하다. 독립적인 검증 데이터셋(Independent Validation Dataset)과 교차 검증(Cross-Validation)은 여러 모델을 결합하는 것이 의미 있는 성능 향상을 제공하는지 판단하는 데 도움이 된다. 앙상블 크기(Ensemble Size), 모델 다양성, 예측 통합(Prediction Aggregation), 하이퍼파라미터 선택(Hyperparameter Selection)은 전체적인 효과에 영향을 미치며, 지나치게 높은 복잡도는 불필요한 계산 비용(Computational Cost)을 초래할 수 있다.

산업 및 피지컬 AI 응용 분야(Industrial and Physical AI Application)에서 앙상블 방법은 장비 고장 진단(Equipment Fault Diagnosis), 자동화 품질 검사(Automated Quality Inspection), 예지 보전(Predictive Maintenance), 환경 인식(Environmental Perception), 운영 예측(Operational Forecasting)을 지원한다. 통계적 모델(Statistical Model), 트리 기반 학습기(Tree-Based Learner), 신경망(Neural Network)을 결합하면 이질적인 센서 입력(Heterogeneous Sensor Input)에 대한 신뢰성(Reliability)을 향상시킬 수 있다. 실제 배포(Deployment)에서는 예측 성능과 추론 지연 시간(Inference Latency), 메모리 사용량(Memory Consumption), 에너지 효율성(Energy Efficiency), 운영 안전성(Operational Safety) 사이의 균형을 유지해야 한다.

현대적인 앙상블 학습(Modern Ensemble Learning)은 사전 학습된 기반 모델(Pretrained Foundation Model), 멀티모달 표현(Multimodal Representation), 특화된 예측 아키텍처(Specialized Predictive Architecture)를 점차 통합하고 있다. 지식 증류(Knowledge Distillation)는 앙상블의 예측 능력을 더 작은 모델로 전달함으로써 기존 예측 성능의 상당 부분을 유지하면서 배포 비용(Deployment Cost)을 감소시킬 수 있다. 앙상블 방법은 전통적인 기계 학습(Classical Machine Learning)과 현대적인 딥러닝(Modern Deep Learning)을 연결하는 중요한 기술로 자리 잡고 있으며, 강건하고 확장 가능한 지능형 시스템(Robust and Scalable Intelligent System)을 구축하기 위한 실용적인 기반을 제공한다.

## 02.04 SVMs

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

일반적으로 SVM이라고 알려진 서포트 벡터 머신(Support Vector Machine, SVM)은 분류(Classification), 회귀(Regression) 및 관련 예측 모델링 작업(Predictive Modeling Task)을 수행하도록 설계된 지도 학습 알고리즘(Supervised Learning Algorithm)이다. 기본 원리는 서로 다른 범주에 속하는 관측 데이터를 분리하는 최적의 결정 경계(Optimal Decision Boundary)를 식별하는 것이다. 주로 분류 오차(Classification Error)를 최소화하는 알고리즘과 달리, SVM은 일반화 성능(Generalization Performance)을 향상시키기 위해 분리 마진(Separation Margin)을 최대화하는 데 중점을 둔다.

이진 분류(Binary Classification)에서 SVM은 특징 공간(Feature Space) 내부에 분리 초평면(Separating Hyperplane)을 구축한다. 초평면(Hyperplane)은 관측 데이터를 서로 다른 두 범주로 분할하는 선형 결정 경계(Linear Decision Boundary)를 나타낸다. 여러 분리 초평면이 존재할 수 있는 경우, 알고리즘은 결정 경계와 가장 가까운 학습 관측 데이터 사이의 최소 거리(Minimum Distance)를 최대화하는 초평면을 선택함으로써 최대 마진 분류기(Maximum-Margin Classifier)를 구축한다.

결정 경계에 가장 가까운 학습 관측 데이터는 서포트 벡터(Support Vector)라고 알려져 있다. 이러한 관측 데이터는 최적 초평면(Optimal Hyperplane)의 위치(Position)와 방향(Orientation)을 결정하는 데 핵심적인 역할을 수행한다. 많은 전통적인 학습 알고리즘(Conventional Learning Algorithm)과 달리, 최종 SVM 결정 함수(Decision Function)는 학습 관측 데이터의 부분집합(Subset)에 직접적으로 의존한다. 이러한 특성은 학습된 분류 경계(Classification Boundary)를 수학적으로 효율적으로 표현할 수 있도록 한다.

최대 마진 원리(Maximum-Margin Principle)는 통계적 학습 이론(Statistical Learning Theory) 및 구조적 위험 최소화(Structural Risk Minimization)와 밀접하게 관련되어 있다. SVM은 분리 마진을 최대화함으로써 만족할 만한 예측 성능(Predictive Performance)을 유지하면서 모델 복잡도(Model Complexity)를 제어하고자 한다. 이러한 접근 방식은 학습 데이터의 변화에 대한 민감도(Sensitivity)를 감소시키고 일반화(Generalization)를 지원하며, 특히 데이터의 차원(Dimensionality)에 비해 사용 가능한 관측 데이터의 수가 상대적으로 적은 경우 효과적이다.

하드 마진 SVM(Hard-Margin SVM)은 학습 관측 데이터가 특징 공간 내에서 완벽하게 분리될 수 있다고 가정한다. 이러한 가정하에서 최적화 과정(Optimization Process)은 분류 오차 없이 모든 관측 데이터를 분리하는 초평면을 식별한다. 그러나 실제 환경의 데이터셋(Real-World Dataset)은 빈번하게 중첩된 클래스(Overlapping Class), 측정 잡음(Measurement Noise), 이상치(Outlier)를 포함하므로 완벽한 분리(Perfect Separation)가 현실적으로 어려우며, 지나치게 제한적인 학습 조건(Restrictive Learning Condition)을 초래할 수 있다.

소프트 마진 SVM(Soft-Margin SVM)은 마진 제약 조건(Margin Constraint)의 제한적인 위반을 허용하는 슬랙 변수(Slack Variable)를 도입함으로써 이러한 한계를 해결한다. 일반적으로 C로 표현되는 정규화 매개변수(Regularization Parameter)는 마진 최대화(Margin Maximization)와 제약 조건 위반에 대한 페널티(Penalty) 사이의 균형을 결정한다. C 값이 클수록 제약 조건 위반에 더 강한 페널티를 부여하는 반면, C 값이 작을수록 일반적으로 더 넓은 마진과 학습 오차(Training Error)에 대한 높은 허용도(Tolerance)를 유도한다.

전통적인 SVM의 기반이 되는 최적화 문제(Optimization Problem)는 볼록 이차 계획법 문제(Convex Quadratic Programming Problem)로 정식화된다. 이러한 수학적 구조(Mathematical Structure)는 잠재적으로 최적이 아닌 국소 해(Local Solution)에 의존하는 대신 전역적으로 최적인 목적 함수 값(Globally Optimal Objective Value)을 식별할 수 있도록 한다. 라그랑주 승수(Lagrange Multiplier)와 쌍대 최적화(Dual Optimization)를 통해 원래의 제약 최적화 문제(Constrained Optimization Problem)는 학습 관측 데이터 사이의 내적(Inner Product)을 포함하는 표현으로 변환될 수 있다.

커널 트릭(Kernel Trick)은 SVM과 관련된 가장 중요한 혁신 중 하나이다. 커널 트릭은 변환된 좌표(Transformed Coordinate)를 명시적으로 계산하지 않고 입력 관측 데이터를 고차원 특징 공간(Higher-Dimensional Feature Space)으로 암묵적으로 매핑(Implicit Mapping)함으로써 비선형 분류(Nonlinear Classification)를 가능하게 한다. 커널 함수(Kernel Function)는 이러한 변환 공간(Transformed Space) 내부의 내적을 계산하며, 이를 통해 SVM은 계산적으로 관리 가능한 연산을 사용하여 복잡한 비선형 결정 경계(Nonlinear Decision Boundary)를 구축할 수 있다.

일반적인 커널 함수에는 선형 커널(Linear Kernel), 다항식 커널(Polynomial Kernel), 방사 기저 함수 커널(Radial Basis Function Kernel, RBF Kernel), 시그모이드 커널(Sigmoid Kernel)이 포함된다. 선형 커널은 근사적으로 선형 분리(Linear Separation)가 가능한 고차원 데이터셋(High-Dimensional Dataset)에서 특히 유용하며, 다항식 커널은 입력 특징(Input Feature) 사이의 상호작용(Interaction)을 포착한다. 방사 기저 함수 커널은 원래 특징 공간 내에서 관측 데이터 사이의 거리에 따라 유사성(Similarity)을 측정함으로써 유연한 비선형 모델링 능력(Nonlinear Modeling Capability)을 제공한다.

커널 선택(Kernel Selection)과 하이퍼파라미터 구성(Hyperparameter Configuration)은 SVM의 성능에 상당한 영향을 미친다. 방사 기저 함수 커널에서 감마 매개변수(Gamma Parameter)는 거리가 증가함에 따라 개별 학습 관측 데이터의 영향력이 얼마나 빠르게 감소하는지를 제어한다. 지나치게 큰 감마 값은 과도하게 국소화된 결정 경계(Overly Localized Decision Boundary)를 생성할 수 있는 반면, 지나치게 작은 감마 값은 중요한 관계를 포착하기 어려울 정도로 평활한 결정 경계(Smooth Decision Boundary)를 생성할 수 있다.

전통적인 SVM 분류기(SVM Classifier)는 기본적으로 이진 분류를 수행하도록 설계되었지만, 분해 전략(Decomposition Strategy)을 통해 다중 클래스 분류 문제(Multiclass Classification Problem)도 해결할 수 있다. 일대다 분류(One-versus-Rest Classification, OvR)는 각각의 범주와 나머지 모든 범주를 구별하는 개별 분류기를 구축한다. 일대일 분류(One-versus-One Classification, OvO)는 개별 범주 쌍(Category Pair)에 대한 분류기를 구축하고, 투표(Voting) 또는 기타 의사결정 통합 메커니즘(Decision Aggregation Mechanism)을 통해 예측 결과를 결합한다.

일반적으로 SVR이라고 알려진 서포트 벡터 회귀(Support Vector Regression, SVR)는 최대 마진 학습 원리(Maximum-Margin Learning Principle)를 연속적인 수치 예측(Continuous Numerical Prediction)으로 확장한다. SVR은 모든 예측 오차(Prediction Error)를 직접 최소화하는 대신 일정 범위 내의 편차에 페널티를 부여하지 않는 엡실론 비민감 영역(Epsilon-Insensitive Region)을 도입한다. 최적화 과정은 모델 평탄성(Model Flatness)과 이러한 영역 외부에서 발생하는 오차 사이의 균형을 유지함으로써 비선형 관계(Nonlinear Relationship)와 잡음이 포함된 관측 데이터(Noisy Observation)를 처리하기 위한 유연한 회귀 프레임워크(Regression Framework)를 제공한다.

효과적인 SVM 구현(Implementation)을 위해서는 신중한 데이터 전처리(Data Preprocessing)와 모델 평가(Model Evaluation)가 필요하다. 많은 커널 함수가 수치적 거리(Numerical Distance) 또는 내적에 의존하기 때문에 특징 스케일링(Feature Scaling)이 특히 중요하다. 교차 검증(Cross-Validation), 하이퍼파라미터 최적화(Hyperparameter Optimization), 독립적 테스트(Independent Testing)는 적절한 모델 구성(Model Configuration)을 식별하는 데 도움이 된다. 분류 평가 지표(Classification Metric)와 회귀 오차 측정 지표(Regression Error Measure)는 예측 작업의 특성과 요구사항에 따라 선택되어야 한다.

이러한 이론적 강점(Theoretical Strength)에도 불구하고, 커널 기반 SVM(Kernel-Based SVM)은 매우 큰 데이터셋(Large-Scale Dataset)에 적용될 때 계산적 한계(Computational Limitation)에 직면한다. 학습 복잡도(Training Complexity)와 메모리 요구사항(Memory Requirement)은 관측 데이터의 수가 증가함에 따라 크게 증가할 수 있으며, 추론 비용(Inference Cost)은 부분적으로 서포트 벡터의 수에 의존한다. 선형 SVM 구현(Linear SVM Implementation), 근사 커널 방법(Approximate Kernel Method), 차원 축소(Dimensionality Reduction)는 확장성(Scalability)을 향상시킬 수 있지만, 이러한 방법의 효과는 응용 분야에 따라 달라진다.

산업 및 피지컬 AI 응용 분야(Industrial and Physical AI Application)에서 SVM은 장비 고장 진단(Equipment Fault Diagnosis), 제조 품질 검사(Manufacturing Quality Inspection), 센서 신호 분류(Sensor Signal Classification), 예지 보전(Predictive Maintenance)을 지원한다. SVM은 레이블 데이터셋(Labeled Dataset)이 제한적이고 특징 표현(Feature Representation)이 잘 구조화되어 있는 경우 특히 유용하다. 현대적인 시스템(Modern System)은 사전 학습된 신경망 표현(Pretrained Neural Representation)과 SVM 분류기를 결합할 수 있으며, 심층 특징 추출(Deep Feature Extraction)과 최대 마진 학습(Maximum-Margin Learning)을 통합함으로써 신뢰할 수 있는 예측 성능(Reliable Predictive Performance)을 달성할 수 있다.

## 02.05 Modern Supervised AI

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

현대적인 지도 학습 인공지능(Modern Supervised Artificial Intelligence)은 발전된 신경망 아키텍처(Advanced Neural Architecture), 대규모 데이터셋(Large-Scale Dataset), 정교한 최적화 알고리즘(Sophisticated Optimization Algorithm), 확장 가능한 계산 인프라(Scalable Computational Infrastructure)를 통합함으로써 전통적인 지도 학습(Traditional Supervised Learning)을 확장한다. 근본적인 목적은 여전히 레이블이 지정된 학습 사례(Labeled Example)로부터 예측 관계(Predictive Relationship)를 학습하는 것이지만, 현대적인 접근 방식은 자동 표현 학습(Automatic Representation Learning), 강건한 일반화(Robust Generalization), 계산 효율성(Computational Efficiency), 복잡한 실제 환경(Real-World Environment)에 대한 적응(Adaptation)을 강조한다.

전통적인 지도 학습은 수작업으로 설계된 특징(Manually Engineered Feature)과 사전에 정의된 수학적 모델(Predefined Mathematical Model)에 크게 의존한다. 현대적인 지도 학습 AI는 원시 관측 데이터(Raw Observation)로부터 계층적 표현(Hierarchical Representation)을 자동으로 추출하는 심층 신경망(Deep Neural Network)을 점차 활용하고 있다. 특징 공학(Feature Engineering)에서 표현 학습(Representation Learning)으로의 이러한 전환은 지능형 시스템(Intelligent System)이 이미지(Image), 자연어(Natural Language), 오디오 신호(Audio Signal), 비디오 스트림(Video Stream), 이질적인 센서 측정값(Heterogeneous Sensor Measurement)을 포함하는 고차원 정보(High-Dimensional Information)를 처리할 수 있도록 한다.

현대적인 지도 학습 아키텍처(Modern Supervised Learning Architecture)는 입력 데이터(Input Data)의 구조적 특성(Structural Characteristic)에 따라 설계된다. 합성곱 신경망(Convolutional Neural Network, CNN)은 공간적 관계(Spatial Relationship)를 효과적으로 포착하는 반면, 순환 신경망(Recurrent Neural Network, RNN)과 트랜스포머(Transformer)는 순차적 정보(Sequential Information)와 문맥적 정보(Contextual Information)를 처리한다. 그래프 신경망(Graph Neural Network, GNN)은 상호 연결된 개체(Interconnected Entity) 사이의 관계를 모델링함으로써 기존의 벡터 표현(Vector Representation)이 충분하지 않을 수 있는 복잡한 시스템(Complex System)에서 지도 학습 기반 예측(Supervised Prediction)을 가능하게 한다.

대규모 지도 학습(Large-Scale Supervised Learning)은 데이터 수집(Data Acquisition), 데이터 주석(Data Annotation), 전처리(Preprocessing), 데이터 증강(Data Augmentation), 품질 검증(Quality Verification)을 지원하는 포괄적인 데이터 엔지니어링 파이프라인(Data Engineering Pipeline)에 의존한다. 레이블 데이터셋(Labeled Dataset)의 신뢰성(Reliability)은 예측 성능(Predictive Performance)과 일반화 능력(Generalization Capability)에 직접적인 영향을 미친다. 현대적인 데이터 주석 시스템(Modern Annotation System)은 적절한 데이터 품질(Data Quality)을 유지하면서 주석 비용(Annotation Cost)을 감소시키기 위해 인간의 전문 지식(Human Expertise), 자동 레이블링(Automated Labeling), 능동 학습(Active Learning), 품질 보증 메커니즘(Quality Assurance Mechanism)을 점차 결합하고 있다.

전이 학습(Transfer Learning)은 현대적인 지도 학습 AI의 핵심 구성 요소(Fundamental Component)이다. 신경망을 무작위 초기화(Random Initialization) 상태에서 처음부터 학습하는 대신, 사전 학습된 모델(Pretrained Model)은 대규모 데이터셋으로부터 획득한 재사용 가능한 표현(Reusable Representation)을 제공한다. 지도 학습 기반 미세 조정(Supervised Fine-Tuning)은 이러한 표현을 특정 다운스트림 작업(Downstream Task)에 적응시킴으로써 계산 요구사항(Computational Requirement)과 레이블 데이터 의존성(Labeled Data Dependency)을 감소시키는 동시에 예측 성능을 향상시키며, 특히 특화된 응용 분야(Specialized Application Domain)에서 효과적이다.

기반 모델(Foundation Model)은 다양한 예측 작업(Prediction Task)에 적응할 수 있는 범용 표현(General-Purpose Representation)을 제공함으로써 지도 학습 패러다임(Supervised Learning Paradigm)을 크게 변화시켰다. 기반 모델의 초기 학습(Initial Training)은 자기 지도 학습 목표(Self-Supervised Objective)를 사용하는 경우가 많지만, 지도 학습 기반 미세 조정은 여전히 작업 특화(Task Specialization)와 행동 정렬(Behavioral Alignment)에 중요한 역할을 수행한다. 이러한 통합(Integration)은 대규모 표현 학습(Large-Scale Representation Learning)과 응용 분야별 지도 학습 최적화(Application-Specific Supervised Optimization) 사이의 연결 관계를 구축한다.

현대적인 지도 학습 최적화(Modern Supervised Optimization)는 수백만 개에서 수십억 개의 매개변수(Parameter)를 포함하는 신경망을 학습하기 위해 모멘텀 기반 확률적 경사 하강법(Stochastic Gradient Descent with Momentum), 아담(Adam), AdamW와 같은 발전된 최적화 알고리즘을 사용한다. 학습률 스케줄링(Learning Rate Scheduling), 기울기 클리핑(Gradient Clipping), 정규화(Normalization), 혼합 정밀도 연산(Mixed-Precision Computation)은 학습 안정성(Training Stability)과 계산 효율성을 향상시킨다. 분산 학습(Distributed Training)은 여러 가속기(Accelerator)와 상호 연결된 컴퓨팅 시스템(Interconnected Computing System)에 걸쳐 최적화를 수행할 수 있도록 한다.

손실 함수 설계(Loss Function Design)는 현대적인 지도 학습 모델(Modern Supervised Model)의 동작 특성(Model Behavior)을 결정하는 데 핵심적인 역할을 수행한다. 교차 엔트로피 손실(Cross-Entropy Loss)은 여전히 분류(Classification)에 널리 사용되며, 평균 제곱 오차(Mean Squared Error, MSE)와 후버 손실(Huber Loss)은 회귀 작업(Regression Task)을 지원한다. 초점 손실(Focal Loss), 대조 손실(Contrastive Loss), 다중 작업 손실 함수(Multitask Loss Function)를 포함하는 특화된 목적 함수(Specialized Objective Function)는 클래스 불균형(Class Imbalance), 표현 품질(Representation Quality), 서로 관련된 여러 예측 목표에 대한 동시 최적화(Simultaneous Optimization) 문제를 해결한다.

다중 작업 지도 학습(Multitask Supervised Learning)은 내부 표현(Internal Representation)을 공유함으로써 단일 신경망 아키텍처(Single Neural Architecture)가 서로 관련된 여러 작업을 동시에 학습할 수 있도록 한다. 예를 들어, 자율 로봇 인식 시스템(Autonomous Robotic Perception System)은 객체 분류(Object Classification), 의미론적 분할(Semantic Segmentation), 깊이 추정(Depth Estimation), 움직임 예측(Motion Prediction)을 공동으로 수행할 수 있다. 공유 표현(Shared Representation)은 계산 효율성과 일반화 성능을 향상시킬 수 있지만, 상충하는 최적화 목표(Conflicting Optimization Objective)는 작업 사이에서 부정적 전이(Negative Transfer)를 발생시킬 수 있다.

멀티모달 지도 학습(Multimodal Supervised Learning)은 개별 정보원(Individual Information Source)만으로 달성할 수 있는 수준을 넘어 예측 능력(Predictive Capability)을 향상시키기 위해 여러 데이터 모달리티(Data Modality)의 정보를 통합한다. 시각 정보(Vision), 언어(Language), 오디오(Audio), 라이다(LiDAR), 레이더(Radar) 및 기타 센서 측정값(Sensor Measurement)은 특화된 융합 아키텍처(Specialized Fusion Architecture)를 통해 결합될 수 있다. 어텐션 메커니즘(Attention Mechanism)과 교차 모달 표현 학습(Cross-Modal Representation Learning)은 모달리티별 특성(Modality Characteristic)의 차이를 처리하면서 모델이 상호 보완적인 정보(Complementary Information)를 활용할 수 있도록 한다.

신뢰할 수 있는 현대적인 지도 학습 AI를 구현하기 위해서는 기존 벤치마크 데이터셋(Conventional Benchmark Dataset)에서 높은 예측 정확도(Predictive Accuracy)를 달성하는 것 이상의 능력이 필요하다. 모델은 데이터 분포 변화(Distribution Shift), 측정 잡음(Measurement Noise), 불완전한 관측 데이터(Incomplete Observation), 적대적 교란(Adversarial Perturbation)에 대한 강건성(Robustness)도 입증해야 한다. 확률 보정(Probability Calibration), 불확실성 추정(Uncertainty Estimation), 분포 외 데이터 탐지(Out-of-Distribution Detection, OOD Detection), 체계적인 검증(Systematic Validation)은 신뢰할 수 없는 예측(Unreliable Prediction)을 식별하고 익숙하지 않은 운영 조건(Operating Condition)에서 적절한 의사결정(Decision-Making)을 지원한다.

모델 압축(Model Compression)과 추론 최적화(Inference Optimization)는 제한된 자원을 사용하는 환경(Resource-Constrained Environment)에 지도 학습 AI를 배포하는 데 필수적이다. 양자화(Quantization), 가지치기(Pruning), 지식 증류(Knowledge Distillation), 저랭크 근사(Low-Rank Approximation)는 계산 요구사항과 메모리 요구사항(Memory Requirement)을 감소시킨다. 하드웨어 인식 최적화(Hardware-Aware Optimization)는 그래픽 처리 장치(Graphics Processing Unit, GPU), 신경망 처리 장치(Neural Processing Unit, NPU), 임베디드 AI 가속기(Embedded AI Accelerator)에서 효율적인 실행을 가능하게 하며, 적절한 정확도(Accuracy)와 에너지 효율성(Energy Efficiency)을 유지하면서 실시간 예측(Real-Time Prediction)을 지원한다.

현대적인 지도 학습 AI는 기계 학습 운영 프레임워크(Machine Learning Operations Framework, MLOps Framework)에 의해 지원되는 지속적인 기계 학습 생명주기(Continuous Machine Learning Lifecycle) 내에서 점차 운영되고 있다. 데이터 버전 관리(Data Versioning), 실험 추적(Experiment Tracking), 자동화 검증(Automated Validation), 모델 배포(Model Deployment), 성능 모니터링(Performance Monitoring)은 예측 시스템(Predictive System)의 체계적인 관리(Systematic Management)를 가능하게 한다. 실제 운영 환경(Operational Environment)에서 수집된 피드백(Feedback)은 변화하는 데이터 분포(Data Distribution)에 대응하기 위한 데이터셋 개선(Dataset Refinement), 주기적 재학습(Periodic Retraining), 통제된 모델 업데이트(Controlled Model Update)를 지원한다.

산업 및 피지컬 AI 응용 분야(Industrial and Physical AI Application)에서 지도 학습은 자동화 검사(Automated Inspection), 예지 보전(Predictive Maintenance), 자율 주행(Autonomous Navigation), 장비 고장 진단(Equipment Fault Diagnosis), 로봇 조작(Robotic Manipulation), 지능형 제어(Intelligent Control)를 지원한다. 실제 배포(Practical Deployment)를 위해서는 예측 모델(Predictive Model)을 센서 처리(Sensor Processing), 시스템 오케스트레이션(System Orchestration), 안전 메커니즘(Safety Mechanism)과 통합해야 한다. 따라서 현대적인 지도 학습 AI는 단순한 학습 알고리즘(Learning Algorithm)의 집합이 아니라 데이터(Data), 모델(Model), 연산(Computation), 운영 지능(Operational Intelligence)을 연결하는 포괄적인 공학 분야(Comprehensive Engineering Discipline)를 나타낸다.
