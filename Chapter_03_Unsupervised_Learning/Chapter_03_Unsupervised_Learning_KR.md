**Volume 00.02. Modern Deep Learning**

# 03. Unsupervised Learning

## 03.00 Clustering

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

군집화(Clustering)는 비지도 학습(Unsupervised Learning)의 기본적인 기법으로, 레이블이 없는 데이터(Unlabeled Data)를 유사성(Similarity), 관계(Relationship), 내재된 구조적 패턴(Underlying Structural Pattern)을 기반으로 의미 있는 그룹으로 구성한다. 지도 분류(Supervised Classification)와 달리 군집화는 사전에 정의된 범주나 주석이 지정된 학습 데이터를 필요로 하지 않는다. 대신 데이터 내부의 자연스러운 그룹을 발견함으로써 인공지능 시스템이 이전에 알려지지 않은 구조를 식별하고 원시 관측 데이터(Raw Observation)로부터 유용한 지식을 추출할 수 있도록 한다.

군집화의 기본 원리는 동일한 군집(Cluster) 내부에 존재하는 데이터 포인트 간의 유사성을 최대화하고 서로 다른 군집 간의 유사성을 최소화하는 것이다. 각 데이터 포인트(Data Point)는 일반적으로 다차원 공간(Multidimensional Space) 내의 특징 벡터(Feature Vector)로 표현된다. 유사성은 유클리드 거리(Euclidean Distance), 맨해튼 거리(Manhattan Distance), 코사인 유사도(Cosine Similarity) 또는 기타 수학적 척도를 사용하여 측정할 수 있다. 적절한 유사성 척도(Similarity Measure)의 선택은 군집화 결과의 품질과 해석에 상당한 영향을 미친다.

군집화 알고리즘(Clustering Algorithm)은 수학적 기반과 동작 메커니즘에 따라 분류할 수 있다. 분할 기반 군집화(Partition-based Clustering)는 데이터세트를 사전에 결정된 수의 그룹으로 분할하며, 계층적 군집화(Hierarchical Clustering)는 데이터 포인트 사이의 중첩된 관계를 구성한다. 밀도 기반 군집화(Density-based Clustering)는 관측 데이터가 집중된 영역을 식별하며, 확률적 군집화(Probabilistic Clustering)는 데이터를 내재된 확률 분포(Probability Distribution)로부터 생성된 표본으로 모델링한다.

K-평균 군집화(K-means Clustering)는 가장 널리 사용되는 분할 기반 군집화 알고리즘 중 하나이다. 이 알고리즘은 지정된 수의 군집 중심점(Cluster Centroid)을 초기화하고 각 데이터 포인트를 가장 가까운 중심점에 반복적으로 할당한다. 이후 각 중심점에 할당된 관측 데이터의 평균 위치를 계산하여 중심점을 갱신한다. 이러한 반복 과정(Iterative Process)은 군집 할당(Cluster Assignment)이 안정화되거나 목적 함수(Objective Function)의 개선 정도가 충분히 작아질 때까지 지속된다.

K-평균(K-means)의 목적은 데이터 포인트와 해당 군집 중심점 사이의 거리 제곱합(Sum of Squared Distances)을 최소화하는 것이다. 계산상의 단순성(Computational Simplicity)은 상대적으로 대규모인 데이터세트와 다양한 산업 응용 분야에 적합하도록 한다. 그러나 K-평균은 군집의 개수를 사전에 지정해야 하며, 중심점 초기화(Centroid Initialization), 이상치(Outlier), 특징 스케일링(Feature Scaling), 불규칙한 군집 형상(Irregular Cluster Geometry)에 민감하다는 한계가 있다.

계층적 군집화(Hierarchical Clustering)는 관측 데이터 사이의 관계를 다단계 구조(Multilevel Structure)로 구성하는 다른 접근 방식을 제공한다. 병합형 계층적 군집화(Agglomerative Hierarchical Clustering)는 개별 데이터 포인트에서 시작하여 유사한 군집들을 점진적으로 병합한다. 분할형 계층적 군집화(Divisive Hierarchical Clustering)는 하나의 군집에서 시작하여 이를 더 작은 그룹으로 재귀적으로 분리한다. 결과적으로 생성된 계층적 구조는 덴드로그램(Dendrogram)이라고 하는 트리 형태의 구조를 통해 표현할 수 있다.

잡음이 있는 응용 분야의 밀도 기반 공간 군집화(Density-Based Spatial Clustering of Applications with Noise), 일반적으로 DBSCAN이라고 알려진 알고리즘은 데이터 포인트의 국소 밀도(Local Density)를 기반으로 군집을 식별한다. 이 알고리즘은 이웃 거리(Neighborhood Distance)와 최소 데이터 포인트 수(Minimum Population) 매개변수를 사용하여 핵심점(Core Point), 경계점(Border Point), 잡음점(Noise Point)을 구분한다. K-평균과 달리 DBSCAN은 사전에 정의된 군집 개수를 필요로 하지 않으며 불규칙한 형태의 구조를 발견할 수 있지만, 서로 다른 밀도는 성능을 복잡하게 만들 수 있다.

확률적 군집화(Probabilistic Clustering)는 각 관측 데이터를 하나의 그룹에 배타적으로 할당하는 대신 확률을 할당함으로써 군집 소속(Cluster Membership)에 불확실성(Uncertainty)을 도입한다. 가우시안 혼합 모델(Gaussian Mixture Model)은 데이터세트를 여러 가우시안 분포(Gaussian Distribution)의 조합으로 표현한다. 모델의 매개변수는 일반적으로 기댓값 최대화 알고리즘(Expectation-Maximization Algorithm)을 통해 추정되며, 이를 통해 시스템은 중첩된 군집과 더욱 유연한 통계적 관계(Statistical Relationship)를 모델링할 수 있다.

스펙트럴 군집화(Spectral Clustering)는 기존의 거리 기반 알고리즘이 포착하기 어려운 복잡한 관계를 발견하기 위해 그래프 이론(Graph Theory)과 선형대수학(Linear Algebra)을 적용한다. 데이터 포인트는 그래프 노드(Graph Node)로 표현되며, 데이터 간의 유사성은 연결 간선(Connecting Edge)의 가중치를 결정한다. 그래프 라플라시안(Graph Laplacian)으로부터 도출된 고유벡터(Eigenvector)는 변환된 표현을 제공하며, 이러한 표현 공간에서는 기존 군집화 기법을 사용하여 의미 있는 군집을 더욱 쉽게 분리할 수 있다.

데이터 전처리(Data Preprocessing)는 군집화 성능에 필수적인 역할을 한다. 수치적 범위가 크게 다른 특징들은 거리 계산(Distance Calculation)을 왜곡하고 잘못된 군집 할당을 생성할 수 있다. 표준화(Standardization), 정규화(Normalization), 결측값 처리(Missing-value Treatment), 특징 선택(Feature Selection)은 일관된 입력 표현을 구축하는 데 도움을 준다. 고차원 데이터세트(High-dimensional Dataset)는 중복 정보(Redundant Information)와 차원의 저주(Curse of Dimensionality)를 완화하기 위해 추가적인 차원 축소(Dimensionality Reduction)를 필요로 할 수 있다.

군집화 품질(Clustering Quality)을 평가하는 것은 실제 정답 레이블(Ground-truth Label)을 확보하기 어려운 경우가 많기 때문에 복잡한 작업이다. 실루엣 점수(Silhouette Score), 데이비스-볼딘 지수(Davies-Bouldin Index), 칼린스키-하라바즈 지수(Calinski-Harabasz Index)와 같은 내부 평가 지표(Internal Evaluation Metric)는 군집의 응집도(Compactness)와 분리도(Separation)를 평가한다. 참조 레이블(Reference Label)을 사용할 수 있는 경우에는 조정 랜드 지수(Adjusted Rand Index)와 정규화 상호 정보량(Normalized Mutual Information)과 같은 외부 평가 지표를 통해 발견된 군집과 알려진 범주 사이의 일치도를 정량화할 수 있다.

현대 딥러닝(Modern Deep Learning)은 신경망 기반 표현 학습(Neural Representation Learning)을 통해 전통적인 군집화의 기능을 확장한다. 오토인코더(Autoencoder), 합성곱 신경망(Convolutional Neural Network), 트랜스포머 기반 인코더(Transformer-based Encoder)는 복잡한 관측 데이터를 압축된 잠재 표현(Compact Latent Representation)으로 변환할 수 있다. 이후 군집화 알고리즘은 학습된 임베딩 공간(Embedding Space)에서 동작하며, 이러한 공간에서는 기존의 고차원 입력 공간보다 의미적 관계(Semantic Relationship)가 더욱 명확하게 구분될 수 있다.

심층 군집화(Deep Clustering)는 표현 학습(Representation Learning)과 군집 할당(Cluster Assignment)을 통합된 최적화 과정(Unified Optimization Process)으로 결합한다. 특징 추출(Feature Extraction)과 군집화를 독립적인 단계로 처리하는 대신, 심층 군집화 기법은 신경망 매개변수(Neural Network Parameter)와 군집 구조(Cluster Structure)를 공동으로 개선한다. 심층 임베딩 군집화(Deep Embedded Clustering)와 같은 기법은 학습된 표현과 보조 목표 분포(Auxiliary Target Distribution)를 활용하여 군집 할당의 일관성을 점진적으로 향상시킨다.

군집화는 산업 인공지능(Industrial AI), 로봇공학(Robotics), 자율 시스템(Autonomous System), 과학적 발견(Scientific Discovery) 등 다양한 분야에서 활용된다. 제조 시스템(Manufacturing System)은 장비의 운전 상태를 그룹화하고 반복적으로 발생하는 생산 패턴을 식별하며 예측 유지보수(Predictive Maintenance)를 지원할 수 있다. 자율 로봇(Autonomous Robot)은 라이다 포인트 클라우드(LiDAR Point Cloud)를 군집화하여 공간적 구조를 식별할 수 있으며, 인식 시스템(Perception System)은 시각적 임베딩(Visual Embedding)을 의미적으로 관련된 객체 또는 환경 범주로 구성할 수 있다.

대규모 군집화(Large-scale Clustering)는 메모리 사용량(Memory Consumption), 거리 계산, 분산 처리(Distributed Processing)와 관련된 계산상의 문제를 발생시킨다. 미니배치 K-평균(Mini-batch K-means), 근사 최근접 이웃 탐색(Approximate Nearest-neighbor Search), GPU 가속(GPU Acceleration), 분산 컴퓨팅(Distributed Computing)은 확장성(Scalability)을 향상시킬 수 있다. 점진적 군집화(Incremental Clustering)와 온라인 군집화(Online Clustering)는 지속적으로 생성되는 데이터 스트림(Data Stream)을 추가로 지원하여 인공지능 시스템이 운용 조건의 변화에 따라 군집 표현을 적응적으로 변경할 수 있도록 한다.

이러한 장점에도 불구하고 군집화는 발견된 그룹이 실제 세계의 의미 있는 범주와 일치한다는 것을 보장하지 않는다. 결과는 데이터 품질(Data Quality), 특징 표현(Feature Representation), 알고리즘의 가정(Algorithmic Assumption), 하이퍼파라미터 선택(Hyperparameter Selection)에 따라 달라진다. 따라서 신뢰할 수 있는 응용 시스템을 구축하기 위해서는 도메인 지식(Domain Knowledge), 안정성 분석(Stability Analysis), 체계적인 검증(Systematic Validation)이 필요하다. 현대 딥러닝에서 군집화는 숨겨진 구조(Hidden Structure)를 발견하고 후속 학습 과정(Subsequent Learning Process)을 지원하는 중요한 기반 기술로 자리 잡고 있다.

## 03.01 Dimensionality Reduction

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

차원 축소(Dimensionality Reduction)는 비지도 학습(Unsupervised Learning)의 기본적인 기법으로, 핵심 정보와 구조적 관계(Structural Relationship)를 보존하면서 고차원 데이터(High-dimensional Data)를 저차원 표현(Lower-dimensional Representation)으로 변환한다. 현대 인공지능 시스템은 수백 또는 수천 개의 특징을 포함하는 데이터세트를 빈번하게 처리하므로, 차원 축소는 계산 효율성(Computational Efficiency), 패턴 발견(Pattern Discovery), 효과적인 기계학습(Machine Learning)을 위한 중요한 기술이다.

데이터세트의 차원성(Dimensionality)은 각 관측 데이터를 표현하는 데 사용되는 특징(Feature) 또는 독립적인 좌표(Independent Coordinate)의 개수를 의미한다. 추가적인 특징은 유용한 정보를 제공할 수 있지만, 과도한 차원성은 종종 정보의 중복성(Redundancy), 잡음(Noise), 계산 복잡성(Computational Complexity)을 증가시킨다. 차원 축소는 원본 데이터의 가장 관련성 높은 특성을 유지하는 압축된 표현(Compact Representation)을 구성함으로써 이러한 문제를 해결한다.

차원의 저주(Curse of Dimensionality)는 차원의 수가 증가함에 따라 발생하는 다양한 수학적 및 계산상의 문제를 의미한다. 고차원 공간(High-dimensional Space)의 부피는 기하급수적으로 증가하며, 이로 인해 사용 가능한 관측 데이터는 점점 더 희소해진다. 거리 측정(Distance Measurement)의 정보 제공 능력이 감소하고 통계적 추정(Statistical Estimation)이 어려워지며, 학습 알고리즘은 신뢰할 수 있는 성능을 달성하기 위해 훨씬 더 큰 규모의 데이터세트를 필요로 할 수 있다.

차원 축소는 일반적으로 특징 선택(Feature Selection)과 특징 추출(Feature Extraction)로 구분할 수 있다. 특징 선택은 후속 분석에 충분한 정보를 제공하는 기존 특징의 부분집합(Subset)을 식별한다. 특징 추출은 원본 변수(Original Variable)를 변환하거나 결합하여 새로운 특징을 구성한다. 특징 선택은 개별 변수의 원래 의미를 보존하는 반면, 특징 추출은 이전에 드러나지 않았던 구조적 관계(Hidden Structural Relationship)를 발견할 수 있다.

주성분 분석(Principal Component Analysis), 일반적으로 PCA라고 알려진 기법은 가장 널리 사용되는 선형 차원 축소(Linear Dimensionality Reduction) 기법 중 하나이다. PCA는 원본 데이터세트의 분산(Variance)이 최대화되는 서로 직교하는 방향(Orthogonal Direction)을 식별한다. 주성분(Principal Component)이라고 하는 이러한 방향은 설명 분산(Explained Variance)에 따라 정렬되며, 이를 통해 데이터세트를 더 적은 수의 정보량이 높은 성분으로 표현할 수 있다.

PCA의 수학적 기반은 공분산 행렬(Covariance Matrix)의 고유값 분해(Eigenvalue Decomposition) 또는 중심화된 데이터 행렬(Centered Data Matrix)의 특이값 분해(Singular Value Decomposition)를 포함한다. 공분산 행렬의 고유벡터(Eigenvector)는 주성분의 방향을 결정하며, 해당 고유값(Eigenvalue)은 각 성분이 포착하는 분산의 크기를 나타낸다. 더 큰 고유값에 해당하는 성분을 유지함으로써 제곱 재구성 오차(Squared Reconstruction Error)를 최소화하면서 차원을 축소할 수 있다.

적절한 주성분 개수를 선택하기 위해서는 정보 보존(Information Preservation)과 표현 복잡성(Representation Complexity) 사이의 균형을 고려해야 한다. 누적 설명 분산(Cumulative Explained Variance)은 차원 축소 이후 얼마나 많은 통계적 변동성(Statistical Variation)이 유지되는지를 결정하기 위한 실용적인 기준을 제공한다. 그러나 높은 분산이 반드시 의미적 중요성(Semantic Importance)과 일치하는 것은 아니며, 낮은 분산을 가진 특징도 특정 응용 분야에서는 중요한 정보를 포함할 수 있다.

특이값 분해(Singular Value Decomposition), 일반적으로 SVD라고 약칭되는 기법은 차원 축소를 위한 또 다른 중요한 수학적 기반을 제공한다. 이 기법은 행렬(Matrix)을 서로 직교하는 특이벡터(Singular Vector)와 해당 특이값(Singular Value)으로 분해한다. 절단 특이값 분해(Truncated SVD)는 지배적인 성분만을 유지하여 저랭크 근사(Low-rank Approximation)를 생성하며, 이는 희소 데이터세트(Sparse Dataset), 문서 분석(Document Analysis), 추천 시스템(Recommendation System), 대규모 행렬 압축(Large-scale Matrix Compression)에 특히 유용하다.

선형 차원 축소(Linear Dimensionality Reduction) 기법은 의미 있는 데이터 구조를 선형 변환(Linear Transformation)을 통해 근사할 수 있는 경우 효과적이다. 그러나 실제 세계의 많은 데이터세트는 선형 투영(Linear Projection)만으로 충분히 표현할 수 없는 복잡한 비선형 관계(Nonlinear Relationship)를 나타낸다. 비선형 차원 축소(Nonlinear Dimensionality Reduction) 기법은 국소 이웃 관계(Local Neighborhood), 기하학적 구조(Geometric Structure), 비선형 통계적 의존성(Nonlinear Statistical Dependency)을 보존함으로써 이러한 한계를 해결하고자 한다.

매니폴드 학습(Manifold Learning)은 고차원 관측 데이터가 원본 특징 공간(Original Feature Space)에 내재된 저차원 기하학적 구조(Lower-dimensional Geometric Structure) 근처에 존재할 수 있다고 가정한다. 아이소맵(Isomap)과 국소 선형 임베딩(Locally Linear Embedding)과 같은 알고리즘은 측지 거리(Geodesic Distance) 또는 국소 재구성 관계(Local Reconstruction Relationship)를 보존함으로써 이러한 내재된 구조를 복원하고자 한다. 이러한 기법의 효과는 충분한 데이터 범위(Data Coverage)와 적절한 이웃 구성(Neighborhood Configuration)에 따라 달라진다.

t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding), 일반적으로 t-SNE라고 알려진 기법은 탐색적 데이터 분석(Exploratory Data Analysis)에 빈번하게 사용되는 비선형 차원 축소 기법이다. 이 기법은 관측 데이터 사이의 유사성을 나타내는 확률 분포(Probability Distribution)를 구성하고 국소 관계(Local Relationship)를 보존하도록 저차원 표현을 최적화한다. 그러나 서로 분리된 그룹 사이의 거리와 시각적으로 나타나는 그룹의 크기는 원본 데이터의 기하학적 구조(Data Geometry)를 정확하게 반영하지 않을 수 있다.

균일 매니폴드 근사 및 투영(Uniform Manifold Approximation and Projection), 일반적으로 UMAP이라고 알려진 기법은 이웃 관계(Neighborhood Relationship)에 대한 그래프 기반 표현(Graph-based Representation)을 구성하고 이에 대응하는 저차원 임베딩(Lower-dimensional Embedding)을 최적화한다. UMAP은 일반적으로 계산 효율성이 높으며 유용한 국소적 구조와 보다 광범위한 구조적 패턴을 보존할 수 있다. 그러나 결과는 하이퍼파라미터 선택(Hyperparameter Selection)에 따라 달라지며, 외형적으로 나타나는 군집을 실제 범주로 자동 해석해서는 안 된다.

현대 딥러닝(Modern Deep Learning)은 오토인코더(Autoencoder)와 기타 표현 학습 아키텍처(Representation Learning Architecture)를 통해 신경망 기반 차원 축소(Neural Dimensionality Reduction)를 도입한다. 오토인코더는 입력 관측 데이터를 잠재 표현(Latent Representation)으로 변환하는 인코더(Encoder)와 원본 입력을 재구성하는 디코더(Decoder)로 구성된다. 제약된 잠재 공간(Constrained Latent Space)은 신경망이 복잡한 데이터의 차원성을 감소시키면서 정보량이 높은 특징을 유지하도록 유도한다.

기존의 선형 변환과 달리 심층 오토인코더(Deep Autoencoder)는 이미지(Image), 오디오 신호(Audio Signal), 센서 측정값(Sensor Measurement), 텍스트 데이터(Textual Data)로부터 계층적 및 비선형 표현(Hierarchical and Nonlinear Representation)을 학습할 수 있다. 이러한 모델의 성능은 신경망 아키텍처(Network Architecture), 학습 목적 함수(Training Objective), 정규화(Regularization), 데이터세트 품질(Dataset Quality)에 따라 달라진다. 변분 오토인코더(Variational Autoencoder)는 구조화된 표현 학습과 생성 모델링(Generative Modeling)을 지원하는 확률적 잠재 표현(Probabilistic Latent Representation)을 추가로 도입한다.

차원 축소는 산업 인공지능(Industrial AI)과 자율 로봇 시스템(Autonomous Robotic System)에서 중요한 역할을 한다. 고차원 센서 측정값(High-dimensional Sensor Measurement)은 장비 모니터링(Equipment Monitoring), 이상 탐지(Anomaly Detection), 환경 인식(Environmental Perception), 센서 융합(Sensor Fusion)을 위한 압축된 표현으로 변환할 수 있다. 축소된 특징 표현(Reduced Feature Representation)은 자원이 제한된 엣지 컴퓨팅 환경(Resource-constrained Edge Computing Environment)에서 메모리 사용량(Memory Consumption), 통신 대역폭(Communication Bandwidth), 추론 지연시간(Inference Latency)을 감소시킬 수 있다.

차원 축소를 평가하기 위해서는 재구성 오차(Reconstruction Error), 설명 분산(Explained Variance), 이웃 관계 보존(Neighborhood Preservation), 계산 효율성(Computational Efficiency), 후속 작업 성능(Downstream Task Performance)을 고려해야 한다. 단일 평가 지표(Evaluation Metric)만으로는 축소된 표현이 모든 관련 정보를 유지한다는 것을 보장할 수 없다. 과도한 압축(Excessive Compression)은 희귀 사건(Rare Event), 미세한 변동(Subtle Variation), 안전 필수 특징(Safety-critical Feature)을 제거할 수 있다. 따라서 신뢰할 수 있는 시스템을 구축하기 위해서는 응용 분야별 검증(Application-specific Validation)과 체계적인 평가(Systematic Evaluation)가 필요하다.

현대 딥러닝에서 차원 축소는 통계적 학습(Statistical Learning), 표현 학습(Representation Learning), 군집화(Clustering), 이상 탐지(Anomaly Detection), 생성 모델링(Generative Modeling)을 연결하는 역할을 한다. 차원 축소의 목적은 단순히 계산 복잡성을 감소시키는 것을 넘어 점점 더 복잡해지는 데이터세트 내부에서 유용한 정보를 포함하는 구조(Informative Structure)를 발견하는 데까지 확장된다. 압축되고 의미 있는 표현(Compact and Meaningful Representation)을 구성함으로써 차원 축소는 확장 가능하고 효과적인 인공지능 시스템(Scalable and Effective AI System)을 구축하기 위한 중요한 기반을 제공한다.

## 03.02 Representation Learning

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

표현 학습(Representation Learning)은 인공지능 시스템이 원시 데이터(Raw Data)로부터 의미 있는 특징(Meaningful Feature)을 자동으로 발견할 수 있도록 하는 비지도 학습(Unsupervised Learning)의 기본 개념이다. 수동으로 설계된 특징에 전적으로 의존하는 대신, 표현 학습은 관측 데이터를 구조화된 수치적 표현(Structured Numerical Representation)으로 변환하여 내재된 데이터 분포(Data Distribution)의 중요한 통계적, 의미적, 맥락적 관계(Statistical, Semantic, and Contextual Relationship)를 포착한다.

전통적인 기계학습(Traditional Machine Learning) 시스템은 도메인 전문가(Domain Expert)가 관련 입력 변수를 수동으로 식별하고 구성하는 특징 공학(Feature Engineering)에 의존하는 경우가 많다. 이러한 접근 방식은 명확하게 정의된 문제에 효과적일 수 있지만, 복잡한 고차원 데이터세트(High-dimensional Dataset)를 처리할 때는 점점 더 어려워진다. 표현 학습은 계산 모델(Computational Model)이 관측 데이터로부터 정보량이 높은 특징(Informative Feature)을 직접 발견할 수 있도록 함으로써 이러한 한계를 해결한다.

표현(Representation)은 특정 특징 공간(Feature Space) 내에서 관측 데이터를 수학적으로 기술한 것이다. 이미지(Image), 오디오 신호(Audio Signal), 텍스트 문서(Textual Document), 센서 측정값(Sensor Measurement)은 각각의 핵심 특성을 인코딩하는 수치 벡터(Numerical Vector)로 변환할 수 있다. 효과적인 표현은 원본 데이터에 포함된 불필요한 중복성(Redundancy), 환경 잡음(Environmental Noise), 관련성이 낮은 변동(Irrelevant Variation)을 감소시키면서 후속 학습 작업(Subsequent Learning Task)에 필요한 정보를 보존한다.

비지도 표현 학습(Unsupervised Representation Learning)은 외부에서 제공되는 목표 레이블(Target Label)을 필요로 하지 않고 유용한 구조를 발견한다. 학습 목적(Learning Objective)은 사용 가능한 관측 데이터의 통계적 특성(Statistical Property), 내부 관계(Internal Relationship), 재구성 요구사항(Reconstruction Requirement)으로부터 도출된다. 이러한 접근 방식은 대량의 레이블 없는 데이터(Unlabeled Data)를 수동으로 주석이 지정된 데이터세트(Manually Annotated Dataset)보다 경제적으로 수집할 수 있는 경우가 많기 때문에 특히 중요하다.

잠재 공간(Latent Space)은 표현 학습의 핵심 개념이다. 잠재 공간은 관측 데이터가 추상적인 수치 표현(Abstract Numerical Representation)으로 인코딩되는 내부 수학적 공간(Internal Mathematical Space)을 의미한다. 이상적으로는 의미 있는 특성을 공유하는 관측 데이터가 이러한 공간 내에서 서로 관련된 영역에 위치한다. 그러나 잠재 표현(Latent Representation)의 구성은 학습 목적(Training Objective), 모델 아키텍처(Model Architecture), 학습 데이터세트(Training Dataset)의 통계적 특성에 따라 달라진다.

오토인코더(Autoencoder)는 비지도 표현 학습에서 널리 사용되는 아키텍처를 제공한다. 인코더(Encoder)는 입력 관측 데이터를 잠재 표현으로 변환하며, 디코더(Decoder)는 이러한 표현으로부터 원본 관측 데이터를 재구성한다. 적절한 아키텍처 제약(Architectural Constraint) 또는 정규화(Regularization)를 적용한 상태에서 재구성 오차(Reconstruction Error)를 최소화함으로써 신경망은 모든 입력의 세부 정보를 단순히 암기하는 대신 정보량이 높은 특성을 보존하도록 학습한다.

희소 표현 학습(Sparse Representation Learning)은 모델이 상대적으로 적은 수의 활성 특징(Active Feature)을 사용하여 관측 데이터를 표현하도록 유도한다. 희소성 제약(Sparsity Constraint)은 효율적인 정보 인코딩(Information Encoding)을 촉진하고 내재된 구조적 구성 요소(Underlying Structural Component)를 발견하는 데 도움을 줄 수 있다. 희소 오토인코더(Sparse Autoencoder)와 사전 학습 알고리즘(Dictionary Learning Algorithm)은 불필요한 특징 활성화(Feature Activation)를 제한하면서 이미지, 신호 및 기타 복잡한 관측 데이터로부터 의미 있는 패턴을 추출하기 위해 이러한 원리를 적용한다.

잡음 제거 오토인코더(Denoising Autoencoder)는 의도적으로 손상된 입력(Corrupted Input)으로부터 원본 관측 데이터를 재구성함으로써 표현 학습을 향상시킨다. 학습 과정에서 잡음(Noise)이나 기타 교란(Disturbance)이 입력 데이터에 추가되며, 신경망은 데이터의 내재된 구조를 복원하도록 요구된다. 이러한 학습 메커니즘(Learning Mechanism)은 특정 환경적 교란(Environmental Disturbance), 측정 오차(Measurement Error), 불완전한 관측 데이터(Incomplete Observation)에도 불구하고 유용한 정보를 유지하는 표현을 개발하도록 유도한다.

계층적 표현 학습(Hierarchical Representation Learning)은 여러 추상화 수준(Level of Abstraction)에 걸쳐 정보를 구성한다. 심층 신경망(Deep Neural Network)에서 초기 계층(Early Layer)은 상대적으로 단순한 특성을 포착할 수 있으며, 후속 계층(Subsequent Layer)은 이러한 특성을 결합하여 점점 더 복잡한 표현을 구성한다. 예를 들어 시각적 표현(Visual Representation)은 경계선(Edge)과 질감(Texture)에서 시작하여 객체 구성 요소(Object Component), 공간적 관계(Spatial Relationship), 상위 수준의 의미적 개념(High-level Semantic Concept)으로 발전할 수 있다.

대조 학습(Contrastive Learning)은 광범위한 수동 주석(Manual Annotation) 없이 의미 있는 표현을 학습하기 위한 또 다른 중요한 접근 방식을 제공한다. 대조 학습은 서로 관련된 관측 데이터의 표현은 가까워지도록 유도하고, 관련성이 없는 관측 데이터의 표현은 서로 분리되도록 한다. 긍정적 관계(Positive Relationship)는 데이터 증강(Data Augmentation) 또는 맥락 정보(Contextual Information)를 통해 구성할 수 있으며, 이를 통해 모델은 데이터 자체로부터 유용한 유사성 구조(Similarity Structure)를 학습할 수 있다.

분리형 표현 학습(Disentangled Representation Learning)은 복잡한 관측 데이터에 포함된 독립적이거나 해석 가능한 변동 요인(Factor of Variation)을 분리하고자 한다. 예를 들어 시각적 표현은 객체의 정체성(Object Identity), 방향(Orientation), 조명(Illumination), 배경 특성(Background Characteristic)을 구분할 수 있다. 추가적인 가정(Assumption)이나 감독(Supervision) 없이 완전한 요인 분리(Disentanglement)를 달성하는 것은 일반적으로 어렵지만, 구조화된 잠재 표현(Structured Latent Representation)은 해석 가능성(Interpretability)을 향상시키고 제어된 정보 조작(Controlled Information Manipulation)을 지원할 수 있다.

표현 학습은 차원 축소(Dimensionality Reduction) 및 군집화(Clustering)와 밀접하게 연결되어 있다. 압축된 임베딩(Compact Embedding)은 고차원 데이터세트 내의 관련성이 낮은 변동을 감소시킴으로써 의미 있는 그룹의 발견을 단순화할 수 있다. 반대로 군집화 목적 함수(Clustering Objective)는 신경망이 잠재 표현을 관측 데이터 사이의 중요한 관계를 반영하는 일관된 구조(Coherent Structure)로 구성하도록 유도하는 추가적인 학습 신호(Learning Signal)를 제공할 수 있다.

현대 파운데이션 모델(Modern Foundation Model)은 대규모 연산 환경에서 표현 학습의 효과를 보여준다. 광범위한 자기지도 사전학습(Self-supervised Pretraining)을 통해 신경망은 다양한 후속 응용 분야(Downstream Application)를 지원할 수 있는 표현을 획득한다. 학습된 임베딩(Learned Embedding)은 이후 분류(Classification), 검색(Retrieval), 분할(Segmentation), 이상 탐지(Anomaly Detection) 및 기타 작업에 전이될 수 있으며, 이를 통해 응용 분야별 레이블 데이터세트(Application-specific Labeled Dataset)에 대한 의존성을 감소시킬 수 있다.

표현 학습은 로봇공학(Robotics)과 물리적 인공지능(Physical AI)에서 특히 중요하다. 자율 시스템(Autonomous System)은 카메라(Camera), 라이다(LiDAR), 마이크로폰(Microphone), 관성 센서(Inertial Sensor) 및 기타 측정 장치(Measurement Device)로부터 획득한 이종 관측 데이터(Heterogeneous Observation)를 해석해야 한다. 학습된 표현(Learned Representation)은 이러한 관측 데이터를 통합하여 환경 조건(Environmental Condition), 객체 특성(Object Characteristic), 공간적 관계(Spatial Relationship), 운용 상태(Operational State)에 대한 압축된 표현을 구성할 수 있다.

표현 품질(Representation Quality)을 평가하기 위해서는 단순히 재구성 정확도(Reconstruction Accuracy)나 학습 손실(Training Loss)을 측정하는 것 이상의 접근이 필요하다. 유용한 표현은 일반화 능력(Generalization), 강건성(Robustness), 의미적 일관성(Semantic Consistency), 후속 작업에서의 효과성(Downstream Task Effectiveness)을 입증해야 한다. 평가 방법에는 선형 프로빙(Linear Probing), 최근접 이웃 분석(Nearest-neighbor Analysis), 전이 학습 실험(Transfer Learning Experiment), 민감도 테스트(Sensitivity Testing)가 포함된다. 비지도 학습에서 표현 학습은 숨겨진 구조(Hidden Structure)를 발견하고 적응 가능한 인공지능 시스템(Adaptable AI System)을 개발하기 위한 중요한 기반을 제공한다.

## 03.03 Anomaly Detection

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

이상 탐지(Anomaly Detection)는 예상되는 조건에서 크게 벗어나는 관측 데이터, 사건 또는 행동 패턴(Behavioral Pattern)을 식별하는 비지도 학습(Unsupervised Learning)의 기본적인 기법이다. 지도 분류(Supervised Classification)와 달리 비지도 이상 탐지(Unsupervised Anomaly Detection)는 비정상 행동에 대한 포괄적인 레이블 데이터(Labeled Data)를 필요로 하지 않는다. 대신 사용 가능한 데이터의 통계적 분포(Statistical Distribution), 구조적 관계(Structural Relationship), 규칙적인 패턴(Regular Pattern)을 학습함으로써 비정상적인 관측 데이터를 발견한다.

이상 현상(Anomaly)은 장비 고장(Equipment Failure), 측정 오차(Measurement Error), 예상하지 못한 환경 변화(Environmental Change), 부정행위(Fraudulent Activity) 또는 이전에 알려지지 않은 운용 조건(Operating Condition)으로부터 발생할 수 있다. 그러나 이상 현상이 반드시 고장이나 바람직하지 않은 사건을 의미하는 것은 아니다. 이상 현상은 확립된 참조 패턴(Reference Pattern)으로부터의 편차(Deviation)를 나타내므로, 특정 응용 분야에서 그 중요성과 잠재적인 결과를 판단하기 위해서는 추가적인 맥락적 해석(Contextual Interpretation)이 필요하다.

이상 현상은 일반적으로 점 이상(Point Anomaly), 맥락적 이상(Contextual Anomaly), 집단적 이상(Collective Anomaly)으로 분류된다. 점 이상은 다른 관측 데이터와 크게 다른 개별 관측 데이터를 의미한다. 맥락적 이상은 특정 환경 또는 운용 조건에서만 비정상적인 특성을 나타내며, 집단적 이상은 개별적으로는 정상적으로 보이지만 결합된 행동이 예상 패턴(Expected Pattern)에서 벗어나는 여러 관측 데이터로 구성된다.

통계적 이상 탐지(Statistical Anomaly Detection)는 정상 데이터 분포(Normal Data Distribution)에 대한 수학적 표현을 구축하고, 비정상적으로 낮은 확률이나 상당한 편차를 나타내는 관측 데이터를 식별한다. 전통적인 접근 방식에는 표준편차 분석(Standard Deviation Analysis), Z-점수 계산(Z-score Calculation), 확률 밀도 추정(Probability Density Estimation)이 포함된다. 이러한 기법은 계산 효율성(Computational Efficiency)이 높지만, 데이터 분포가 복잡하거나 비선형적이거나 동적으로 변화하는 경우 신뢰성이 저하될 수 있다.

거리 기반 이상 탐지(Distance-based Anomaly Detection)는 인접한 데이터 포인트와의 거리(Separation)를 측정하여 비정상적인 관측 데이터를 식별한다. 데이터가 밀집된 영역에서 멀리 떨어진 관측 데이터는 잠재적인 이상 현상(Potential Anomaly)으로 간주된다. 최근접 이웃 기법(Nearest-neighbor Method)은 개별 관측 데이터와 주변 표본 사이의 거리를 계산함으로써 이러한 원리를 적용한다. 이러한 기법의 효과는 특징 표현(Feature Representation), 거리 척도(Distance Metric), 데이터세트의 차원성(Dimensionality)에 따라 달라진다.

밀도 기반 이상 탐지(Density-based Anomaly Detection)는 국소 이웃 영역(Local Neighborhood) 내에서 관측 데이터의 상대적 밀집도를 평가한다. 국소 이상치 인자(Local Outlier Factor, LOF) 알고리즘은 특정 관측 데이터의 국소 밀도(Local Density)를 인접한 관측 데이터의 밀도와 비교한다. 이러한 접근 방식은 서로 다른 밀도를 가진 영역을 포함하는 데이터세트에서 이상 현상을 식별할 수 있지만, 그 성능은 이웃 영역의 크기(Neighborhood Size), 특징 스케일링(Feature Scaling), 사용 가능한 관측 데이터의 분포에 민감하다.

고립 포레스트(Isolation Forest)는 명시적인 거리 또는 밀도 추정(Density Estimation) 대신 무작위 분할(Random Partitioning)을 기반으로 하는 대안적인 이상 탐지 메커니즘을 도입한다. 이 알고리즘은 특징 공간(Feature Space)을 재귀적으로 분할하는 여러 무작위 결정 트리(Randomized Decision Tree)를 구성한다. 비정상적인 관측 데이터는 정상적인 관측 데이터보다 적은 수의 분할 연산(Partitioning Operation)을 통해 고립되는 경우가 많으므로, 상대적으로 대규모인 데이터세트에서도 이상 점수(Anomaly Score)를 효율적으로 추정할 수 있다.

단일 클래스 서포트 벡터 머신(One-Class Support Vector Machine, One-Class SVM)은 정상적인 관측 데이터를 나타내는 영역 주변에 결정 경계(Decision Boundary)를 구축한다. 학습 과정에서 알고리즘은 대부분의 참조 표본(Reference Sample)을 포함하면서 비정상적인 관측 데이터를 제외하는 수학적 경계를 식별하고자 한다. 커널 함수(Kernel Function)는 비선형 경계(Nonlinear Boundary)의 구성을 가능하게 하지만, 계산 복잡성(Computational Complexity)과 하이퍼파라미터(Hyperparameter)에 대한 민감성은 고차원 산업 응용 분야에서 확장성(Scalability)을 제한할 수 있다.

군집화 기반 이상 탐지(Clustering-based Anomaly Detection)는 확립된 군집(Cluster)과의 관계를 분석하여 비정상적인 관측 데이터를 식별한다. 군집 중심점(Cluster Centroid)에서 멀리 떨어져 있거나, 매우 작은 군집에 할당되거나, 주요 군집에서 제외된 데이터 포인트는 비정상적인 조건(Abnormal Condition)을 나타낼 수 있다. 그러나 희귀 군집(Rare Cluster)은 정상적으로 존재하는 운용 모드(Operating Mode)에 해당할 수도 있으므로, 이러한 관측 데이터를 실제 고장으로 판단하기 전에 도메인별 해석(Domain-specific Interpretation)이 필수적이다.

딥러닝(Deep Learning)은 복잡한 비선형 표현(Nonlinear Representation)을 학습할 수 있는 신경망(Neural Network)을 통해 이상 탐지의 기능을 확장한다. 오토인코더 기반 이상 탐지(Autoencoder-based Anomaly Detection)는 정상적인 조건을 나타내는 관측 데이터를 재구성하도록 신경망을 학습시킨다. 이전에 관측되지 않은 비정상 데이터가 상당히 큰 재구성 오차(Reconstruction Error)를 발생시키는 경우, 이러한 오차를 이상 점수(Anomaly Score)로 활용할 수 있다. 그러나 충분히 높은 표현 능력(Expressive Capacity)을 가진 신경망은 일부 비정상적인 입력도 정확하게 재구성할 수 있다.

변분 오토인코더(Variational Autoencoder, VAE)는 재구성 특성(Reconstruction Behavior)과 추정된 분포 특성(Distributional Characteristic)을 통해 이상 탐지를 수행할 수 있도록 확률적 잠재 표현(Probabilistic Latent Representation)을 도입한다. 이러한 모델은 관측 데이터를 결정론적 벡터(Deterministic Vector)로만 인코딩하는 대신 잠재 공간(Latent Space) 내의 확률 분포를 학습한다. 비정상적인 관측 데이터는 특이한 잠재 표현이나 낮은 확률적 점수(Probabilistic Score)를 나타낼 수 있지만, 가능도(Likelihood)만으로 비정상적인 입력을 항상 신뢰성 있게 구분할 수 있는 것은 아니다.

시계열 이상 탐지(Time-series Anomaly Detection)는 순차적 관측 데이터(Sequential Observation) 내에서 비정상적인 시간적 패턴(Temporal Pattern)을 식별하는 데 중점을 둔다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 메모리 신경망(Long Short-Term Memory Network, LSTM), 시간적 합성곱 신경망(Temporal Convolutional Network, TCN), 트랜스포머(Transformer)는 시간에 따른 예상 관계를 학습할 수 있다. 이후 예측 오차(Prediction Error), 재구성 오차(Reconstruction Error), 예상하지 못한 상태 전이(State Transition), 확립된 시간적 의존성(Temporal Dependency)으로부터의 편차를 통해 이상 현상을 식별할 수 있다.

멀티모달 이상 탐지(Multimodal Anomaly Detection)는 시각 이미지(Visual Image), 음향 신호(Acoustic Signal), 열 측정값(Thermal Measurement), 진동 센서(Vibration Sensor), 운용 원격 측정 데이터(Operational Telemetry)를 포함하는 이종 데이터 소스(Heterogeneous Data Source)의 정보를 통합한다. 상호 보완적인 관측 데이터(Complementary Observation)를 결합하면 개별 센서가 불완전한 정보를 제공하는 경우에도 탐지 신뢰성(Detection Reliability)을 향상시킬 수 있다. 효과적인 멀티모달 시스템(Multimodal System)은 시간 동기화(Temporal Synchronization), 일관된 특징 표현(Consistent Feature Representation), 누락되거나 신뢰성이 낮은 센서 측정값을 처리하기 위한 메커니즘을 필요로 한다.

이상 탐지는 산업 인공지능(Industrial AI), 예측 유지보수(Predictive Maintenance), 자율 로봇공학(Autonomous Robotics), 물리적 인공지능(Physical AI)에서 중요한 역할을 한다. 제조 시스템(Manufacturing System)은 비정상적인 진동 특성(Vibration Signature), 예상하지 못한 온도 상승(Temperature Increase), 불규칙한 장비 동작(Equipment Behavior)을 식별할 수 있다. 자율 로봇(Autonomous Robot)은 센서 일관성(Sensor Consistency), 주행 성능(Navigation Performance), 액추에이터 응답(Actuator Response), 환경 변화(Environmental Change)를 모니터링하여 추가적인 검사(Inspection) 또는 운용 개입(Operational Intervention)이 필요한 조건을 식별할 수 있다.

이상 탐지 성능(Anomaly Detection Performance)은 적절한 결정 임계값(Decision Threshold)의 선택에 크게 의존한다. 지나치게 민감한 임계값은 빈번한 오경보(False Alarm)를 발생시킬 수 있으며, 지나치게 보수적인 임계값은 중요한 비정상 사건(Abnormal Event)을 놓칠 수 있다. 적응형 임계값 설정(Adaptive Thresholding)은 변화하는 운용 조건에 대응할 수 있지만, 통제되지 않은 적응(Uncontrolled Adaptation)은 비정상적인 행동을 참조 분포(Reference Distribution)에 점진적으로 포함시켜 장기적인 탐지 신뢰성(Long-term Detection Reliability)을 저하시킬 수 있다.

이상 탐지 시스템(Anomaly Detection System)을 평가하기 위해서는 비정상 사건의 희소성(Rarity)을 고려하는 평가 지표(Evaluation Metric)가 필요하다. 정밀도(Precision), 재현율(Recall), F1 점수(F1-score), 정밀도-재현율 곡선(Precision-Recall Curve), 오경보율(False Alarm Rate), 탐지 지연시간(Detection Latency)은 상호 보완적인 성능 측정 지표를 제공한다. 정상적인 관측 데이터의 수가 이상 데이터의 수보다 압도적으로 많은 경우 전통적인 정확도(Accuracy)는 잘못된 판단을 유도할 수 있다. 따라서 신뢰할 수 있는 평가를 위해서는 운용상의 결과(Operational Consequence), 사건의 심각도(Event Severity), 대표성 있는 시험 조건(Representative Testing Condition)을 고려해야 한다.

현대 딥러닝(Modern Deep Learning)에서 이상 탐지는 통계적 학습(Statistical Learning), 군집화(Clustering), 차원 축소(Dimensionality Reduction), 표현 학습(Representation Learning), 생성 모델링(Generative Modeling)을 연결하는 역할을 한다. 이상 탐지의 효과는 학습된 정상성 모델(Normality Model)의 품질, 분포 변화(Distribution Shift)에 대한 강건성(Robustness), 적절한 맥락적 해석(Contextual Interpretation)에 따라 달라진다. 모든 비정상 사례를 포괄적으로 확보하지 않고도 예상하지 못한 패턴(Unexpected Pattern)을 발견할 수 있다는 점에서, 이상 탐지는 신뢰할 수 있고 적응 가능한 인공지능 시스템(Reliable and Adaptive AI System)을 구축하기 위한 중요한 기반을 제공한다.

## 03.04 Generative Modeling

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

생성 모델링(Generative Modeling)은 인공지능 시스템이 데이터 분포(Data Distribution)의 내재된 특성을 학습하고, 유사한 통계적 및 구조적 특성(Statistical and Structural Property)을 가진 새로운 관측 데이터를 생성할 수 있도록 하는 비지도 학습(Unsupervised Learning)의 기본적인 접근 방식이다. 주로 범주 또는 목표값(Target Value)을 예측하는 데 중점을 두는 판별 모델링(Discriminative Modeling)과 달리, 생성 모델링은 관측 데이터가 어떻게 분포하거나 생성되는지를 설명하고자 한다.

생성 모델링의 핵심 목적은 수학적 또는 계산 모델(Mathematical or Computational Model)을 사용하여 알려지지 않은 데이터 분포(Unknown Data Distribution)를 근사하는 것이다. 데이터 분포가 학습되면 모델은 합성 표본(Synthetic Sample)을 생성하고, 확률(Probability)을 추정하며, 불완전한 관측 데이터(Incomplete Observation)를 재구성하거나 내재된 패턴(Underlying Pattern)을 발견할 수 있다. 이러한 능력을 통해 인공지능 시스템은 외부에서 제공되는 분류 레이블(Classification Label)을 필요로 하지 않고 유용한 정보를 학습할 수 있다.

생성 모델(Generative Model)은 일반적으로 명시적 확률 모델(Explicit Probabilistic Model)과 암시적 확률 모델(Implicit Probabilistic Model)로 구분할 수 있다. 명시적 생성 모델(Explicit Generative Model)은 직접 평가하거나 계산 기법을 통해 근사할 수 있는 확률 분포(Probability Distribution)를 정의한다. 암시적 생성 모델(Implicit Generative Model)은 반드시 계산 가능한 확률 밀도 함수(Probability Density Function)를 제공하지 않더라도 표본을 생성하기 위한 메커니즘을 학습한다. 두 접근 방식은 계산 효율성(Computational Efficiency), 유연성(Flexibility), 표본 품질(Sample Quality) 측면에서 서로 다른 장점을 제공한다.

전통적인 생성 모델링(Traditional Generative Modeling) 기법에는 가우시안 혼합 모델(Gaussian Mixture Model, GMM), 은닉 마르코프 모델(Hidden Markov Model, HMM), 확률적 그래프 모델(Probabilistic Graphical Model)이 포함된다. 이러한 접근 방식은 수학적 분포(Mathematical Distribution), 잠재 변수(Latent Variable), 통계적 의존성(Statistical Dependency)을 통해 관측 데이터를 표현한다. 구조화된 데이터세트(Structured Dataset)와 상대적으로 명확하게 정의된 문제에는 효과적이지만, 전통적인 생성 모델은 고차원 및 비선형 데이터 분포(High-dimensional and Nonlinear Data Distribution)의 복잡성을 포착하는 데 어려움을 겪을 수 있다.

잠재 변수 모델링(Latent Variable Modeling)은 관측 데이터의 생성에 영향을 미치는 내재된 요인을 표현하는 숨겨진 수학적 변수(Hidden Mathematical Variable)를 도입한다. 복잡한 관측 데이터의 모든 특성을 직접 모델링하는 대신, 생성 모델은 관측 데이터를 생성할 수 있는 압축된 잠재 표현(Compact Latent Representation)을 학습할 수 있다. 이러한 표현은 객체의 외형(Object Appearance), 환경 조건(Environmental Condition), 시간적 행동(Temporal Behavior), 의미적 특성(Semantic Characteristic)과 관련된 의미 있는 변동을 포착할 수 있다.

변분 오토인코더(Variational Autoencoder, VAE)는 확률적 생성 모델링(Probabilistic Generative Modeling)을 위한 중요한 프레임워크를 제공한다. VAE는 잠재 변수에 대한 확률 분포를 추정하는 인코더(Encoder)와 표본 추출된 잠재 표현(Sampled Latent Representation)으로부터 관측 데이터를 생성하는 디코더(Decoder)로 구성된다. 학습 목적 함수(Training Objective)는 재구성 품질(Reconstruction Quality)과 잠재 분포(Latent Distribution)가 사전에 정의된 사전 분포(Prior Distribution)와 일관성을 유지하도록 유도하는 정규화(Regularization) 사이의 균형을 유지한다.

변분 오토인코더의 수학적 기반은 일반적으로 ELBO라고 약칭되는 증거 하한(Evidence Lower Bound)을 최대화하는 것을 포함한다. 이러한 목적 함수(Objective Function)는 기대 재구성 항(Expected Reconstruction Term)과 쿨백-라이블러 발산(Kullback-Leibler Divergence, KL Divergence)을 기반으로 하는 정규화 항(Regularization Term)을 결합한다. 이러한 목적 함수를 최적화함으로써 모델은 확률적 추론(Probabilistic Inference)을 근사하는 동시에 연속적인 표본 추출(Continuous Sampling), 보간(Interpolation), 제어된 데이터 생성(Controlled Data Generation)을 지원하는 잠재 공간(Latent Space)을 구성한다.

생성적 적대 신경망(Generative Adversarial Network, GAN)은 두 개의 신경망(Neural Network)이 참여하는 경쟁적 학습 프레임워크(Competitive Learning Framework)를 도입한다. 생성자(Generator)는 합성 관측 데이터(Synthetic Observation)를 생성하며, 판별자(Discriminator)는 생성된 표본과 실제 학습 관측 데이터를 구분하고자 한다. 적대적 최적화(Adversarial Optimization)를 통해 생성자는 학습 데이터 분포(Training Distribution)의 통계적 특성과 유사한, 점점 더 사실적인 표본을 생성하도록 학습한다.

생성적 적대 신경망은 매우 사실적인 관측 데이터를 생성할 수 있지만, 학습 과정(Training Process)에서 상당한 문제를 발생시킬 수 있다. 모드 붕괴(Mode Collapse)는 생성자가 내재된 데이터 분포의 다양성을 충분히 포착하지 못하고 제한된 종류의 표본만을 생성할 때 발생한다. 학습 불안정성(Training Instability), 하이퍼파라미터 민감성(Hyperparameter Sensitivity), 생성자와 판별자 사이의 균형 유지에 대한 어려움은 신뢰할 수 있는 모델 개발(Model Development)을 더욱 복잡하게 만들 수 있다.

자기회귀 생성 모델(Autoregressive Generative Model)은 복잡한 확률 분포를 조건부 확률(Conditional Probability)의 연속적인 시퀀스(Sequence)로 표현한다. 관측 데이터의 각 구성 요소는 이전에 생성되거나 관측된 구성 요소에 따라 생성된다. 이러한 접근 방식은 순차적 의존성(Sequential Dependency)을 모델링하기 위한 수학적으로 일관된 프레임워크를 제공하며, 현대 언어 모델(Modern Language Model), 오디오 생성 시스템(Audio Generation System), 기타 순차적 생성 아키텍처(Sequential Generative Architecture)의 중요한 기반을 형성한다.

정규화 흐름(Normalizing Flow)은 일련의 가역적 수학 연산(Invertible Mathematical Operation)을 통해 단순한 확률 분포를 복잡한 확률 분포로 변환하는 또 다른 생성 모델링 접근 방식을 제공한다. 이러한 변환(Transformation)은 적절한 아키텍처 조건에서 정확한 가능도 평가(Exact Likelihood Evaluation)를 가능하게 한다. 그러나 가역성(Invertibility)과 계산 가능한 야코비안 행렬식(Tractable Jacobian Determinant)에 대한 요구사항은 신경망 설계(Network Design)와 계산 확장성(Computational Scalability)에 제약을 가할 수 있다.

확산 모델(Diffusion Model)은 점진적인 잡음 손상 과정(Gradual Noise Corruption Process)을 역전시킴으로써 관측 데이터를 생성하도록 학습한다. 학습 과정에서 모델은 서로 다른 손상 수준(Corruption Level)에서 잡음(Noise), 손상되지 않은 데이터(Clean Data), 또는 이와 관련된 수량을 추정하도록 학습한다. 생성 과정(Generation Process)에서는 초기 잡음 표현(Noisy Representation)이 점진적으로 구조화된 관측 데이터(Structured Observation)로 변환된다. 확산 모델은 이미지(Image), 오디오(Audio), 비디오(Video) 및 기타 고차원 데이터 생성 작업(High-dimensional Data Generation Task)에서 뛰어난 능력을 입증해 왔다.

생성 모델링은 표현 학습(Representation Learning), 차원 축소(Dimensionality Reduction), 군집화(Clustering), 이상 탐지(Anomaly Detection)와 밀접하게 연결되어 있다. 학습된 잠재 표현(Learned Latent Representation)은 복잡한 데이터세트 내부의 구조적 관계(Structural Relationship)를 발견할 수 있으며, 재구성 오차(Reconstruction Error)와 분포 추정(Distributional Estimation)은 이상 탐지를 지원할 수 있다. 생성 모델은 합성 학습 표본(Synthetic Training Sample)을 생성할 수도 있지만, 생성된 관측 데이터의 유용성(Usefulness)과 통계적 신뢰성(Statistical Reliability)을 보장하기 위해서는 검증(Validation)이 필요하다.

산업 인공지능(Industrial AI)과 로봇공학(Robotics)에서 생성 모델링은 합성 센서 데이터 생성(Synthetic Sensor Data Generation), 시뮬레이션(Simulation), 환경 모델링(Environmental Modeling), 제한된 학습 데이터세트의 증강(Data Augmentation)을 지원한다. 생성 모델은 조명(Lighting), 객체 형상(Object Geometry), 장비 상태(Equipment Condition), 운용 환경(Operational Environment)의 다양한 변동을 표현할 수 있다. 그러나 합성 관측 데이터와 실제 물리적 관측 데이터(Physical Observation) 사이의 불일치는 실제 환경 성능(Real-world Performance)을 저하시키는 분포 변화(Distribution Shift)를 발생시킬 수 있다.

생성 모델을 평가하기 위해서는 표본 품질(Sample Quality), 다양성(Diversity), 분포 포괄성(Distributional Coverage), 계산 효율성(Computational Efficiency), 후속 작업 성능(Downstream Task Performance)을 고려해야 한다. 음의 로그 가능도(Negative Log-likelihood, NLL), 프레셰 인셉션 거리(Fréchet Inception Distance, FID), 생성 정밀도 및 재현율(Generative Precision and Recall)과 같은 평가 지표는 상호 보완적인 평가 관점(Evaluation Perspective)을 제공한다. 단일 평가 지표만으로는 생성 성능(Generative Performance)을 완전하게 평가할 수 없으므로, 응용 분야별 검증(Application-specific Validation)과 체계적인 평가(Systematic Evaluation)가 필수적이다.

현대 딥러닝(Modern Deep Learning)에서 생성 모델링은 복잡한 데이터 분포를 학습하고 획득된 표현(Acquired Representation)으로부터 새로운 관측 데이터를 구성하기 위한 기반을 제공한다. 생성 모델링의 효과는 모델 아키텍처(Model Architecture), 학습 목적 함수(Training Objective), 데이터 품질(Data Quality), 계산 자원(Computational Resource), 적절한 평가(Appropriate Evaluation)에 따라 달라진다. 비지도 학습의 범위를 패턴 발견(Pattern Discovery)에서 데이터 생성(Data Generation)으로 확장함으로써, 생성 모델링은 점점 더 다목적화되는 인공지능 시스템(Versatile AI System)의 개발을 지원한다.ㄴㄴㄴ

## 03.05 Unsupervised Pipelines

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습 파이프라인(Unsupervised Learning Pipeline)은 레이블이 없는 데이터세트(Unlabeled Dataset) 내부에서 의미 있는 패턴(Pattern), 관계(Relationship), 표현(Representation)을 발견하기 위한 구조화된 작업 흐름(Structured Workflow)을 제공한다. 단일 알고리즘에 의존하는 대신, 이러한 파이프라인은 데이터 수집(Data Acquisition), 전처리(Preprocessing), 차원 축소(Dimensionality Reduction), 표현 학습(Representation Learning), 군집화(Clustering), 이상 탐지(Anomaly Detection), 생성 모델링(Generative Modeling)을 실용적인 인공지능 응용 분야를 지원하는 통합된 계산 과정(Coordinated Computational Process)으로 결합한다.

비지도 학습 파이프라인의 주요 목적은 사전에 정의된 목표 레이블(Target Label)을 필요로 하지 않고 원시 관측 데이터(Raw Observation)를 유용한 정보로 변환하는 것이다. 응용 분야의 요구사항(Application Requirement)에 따라 파이프라인은 이전에 알려지지 않은 범주를 발견하고, 비정상적인 운용 조건(Abnormal Operating Condition)을 식별하며, 압축된 특징 표현(Compact Feature Representation)을 구성하거나 내재된 확률 분포(Underlying Probability Distribution)를 학습할 수 있다. 각 처리 단계(Processing Stage)는 결과 시스템의 신뢰성(Reliability)과 효과성(Effectiveness)에 기여한다.

데이터 수집(Data Acquisition)은 비지도 학습 파이프라인의 기반을 구축한다. 입력 관측 데이터(Input Observation)는 데이터베이스(Database), 산업용 센서(Industrial Sensor), 카메라(Camera), 마이크로폰(Microphone), 운용 로그(Operational Log), 대규모 디지털 저장소(Large-scale Digital Repository)로부터 획득할 수 있다. 비지도 학습 알고리즘은 사용 가능한 관측 데이터로부터 직접 학습하기 때문에 불완전한 데이터 범위(Incomplete Data Coverage), 측정 오차(Measurement Error), 표본 추출 편향(Sampling Bias), 일관되지 않은 수집 조건(Inconsistent Acquisition Condition)은 학습 과정에서 발견되는 구조에 상당한 영향을 미칠 수 있다.

데이터 전처리(Data Preprocessing)는 이종 원시 관측 데이터(Heterogeneous Raw Observation)를 일관되고 계산에 적합한 입력 표현(Input Representation)으로 변환한다. 일반적인 처리 작업에는 결측값 처리(Missing-value Treatment), 중복 제거(Duplicate Removal), 잡음 필터링(Noise Filtering), 특징 스케일링(Feature Scaling), 정규화(Normalization), 범주형 인코딩(Categorical Encoding)이 포함된다. 과도한 필터링(Aggressive Filtering)이나 부적절한 변환(Inappropriate Transformation)은 중요한 패턴과 희귀 사건(Rare Event)을 제거할 수 있으므로, 전처리 과정에서는 원본 데이터에 포함된 의미 있는 변동(Meaningful Variation)을 보존해야 한다.

탐색적 데이터 분석(Exploratory Data Analysis, EDA)은 모델 개발(Model Development)에 앞서 사용 가능한 관측 데이터의 통계적 특성(Statistical Property)과 구조적 관계(Structural Relationship)를 파악하는 데 도움을 준다. 분포 분석(Distribution Analysis), 상관관계 측정(Correlation Measurement), 특징 통계(Feature Statistics)는 데이터 변동성(Data Variability), 중복성(Redundancy), 잠재적인 불규칙성(Potential Irregularity)에 대한 정보를 제공한다. 이러한 분석은 알고리즘 선택(Algorithm Selection)을 지원하고 내재된 데이터 분포에 관한 적절한 가정(Assumption)을 수립하는 데 도움을 준다.

차원 축소(Dimensionality Reduction)는 고차원 특징 공간(High-dimensional Feature Space)을 처리하기 위해 비지도 학습 파이프라인에 빈번하게 통합된다. 주성분 분석(Principal Component Analysis, PCA), 특이값 분해(Singular Value Decomposition, SVD), 매니폴드 학습(Manifold Learning), 신경망 기반 오토인코더(Neural Autoencoder)는 관련 정보를 보존하는 압축된 표현(Compact Representation)을 구성할 수 있다. 차원성 감소(Reduced Dimensionality)는 계산 효율성(Computational Efficiency)을 향상시키고 후속 학습(Subsequent Learning)을 단순화할 수 있지만, 과도한 압축(Excessive Compression)은 중요한 구조적 특성(Structural Characteristic)을 제거할 수 있다.

표현 학습(Representation Learning)은 비지도 학습 파이프라인이 복잡한 관측 데이터로부터 정보량이 높은 특징(Informative Feature)을 자동으로 추출할 수 있도록 한다. 오토인코더(Autoencoder), 대조 학습 아키텍처(Contrastive Learning Architecture), 사전학습된 파운데이션 모델(Pretrained Foundation Model)은 원시 입력(Raw Input)을 구조화된 임베딩(Structured Embedding)으로 변환할 수 있다. 이러한 표현은 기존의 수동 설계 특징(Manually Engineered Feature)으로 충분히 기술하기 어려운 의미적 관계(Semantic Relationship)와 맥락 정보(Contextual Information)를 포착할 수 있다.

군집화(Clustering)는 학습된 표현(Learned Representation)을 의미 있는 그룹으로 구성하기 위한 메커니즘을 제공한다. K-평균(K-means), 계층적 군집화(Hierarchical Clustering), 밀도 기반 공간 군집화(DBSCAN), 가우시안 혼합 모델(Gaussian Mixture Model, GMM)과 같은 알고리즘은 레이블이 없는 데이터세트 내부에서 반복적으로 나타나는 패턴(Recurring Pattern)과 잠재적인 범주(Potential Category)를 발견할 수 있다. 알고리즘을 선택할 때는 군집 형상(Cluster Geometry), 밀도 변동(Density Variation), 계산 요구사항(Computational Requirement), 발견된 구조에 대한 의도된 해석(Intended Interpretation)을 고려해야 한다.

이상 탐지(Anomaly Detection)는 확립된 통계적 또는 구조적 패턴(Statistical or Structural Pattern)에서 벗어나는 관측 데이터를 식별함으로써 비지도 학습 파이프라인의 기능을 확장한다. 고립 포레스트(Isolation Forest), 국소 이상치 인자(Local Outlier Factor, LOF), 군집화 기반 기법(Clustering-based Method), 재구성 기반 신경망(Reconstruction-based Neural Network)은 이상 점수(Anomaly Score)를 생성할 수 있다. 의미 있는 비정상 사건(Abnormal Event)과 정상적인 운용 행동의 변동(Operational Behavior Variation)을 구분하기 위해서는 적절한 결정 임계값(Decision Threshold)과 맥락적 검증(Contextual Validation)이 필요하다.

생성 모델링(Generative Modeling)은 데이터 분포를 학습하고 합성 관측 데이터(Synthetic Observation)를 생성하는 기능을 도입한다. 변분 오토인코더(Variational Autoencoder, VAE), 생성적 적대 신경망(Generative Adversarial Network, GAN), 자기회귀 모델(Autoregressive Model), 확산 모델(Diffusion Model)은 데이터 재구성(Data Reconstruction), 시뮬레이션(Simulation), 데이터세트 증강(Dataset Augmentation)을 지원할 수 있다. 비현실적인 표본(Unrealistic Sample)이나 불충분한 분포 포괄성(Insufficient Distributional Coverage)은 잘못된 학습 신호(Misleading Learning Signal)를 발생시킬 수 있으므로, 생성된 관측 데이터는 신중하게 평가해야 한다.

파이프라인 구성(Pipeline Configuration)은 상호 호환되는 알고리즘(Compatible Algorithm), 모델 아키텍처(Model Architecture), 하이퍼파라미터(Hyperparameter), 처리 순서(Processing Sequence)를 선택하는 과정을 포함한다. 지도 학습(Supervised Learning)과 달리 비지도 학습은 최적화(Optimization)에 직접 사용할 수 있는 참조 레이블(Reference Label)이 없는 경우가 많다. 따라서 모델 선택(Model Selection)에는 내부 평가 지표(Internal Evaluation Metric), 통계적 분석(Statistical Analysis), 안정성 테스트(Stability Testing), 도메인 지식(Domain Knowledge), 독립적으로 주석이 지정된 제한적인 검증 데이터세트(Independently Annotated Validation Dataset)가 필요할 수 있다.

비지도 학습 파이프라인의 평가(Evaluation)는 상호 보완적인 여러 관점을 필요로 한다. 군집화 품질(Clustering Quality)은 응집도(Compactness)와 분리도(Separation) 지표를 통해 평가할 수 있으며, 표현 품질(Representation Quality)은 재구성 정확도(Reconstruction Accuracy)와 후속 작업 성능(Downstream Task Performance)을 통해 평가할 수 있다. 이상 탐지와 생성 모델링은 운용 신뢰성(Operational Reliability), 분포 포괄성(Distributional Coverage), 응용 분야별 목표(Application-specific Objective)를 반영하는 추가적인 측정 지표를 필요로 한다.

확장 가능한 비지도 학습 파이프라인(Scalable Unsupervised Learning Pipeline)은 계산 복잡성(Computational Complexity), 메모리 사용량(Memory Consumption), 증가하는 데이터 규모(Data Volume)에 대응해야 한다. 미니배치 처리(Mini-batch Processing), 근사 최근접 이웃 탐색(Approximate Nearest-neighbor Search), GPU 가속(GPU Acceleration), 분산 컴퓨팅(Distributed Computing)은 처리 효율성(Processing Efficiency)을 향상시킬 수 있다. 모듈형 파이프라인 아키텍처(Modular Pipeline Architecture)는 전체 학습 시스템을 완전히 재구축하지 않고도 개별 구성 요소(Individual Component)를 최적화하거나 교체할 수 있도록 한다.

배포(Deployment)는 실험적 모델 성능(Experimental Model Performance)을 넘어서는 추가적인 요구사항을 도입한다. 실제 운영 환경의 파이프라인(Production Pipeline)은 일관된 전처리(Consistent Preprocessing), 모델 버전 관리(Model Versioning), 특징 호환성(Feature Compatibility), 재현 가능한 추론 동작(Reproducible Inference Behavior)을 유지해야 한다. 모니터링 메커니즘(Monitoring Mechanism)은 데이터 분포 변화(Data Distribution Shift), 군집 구조 변화(Cluster Structure Change), 표현 품질 저하(Declining Representation Quality)를 식별하여 기존의 운용 신뢰성을 저해하지 않으면서 통제된 모델 갱신(Controlled Model Update)을 수행할 수 있도록 해야 한다.

산업 인공지능(Industrial AI)과 자율 로봇공학(Autonomous Robotics)은 통합 비지도 학습 파이프라인(Integrated Unsupervised Learning Pipeline)의 중요한 응용 분야를 제공한다. 센서 관측 데이터(Sensor Observation)는 압축된 임베딩(Compact Embedding)으로 변환되고, 운용 상태(Operational State)에 따라 그룹화되며, 비정상적인 행동(Abnormal Behavior)을 식별하기 위해 분석될 수 있다. 생성 모델(Generative Model)은 시뮬레이션과 합성 데이터 증강(Synthetic Data Augmentation)을 추가적으로 지원할 수 있으며, 도메인별 검증(Domain-specific Validation)은 발견된 패턴이 의미 있는 물리적 조건(Physical Condition)과 일치하는지를 확인한다.

현대 딥러닝(Modern Deep Learning)에서 비지도 학습 파이프라인은 통계적 학습(Statistical Learning), 자동화된 특징 발견(Automated Feature Discovery), 표현 학습(Representation Learning), 운용 지능(Operational Intelligence)을 연결하는 역할을 한다. 이러한 파이프라인의 효과는 조율된 구성 요소 설계(Coordinated Component Design), 신뢰할 수 있는 데이터 관리(Reliable Data Management), 체계적인 평가(Systematic Evaluation), 지속적인 모니터링(Continuous Monitoring)에 따라 달라진다. 상호 보완적인 학습 기법(Complementary Learning Technique)을 통합함으로써 비지도 학습 파이프라인은 확장 가능하고 적응적이며 점차 높은 자율성을 갖추는 인공지능 시스템(Scalable, Adaptive, and Autonomous AI System)을 구축하기 위한 기반을 제공한다.
