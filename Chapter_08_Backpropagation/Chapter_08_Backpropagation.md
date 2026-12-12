**Volume 00.02. Modern Deep Learning**


# 08. Backpropagation

## 08.00 Computational Graphs

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image2.png){width="7.268055555555556in" height="7.152777777777778in"}

Computational graphs provide a fundamental mathematical and structural framework for representing computations in modern deep learning. A computational graph expresses a complex mathematical function as a collection of interconnected elementary operations, making relationships between inputs, intermediate variables, parameters, and outputs explicit. This representation enables neural networks to perform forward computation and systematically calculate gradients during training.

A computational graph consists of nodes and directed edges that describe the dependencies between mathematical operations. Nodes represent input variables, constants, parameters, intermediate results, or computational operations, depending on the representation convention. Directed edges indicate how information flows between these components. Complex neural network architectures can therefore be decomposed into smaller, manageable computational units.

Most computational graphs used in neural network training can be represented as directed acyclic graphs, commonly referred to as DAGs. A directed acyclic graph contains no directed cycles, allowing operations to be evaluated according to their dependency relationships. Even recurrent neural networks can be represented through computational graphs by unfolding recurrent operations across a finite sequence of time steps during training.

The forward pass is the process of evaluating a computational graph from its input nodes toward its output nodes. Input data and trainable parameters are combined through mathematical operations such as matrix multiplication, addition, normalization, and nonlinear activation. Each operation produces intermediate results that become inputs to subsequent operations until the network generates predictions and evaluates the loss function.

For example, a simple neural network operation may be expressed as y = f(wx + b), where x represents the input, w represents the weight, b represents the bias, and f represents an activation function. The computational graph separates this expression into multiplication, addition, and activation operations. Each intermediate variable establishes a dependency relationship that can subsequently be used to calculate derivatives.

The loss function typically forms the final computational objective within a training graph. It measures the difference between model predictions and desired outcomes or evaluates another learning objective. By connecting the loss function to all relevant trainable parameters through intermediate operations, the computational graph establishes the mathematical foundation for determining how individual parameters influence overall model performance.

The backward pass traverses the computational graph in the reverse direction to determine how changes in intermediate variables and parameters affect the loss function. Starting from the final objective, derivative information propagates backward through connected operations. This process relies on local derivatives and the chain rule of calculus, allowing complex global gradients to be calculated through relatively simple mathematical transformations.

One important advantage of computational graphs is their ability to reuse intermediate results during differentiation. Instead of independently calculating the complete derivative expression for every trainable parameter, backpropagation distributes derivative information through shared computational dependencies. This approach substantially reduces redundant calculations and makes gradient computation practical for large neural networks containing billions of parameters.

Computational graphs also support branching and merging operations. A single intermediate variable may contribute to multiple subsequent computations, while several computational paths may converge into a common operation. During backward propagation, gradient contributions from different downstream paths must be accumulated correctly. This property is particularly important in residual networks, attention mechanisms, and architectures with shared parameters.

Modern computational graphs primarily operate on multidimensional arrays known as tensors rather than individual scalar variables. Tensor-based representations allow matrix multiplication, convolution, attention, and other mathematical transformations to process large quantities of information simultaneously. These operations can be efficiently executed on graphics processing units, tensor processing units, and specialized artificial intelligence accelerators.

Computational graphs are commonly categorized into static and dynamic computational graphs. Static computational graphs define computational relationships before execution, enabling the system to analyze and optimize the overall structure in advance. Such representations facilitate operation scheduling, memory allocation, kernel fusion, and hardware-specific optimization, particularly when computational patterns remain consistent across multiple executions.

Dynamic computational graphs are constructed as operations execute, allowing their structures to change according to input data, conditional statements, loops, and other runtime decisions. This approach provides greater flexibility for experimental neural network architectures and variable-length sequence processing. Dynamic graph construction also simplifies debugging because computational behavior can be inspected using conventional programming techniques.

Modern deep learning frameworks such as PyTorch, TensorFlow, and JAX provide computational graph mechanisms that support automatic differentiation. PyTorch commonly records operations dynamically, TensorFlow supports eager execution and graph compilation, and JAX transforms and traces numerical functions. These frameworks increasingly combine flexible programming interfaces with graph-based compilation to improve computational efficiency.

Memory management represents an important consideration in computational graph execution. During the forward pass, intermediate activations and other values required for gradient computation may need to remain in memory until the backward pass is completed. As neural networks become deeper and training batches become larger, these stored tensors can consume substantial memory. Activation checkpointing addresses this challenge by recomputing selected intermediate results.

Computational graph optimization improves execution efficiency by transforming computational structures while preserving their intended mathematical behavior. Techniques such as constant folding, dead code elimination, common subexpression elimination, and operator fusion reduce unnecessary operations and memory transfers. Graph compilers can also reorganize computational workloads to exploit parallel processing capabilities and improve hardware utilization.

In distributed deep learning, computational graphs provide a structural foundation for partitioning operations across multiple computing devices. Different graph components may execute on separate accelerators, while communication operations exchange intermediate activations, parameters, and gradients. Efficient graph partitioning and execution scheduling help balance computational workloads, reduce communication overhead, and support large-scale neural network training.

Computational graphs must also account for operations that are nondifferentiable, discontinuous, or numerically unstable. Some operations require subgradient conventions, differentiable approximations, or explicitly defined gradient behavior. Mechanisms such as gradient detachment can intentionally prevent derivative information from propagating through selected computational paths, providing additional control over parameter updates and complex learning objectives.

Understanding computational graphs establishes the conceptual foundation for studying the chain rule, gradient computation, automatic differentiation, and modern backpropagation. They connect mathematical expressions with executable neural network operations and provide a unified representation of forward evaluation and backward differentiation. Their structure directly influences training efficiency, memory consumption, numerical stability, and scalability across modern deep learning systems.

계산 그래프(Computational Graph)는 현대 딥러닝(Modern Deep Learning)에서 계산 과정을 표현하기 위한 기본적인 수학적 및 구조적 프레임워크(Framework)를 제공한다. 계산 그래프는 복잡한 수학적 함수(Mathematical Function)를 상호 연결된 기본 연산(Elementary Operation)의 집합으로 표현하여 입력값(Input), 중간 변수(Intermediate Variable), 매개변수(Parameter), 출력값(Output) 사이의 관계를 명확하게 나타낸다. 이러한 표현 방식은 신경망(Neural Network)이 순전파 계산(Forward Computation)을 수행하고 학습 과정에서 기울기(Gradient)를 체계적으로 계산할 수 있도록 한다.

계산 그래프는 수학적 연산 사이의 의존 관계(Dependency Relationship)를 표현하는 노드(Node)와 방향성 간선(Directed Edge)으로 구성된다. 노드는 표현 방식에 따라 입력 변수(Input Variable), 상수(Constant), 매개변수, 중간 결과(Intermediate Result) 또는 계산 연산(Computational Operation)을 나타낸다. 방향성 간선은 이러한 구성 요소 사이에서 정보가 흐르는 방향을 나타낸다. 따라서 복잡한 신경망 아키텍처(Neural Network Architecture)를 더욱 작고 관리하기 쉬운 계산 단위(Computational Unit)로 분해할 수 있다.

신경망 학습에 사용되는 대부분의 계산 그래프는 방향성 비순환 그래프(Directed Acyclic Graph, DAG)로 표현할 수 있다. 방향성 비순환 그래프는 방향성을 가진 순환 경로(Directed Cycle)가 존재하지 않으므로 연산을 의존 관계에 따라 순차적으로 평가할 수 있다. 순환 신경망(Recurrent Neural Network, RNN) 역시 학습 과정에서 유한한 시간 단계(Time Step)에 걸쳐 순환 연산(Recurrent Operation)을 펼치는 방식인 시간 전개(Unrolling)를 통해 계산 그래프로 표현할 수 있다.

순전파(Forward Pass)는 계산 그래프를 입력 노드(Input Node)에서 출력 노드(Output Node) 방향으로 평가하는 과정이다. 입력 데이터(Input Data)와 학습 가능한 매개변수(Trainable Parameter)는 행렬 곱셈(Matrix Multiplication), 덧셈(Addition), 정규화(Normalization), 비선형 활성화(Nonlinear Activation)와 같은 수학적 연산을 통해 결합된다. 각각의 연산은 중간 결과를 생성하며, 이러한 결과는 후속 연산의 입력으로 사용되어 최종적으로 신경망이 예측값(Prediction)을 생성하고 손실 함수(Loss Function)를 평가하도록 한다.

예를 들어, 간단한 신경망 연산은 y = f(wx + b)로 표현할 수 있으며, 여기서 x는 입력값(Input), w는 가중치(Weight), b는 편향(Bias), f는 활성화 함수(Activation Function)를 나타낸다. 계산 그래프는 이러한 수식을 곱셈(Multiplication), 덧셈(Addition), 활성화(Activation) 연산으로 분리한다. 각각의 중간 변수는 의존 관계를 형성하며, 이러한 관계는 이후 미분값(Derivative)을 계산하는 데 활용될 수 있다.

손실 함수(Loss Function)는 일반적으로 학습 그래프(Training Graph)의 최종 계산 목적(Computational Objective)을 구성한다. 손실 함수는 모델의 예측값과 목표 결과(Desired Outcome) 사이의 차이를 측정하거나 다른 학습 목적(Learning Objective)을 평가한다. 계산 그래프는 중간 연산을 통해 손실 함수와 관련된 모든 학습 가능한 매개변수를 연결함으로써 개별 매개변수가 전체 모델 성능(Model Performance)에 어떠한 영향을 미치는지 결정하기 위한 수학적 기반(Mathematical Foundation)을 제공한다.

역전파(Backward Pass)는 중간 변수와 매개변수의 변화가 손실 함수에 어떠한 영향을 미치는지 결정하기 위해 계산 그래프를 역방향(Reverse Direction)으로 탐색하는 과정이다. 최종 목적 함수(Objective Function)에서 시작하여 미분 정보(Derivative Information)가 연결된 연산을 따라 역방향으로 전달된다. 이러한 과정은 국소 미분값(Local Derivative)과 미적분학(Calculus)의 연쇄 법칙(Chain Rule)을 기반으로 하며, 비교적 단순한 수학적 변환을 통해 복잡한 전체 기울기(Global Gradient)를 계산할 수 있도록 한다.

계산 그래프의 중요한 장점 중 하나는 미분(Differentiation) 과정에서 중간 결과를 재사용(Reuse)할 수 있다는 점이다. 각각의 학습 가능한 매개변수에 대해 전체 미분식을 독립적으로 계산하는 대신, 역전파(Backpropagation)는 공유된 계산 의존 관계(Computational Dependency)를 통해 미분 정보를 전달한다. 이러한 접근 방식은 중복 계산(Redundant Computation)을 크게 감소시키며, 수십억 개의 매개변수를 포함하는 대규모 신경망(Large-scale Neural Network)에서도 실용적인 기울기 계산(Gradient Computation)을 가능하게 한다.

계산 그래프는 분기 연산(Branching Operation)과 병합 연산(Merging Operation)도 지원한다. 하나의 중간 변수가 여러 후속 계산에 기여할 수 있으며, 여러 계산 경로(Computational Path)가 하나의 공통 연산으로 수렴할 수도 있다. 역전파 과정에서는 서로 다른 하위 계산 경로(Downstream Path)에서 전달되는 기울기 기여분(Gradient Contribution)을 정확하게 누적(Accumulation)해야 한다. 이러한 특성은 잔차 신경망(Residual Network), 어텐션 메커니즘(Attention Mechanism), 공유 매개변수(Shared Parameter)를 사용하는 아키텍처에서 특히 중요하다.

현대적인 계산 그래프는 개별 스칼라 변수(Scalar Variable)보다 텐서(Tensor)라고 불리는 다차원 배열(Multidimensional Array)을 중심으로 동작한다. 텐서 기반 표현(Tensor-based Representation)은 행렬 곱셈, 합성곱(Convolution), 어텐션(Attention) 및 기타 수학적 변환이 대량의 정보를 동시에 처리할 수 있도록 한다. 이러한 연산은 그래픽 처리 장치(Graphics Processing Unit, GPU), 텐서 처리 장치(Tensor Processing Unit, TPU), 특수 인공지능 가속기(Specialized AI Accelerator)에서 효율적으로 실행될 수 있다.

계산 그래프는 일반적으로 정적 계산 그래프(Static Computational Graph)와 동적 계산 그래프(Dynamic Computational Graph)로 분류된다. 정적 계산 그래프는 실행 이전에 계산 관계(Computational Relationship)를 정의함으로써 시스템이 전체 구조를 사전에 분석하고 최적화할 수 있도록 한다. 이러한 표현 방식은 연산 스케줄링(Operation Scheduling), 메모리 할당(Memory Allocation), 커널 융합(Kernel Fusion), 하드웨어 특화 최적화(Hardware-specific Optimization)를 용이하게 하며, 특히 여러 실행 과정에서 계산 패턴이 일정하게 유지되는 경우 효과적이다.

동적 계산 그래프(Dynamic Computational Graph)는 연산이 실행되는 과정에서 구성되므로 입력 데이터, 조건문(Conditional Statement), 반복문(Loop), 기타 실행 시간 의사결정(Runtime Decision)에 따라 구조를 변경할 수 있다. 이러한 접근 방식은 실험적인 신경망 아키텍처(Experimental Neural Network Architecture)와 가변 길이 시퀀스 처리(Variable-length Sequence Processing)에 더욱 높은 유연성(Flexibility)을 제공한다. 또한 일반적인 프로그래밍 기법을 사용하여 계산 동작을 검사할 수 있으므로 디버깅(Debugging) 과정도 단순화된다.

PyTorch, TensorFlow, JAX와 같은 현대 딥러닝 프레임워크(Deep Learning Framework)는 자동 미분(Automatic Differentiation)을 지원하는 계산 그래프 메커니즘을 제공한다. PyTorch는 일반적으로 연산을 동적으로 기록하며, TensorFlow는 즉시 실행(Eager Execution)과 그래프 컴파일(Graph Compilation)을 지원하고, JAX는 수치 함수(Numerical Function)를 변환하고 추적(Tracing)한다. 이러한 프레임워크는 계산 효율성(Computational Efficiency)을 향상시키기 위해 유연한 프로그래밍 인터페이스(Programming Interface)와 그래프 기반 컴파일(Graph-based Compilation)을 점차 결합하고 있다.

메모리 관리(Memory Management)는 계산 그래프 실행에서 중요한 고려 사항이다. 순전파 과정에서 기울기 계산에 필요한 중간 활성화값(Intermediate Activation)과 기타 값들은 역전파 과정이 완료될 때까지 메모리에 유지되어야 할 수 있다. 신경망이 더욱 깊어지고 학습 배치(Training Batch)의 크기가 증가함에 따라 이러한 저장 텐서(Stored Tensor)는 상당한 메모리를 소비할 수 있다. 활성화 체크포인팅(Activation Checkpointing)은 선택된 중간 결과를 다시 계산하는 방식으로 이러한 문제를 해결한다.

계산 그래프 최적화(Computational Graph Optimization)는 의도된 수학적 동작을 유지하면서 계산 구조를 변환하여 실행 효율성(Execution Efficiency)을 향상시킨다. 상수 접기(Constant Folding), 불필요 코드 제거(Dead Code Elimination), 공통 부분식 제거(Common Subexpression Elimination), 연산자 융합(Operator Fusion)과 같은 기법은 불필요한 연산과 메모리 전송(Memory Transfer)을 감소시킨다. 그래프 컴파일러(Graph Compiler)는 병렬 처리(Parallel Processing) 능력을 활용하고 하드웨어 활용률(Hardware Utilization)을 향상시키기 위해 계산 작업 부하(Computational Workload)를 재구성할 수도 있다.

분산 딥러닝(Distributed Deep Learning)에서 계산 그래프는 여러 컴퓨팅 장치에 걸쳐 연산을 분할하기 위한 구조적 기반(Structural Foundation)을 제공한다. 서로 다른 그래프 구성 요소는 개별 가속기(Accelerator)에서 실행될 수 있으며, 통신 연산(Communication Operation)을 통해 중간 활성화값, 매개변수, 기울기를 교환한다. 효율적인 그래프 분할(Graph Partitioning)과 실행 스케줄링(Execution Scheduling)은 계산 작업 부하의 균형을 유지하고 통신 오버헤드(Communication Overhead)를 감소시키며 대규모 신경망 학습을 지원한다.

계산 그래프는 미분 불가능한 연산(Non-differentiable Operation), 불연속 연산(Discontinuous Operation), 수치적으로 불안정한 연산(Numerically Unstable Operation)도 고려해야 한다. 일부 연산에는 부분기울기 규약(Subgradient Convention), 미분 가능한 근사(Differentiable Approximation) 또는 명시적으로 정의된 기울기 동작(Gradient Behavior)이 필요하다. 기울기 분리(Gradient Detachment)와 같은 메커니즘은 선택된 계산 경로를 통해 미분 정보가 전달되는 것을 의도적으로 차단하여 매개변수 갱신(Parameter Update)과 복잡한 학습 목적에 대한 추가적인 제어 기능을 제공한다.

계산 그래프에 대한 이해는 연쇄 법칙(Chain Rule), 기울기 계산(Gradient Computation), 자동 미분(Automatic Differentiation), 현대 역전파(Modern Backpropagation)를 학습하기 위한 개념적 기반(Conceptual Foundation)을 형성한다. 계산 그래프는 수학적 표현(Mathematical Expression)과 실행 가능한 신경망 연산을 연결하며, 순방향 평가(Forward Evaluation)와 역방향 미분(Backward Differentiation)을 위한 통합된 표현 체계(Unified Representation)를 제공한다. 이러한 구조는 현대 딥러닝 시스템 전반의 학습 효율성(Training Efficiency), 메모리 소비(Memory Consumption), 수치적 안정성(Numerical Stability), 확장성(Scalability)에 직접적인 영향을 미친다.

## 08.01 Chain Rule

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

The chain rule is a fundamental principle of calculus that enables the differentiation of composite functions and provides the mathematical foundation for backpropagation in deep learning. Neural networks consist of multiple interconnected mathematical transformations, where the output of one operation becomes the input of another. The chain rule determines how changes in individual variables propagate through these interconnected transformations and influence the final output.

A composite function is formed when one mathematical function operates on the result of another function. For example, if y = f(g(x)), the output y depends on x indirectly through the intermediate function g(x). The chain rule states that the derivative of y with respect to x is given by dy/dx = f′(g(x)) × g′(x). This relationship allows complicated derivative expressions to be decomposed into products of simpler local derivatives.

In deep neural networks, composite functions arise naturally because each layer transforms the representation produced by the preceding layer. A network containing multiple layers can be expressed as a nested composition of mathematical functions. The chain rule enables the calculation of derivatives through these nested transformations, allowing the learning algorithm to determine how parameters located in earlier layers influence the final prediction and loss function.

The relationship between the chain rule and computational graphs is particularly important. A computational graph represents mathematical operations and their dependency relationships through interconnected nodes and directed edges. Each operation has an associated local derivative that describes its sensitivity to its inputs. The chain rule combines these local derivatives to calculate the overall sensitivity of the final output to variables throughout the graph.

Consider a simple neural network where z = wx + b, a = f(z), and L = ℓ(a, t), where t represents the target value. The derivative of the loss L with respect to the weight w can be expressed as dL/dw = (dL/da) × (da/dz) × (dz/dw). Since dz/dw = x, the gradient depends on the sensitivity of the loss, the derivative of the activation function, and the original input. Each derivative corresponds to a specific computational operation.

During backpropagation, the chain rule is applied in reverse computational order, beginning with the loss function and proceeding toward earlier network layers. Each operation receives derivative information from subsequent operations and combines it with its local derivative. This mechanism allows gradients to propagate backward through the network without independently deriving the complete mathematical expression for every trainable parameter.

When a variable contributes to multiple computational paths, the multivariable chain rule requires the derivative contributions from all relevant paths to be accumulated. For example, if an intermediate variable influences two separate operations that ultimately contribute to the same loss, its total gradient is the sum of the gradients associated with both paths. This principle is essential for correctly differentiating branching computational graphs.

Modern neural networks primarily process vectors, matrices, and multidimensional tensors rather than individual scalar variables. Consequently, the chain rule must be extended to multivariable and vector-valued functions. Jacobian matrices represent the partial derivatives of output components with respect to input components. Compositions of vector-valued functions can therefore be differentiated through appropriately ordered products of Jacobian matrices.

Explicitly constructing complete Jacobian matrices can be computationally expensive and memory-intensive, particularly in large neural networks. Modern backpropagation algorithms instead use vector-Jacobian products to propagate derivative information efficiently. This approach calculates the required gradient contributions without materializing every element of the Jacobian matrix, substantially reducing computational and memory requirements during training.

The chain rule also explains why gradient propagation becomes challenging in very deep neural networks. Because derivatives are repeatedly multiplied across successive layers, small derivative magnitudes may cause gradients to decrease exponentially under certain conditions. This phenomenon, known as the vanishing gradient problem, reduces the learning signals available to earlier layers and can significantly slow or prevent effective parameter optimization.

Conversely, repeated multiplication of derivatives with large magnitudes can cause gradients to increase rapidly, producing the exploding gradient problem. Excessively large gradients may lead to unstable parameter updates, numerical overflow, and divergence during training. Appropriate weight initialization, normalization techniques, residual connections, and gradient clipping help mitigate these challenges by improving or controlling gradient propagation.

Activation functions play an important role in determining how the chain rule influences learning behavior. Sigmoid and hyperbolic tangent functions can produce small derivatives in saturated regions, contributing to vanishing gradients. Rectified linear units provide a derivative of one for positive inputs, improving gradient transmission in active regions. However, inactive units and unfavorable weight transformations can still interrupt or weaken gradient flow.

Residual connections improve gradient propagation by introducing alternative computational paths between network layers. When a residual block is expressed as y = x + F(x), its Jacobian becomes I + JF(x), where I represents the identity matrix. The chain rule consequently incorporates a direct identity contribution to gradient transmission, helping information propagate through deep architectures without depending exclusively on successive nonlinear transformations.

The chain rule is equally important in recurrent neural networks, where computational operations are repeated across sequential time steps. Backpropagation through time applies the chain rule to an unfolded recurrent computational graph. Because recurrent parameters are shared across time steps, their gradients accumulate contributions from multiple temporal dependencies. Long sequences can intensify vanishing and exploding gradient problems.

Automatic differentiation systems implement the chain rule by associating elementary computational operations with derivative rules. During forward execution, the system records or represents computational dependencies. During reverse-mode differentiation, these dependencies are traversed backward to calculate gradients. This mechanism allows developers to construct complex neural network architectures without manually deriving every partial derivative.

Although the classical chain rule assumes differentiability at the relevant points, practical deep learning systems frequently contain operations that are not differentiable everywhere. Functions such as ReLU and maximum selection require defined derivative conventions at certain points. Automatic differentiation frameworks apply operation-specific rules, including suitable subgradient conventions where applicable, to support gradient-based learning in such computational structures.

Understanding the chain rule establishes a direct connection between differential calculus, computational graphs, gradient computation, and automatic differentiation. It explains how local mathematical sensitivities combine to produce global learning signals and why architectural choices influence training stability. As neural networks become increasingly complex, the chain rule remains the essential mathematical mechanism underlying efficient backpropagation and parameter learning.

연쇄 법칙(Chain Rule)은 합성 함수(Composite Function)의 미분(Differentiation)을 가능하게 하는 미적분학(Calculus)의 기본 원리이며, 딥러닝(Deep Learning)에서 역전파(Backpropagation)를 위한 수학적 기반(Mathematical Foundation)을 제공한다. 신경망(Neural Network)은 상호 연결된 여러 수학적 변환(Mathematical Transformation)으로 구성되며, 하나의 연산 출력값(Output)은 다른 연산의 입력값(Input)이 된다. 연쇄 법칙은 개별 변수의 변화가 이러한 상호 연결된 변환을 통해 어떻게 전달되고 최종 출력값에 영향을 미치는지 결정한다.

합성 함수(Composite Function)는 하나의 수학적 함수(Mathematical Function)가 다른 함수의 결과에 적용될 때 형성된다. 예를 들어, y = f(g(x))인 경우 출력값 y는 중간 함수(Intermediate Function) g(x)를 통해 간접적으로 x에 의존한다. 연쇄 법칙에 따르면 x에 대한 y의 미분값(Derivative)은 dy/dx = f′(g(x)) × g′(x)로 표현된다. 이러한 관계를 통해 복잡한 미분식(Derivative Expression)을 더욱 단순한 국소 미분값(Local Derivative)의 곱으로 분해할 수 있다.

심층 신경망(Deep Neural Network)에서는 각각의 계층(Layer)이 이전 계층에서 생성된 표현(Representation)을 변환하므로 합성 함수가 자연스럽게 형성된다. 여러 계층을 포함하는 신경망은 수학적 함수의 중첩 합성(Nested Composition)으로 표현할 수 있다. 연쇄 법칙은 이러한 중첩 변환(Nested Transformation)을 통한 미분값 계산을 가능하게 하며, 학습 알고리즘(Learning Algorithm)이 초기 계층에 위치한 매개변수(Parameter)가 최종 예측값(Prediction)과 손실 함수(Loss Function)에 어떠한 영향을 미치는지 결정할 수 있도록 한다.

연쇄 법칙과 계산 그래프(Computational Graph) 사이의 관계는 특히 중요하다. 계산 그래프는 상호 연결된 노드(Node)와 방향성 간선(Directed Edge)을 통해 수학적 연산(Mathematical Operation)과 의존 관계(Dependency Relationship)를 표현한다. 각각의 연산에는 입력값에 대한 민감도(Sensitivity)를 설명하는 국소 미분값이 존재한다. 연쇄 법칙은 이러한 국소 미분값을 결합하여 그래프 전체에 존재하는 변수에 대한 최종 출력값의 전체 민감도(Global Sensitivity)를 계산한다.

z = wx + b, a = f(z), L = ℓ(a, t)로 표현되는 간단한 신경망을 고려할 수 있으며, 여기서 t는 목표값(Target Value)을 나타낸다. 가중치(Weight) w에 대한 손실값(Loss) L의 미분은 dL/dw = (dL/da) × (da/dz) × (dz/dw)로 표현할 수 있다. dz/dw = x이므로 기울기(Gradient)는 손실 함수의 민감도, 활성화 함수(Activation Function)의 미분값, 원래 입력값에 의해 결정된다. 각각의 미분값은 특정 계산 연산(Computational Operation)에 대응한다.

역전파 과정에서 연쇄 법칙은 손실 함수에서 시작하여 신경망의 초기 계층 방향으로 진행되는 역방향 계산 순서(Reverse Computational Order)에 따라 적용된다. 각각의 연산은 후속 연산으로부터 미분 정보(Derivative Information)를 전달받고 이를 자신의 국소 미분값과 결합한다. 이러한 메커니즘(Mechanism)은 각각의 학습 가능한 매개변수(Trainable Parameter)에 대해 전체 수학적 표현을 독립적으로 유도하지 않고도 기울기가 신경망을 통해 역방향으로 전달될 수 있도록 한다.

하나의 변수가 여러 계산 경로(Computational Path)에 기여하는 경우, 다변수 연쇄 법칙(Multivariable Chain Rule)에 따라 모든 관련 경로에서 발생하는 미분 기여분(Derivative Contribution)을 누적해야 한다. 예를 들어, 하나의 중간 변수(Intermediate Variable)가 궁극적으로 동일한 손실 함수에 기여하는 두 개의 독립적인 연산에 영향을 미친다면, 해당 변수의 전체 기울기(Total Gradient)는 두 경로와 관련된 기울기의 합으로 계산된다. 이러한 원리는 분기형 계산 그래프(Branching Computational Graph)를 정확하게 미분하는 데 필수적이다.

현대 신경망(Modern Neural Network)은 개별 스칼라 변수(Scalar Variable)보다 벡터(Vector), 행렬(Matrix), 다차원 텐서(Multidimensional Tensor)를 중심으로 처리한다. 따라서 연쇄 법칙은 다변수 함수(Multivariable Function)와 벡터값 함수(Vector-valued Function)로 확장되어야 한다. 야코비안 행렬(Jacobian Matrix)은 입력 구성 요소에 대한 출력 구성 요소의 편미분(Partial Derivative)을 표현한다. 따라서 벡터값 함수의 합성은 적절한 순서로 배열된 야코비안 행렬의 곱을 통해 미분할 수 있다.

전체 야코비안 행렬을 명시적으로 구성하는 작업은 특히 대규모 신경망(Large-scale Neural Network)에서 높은 계산 비용(Computational Cost)과 메모리 사용량(Memory Usage)을 요구할 수 있다. 현대 역전파 알고리즘(Modern Backpropagation Algorithm)은 대신 벡터-야코비안 곱(Vector-Jacobian Product, VJP)을 사용하여 미분 정보를 효율적으로 전달한다. 이러한 접근 방식은 야코비안 행렬의 모든 요소를 실제로 생성하지 않고도 필요한 기울기 기여분(Gradient Contribution)을 계산하여 학습 과정의 계산 및 메모리 요구사항을 크게 감소시킨다.

연쇄 법칙은 매우 깊은 신경망에서 기울기 전달(Gradient Propagation)이 어려워지는 이유도 설명한다. 연속적인 계층을 통과하면서 미분값이 반복적으로 곱해지기 때문에 미분값의 크기가 작은 경우 특정 조건에서 기울기가 지수적으로 감소할 수 있다. 이러한 현상을 기울기 소실 문제(Vanishing Gradient Problem)라고 하며, 초기 계층에 전달되는 학습 신호(Learning Signal)를 감소시켜 효과적인 매개변수 최적화(Parameter Optimization)를 크게 지연시키거나 방해할 수 있다.

반대로 크기가 큰 미분값이 반복적으로 곱해지면 기울기가 급격하게 증가하여 기울기 폭주 문제(Exploding Gradient Problem)가 발생할 수 있다. 지나치게 큰 기울기는 불안정한 매개변수 갱신(Parameter Update), 수치적 오버플로(Numerical Overflow), 학습 과정에서의 발산(Divergence)을 유발할 수 있다. 적절한 가중치 초기화(Weight Initialization), 정규화 기법(Normalization Technique), 잔차 연결(Residual Connection), 기울기 클리핑(Gradient Clipping)은 기울기 전달을 개선하거나 제어함으로써 이러한 문제를 완화한다.

활성화 함수(Activation Function)는 연쇄 법칙이 학습 동작(Learning Behavior)에 어떠한 영향을 미치는지 결정하는 데 중요한 역할을 한다. 시그모이드 함수(Sigmoid Function)와 쌍곡탄젠트 함수(Hyperbolic Tangent Function)는 포화 영역(Saturated Region)에서 작은 미분값을 생성하여 기울기 소실을 유발할 수 있다. 정류 선형 유닛(Rectified Linear Unit, ReLU)은 양수 입력에 대해 1의 미분값을 제공하므로 활성 영역(Active Region)에서 기울기 전달을 개선한다. 그러나 비활성 유닛(Inactive Unit)과 불리한 가중치 변환(Weight Transformation)은 여전히 기울기 흐름(Gradient Flow)을 차단하거나 약화할 수 있다.

잔차 연결(Residual Connection)은 신경망 계층 사이에 대체 계산 경로(Alternative Computational Path)를 도입함으로써 기울기 전달을 개선한다. 잔차 블록(Residual Block)이 y = x + F(x)로 표현되는 경우, 해당 야코비안은 I + JF(x)가 되며, 여기서 I는 단위 행렬(Identity Matrix)을 나타낸다. 따라서 연쇄 법칙은 기울기 전달 과정에 직접적인 항등 기여분(Identity Contribution)을 포함하게 되며, 연속적인 비선형 변환(Nonlinear Transformation)에만 의존하지 않고도 정보가 심층 아키텍처(Deep Architecture)를 통해 전달될 수 있도록 지원한다.

연쇄 법칙은 계산 연산이 연속적인 시간 단계(Time Step)에 걸쳐 반복되는 순환 신경망(Recurrent Neural Network, RNN)에서도 동일하게 중요하다. 시간 역전파(Backpropagation Through Time, BPTT)는 시간축으로 전개된 순환 계산 그래프(Unfolded Recurrent Computational Graph)에 연쇄 법칙을 적용한다. 순환 매개변수(Recurrent Parameter)는 여러 시간 단계에서 공유되므로 해당 기울기는 다양한 시간적 의존 관계(Temporal Dependency)에서 발생하는 기여분을 누적한다. 긴 시퀀스(Long Sequence)는 기울기 소실 문제와 기울기 폭주 문제를 더욱 심화시킬 수 있다.

자동 미분 시스템(Automatic Differentiation System)은 기본 계산 연산(Elementary Computational Operation)에 미분 규칙(Derivative Rule)을 연결하는 방식으로 연쇄 법칙을 구현한다. 순방향 실행(Forward Execution) 과정에서 시스템은 계산 의존 관계(Computational Dependency)를 기록하거나 표현한다. 역방향 모드 미분(Reverse-mode Differentiation) 과정에서는 이러한 의존 관계를 역방향으로 탐색하여 기울기를 계산한다. 이러한 메커니즘을 통해 개발자는 모든 편미분값을 수동으로 유도하지 않고도 복잡한 신경망 아키텍처(Neural Network Architecture)를 구성할 수 있다.

고전적인 연쇄 법칙(Classical Chain Rule)은 관련 지점에서 미분 가능성(Differentiability)을 가정하지만, 실제 딥러닝 시스템에는 모든 지점에서 미분 가능하지 않은 연산이 자주 포함된다. ReLU와 최댓값 선택(Maximum Selection)과 같은 함수는 특정 지점에서 정의된 미분 규약(Derivative Convention)을 필요로 한다. 자동 미분 프레임워크(Automatic Differentiation Framework)는 적용 가능한 경우 적절한 부분기울기 규약(Subgradient Convention)을 포함하는 연산별 규칙(Operation-specific Rule)을 적용하여 이러한 계산 구조에서도 기울기 기반 학습(Gradient-based Learning)을 지원한다.

연쇄 법칙에 대한 이해는 미분학(Differential Calculus), 계산 그래프(Computational Graph), 기울기 계산(Gradient Computation), 자동 미분(Automatic Differentiation) 사이의 직접적인 연결 관계를 확립한다. 연쇄 법칙은 국소적인 수학적 민감도(Local Mathematical Sensitivity)가 어떻게 결합하여 전체 학습 신호(Global Learning Signal)를 생성하는지 설명하며, 아키텍처 선택(Architectural Choice)이 학습 안정성(Training Stability)에 영향을 미치는 이유를 보여준다. 신경망이 더욱 복잡해짐에 따라 연쇄 법칙은 효율적인 역전파와 매개변수 학습(Parameter Learning)을 뒷받침하는 핵심적인 수학적 메커니즘으로 유지된다.

## 08.02 Gradient Computation

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Gradient computation is a fundamental process in deep learning that determines how changes in model parameters influence the value of a loss function. By calculating the sensitivity of the learning objective to individual weights and biases, gradient computation provides the information required for parameter optimization. It establishes the mathematical connection between network predictions, prediction errors, and the learning process.

A gradient is a vector containing the partial derivatives of a scalar-valued function with respect to its independent variables. In neural network training, the scalar function is typically the loss function, while the independent variables are trainable parameters. Each gradient component indicates the direction and magnitude of the local change in the loss function associated with a particular parameter.

For a neural network with parameters represented by θ = (θ₁, θ₂, \..., θₙ), the gradient of the loss function L is expressed as ∇L(θ) = (∂L/∂θ₁, ∂L/∂θ₂, \..., ∂L/∂θₙ). The gradient points toward the direction of steepest local increase in the loss function under the Euclidean metric. Consequently, moving parameters in the opposite direction generally reduces the loss when the update size is sufficiently small.

Gradient computation begins with the forward pass, during which input data travels through successive neural network layers to generate predictions. The loss function evaluates these predictions against target values or another learning objective. Intermediate activations, parameter values, and computational dependencies required for differentiation are preserved or made available for the subsequent backward pass.

During the backward pass, gradients are calculated by applying the chain rule to the computational graph in reverse order. Starting from the loss function, derivative information propagates through successive mathematical operations toward earlier network layers. Each operation combines incoming gradient information with its local derivatives, allowing the system to determine how individual parameters contribute to the final loss.

Consider a fully connected neural network layer defined by z = Wx + b and a = f(z), where W represents the weight matrix, x represents the input vector, b represents the bias vector, and f represents an elementwise activation function. If the incoming gradient is ∂L/∂a, the gradient with respect to the preactivation vector z is calculated by multiplying the incoming gradient elementwise by the derivative of f(z).

Once the preactivation gradient δ = ∂L/∂z has been calculated, the weight gradient is obtained as ∂L/∂W = δxᵀ, while the bias gradient is ∂L/∂b = δ. The gradient with respect to the input is calculated as ∂L/∂x = Wᵀδ. These relationships demonstrate how a single neural network layer computes its parameter gradients while simultaneously transmitting derivative information to preceding layers.

In practical deep learning systems, gradient computation is generally performed using batches of training samples rather than individual observations. Each sample contributes to the overall learning objective, and the corresponding parameter gradients are aggregated according to the loss reduction method. When the batch loss is defined as the mean of individual losses, the resulting gradient is the average of their gradients.

Gradient accumulation enables neural networks to combine gradient contributions across multiple computational paths or training batches. Within a computational graph, shared parameters receive contributions from every operation that depends on them. Across training batches, accumulated gradients can approximate the behavior of larger batches when the loss is scaled appropriately, reducing peak activation memory requirements.

Several mathematical approaches can be used to calculate gradients, including analytical differentiation, numerical differentiation, and automatic differentiation. Analytical differentiation derives explicit mathematical expressions for derivatives, while numerical differentiation estimates derivatives through small perturbations of input variables. Automatic differentiation systematically applies derivative rules to executed or represented computations.

Numerical gradient computation commonly uses finite difference approximations. A central difference estimate evaluates the loss function at slightly increased and decreased parameter values and divides their difference by twice the perturbation magnitude. Although this technique is useful for verifying gradient correctness, its computational cost makes it impractical for routine training of neural networks containing millions or billions of parameters.

Reverse-mode differentiation provides an efficient mechanism for computing gradients when a function has many input variables and a single scalar output. Instead of independently calculating the derivative for each parameter, reverse-mode differentiation propagates derivative information backward through shared computational dependencies. Backpropagation applies this principle to neural networks, making large-scale gradient computation feasible.

The numerical precision of gradient computation directly influences training stability. Low-precision arithmetic can introduce rounding errors, underflow, and overflow, particularly when gradients have extremely small or large magnitudes. Mixed-precision training combines reduced-precision operations with higher-precision computations where necessary. Loss scaling can help preserve small gradients when training with limited-range floating-point formats.

Gradient monitoring is an important practice for diagnosing neural network training behavior. Extremely small gradient norms may indicate vanishing gradients, inactive neurons, or limited learning signals, while excessively large norms may indicate exploding gradients or unstable optimization. Monitoring gradient distributions across network layers helps identify architectural limitations, numerical problems, and ineffective parameter initialization.

Gradient computation in distributed deep learning requires coordination across multiple computing devices. In data-parallel training, each device computes gradients using a different subset of training samples, after which collective communication operations aggregate the results. Model-parallel and pipeline-parallel systems additionally exchange intermediate activations and their gradients across devices to maintain consistent differentiation.

Modern gradient computation also supports higher-order derivatives, which describe how gradients themselves change with respect to model parameters. Second-order derivatives provide information about the curvature of the loss landscape and can support advanced optimization, meta-learning, and sensitivity analysis. Because explicit Hessian matrices are expensive to construct, Hessian-vector products offer a more practical computational alternative.

Accurate and efficient gradient computation forms the foundation of modern neural network learning. It transforms mathematical loss functions into actionable parameter sensitivities, allowing optimization algorithms to improve model performance iteratively. Understanding gradient computation is therefore essential for studying automatic differentiation, optimization theory, numerical stability, and scalable backpropagation across modern deep learning architectures.

기울기 계산(Gradient Computation)은 모델 매개변수(Model Parameter)의 변화가 손실 함수(Loss Function)의 값에 어떠한 영향을 미치는지 결정하는 딥러닝(Deep Learning)의 기본적인 과정이다. 개별 가중치(Weight)와 편향(Bias)에 대한 학습 목적(Learning Objective)의 민감도(Sensitivity)를 계산함으로써 기울기 계산은 매개변수 최적화(Parameter Optimization)에 필요한 정보를 제공한다. 이는 신경망 예측값(Network Prediction), 예측 오차(Prediction Error), 학습 과정(Learning Process) 사이의 수학적 연결 관계(Mathematical Connection)를 확립한다.

기울기(Gradient)는 독립 변수(Independent Variable)에 대한 스칼라값 함수(Scalar-valued Function)의 편미분(Partial Derivative)을 포함하는 벡터(Vector)이다. 신경망 학습(Neural Network Training)에서 스칼라 함수는 일반적으로 손실 함수이며, 독립 변수는 학습 가능한 매개변수(Trainable Parameter)이다. 각각의 기울기 구성 요소(Gradient Component)는 특정 매개변수의 변화에 따른 손실 함수의 국소적인 변화(Local Change)의 방향과 크기를 나타낸다.

매개변수가 θ = (θ₁, θ₂, \..., θₙ)으로 표현되는 신경망에서 손실 함수 L의 기울기는 ∇L(θ) = (∂L/∂θ₁, ∂L/∂θ₂, \..., ∂L/∂θₙ)로 표현된다. 기울기는 유클리드 거리 척도(Euclidean Metric)에서 손실 함수가 국소적으로 가장 가파르게 증가하는 방향(Direction of Steepest Local Increase)을 나타낸다. 따라서 매개변수를 기울기의 반대 방향으로 이동시키면 갱신 크기(Update Size)가 충분히 작은 경우 일반적으로 손실값(Loss)이 감소한다.

기울기 계산은 순전파(Forward Pass)에서 시작되며, 이 과정에서 입력 데이터(Input Data)는 연속적인 신경망 계층(Neural Network Layer)을 통과하여 예측값(Prediction)을 생성한다. 손실 함수는 이러한 예측값을 목표값(Target Value) 또는 다른 학습 목적과 비교하여 평가한다. 미분(Differentiation)에 필요한 중간 활성화값(Intermediate Activation), 매개변수 값(Parameter Value), 계산 의존 관계(Computational Dependency)는 이후의 역전파(Backward Pass)를 위해 보존되거나 사용할 수 있는 상태로 유지된다.

역전파 과정에서는 계산 그래프(Computational Graph)에 연쇄 법칙(Chain Rule)을 역순으로 적용하여 기울기를 계산한다. 손실 함수에서 시작하여 미분 정보(Derivative Information)는 연속적인 수학적 연산(Mathematical Operation)을 통해 신경망의 초기 계층 방향으로 전달된다. 각각의 연산은 입력되는 기울기 정보(Gradient Information)를 자신의 국소 미분값(Local Derivative)과 결합하여 개별 매개변수가 최종 손실값에 어떻게 기여하는지 결정할 수 있도록 한다.

z = Wx + b 및 a = f(z)로 정의되는 완전 연결 신경망 계층(Fully Connected Neural Network Layer)을 고려할 수 있다. 여기서 W는 가중치 행렬(Weight Matrix), x는 입력 벡터(Input Vector), b는 편향 벡터(Bias Vector), f는 요소별 활성화 함수(Elementwise Activation Function)를 나타낸다. 입력되는 기울기가 ∂L/∂a인 경우, 활성화 이전 벡터(Preactivation Vector) z에 대한 기울기는 입력 기울기와 f(z)의 미분값을 요소별 곱셈(Elementwise Multiplication)하는 방식으로 계산된다.

활성화 이전 기울기(Preactivation Gradient) δ = ∂L/∂z가 계산되면 가중치 기울기(Weight Gradient)는 ∂L/∂W = δxᵀ로 계산되며, 편향 기울기(Bias Gradient)는 ∂L/∂b = δ로 계산된다. 입력값에 대한 기울기(Input Gradient)는 ∂L/∂x = Wᵀδ로 계산된다. 이러한 관계는 하나의 신경망 계층이 자신의 매개변수 기울기(Parameter Gradient)를 계산하는 동시에 이전 계층(Preceding Layer)으로 미분 정보를 전달하는 방식을 보여준다.

실제 딥러닝 시스템(Deep Learning System)에서 기울기 계산은 일반적으로 개별 관측값(Individual Observation)이 아닌 학습 샘플(Training Sample)의 배치(Batch)를 사용하여 수행된다. 각각의 샘플은 전체 학습 목적에 기여하며, 해당 매개변수 기울기는 손실값 축소 방식(Loss Reduction Method)에 따라 집계(Aggregation)된다. 배치 손실값(Batch Loss)이 개별 손실값의 평균으로 정의되는 경우, 최종 기울기는 각 샘플에서 계산된 기울기의 평균값(Average Gradient)이 된다.

기울기 누적(Gradient Accumulation)은 신경망이 여러 계산 경로(Computational Path) 또는 학습 배치(Training Batch)에서 발생하는 기울기 기여분(Gradient Contribution)을 결합할 수 있도록 한다. 계산 그래프 내부에서 공유 매개변수(Shared Parameter)는 자신에게 의존하는 모든 연산으로부터 기울기 기여분을 전달받는다. 여러 학습 배치에 걸쳐 손실값의 크기를 적절하게 조정하면 누적된 기울기는 더 큰 배치의 동작을 근사할 수 있으며, 최대 활성화 메모리 요구사항(Peak Activation Memory Requirement)을 감소시킬 수 있다.

기울기를 계산하기 위해 해석적 미분(Analytical Differentiation), 수치 미분(Numerical Differentiation), 자동 미분(Automatic Differentiation)을 포함하는 여러 수학적 접근 방식(Mathematical Approach)을 사용할 수 있다. 해석적 미분은 미분값에 대한 명시적인 수학적 표현(Explicit Mathematical Expression)을 유도하며, 수치 미분은 입력 변수에 작은 섭동(Perturbation)을 적용하여 미분값을 추정한다. 자동 미분은 실행되거나 표현된 계산에 미분 규칙(Derivative Rule)을 체계적으로 적용한다.

수치적 기울기 계산(Numerical Gradient Computation)은 일반적으로 유한 차분 근사(Finite Difference Approximation)를 사용한다. 중앙 차분 추정(Central Difference Estimation)은 매개변수 값을 미세하게 증가시키거나 감소시킨 상태에서 각각 손실 함수를 평가하고, 두 결과의 차이를 섭동 크기(Perturbation Magnitude)의 두 배로 나누는 방식으로 수행된다. 이러한 기법은 기울기의 정확성(Gradient Correctness)을 검증하는 데 유용하지만, 높은 계산 비용(Computational Cost)으로 인해 수백만 개 또는 수십억 개의 매개변수를 포함하는 신경망의 일반적인 학습에는 실용적이지 않다.

역방향 모드 미분(Reverse-mode Differentiation)은 함수가 많은 입력 변수(Input Variable)와 하나의 스칼라 출력값(Scalar Output)을 가지는 경우 기울기를 효율적으로 계산하기 위한 메커니즘(Mechanism)을 제공한다. 각각의 매개변수에 대한 미분값을 독립적으로 계산하는 대신, 역방향 모드 미분은 공유된 계산 의존 관계를 통해 미분 정보를 역방향으로 전달한다. 역전파(Backpropagation)는 이러한 원리를 신경망에 적용하여 대규모 기울기 계산(Large-scale Gradient Computation)을 가능하게 한다.

기울기 계산의 수치적 정밀도(Numerical Precision)는 학습 안정성(Training Stability)에 직접적인 영향을 미친다. 저정밀도 연산(Low-precision Arithmetic)은 특히 기울기의 크기가 극도로 작거나 큰 경우 반올림 오차(Rounding Error), 언더플로(Underflow), 오버플로(Overflow)를 발생시킬 수 있다. 혼합 정밀도 학습(Mixed-precision Training)은 저정밀도 연산과 필요한 부분의 고정밀도 연산(Higher-precision Computation)을 결합한다. 손실 스케일링(Loss Scaling)은 표현 범위가 제한된 부동소수점 형식(Floating-point Format)을 사용하여 학습할 때 작은 기울기값을 보존하는 데 도움을 준다.

기울기 모니터링(Gradient Monitoring)은 신경망의 학습 동작(Training Behavior)을 진단하기 위한 중요한 방법이다. 극도로 작은 기울기 노름(Gradient Norm)은 기울기 소실(Vanishing Gradient), 비활성 뉴런(Inactive Neuron), 제한적인 학습 신호(Learning Signal)를 나타낼 수 있으며, 지나치게 큰 기울기 노름은 기울기 폭주(Exploding Gradient) 또는 불안정한 최적화(Unstable Optimization)를 나타낼 수 있다. 신경망 계층 전반에 걸쳐 기울기 분포(Gradient Distribution)를 모니터링하면 아키텍처의 한계(Architectural Limitation), 수치적 문제(Numerical Problem), 비효율적인 매개변수 초기화(Parameter Initialization)를 식별하는 데 도움이 된다.

분산 딥러닝(Distributed Deep Learning)에서 기울기 계산은 여러 컴퓨팅 장치(Computing Device) 사이의 협조(Coordination)를 필요로 한다. 데이터 병렬 학습(Data-parallel Training)에서는 각각의 장치가 서로 다른 학습 샘플의 부분집합(Subset)을 사용하여 기울기를 계산한 후, 집단 통신 연산(Collective Communication Operation)을 통해 결과를 집계한다. 모델 병렬 시스템(Model-parallel System)과 파이프라인 병렬 시스템(Pipeline-parallel System)은 일관된 미분(Consistent Differentiation)을 유지하기 위해 장치 사이에서 중간 활성화값과 해당 기울기를 추가적으로 교환한다.

현대적인 기울기 계산은 모델 매개변수에 따라 기울기 자체가 어떻게 변화하는지 설명하는 고차 미분(Higher-order Derivative)도 지원한다. 이차 미분(Second-order Derivative)은 손실 지형(Loss Landscape)의 곡률(Curvature)에 대한 정보를 제공하며, 고급 최적화(Advanced Optimization), 메타 학습(Meta-learning), 민감도 분석(Sensitivity Analysis)을 지원할 수 있다. 헤시안 행렬(Hessian Matrix)을 명시적으로 구성하는 작업은 높은 계산 비용을 요구하므로, 헤시안-벡터 곱(Hessian-vector Product, HVP)은 더욱 실용적인 계산 대안을 제공한다.

정확하고 효율적인 기울기 계산은 현대 신경망 학습(Modern Neural Network Learning)의 기반을 형성한다. 기울기 계산은 수학적 손실 함수를 실제 매개변수 갱신에 활용할 수 있는 매개변수 민감도(Parameter Sensitivity)로 변환하여 최적화 알고리즘(Optimization Algorithm)이 반복적으로 모델 성능(Model Performance)을 향상시킬 수 있도록 한다. 따라서 기울기 계산에 대한 이해는 현대 딥러닝 아키텍처(Modern Deep Learning Architecture) 전반에서 자동 미분(Automatic Differentiation), 최적화 이론(Optimization Theory), 수치적 안정성(Numerical Stability), 확장 가능한 역전파(Scalable Backpropagation)를 학습하는 데 필수적이다.

## 08.03 Automatic Differentiation

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Automatic differentiation, commonly referred to as autodiff or AD, is a computational technique that automatically evaluates derivatives of mathematical functions expressed as executable programs. It provides the foundation for gradient computation in modern deep learning frameworks and eliminates the need to manually derive complex derivative expressions. Automatic differentiation enables efficient and systematic training of sophisticated neural network architectures.

The fundamental principle of automatic differentiation is that complex mathematical computations can be decomposed into elementary operations with known derivative rules. Operations such as addition, multiplication, division, exponentiation, matrix multiplication, and nonlinear activation each possess defined differentiation procedures. By applying the chain rule to these elementary operations, automatic differentiation calculates derivatives of composite functions.

Automatic differentiation differs fundamentally from symbolic differentiation and numerical differentiation. Symbolic differentiation manipulates mathematical expressions to produce explicit derivative formulas, which may become excessively complicated for large computational systems. Numerical differentiation estimates derivatives through small input perturbations and introduces approximation errors associated with finite differences and numerical precision.

Unlike numerical differentiation, automatic differentiation evaluates derivatives by applying mathematical differentiation rules directly to computational operations. Its results are accurate up to floating-point rounding errors, provided that the relevant operations are differentiable and their derivative rules are correctly implemented. This combination of numerical accuracy and computational efficiency makes automatic differentiation particularly suitable for deep learning.

Computational graphs provide a structural representation of the operations and dependencies involved in automatic differentiation. During forward execution, intermediate variables are calculated from input data and model parameters. The differentiation system uses these computational relationships to determine how derivative information should propagate between operations, ultimately connecting the learning objective to trainable parameters.

Automatic differentiation is generally implemented through two principal approaches known as forward-mode differentiation and reverse-mode differentiation. Both approaches apply the chain rule but differ in the direction in which derivative information propagates through computational operations. Their relative computational efficiency depends primarily on the dimensionality of the input and output spaces of the function being differentiated.

Forward-mode automatic differentiation propagates derivative information alongside numerical values during forward computation. Each intermediate variable is associated with a derivative or tangent value that describes its sensitivity to a selected input direction. This approach efficiently calculates Jacobian-vector products and is particularly advantageous when a function contains relatively few input variables and many output variables.

Reverse-mode automatic differentiation first evaluates the original computational function and subsequently propagates derivative information backward through its computational dependencies. Each intermediate variable receives an adjoint value representing the sensitivity of the final objective to that variable. Reverse-mode differentiation efficiently calculates vector-Jacobian products without explicitly constructing complete Jacobian matrices.

Deep learning primarily relies on reverse-mode automatic differentiation because neural networks typically contain large numbers of trainable parameters while producing a scalar loss function. A single reverse differentiation pass can calculate gradients with respect to all relevant parameters. Backpropagation represents a specialized application of reverse-mode automatic differentiation to neural network training and computational graph structures.

For example, consider a function defined by u = xy, v = sin(u), and L = v². During forward execution, the system evaluates u, v, and L sequentially. Reverse-mode differentiation begins with ∂L/∂L = 1 and calculates ∂L/∂v = 2v, followed by ∂L/∂u = 2v cos(u). The derivatives with respect to x and y are subsequently obtained by multiplying this intermediate derivative by y and x, respectively.

Modern automatic differentiation frameworks implement derivative rules for tensor operations rather than relying exclusively on scalar computations. Matrix multiplication, convolution, normalization, attention, and tensor reshaping are associated with specialized differentiation procedures. These procedures exploit mathematical structure and hardware-accelerated operations to calculate gradients efficiently across high-dimensional neural network architectures.

PyTorch, TensorFlow, and JAX provide different mechanisms for implementing automatic differentiation. PyTorch commonly records computational operations dynamically through its autograd system. TensorFlow provides gradient recording through GradientTape and supports compiled computational graphs. JAX implements composable function transformations, including differentiation, vectorization, and just-in-time compilation.

Memory consumption represents an important challenge in reverse-mode automatic differentiation. Intermediate activations and other computational values may need to remain available until the backward pass reaches their associated operations. Activation checkpointing reduces memory consumption by selectively discarding intermediate results and recomputing them during differentiation, introducing a trade-off between computational cost and memory efficiency.

Automatic differentiation also supports higher-order derivatives by differentiating computational procedures that themselves calculate derivatives. Second-order derivatives describe the curvature of mathematical functions and can support advanced optimization, meta-learning, and scientific computing. Combinations of forward-mode and reverse-mode differentiation enable efficient Hessian-vector products without explicitly constructing complete Hessian matrices.

Not every computational operation is differentiable, and automatic differentiation frameworks must handle such limitations carefully. Operations involving discrete decisions, integer indexing, rounding, and sampling may prevent conventional gradient propagation. Differentiable approximations, gradient estimators, custom derivative rules, and gradient detachment mechanisms provide alternative strategies for controlling differentiation behavior.

Automatic differentiation is increasingly important beyond conventional neural network training, including differentiable physics, scientific machine learning, robotic control, and differentiable simulation. By enabling gradients to propagate through mathematical models and simulation environments, it supports parameter identification, trajectory optimization, system calibration, and end-to-end learning across interconnected computational systems.

Automatic differentiation establishes a unified connection between mathematical functions, executable programs, computational graphs, and gradient-based optimization. Its ability to calculate derivatives automatically allows researchers and engineers to concentrate on model architecture and learning objectives rather than manual differentiation. It remains an essential computational technology supporting scalable backpropagation and modern artificial intelligence systems.

자동 미분(Automatic Differentiation)은 일반적으로 오토디프(Autodiff) 또는 AD라고 불리며, 실행 가능한 프로그램(Executable Program)으로 표현된 수학적 함수(Mathematical Function)의 미분값(Derivative)을 자동으로 계산하는 계산 기법(Computational Technique)이다. 자동 미분은 현대 딥러닝 프레임워크(Modern Deep Learning Framework)에서 기울기 계산(Gradient Computation)의 기반을 제공하며, 복잡한 미분식(Derivative Expression)을 수동으로 유도할 필요성을 제거한다. 이를 통해 정교한 신경망 아키텍처(Neural Network Architecture)를 효율적이고 체계적으로 학습할 수 있다.

자동 미분의 기본 원리(Fundamental Principle)는 복잡한 수학적 계산(Mathematical Computation)을 이미 알려진 미분 규칙(Derivative Rule)을 가진 기본 연산(Elementary Operation)으로 분해할 수 있다는 것이다. 덧셈(Addition), 곱셈(Multiplication), 나눗셈(Division), 거듭제곱(Exponentiation), 행렬 곱셈(Matrix Multiplication), 비선형 활성화(Nonlinear Activation)와 같은 연산은 각각 정의된 미분 절차(Differentiation Procedure)를 가진다. 자동 미분은 이러한 기본 연산에 연쇄 법칙(Chain Rule)을 적용하여 합성 함수(Composite Function)의 미분값을 계산한다.

자동 미분은 기호 미분(Symbolic Differentiation) 및 수치 미분(Numerical Differentiation)과 근본적으로 다르다. 기호 미분은 수학적 표현(Mathematical Expression)을 조작하여 명시적인 미분 공식(Explicit Derivative Formula)을 생성하지만, 대규모 계산 시스템(Large-scale Computational System)에서는 이러한 공식이 지나치게 복잡해질 수 있다. 수치 미분은 입력값에 작은 섭동(Input Perturbation)을 적용하여 미분값을 추정하며, 유한 차분(Finite Difference)과 수치적 정밀도(Numerical Precision)에 관련된 근사 오차(Approximation Error)를 발생시킨다.

수치 미분과 달리 자동 미분은 계산 연산(Computational Operation)에 수학적 미분 규칙(Mathematical Differentiation Rule)을 직접 적용하여 미분값을 계산한다. 관련 연산이 미분 가능하고 해당 미분 규칙이 정확하게 구현되어 있다면, 계산 결과는 부동소수점 반올림 오차(Floating-point Rounding Error)의 범위 내에서 정확하다. 이러한 수치적 정확성(Numerical Accuracy)과 계산 효율성(Computational Efficiency)의 결합은 자동 미분이 딥러닝(Deep Learning)에 특히 적합하도록 한다.

계산 그래프(Computational Graph)는 자동 미분에 포함되는 연산과 의존 관계(Dependency Relationship)를 구조적으로 표현한다. 순방향 실행(Forward Execution) 과정에서 중간 변수(Intermediate Variable)는 입력 데이터(Input Data)와 모델 매개변수(Model Parameter)를 기반으로 계산된다. 미분 시스템(Differentiation System)은 이러한 계산 관계(Computational Relationship)를 활용하여 미분 정보(Derivative Information)가 연산 사이에서 어떻게 전달되어야 하는지 결정하며, 궁극적으로 학습 목적(Learning Objective)과 학습 가능한 매개변수(Trainable Parameter)를 연결한다.

자동 미분은 일반적으로 순방향 모드 미분(Forward-mode Differentiation)과 역방향 모드 미분(Reverse-mode Differentiation)이라고 불리는 두 가지 주요 접근 방식으로 구현된다. 두 접근 방식 모두 연쇄 법칙을 적용하지만, 미분 정보가 계산 연산을 통해 전달되는 방향에서 차이가 있다. 각각의 상대적인 계산 효율성은 주로 미분 대상 함수의 입력 공간(Input Space)과 출력 공간(Output Space)의 차원(Dimensionality)에 따라 결정된다.

순방향 모드 자동 미분(Forward-mode Automatic Differentiation)은 순방향 계산(Forward Computation) 과정에서 수치값(Numerical Value)과 함께 미분 정보를 전달한다. 각각의 중간 변수에는 선택된 입력 방향(Input Direction)에 대한 민감도(Sensitivity)를 설명하는 미분값 또는 접선값(Tangent Value)이 연결된다. 이러한 접근 방식은 야코비안-벡터 곱(Jacobian-vector Product, JVP)을 효율적으로 계산하며, 함수가 상대적으로 적은 수의 입력 변수(Input Variable)와 많은 수의 출력 변수(Output Variable)를 포함하는 경우 특히 유리하다.

역방향 모드 자동 미분(Reverse-mode Automatic Differentiation)은 먼저 원래의 계산 함수(Computational Function)를 평가한 후 계산 의존 관계(Computational Dependency)를 통해 미분 정보를 역방향으로 전달한다. 각각의 중간 변수는 해당 변수에 대한 최종 목적 함수(Final Objective)의 민감도를 나타내는 수반값(Adjoint Value)을 전달받는다. 역방향 모드 미분은 전체 야코비안 행렬(Jacobian Matrix)을 명시적으로 구성하지 않고도 벡터-야코비안 곱(Vector-Jacobian Product, VJP)을 효율적으로 계산한다.

딥러닝은 일반적으로 신경망(Neural Network)이 많은 수의 학습 가능한 매개변수를 포함하면서 하나의 스칼라 손실 함수(Scalar Loss Function)를 생성하기 때문에 주로 역방향 모드 자동 미분에 의존한다. 단일 역방향 미분 과정(Reverse Differentiation Pass)을 통해 모든 관련 매개변수에 대한 기울기(Gradient)를 계산할 수 있다. 역전파(Backpropagation)는 신경망 학습(Neural Network Training)과 계산 그래프 구조(Computational Graph Structure)에 역방향 모드 자동 미분을 적용한 특수한 형태이다.

예를 들어, u = xy, v = sin(u), L = v²로 정의되는 함수를 고려할 수 있다. 순방향 실행 과정에서 시스템은 u, v, L을 순차적으로 계산한다. 역방향 모드 미분은 ∂L/∂L = 1에서 시작하여 ∂L/∂v = 2v를 계산한 후, ∂L/∂u = 2v cos(u)를 계산한다. 이후 x와 y에 대한 미분값은 이러한 중간 미분값(Intermediate Derivative)에 각각 y와 x를 곱하는 방식으로 얻어진다.

현대 자동 미분 프레임워크(Modern Automatic Differentiation Framework)는 스칼라 계산(Scalar Computation)에만 의존하지 않고 텐서 연산(Tensor Operation)에 대한 미분 규칙을 구현한다. 행렬 곱셈, 합성곱(Convolution), 정규화(Normalization), 어텐션(Attention), 텐서 형태 변환(Tensor Reshaping)에는 각각 특화된 미분 절차(Specialized Differentiation Procedure)가 연결된다. 이러한 절차는 수학적 구조(Mathematical Structure)와 하드웨어 가속 연산(Hardware-accelerated Operation)을 활용하여 고차원 신경망 아키텍처(High-dimensional Neural Network Architecture) 전반에서 기울기를 효율적으로 계산한다.

PyTorch, TensorFlow, JAX는 자동 미분을 구현하기 위한 서로 다른 메커니즘(Mechanism)을 제공한다. PyTorch는 일반적으로 자동 기울기 계산 시스템(Autograd System)을 통해 계산 연산을 동적으로 기록한다. TensorFlow는 GradientTape를 통해 기울기 기록(Gradient Recording) 기능을 제공하며 컴파일된 계산 그래프(Compiled Computational Graph)를 지원한다. JAX는 미분(Differentiation), 벡터화(Vectorization), 적시 컴파일(Just-in-time Compilation, JIT)을 포함하는 합성 가능한 함수 변환(Composable Function Transformation)을 구현한다.

메모리 소비(Memory Consumption)는 역방향 모드 자동 미분에서 중요한 과제(Challenge)이다. 중간 활성화값(Intermediate Activation)과 기타 계산값(Computational Value)은 역전파 과정이 해당 연산에 도달할 때까지 사용할 수 있는 상태로 유지되어야 할 수 있다. 활성화 체크포인팅(Activation Checkpointing)은 선택적으로 중간 결과를 제거하고 미분 과정에서 이를 다시 계산함으로써 메모리 소비를 감소시키며, 계산 비용(Computational Cost)과 메모리 효율성(Memory Efficiency) 사이의 절충 관계(Trade-off)를 형성한다.

자동 미분은 미분값을 계산하는 계산 절차 자체를 다시 미분함으로써 고차 미분(Higher-order Derivative)도 지원한다. 이차 미분(Second-order Derivative)은 수학적 함수의 곡률(Curvature)을 설명하며, 고급 최적화(Advanced Optimization), 메타 학습(Meta-learning), 과학 컴퓨팅(Scientific Computing)을 지원할 수 있다. 순방향 모드 미분과 역방향 모드 미분을 결합하면 전체 헤시안 행렬(Hessian Matrix)을 명시적으로 구성하지 않고도 헤시안-벡터 곱(Hessian-vector Product, HVP)을 효율적으로 계산할 수 있다.

모든 계산 연산이 미분 가능한 것은 아니므로 자동 미분 프레임워크는 이러한 한계(Limitation)를 신중하게 처리해야 한다. 이산적 의사결정(Discrete Decision), 정수 인덱싱(Integer Indexing), 반올림(Rounding), 샘플링(Sampling)을 포함하는 연산은 일반적인 기울기 전달(Gradient Propagation)을 방해할 수 있다. 미분 가능한 근사(Differentiable Approximation), 기울기 추정기(Gradient Estimator), 사용자 정의 미분 규칙(Custom Derivative Rule), 기울기 분리 메커니즘(Gradient Detachment Mechanism)은 미분 동작(Differentiation Behavior)을 제어하기 위한 대안적인 전략을 제공한다.

자동 미분은 기존의 신경망 학습을 넘어 미분 가능 물리학(Differentiable Physics), 과학적 머신러닝(Scientific Machine Learning), 로봇 제어(Robotic Control), 미분 가능 시뮬레이션(Differentiable Simulation)을 포함하는 다양한 분야에서 점차 중요해지고 있다. 수학적 모델(Mathematical Model)과 시뮬레이션 환경(Simulation Environment)을 통해 기울기가 전달될 수 있도록 함으로써 매개변수 식별(Parameter Identification), 궤적 최적화(Trajectory Optimization), 시스템 보정(System Calibration), 상호 연결된 계산 시스템(Interconnected Computational System) 전반의 종단간 학습(End-to-end Learning)을 지원한다.

자동 미분은 수학적 함수, 실행 가능한 프로그램, 계산 그래프, 기울기 기반 최적화(Gradient-based Optimization) 사이의 통합된 연결 관계(Unified Connection)를 확립한다. 미분값을 자동으로 계산하는 능력은 연구자와 엔지니어가 수동 미분(Manual Differentiation)보다 모델 아키텍처(Model Architecture)와 학습 목적에 집중할 수 있도록 한다. 자동 미분은 확장 가능한 역전파(Scalable Backpropagation)와 현대 인공지능 시스템(Modern Artificial Intelligence System)을 지원하는 핵심적인 계산 기술(Computational Technology)로 유지된다.

## 08.04 Optimization Theory

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

Optimization theory provides the mathematical foundation for determining how neural network parameters should be adjusted to improve model performance. While backpropagation calculates gradients that describe the sensitivity of a loss function to individual parameters, optimization theory explains how these gradients can be transformed into effective parameter updates. Together, these mechanisms establish the fundamental learning process of modern deep learning.

The central objective of neural network optimization is to identify a set of model parameters that minimizes a predefined objective function. Given a parameter vector θ and a loss function L(θ), the optimization problem seeks a parameter configuration θ\\\* that achieves the lowest possible objective value. In practical machine learning, this objective may combine prediction errors, regularization terms, and additional task-specific constraints.

An important distinction exists between empirical risk minimization and population risk minimization. Empirical risk represents the average loss calculated over available training samples, whereas population risk represents the expected loss over the underlying data distribution. Because the complete distribution is generally unknown, neural networks optimize empirical objectives while attempting to achieve reliable generalization to unseen observations.

The loss landscape describes how the objective function changes across different configurations of model parameters. In deep neural networks, this landscape exists within a high-dimensional parameter space containing complex geometric structures, including local minima, saddle points, flat regions, and steep valleys. Understanding these characteristics helps explain why optimization can be difficult even when gradients are calculated accurately.

First-order optimization methods rely primarily on gradient information to determine parameter update directions. The fundamental gradient descent rule is expressed as θₜ₊₁ = θₜ − η∇L(θₜ), where η represents the learning rate. Backpropagation supplies the gradient, while the optimization algorithm determines how this information is applied to modify the parameters and progressively reduce the objective function.

The learning rate controls the magnitude of each parameter update and strongly influences optimization stability and convergence speed. An excessively small learning rate may result in slow progress, whereas an excessively large learning rate may cause oscillation, overshooting, or divergence. Appropriate learning rates depend on the curvature of the objective function, gradient magnitudes, parameter initialization, and characteristics of the training data.

Convex optimization provides an important theoretical foundation for understanding optimization behavior. In a convex objective function, every local minimum is also a global minimum, and established mathematical conditions can guarantee convergence for suitable algorithms. However, most deep neural networks produce nonconvex objective functions because their parameters interact through multiple layers of nonlinear transformations.

Nonconvex optimization introduces challenges that cannot generally be resolved through conventional convex optimization guarantees. Neural network training may encounter saddle points, poorly conditioned regions, and numerous parameter configurations with similar objective values. Nevertheless, gradient-based methods frequently discover effective solutions in practice, particularly when architectures, initialization strategies, and optimization procedures are appropriately designed.

Stationary points are parameter configurations at which the gradient of the objective function becomes zero. However, a zero gradient does not necessarily indicate that a global or local minimum has been reached. Stationary points may correspond to local minima, local maxima, or saddle points. Consequently, gradient magnitude alone cannot fully characterize the quality of an optimization solution or the geometry of the surrounding loss landscape.

Second-order optimization methods incorporate information about the curvature of the objective function in addition to its gradients. The Hessian matrix contains second-order partial derivatives that describe how gradients change across parameter directions. Curvature information can help determine more effective update directions and step sizes, particularly when the objective function exhibits substantially different sensitivities across dimensions.

Direct application of second-order methods is often impractical for large neural networks because constructing, storing, and manipulating complete Hessian matrices requires substantial computational resources. Approximate curvature methods, quasi-Newton algorithms, and Hessian-vector products provide alternatives that exploit second-order information without explicitly constructing the entire matrix, although their practical costs remain significant.

Conditioning describes how differences in curvature across parameter directions influence optimization efficiency. Poorly conditioned objective functions may contain narrow valleys in which gradients produce oscillations along steep directions while making limited progress along flatter directions. Preconditioning, normalization, and adaptive parameter scaling can improve optimization behavior by reducing disparities between effective update magnitudes.

Stochastic optimization addresses the computational challenges of evaluating gradients over large training datasets. Instead of calculating the exact empirical gradient using every available sample, stochastic methods estimate gradients from randomly selected observations or mini-batches. These estimates introduce statistical noise into parameter updates, but substantially reduce the computational cost of individual optimization iterations.

Convergence theory investigates the conditions under which optimization algorithms approach minimum values or stationary points. Relevant mathematical properties include gradient smoothness, bounded variance, learning rate schedules, and objective function curvature. Although theoretical guarantees often depend on simplifying assumptions, they provide valuable guidance for understanding algorithmic stability and designing effective training procedures.

Regularization introduces additional preferences or constraints into the optimization process to discourage undesirable parameter configurations. Explicit regularization modifies the objective function through additional penalty terms, while implicit regularization arises from properties of the optimization algorithm and training dynamics. These mechanisms demonstrate that minimizing training loss alone does not necessarily produce the best generalization performance.

Optimization theory also distinguishes between unconstrained and constrained optimization problems. Unconstrained optimization permits parameters to vary freely within their defined space, whereas constrained optimization restricts feasible solutions according to specified conditions. Projection methods, penalty functions, and Lagrange multipliers provide mathematical mechanisms for incorporating constraints into gradient-based learning systems.

The relationship between backpropagation and optimization theory is essential for understanding modern neural network training. Backpropagation efficiently computes derivative information, while optimization theory establishes the principles governing parameter updates, convergence, stability, and solution quality. Their integration provides the foundation for gradient descent, stochastic optimization, adaptive learning methods, and large-scale deep learning systems.

최적화 이론(Optimization Theory)은 모델 성능(Model Performance)을 향상시키기 위해 신경망 매개변수(Neural Network Parameter)를 어떻게 조정해야 하는지 결정하는 수학적 기반(Mathematical Foundation)을 제공한다. 역전파(Backpropagation)가 개별 매개변수에 대한 손실 함수(Loss Function)의 민감도(Sensitivity)를 나타내는 기울기(Gradient)를 계산하는 반면, 최적화 이론은 이러한 기울기를 효과적인 매개변수 갱신(Parameter Update)으로 변환하는 방법을 설명한다. 이러한 두 가지 메커니즘(Mechanism)은 현대 딥러닝(Modern Deep Learning)의 기본적인 학습 과정(Learning Process)을 확립한다.

신경망 최적화(Neural Network Optimization)의 핵심 목적은 사전에 정의된 목적 함수(Objective Function)를 최소화하는 모델 매개변수(Model Parameter)의 집합을 식별하는 것이다. 매개변수 벡터(Parameter Vector) θ와 손실 함수 L(θ)가 주어지면, 최적화 문제(Optimization Problem)는 가능한 가장 낮은 목적 함수값(Objective Value)을 달성하는 매개변수 구성(Parameter Configuration) θ\\\*를 찾는 것이다. 실제 머신러닝(Machine Learning)에서 이러한 목적 함수는 예측 오차(Prediction Error), 정규화 항(Regularization Term), 추가적인 작업별 제약조건(Task-specific Constraint)을 결합할 수 있다.

경험적 위험 최소화(Empirical Risk Minimization)와 모집단 위험 최소화(Population Risk Minimization) 사이에는 중요한 차이가 존재한다. 경험적 위험(Empirical Risk)은 사용 가능한 학습 샘플(Training Sample)에 대해 계산된 평균 손실값(Average Loss)을 나타내는 반면, 모집단 위험(Population Risk)은 기저 데이터 분포(Underlying Data Distribution)에 대한 기대 손실값(Expected Loss)을 나타낸다. 전체 데이터 분포를 일반적으로 알 수 없으므로 신경망은 경험적 목적 함수(Empirical Objective)를 최적화하면서 관측되지 않은 데이터(Unseen Observation)에 대한 신뢰성 있는 일반화(Generalization)를 달성하고자 한다.

손실 지형(Loss Landscape)은 모델 매개변수의 다양한 구성에 따라 목적 함수가 어떻게 변화하는지 설명한다. 심층 신경망(Deep Neural Network)에서 이러한 지형은 지역 최솟값(Local Minimum), 안장점(Saddle Point), 평탄 영역(Flat Region), 가파른 골짜기(Steep Valley)를 포함하는 복잡한 기하학적 구조(Geometric Structure)를 가진 고차원 매개변수 공간(High-dimensional Parameter Space)에 존재한다. 이러한 특성에 대한 이해는 기울기가 정확하게 계산되더라도 최적화가 어려울 수 있는 이유를 설명하는 데 도움이 된다.

일차 최적화 방법(First-order Optimization Method)은 매개변수 갱신 방향(Parameter Update Direction)을 결정하기 위해 주로 기울기 정보(Gradient Information)에 의존한다. 기본적인 경사 하강법(Gradient Descent)의 갱신 규칙(Update Rule)은 θₜ₊₁ = θₜ − η∇L(θₜ)로 표현되며, 여기서 η는 학습률(Learning Rate)을 나타낸다. 역전파는 기울기를 제공하는 반면, 최적화 알고리즘(Optimization Algorithm)은 이러한 정보를 어떻게 적용하여 매개변수를 수정하고 목적 함수값을 점진적으로 감소시킬 것인지 결정한다.

학습률(Learning Rate)은 각각의 매개변수 갱신 크기(Update Magnitude)를 제어하며 최적화 안정성(Optimization Stability)과 수렴 속도(Convergence Speed)에 큰 영향을 미친다. 지나치게 작은 학습률은 느린 학습 진행(Slow Progress)을 초래할 수 있으며, 지나치게 큰 학습률은 진동(Oscillation), 초과 이동(Overshooting), 발산(Divergence)을 발생시킬 수 있다. 적절한 학습률은 목적 함수의 곡률(Curvature), 기울기 크기(Gradient Magnitude), 매개변수 초기화(Parameter Initialization), 학습 데이터(Training Data)의 특성에 따라 달라진다.

볼록 최적화(Convex Optimization)는 최적화 동작(Optimization Behavior)을 이해하기 위한 중요한 이론적 기반(Theoretical Foundation)을 제공한다. 볼록 목적 함수(Convex Objective Function)에서는 모든 지역 최솟값(Local Minimum)이 전역 최솟값(Global Minimum)이기도 하며, 확립된 수학적 조건(Mathematical Condition)에 따라 적절한 알고리즘의 수렴(Convergence)을 보장할 수 있다. 그러나 대부분의 심층 신경망은 매개변수가 여러 계층의 비선형 변환(Nonlinear Transformation)을 통해 상호작용하기 때문에 비볼록 목적 함수(Nonconvex Objective Function)를 생성한다.

비볼록 최적화(Nonconvex Optimization)는 일반적으로 기존의 볼록 최적화 보장(Convex Optimization Guarantee)만으로 해결할 수 없는 문제를 발생시킨다. 신경망 학습(Neural Network Training)은 안장점(Saddle Point), 조건이 좋지 않은 영역(Poorly Conditioned Region), 유사한 목적 함수값을 가지는 수많은 매개변수 구성에 직면할 수 있다. 그럼에도 불구하고 기울기 기반 방법(Gradient-based Method)은 실제 환경에서 효과적인 해(Solution)를 자주 발견하며, 특히 아키텍처(Architecture), 초기화 전략(Initialization Strategy), 최적화 절차(Optimization Procedure)가 적절하게 설계된 경우 더욱 효과적이다.

정상점(Stationary Point)은 목적 함수의 기울기가 0이 되는 매개변수 구성을 의미한다. 그러나 기울기가 0이라는 사실이 반드시 전역 최솟값이나 지역 최솟값에 도달했음을 의미하는 것은 아니다. 정상점은 지역 최솟값(Local Minimum), 지역 최댓값(Local Maximum), 안장점(Saddle Point)에 해당할 수 있다. 따라서 기울기 크기만으로는 최적화 해(Optimization Solution)의 품질이나 주변 손실 지형의 기하학적 특성(Geometric Characteristic)을 완전하게 설명할 수 없다.

이차 최적화 방법(Second-order Optimization Method)은 기울기 정보뿐만 아니라 목적 함수의 곡률 정보(Curvature Information)도 활용한다. 헤시안 행렬(Hessian Matrix)은 다양한 매개변수 방향(Parameter Direction)에 따라 기울기가 어떻게 변화하는지 설명하는 이차 편미분(Second-order Partial Derivative)을 포함한다. 곡률 정보는 더욱 효과적인 갱신 방향(Update Direction)과 이동 크기(Step Size)를 결정하는 데 도움을 줄 수 있으며, 특히 목적 함수가 각 차원에서 상당히 다른 민감도를 나타내는 경우 효과적이다.

대규모 신경망(Large-scale Neural Network)에서는 전체 헤시안 행렬을 구성하고 저장하며 조작하는 데 상당한 계산 자원(Computational Resource)이 필요하므로 이차 최적화 방법을 직접 적용하는 것은 실용적이지 않은 경우가 많다. 근사 곡률 방법(Approximate Curvature Method), 준뉴턴 알고리즘(Quasi-Newton Algorithm), 헤시안-벡터 곱(Hessian-vector Product, HVP)은 전체 행렬을 명시적으로 구성하지 않고도 이차 정보(Second-order Information)를 활용할 수 있는 대안을 제공하지만, 실제 적용에 필요한 계산 비용(Computational Cost)은 여전히 상당하다.

조건화(Conditioning)는 매개변수 방향에 따른 곡률의 차이가 최적화 효율성(Optimization Efficiency)에 어떠한 영향을 미치는지 설명한다. 조건이 좋지 않은 목적 함수(Poorly Conditioned Objective Function)는 좁은 골짜기(Narrow Valley)를 포함할 수 있으며, 이러한 영역에서 기울기는 가파른 방향(Steep Direction)으로 진동을 발생시키는 동시에 상대적으로 평탄한 방향(Flatter Direction)에서는 제한적인 진행만을 가능하게 한다. 전처리 조건화(Preconditioning), 정규화(Normalization), 적응형 매개변수 스케일링(Adaptive Parameter Scaling)은 실질적인 갱신 크기 사이의 불균형을 감소시켜 최적화 동작을 개선할 수 있다.

확률적 최적화(Stochastic Optimization)는 대규모 학습 데이터셋(Large-scale Training Dataset)에 대한 기울기 계산에서 발생하는 계산상의 문제를 해결한다. 사용 가능한 모든 샘플을 활용하여 정확한 경험적 기울기(Empirical Gradient)를 계산하는 대신, 확률적 방법(Stochastic Method)은 무작위로 선택된 관측값(Randomly Selected Observation) 또는 미니배치(Mini-batch)를 사용하여 기울기를 추정한다. 이러한 추정값은 매개변수 갱신 과정에 통계적 잡음(Statistical Noise)을 도입하지만, 개별 최적화 반복(Optimization Iteration)에 필요한 계산 비용을 크게 감소시킨다.

수렴 이론(Convergence Theory)은 최적화 알고리즘이 최솟값(Minimum Value) 또는 정상점에 접근하기 위한 조건을 연구한다. 관련된 수학적 특성(Mathematical Property)에는 기울기 평활성(Gradient Smoothness), 유계 분산(Bounded Variance), 학습률 스케줄(Learning Rate Schedule), 목적 함수의 곡률이 포함된다. 이론적 보장(Theoretical Guarantee)은 종종 단순화된 가정(Simplifying Assumption)에 의존하지만, 알고리즘 안정성(Algorithmic Stability)을 이해하고 효과적인 학습 절차(Training Procedure)를 설계하기 위한 중요한 지침을 제공한다.

정규화(Regularization)는 바람직하지 않은 매개변수 구성(Undesirable Parameter Configuration)을 억제하기 위해 최적화 과정에 추가적인 선호 조건(Preference) 또는 제약조건(Constraint)을 도입한다. 명시적 정규화(Explicit Regularization)는 추가적인 벌점 항(Penalty Term)을 통해 목적 함수를 수정하는 반면, 암묵적 정규화(Implicit Regularization)는 최적화 알고리즘의 특성과 학습 동역학(Training Dynamics)에서 발생한다. 이러한 메커니즘은 학습 손실(Training Loss)을 최소화하는 것만으로 반드시 최상의 일반화 성능(Generalization Performance)을 달성할 수 있는 것은 아님을 보여준다.

최적화 이론은 비제약 최적화 문제(Unconstrained Optimization Problem)와 제약 최적화 문제(Constrained Optimization Problem)도 구분한다. 비제약 최적화(Unconstrained Optimization)는 정의된 매개변수 공간 내에서 매개변수가 자유롭게 변화할 수 있도록 허용하는 반면, 제약 최적화(Constrained Optimization)는 지정된 조건에 따라 실행 가능 해(Feasible Solution)의 범위를 제한한다. 투영 방법(Projection Method), 벌점 함수(Penalty Function), 라그랑주 승수(Lagrange Multiplier)는 기울기 기반 학습 시스템(Gradient-based Learning System)에 제약조건을 통합하기 위한 수학적 메커니즘을 제공한다.

역전파(Backpropagation)와 최적화 이론(Optimization Theory) 사이의 관계는 현대 신경망 학습(Modern Neural Network Training)을 이해하는 데 필수적이다. 역전파는 미분 정보(Derivative Information)를 효율적으로 계산하는 반면, 최적화 이론은 매개변수 갱신(Parameter Update), 수렴(Convergence), 안정성(Stability), 해의 품질(Solution Quality)을 결정하는 기본 원리를 확립한다. 이러한 두 가지 메커니즘의 통합(Integration)은 경사 하강법(Gradient Descent), 확률적 최적화(Stochastic Optimization), 적응형 학습 방법(Adaptive Learning Method), 대규모 딥러닝 시스템(Large-scale Deep Learning System)을 위한 기반을 제공한다.

## 08.05 Modern Backpropagation

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Modern backpropagation extends the classical principles of gradient computation into a comprehensive computational framework capable of supporting increasingly complex neural network architectures. Although its mathematical foundation remains the chain rule and reverse-mode automatic differentiation, contemporary implementations incorporate advanced techniques for memory management, numerical stability, parallel execution, and hardware acceleration.

The fundamental workflow of modern backpropagation consists of forward computation, loss evaluation, backward differentiation, and parameter optimization. During the forward pass, neural networks transform input data into predictions through interconnected computational operations. During the backward pass, derivative information propagates through these operations, providing the gradients required by optimization algorithms to update trainable parameters.

Modern deep learning frameworks implement backpropagation through automatic differentiation engines that systematically manage computational dependencies and derivative rules. Frameworks such as PyTorch, TensorFlow, and JAX allow developers to define sophisticated neural network architectures without manually deriving gradients. These systems support tensor operations, dynamic execution, graph compilation, and customized differentiation procedures.

The increasing depth of neural networks has introduced significant challenges related to gradient propagation. Repeated multiplication of local derivatives can produce vanishing or exploding gradients, particularly in architectures containing numerous sequential transformations. Modern network designs address these problems through appropriate parameter initialization, residual connections, normalization techniques, and carefully selected activation functions.

Residual connections have become particularly important in modern backpropagation because they establish alternative pathways for gradient transmission. By allowing information to bypass selected computational transformations, residual architectures reduce dependence on long sequences of nonlinear operations. This structural characteristic facilitates the training of deep convolutional networks, transformer architectures, and large-scale foundation models.

Normalization techniques also influence the stability and efficiency of backpropagation. Batch normalization, layer normalization, and root mean square normalization modify intermediate representations and their associated gradient dynamics. These mechanisms can improve optimization behavior by controlling activation scales and reducing sensitivity to parameter configurations, although their effects depend on architectural design and placement.

Mixed-precision training has become a widely used approach for improving backpropagation efficiency on modern artificial intelligence accelerators. Reduced-precision formats such as FP16 and BF16 decrease memory consumption and increase computational throughput, while selected operations and accumulations may retain higher precision. Loss scaling is particularly useful for preventing gradient underflow when using FP16 arithmetic.

Activation checkpointing addresses the substantial memory requirements associated with storing intermediate activations during forward computation. Rather than preserving every intermediate tensor, checkpointing retains selected values and reconstructs other activations during the backward pass. This technique exchanges additional computation for reduced memory consumption, enabling deeper networks and larger training batches on limited hardware.

Distributed backpropagation enables neural networks to be trained across multiple graphics processing units and other computing accelerators. Data-parallel systems calculate local gradients using different subsets of training data and aggregate them through collective communication. Model parallelism and pipeline parallelism distribute computational operations and their corresponding backward dependencies across multiple devices.

Communication efficiency becomes increasingly important when backpropagation is performed across large distributed computing environments. Gradient synchronization, communication scheduling, and overlapping communication with computation help reduce accelerator idle time. Techniques such as gradient bucketing and reduce-scatter operations improve resource utilization by organizing gradient exchanges according to computational dependencies and hardware characteristics.

Graph compilation and operator fusion further improve modern backpropagation performance by transforming computational operations into optimized execution sequences. Combining compatible operations reduces kernel launch overhead and unnecessary memory transfers between processing units and device memory. Specialized backward kernels can exploit the mathematical structure of attention, convolution, and normalization operations to improve execution efficiency.

Modern backpropagation also supports learning architectures containing multiple objectives, shared parameters, and partially frozen network components. Gradient contributions from different loss functions can be combined, weighted, or selectively restricted according to training requirements. Gradient detachment, parameter freezing, and custom differentiation rules provide precise control over which computational pathways participate in parameter learning.

Parameter-efficient fine-tuning methods extend these principles to the adaptation of large pretrained models. Techniques such as low-rank adaptation introduce relatively small trainable parameter structures while keeping most pretrained weights fixed. Backpropagation computes gradients for the trainable components and propagates through frozen operations where necessary, reducing parameter gradient storage and optimizer memory requirements.

Modern backpropagation increasingly extends beyond conventional neural network architectures into differentiable programming, scientific machine learning, and physical artificial intelligence. Differentiable simulation and differentiable control allow gradients to propagate through computational representations of physical processes. These capabilities support system identification, robotic trajectory optimization, and end-to-end learning across interconnected systems.

Despite these advances, modern backpropagation remains subject to fundamental limitations involving memory consumption, computational complexity, numerical precision, and nondifferentiable operations. Effective training therefore requires coordinated design across mathematical objectives, neural network architectures, optimization algorithms, software frameworks, and computing infrastructure. Modern backpropagation represents the integration of these disciplines into a scalable learning mechanism that supports contemporary deep learning and increasingly sophisticated artificial intelligence systems.

현대 역전파(Modern Backpropagation)는 기울기 계산(Gradient Computation)의 고전적인 원리를 확장하여 점차 복잡해지는 신경망 아키텍처(Neural Network Architecture)를 지원할 수 있는 포괄적인 계산 프레임워크(Computational Framework)로 발전하였다. 수학적 기반(Mathematical Foundation)은 여전히 연쇄 법칙(Chain Rule)과 역방향 모드 자동 미분(Reverse-mode Automatic Differentiation)에 있지만, 현대적인 구현 방식은 메모리 관리(Memory Management), 수치적 안정성(Numerical Stability), 병렬 실행(Parallel Execution), 하드웨어 가속(Hardware Acceleration)을 위한 고급 기법을 통합한다.

현대 역전파의 기본적인 작업 흐름(Workflow)은 순방향 계산(Forward Computation), 손실 평가(Loss Evaluation), 역방향 미분(Backward Differentiation), 매개변수 최적화(Parameter Optimization)로 구성된다. 순전파(Forward Pass) 과정에서 신경망은 상호 연결된 계산 연산(Computational Operation)을 통해 입력 데이터(Input Data)를 예측값(Prediction)으로 변환한다. 역전파(Backward Pass) 과정에서는 미분 정보(Derivative Information)가 이러한 연산을 통해 전달되며, 최적화 알고리즘(Optimization Algorithm)이 학습 가능한 매개변수(Trainable Parameter)를 갱신하는 데 필요한 기울기(Gradient)를 제공한다.

현대 딥러닝 프레임워크(Modern Deep Learning Framework)는 계산 의존 관계(Computational Dependency)와 미분 규칙(Derivative Rule)을 체계적으로 관리하는 자동 미분 엔진(Automatic Differentiation Engine)을 통해 역전파를 구현한다. PyTorch, TensorFlow, JAX와 같은 프레임워크는 개발자가 기울기를 수동으로 유도하지 않고도 정교한 신경망 아키텍처를 정의할 수 있도록 한다. 이러한 시스템은 텐서 연산(Tensor Operation), 동적 실행(Dynamic Execution), 그래프 컴파일(Graph Compilation), 사용자 정의 미분 절차(Customized Differentiation Procedure)를 지원한다.

신경망의 깊이(Network Depth)가 증가함에 따라 기울기 전달(Gradient Propagation)과 관련된 중요한 문제가 발생하였다. 국소 미분값(Local Derivative)의 반복적인 곱셈은 특히 다수의 순차적 변환(Sequential Transformation)을 포함하는 아키텍처에서 기울기 소실(Vanishing Gradient) 또는 기울기 폭주(Exploding Gradient)를 발생시킬 수 있다. 현대 신경망 설계(Modern Network Design)는 적절한 매개변수 초기화(Parameter Initialization), 잔차 연결(Residual Connection), 정규화 기법(Normalization Technique), 신중하게 선택된 활성화 함수(Activation Function)를 통해 이러한 문제를 해결한다.

잔차 연결(Residual Connection)은 기울기 전달(Gradient Transmission)을 위한 대체 경로(Alternative Pathway)를 형성하기 때문에 현대 역전파에서 특히 중요해졌다. 정보가 선택된 계산 변환(Computational Transformation)을 우회할 수 있도록 함으로써 잔차 아키텍처(Residual Architecture)는 긴 비선형 연산 시퀀스(Nonlinear Operation Sequence)에 대한 의존성을 감소시킨다. 이러한 구조적 특성(Structural Characteristic)은 심층 합성곱 신경망(Deep Convolutional Neural Network), 트랜스포머 아키텍처(Transformer Architecture), 대규모 기반 모델(Large-scale Foundation Model)의 학습을 용이하게 한다.

정규화 기법(Normalization Technique) 역시 역전파의 안정성(Stability)과 효율성(Efficiency)에 영향을 미친다. 배치 정규화(Batch Normalization), 계층 정규화(Layer Normalization), 제곱평균제곱근 정규화(Root Mean Square Normalization, RMSNorm)는 중간 표현(Intermediate Representation)과 관련된 기울기 동역학(Gradient Dynamics)을 변화시킨다. 이러한 메커니즘(Mechanism)은 활성화값의 크기(Activation Scale)를 제어하고 매개변수 구성(Parameter Configuration)에 대한 민감도(Sensitivity)를 감소시킴으로써 최적화 동작(Optimization Behavior)을 개선할 수 있지만, 그 효과는 아키텍처 설계(Architectural Design)와 적용 위치(Placement)에 따라 달라진다.

혼합 정밀도 학습(Mixed-precision Training)은 현대 인공지능 가속기(Modern AI Accelerator)에서 역전파 효율성을 향상시키기 위해 널리 사용되는 접근 방식이 되었다. FP16과 BF16과 같은 저정밀도 형식(Reduced-precision Format)은 메모리 소비(Memory Consumption)를 감소시키고 계산 처리량(Computational Throughput)을 증가시키는 반면, 선택된 연산과 누적 계산(Accumulation)은 더 높은 정밀도(Higher Precision)를 유지할 수 있다. 손실 스케일링(Loss Scaling)은 FP16 연산을 사용할 때 기울기 언더플로(Gradient Underflow)를 방지하는 데 특히 유용하다.

활성화 체크포인팅(Activation Checkpointing)은 순방향 계산 과정에서 중간 활성화값(Intermediate Activation)을 저장하는 데 필요한 상당한 메모리 요구사항(Memory Requirement)을 해결한다. 모든 중간 텐서(Intermediate Tensor)를 보존하는 대신, 체크포인팅(Checkpointing)은 선택된 값만 유지하고 역전파 과정에서 나머지 활성화값을 다시 계산한다. 이러한 기법은 추가적인 계산(Additional Computation)을 통해 메모리 소비를 감소시키는 절충 방식(Trade-off)으로, 제한된 하드웨어 환경(Limited Hardware Environment)에서도 더욱 깊은 신경망과 더 큰 학습 배치(Training Batch)를 사용할 수 있도록 한다.

분산 역전파(Distributed Backpropagation)는 여러 그래픽 처리 장치(Graphics Processing Unit, GPU)와 기타 컴퓨팅 가속기(Computing Accelerator)에 걸쳐 신경망을 학습할 수 있도록 한다. 데이터 병렬 시스템(Data-parallel System)은 서로 다른 학습 데이터 부분집합(Training Data Subset)을 사용하여 국소 기울기(Local Gradient)를 계산하고 집단 통신(Collective Communication)을 통해 이를 집계한다. 모델 병렬화(Model Parallelism)와 파이프라인 병렬화(Pipeline Parallelism)는 계산 연산과 이에 대응하는 역방향 의존 관계(Backward Dependency)를 여러 장치에 걸쳐 분산한다.

대규모 분산 컴퓨팅 환경(Large-scale Distributed Computing Environment)에서 역전파가 수행되는 경우 통신 효율성(Communication Efficiency)은 더욱 중요해진다. 기울기 동기화(Gradient Synchronization), 통신 스케줄링(Communication Scheduling), 통신과 계산의 중첩(Overlapping Communication with Computation)은 가속기 유휴 시간(Accelerator Idle Time)을 감소시키는 데 도움을 준다. 기울기 버킷화(Gradient Bucketing)와 축소-분산 연산(Reduce-scatter Operation)과 같은 기법은 계산 의존 관계와 하드웨어 특성(Hardware Characteristic)에 따라 기울기 교환(Gradient Exchange)을 구성함으로써 자원 활용률(Resource Utilization)을 향상시킨다.

그래프 컴파일(Graph Compilation)과 연산자 융합(Operator Fusion)은 계산 연산을 최적화된 실행 시퀀스(Optimized Execution Sequence)로 변환함으로써 현대 역전파의 성능을 더욱 향상시킨다. 호환 가능한 연산(Compatible Operation)을 결합하면 커널 실행 오버헤드(Kernel Launch Overhead)와 처리 장치(Processing Unit) 및 장치 메모리(Device Memory) 사이의 불필요한 메모리 전송(Memory Transfer)을 감소시킬 수 있다. 특화된 역방향 커널(Specialized Backward Kernel)은 어텐션(Attention), 합성곱(Convolution), 정규화(Normalization) 연산의 수학적 구조(Mathematical Structure)를 활용하여 실행 효율성(Execution Efficiency)을 향상시킬 수 있다.

현대 역전파는 다중 목적(Multiple Objective), 공유 매개변수(Shared Parameter), 부분적으로 동결된 신경망 구성 요소(Partially Frozen Network Component)를 포함하는 학습 아키텍처(Learning Architecture)도 지원한다. 서로 다른 손실 함수(Loss Function)에서 발생하는 기울기 기여분(Gradient Contribution)은 학습 요구사항(Training Requirement)에 따라 결합되거나 가중치가 부여되거나 선택적으로 제한될 수 있다. 기울기 분리(Gradient Detachment), 매개변수 동결(Parameter Freezing), 사용자 정의 미분 규칙(Custom Differentiation Rule)은 어떠한 계산 경로(Computational Pathway)가 매개변수 학습(Parameter Learning)에 참여할 것인지 정밀하게 제어할 수 있도록 한다.

매개변수 효율적 미세조정(Parameter-efficient Fine-tuning, PEFT) 방법은 이러한 원리를 대규모 사전학습 모델(Large Pretrained Model)의 적응(Adaptation)으로 확장한다. 저랭크 적응(Low-rank Adaptation, LoRA)과 같은 기법은 대부분의 사전학습 가중치(Pretrained Weight)를 고정된 상태로 유지하면서 상대적으로 작은 학습 가능 매개변수 구조(Trainable Parameter Structure)를 도입한다. 역전파는 학습 가능한 구성 요소에 대한 기울기를 계산하고 필요한 경우 동결된 연산(Frozen Operation)을 통해 기울기를 전달함으로써 매개변수 기울기 저장 공간(Parameter Gradient Storage)과 최적화 알고리즘의 메모리 요구사항(Optimizer Memory Requirement)을 감소시킨다.

현대 역전파는 기존의 신경망 아키텍처를 넘어 미분 가능 프로그래밍(Differentiable Programming), 과학적 머신러닝(Scientific Machine Learning), 물리적 인공지능(Physical Artificial Intelligence, Physical AI)으로 점차 확장되고 있다. 미분 가능 시뮬레이션(Differentiable Simulation)과 미분 가능 제어(Differentiable Control)는 물리적 과정(Physical Process)의 계산적 표현(Computational Representation)을 통해 기울기가 전달될 수 있도록 한다. 이러한 기능은 시스템 식별(System Identification), 로봇 궤적 최적화(Robotic Trajectory Optimization), 상호 연결된 시스템(Interconnected System) 전반의 종단간 학습(End-to-end Learning)을 지원한다.

이러한 발전에도 불구하고 현대 역전파는 메모리 소비(Memory Consumption), 계산 복잡도(Computational Complexity), 수치적 정밀도(Numerical Precision), 미분 불가능한 연산(Non-differentiable Operation)과 관련된 근본적인 한계(Fundamental Limitation)를 여전히 가지고 있다. 따라서 효과적인 학습을 위해서는 수학적 목적 함수(Mathematical Objective), 신경망 아키텍처(Neural Network Architecture), 최적화 알고리즘(Optimization Algorithm), 소프트웨어 프레임워크(Software Framework), 컴퓨팅 인프라(Computing Infrastructure) 전반에 걸친 조화로운 설계(Coordinated Design)가 필요하다. 현대 역전파는 이러한 분야를 확장 가능한 학습 메커니즘(Scalable Learning Mechanism)으로 통합한 기술이며, 현대 딥러닝과 점차 정교해지는 인공지능 시스템(Artificial Intelligence System)을 지원하는 핵심적인 기반을 형성한다.
