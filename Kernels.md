[[images/kernel.png]]



## Implementing Custom Kernels.

You can implement your own custom kernels by extending the `LocalSVMKernel[DenseVector[Double]]` interface, for example:

```scala
import breeze.linalg.{DenseMatrix, norm, DenseVector}

//You can have any number of constructor parameters
class MyNewKernel(th: Double = 1.0)
  extends SVMKernel[DenseMatrix[Double]]
  with LocalSVMKernel[DenseVector[Double]]
  with Serializable {
  
  //One must specify the names of each hyper-parameter
  override val hyper_parameters = List("theta")

  //The state variable stores the 
  //current value of all kernel hyper-parameters
  state = Map("theta" -> th)

  // The implementation of the actual kernel function
  override def evaluate(x: DenseVector[Double],
                        y: DenseVector[Double]): Double = ...

  // Return the gradient of the kernel for each hyper-parameter
  // for a particular pair of points x,y
  override def gradient(x: DenseVector[Double],
                        y: DenseVector[Double]): Map[String, Double] = ...
}

``` 

## Useful Links

### User Guide

* [Kernels Help Page](http://transcendent-ai-labs.github.io/DynaML/core_kernels.html)

### DynaML API
* [Kernels v1.4.1](http://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4.1/dynaml-core/index.html#io.github.mandar2812.dynaml.kernels.package)
* [Kernels v1.4](http://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4/dynaml-core/index.html#io.github.mandar2812.dynaml.kernels.package)

### DynaML Kernel Models

* [Dual LSSVM](Dual-LSSVM)
* [Gaussian Process Regression](Gaussian-Processes)