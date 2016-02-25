[[images/kernel.png]]


## Kernels available in DynaML

### Radial Basis Function Kernel / Squared Exponential Kernel

[[http://mathurl.com/hdkqhwo.png]]

The RBF kernel is the most popular kernel function applied in machine learning, it represents an inner product space which is spanned by the _Hermite_ polynomials and as such is suitable to model smooth functions. The RBF kernel is also called a _universal_ kernel for the reason that any smooth function can be represented with a high degree of accuracy assuming we can find a suitable value of the bandwidth.

```scala
val rbf = new RBFKernel(4.0)
```

A genralization of the RBF Kernel is the Squared Exponential Kernel

[[http://mathurl.com/juj3jl6.png]]

```scala
val rbf = new SEKernel(4.0, 2.0)
```

### Laplacian Kernel

[[http://mathurl.com/hujyodd.png]]

The Laplacian kernel is the covariance function of the well known [Ornstein Ulhenbeck process](https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process), samples drawn from this process are continuous and only once differentiable.

```scala
val lap = new LaplacianKernel(4.0)
```

### T-Student Kernel

[[http://mathurl.com/hkwlfyb.png]]

```scala
val tstud = new TStudentKernel(2.0)
```


### Rational Quadratic Kernel

[[http://mathurl.com/jlf6s7l.png]]

```scala
val rat = new RationalQuadraticKernel(3.5)
```

### Cauchy Kernel

[[http://mathurl.com/zc3a5do.png]]

```scala
val cau = new CauchyKernel(2.5)
```

### Wavelet Kernel

The Wavelet kernel ([Zhang et al, 2004](http://dx.doi.org/10.1109/TSMCB.2003.811113)) comes from Wavelet theory and is given as

[[http://mathurl.com/zuqmr5l.png]]

Where the function `h` is known as the mother wavelet function, Zhang et. al suggest the following expression for the mother wavelet function.

[[http://mathurl.com/zwxy8ag.png]]

```scala
val wv = new WaveletKernel(x => math.cos(1.75*x)*math.exp(-1.0*x*x/2.0))(1.5)
```


### Fractional Brownian Field (FBM) Kernel

[[http://mathurl.com/hjoqqy4.png]]

```scala
val fbm = new FBMKernel(0.99)
```

The FBM kernel is the generalization of fractional Brownian motion to multi-variate index sets. Fractional Brownian motion is a stochastic process which is the generalization of Brownian motion, it was first studied by [Mandelbrot and Von Ness](https://www.jstor.org/stable/2027184). It is a _self similar_ stochastic process, with stationary increments. However the process itself is non-stationary (as can be seen from the expression for the kernel) and has long range non vanishing covariance.

## Creating Composite Kernels

In machine learning it is well known that kernels can be combined to give other valid kernels. The symmetric positive semi-definite property of a kernel is preserved as long as it is added or multiplied to another valid kernel. In DynaML adding and multiplying kernels is elementary.

```scala

val k1 = new RBFKernel(2.5)
val k2 = new RationalQuadraticKernel(2.0)

val k = k1 + k2
```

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

### DynaML API
* [Kernels](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.kernels.package)

### DynaML Kernel Models

* [Dual LSSVM](Dual-LSSVM)
* [Gaussian Process Regression](Gaussian-Processes)
