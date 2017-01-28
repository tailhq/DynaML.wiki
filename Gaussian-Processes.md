[[images/plot_gp_regression.png]]

## Gaussian Process Regression

Gaussian Process models are function smoothers which rely on the theory of _Stochastic Processes_ to construct probability measures on function spaces (_Hilbert Spaces_). They do not explicity construct a probability expression for each function in a Hilbert space but rather model unknown signals by representing their finite dimensional distributions on a data set.
 For a comprehensive background on Gaussian Processes for machine learning applications you may refer to the seminal book on the subject [Ramussen and Williams](https://books.google.nl/books/about/Gaussian_Processes_for_Machine_Learning.html?id=vWtwQgAACAAJ&hl=en).

###Assumptions

Gaussian Process assume that the target data are noisy observations of an unknown function ![](http://mathurl.com/jncjoaa.png). This modeling assumption leads to a _Stochastic Process_ formulation for the prior distribution on this unknown function.

The existence of such a _stochastic process_ is established in the [Kolmogorov Extension Theorem](https://en.wikipedia.org/wiki/Kolmogorov_extension_theorem) with the assumption of existence of a positive semi-definite, symmetric covariance function ![](http://mathurl.com/hoygp4u.png).

This covariance function uniquely determines the behavior of the stochastic process, since due to the Gaussian assumption the second order statistic is sufficient to determine all the moments of its finite dimensional distribution.

We further assume that the finite dimensional distributions are multivariate gaussian, leading to the following set of equations for the finite dimensional distributions of the unknown function ![](http://mathurl.com/jncjoaa.png).

###Formulation

[[http://mathurl.com/zqvhqm9.png]]

[[http://mathurl.com/jahbmjj.png]]

[[http://mathurl.com/z3s4xze.png]] 
  
###Posterior Predictive Distribution
In the presence of training data ![alt text](http://mathurl.com/jg4n58a.png), one may calculate using _Bayes Theorem_ the posterior predictive distribution ![](http://mathurl.com/zf9w46y.png) assuming ![](http://mathurl.com/zsx2j5d.png), the test inputs are known.

[[http://mathurl.com/zf5vxyf.png]]

[[http://mathurl.com/zyv4wfg.png]]

[[http://mathurl.com/h4ranme.png]]

## Gaussian Process Regression in DynaML

Creating a Gaussian Process model can be done in the following manner, assuming that `trainingData: Seq[(DenseVector[Double], Double)]` (input-output patterns) are provided by the user.

```scala
val kernel = new RBFKernel(2.5)
val noiseKernel = new DiracKernel(1.5)
val model = new GPRegression(kernel, noiseKernel, trainingData)
```

### Covariance/Kernel Functions

[[images/gaussiankernel.jpg]]


The choice of covariance function ![](http://mathurl.com/hoygp4u.png) is the most important design decision taken by the modeller. This is because each kernel function generates a Hilbert space of functions which it uses to represent the unknown function. It is thus advisable for the analyst to experiment with various kernel functions before settling on a suitable category.

For more information on the different kernels available in DynaML refer to the wiki entry on [kernels](Kernels).

### Extending the DynaML GP implementation

In case you want to customize the implementation of _Gaussian Process_ models in DynaML, you can do so by extending the GP abstract skeleton ```GaussianProcessModel``` and using your own data structures for the type parameters `I` and `T`.

```scala
/**
  * Single-Output Gaussian Process Regression Model
  * Performs gp/spline smoothing/regression with
  * vector inputs and a singular scalar output.
  *
  * T The data structure holding the training data.
  *
  * I The index set over which the Gaussian Process
  *   is defined.
  *   e.g  1) I = Double when implementing GP time series
  *        2) I = DenseVector when implementing GP regression
  *
  */
class MyGPRegressionModel(
  cov: CovarianceFunction[I, Double, DenseMatrix[Double]],
  n: CovarianceFunction[I, Double, DenseMatrix[Double]] = new DiracKernel(1.0),
  data: T, num: Int) extends
  GaussianProcessModel[T, I, Double, Double, DenseMatrix[Double],
  (DenseVector[Double], DenseMatrix[Double])]
with GloballyOptimizable {

  private val logger = Logger.getLogger(this.getClass)

  /**
   * The GP is taken to be zero mean, or centered.
   * This is ensured by standardization of the data
   * before being used for further processing.
   *
   * */
  override val mean: (I) => Double = _ => 0.0

  override val covariance = cov

  override val noiseModel = n

  override protected val g: T = data

  val npoints = num

  /**
    * Convert from the underlying data structure to
    * Seq[(I, Y)] where I is the index set of the GP
    * and Y is the value/label type.
    **/
  override def dataAsSeq(data: T): Seq[(I, Double)] = ...

  /**
    * Set the model "state" which
    * contains values of its hyper-parameters
    * with respect to the covariance and noise
    * kernels.
    * */
  def setState(s: Map[String, Double]): this.type ={
    covariance.setHyperParameters(s)
    noiseModel.setHyperParameters(s)
    current_state = cov.state ++ noiseModel.state
    this
  }

  override protected var hyper_parameters: List[String] =
    covariance.hyper_parameters ++ noiseModel.hyper_parameters

  override protected var current_state: Map[String, Double] =
    covariance.state ++ noiseModel.state

  /**
    * Calculates the energy of the configuration,
    * in most global optimization algorithms
    * we aim to find an approximate value of
    * the hyper-parameters such that this function
    * is minimized.
    *
    * @param h The value of the hyper-parameters in the configuration space
    * @param options Optional parameters about configuration
    * @return Configuration Energy E(h)
    *
    * In this particular case E(h) = -log p(Y|X,h)
    * also known as log likelihood.
    **/
  override def energy(h: Map[String, Double], 
                      options: Map[String, String]): Double = ...

  /**
    * Calculates the gradient energy of the configuration and
    * subtracts this from the current value of h to yield a new
    * hyper-parameter configuration.
    *
    * Over ride this function if you aim to implement a gradient based
    * hyper-parameter optimization routine like ML-II
    *
    * @param h The value of the hyper-parameters in the configuration space
    * @return Gradient of the objective function (marginal likelihood) as a Map
    **/
  override def gradEnergy(h: Map[String, Double]): Map[String, Double] = ...

  /**
   * Calculates posterior predictive distribution for
   * a particular set of test data points.
   *
   * @param test A Sequence or Sequence like data structure
   *             storing the values of the input patters.
   **/
  override def predictiveDistribution[U <: Seq[I]](test: U):
  (DenseVector[Double], DenseMatrix[Double]) = ...

 //Use the predictive distribution to generate a point prediction
 override def predict(point: I): Double = ...
}

```
## Useful Links

### DynaML API Links
* GP Regression
  - [v1.4.1](https://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4.1/dynaml-core/index.html#io.github.mandar2812.dynaml.models.gp.GPRegression)

  - [v1.4](https://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4/dynaml-core/index.html#io.github.mandar2812.dynaml.models.gp.GPRegression)

* GP Non Linear Autoregressive (GP-NAR)
  - [v1.4.1](https://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4.1/dynaml-core/index.html#io.github.mandar2812.dynaml.models.gp.GPNarModel)

  - [v1.4](https://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4/dynaml-core/index.html#io.github.mandar2812.dynaml.models.gp.GPNarModel)

* GP Non Linear Autoregressive with eXogenous inputs (GP-NARX)
  - [v1.4.1](https://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4.1/dynaml-core/index.html#io.github.mandar2812.dynaml.models.gp.GPNarXModel)

  - [v1.4](https://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4/dynaml-core/index.html#io.github.mandar2812.dynaml.models.gp.GPNarXModel)

### DynaML Examples ([docs](https://transcendent-ai-labs.github.io/DynaML/api_docs/v1.4.1/dynaml-examples/index.html#package))
#### GP Delve 

```scala
TestGPDelve("RBF", 2.0, 1.0, 500, 1000)
```

#### GP Boston Housing 

```scala
TestGPHousing(kernel = new SEKernel(2.99, 3.0), 
noise = new DiracKernel(2.0), maxIt = 20, 
grid = 10, stepSize = 0.1, step = 0.03, 
globalOpt = "ML", trainFraction = 0.45)
```

### See Also

* [[Gaussian Processes]]

* [[Dual LSSVM]]