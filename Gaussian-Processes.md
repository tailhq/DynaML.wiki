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

## Useful Links

### DynaML API Links
* [GP Regression](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.gp.GPRegression)
* [GP Non Linear Autoregressive (GP-NAR)](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.gp.GPNarModel)
* [GP Non Linear Autoregressive with eXogenous inputs (GP-NARX)](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.models.gp.GPNarXModel)

### DynaML Examples
#### GP Delve ([api docs](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.examples.TestGPDelve$))

```scala
TestGPDelve("RBF", 2.0, 1.0, 500, 1000)
```

#### GP Boston Housing ([api docs](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.examples.TestGPHousing$))

```scala
TestGPHousing(kernel = new SEKernel(2.99, 3.0), 
noise = new DiracKernel(2.0), maxIt = 20, 
grid = 10, stepSize = 0.1, step = 0.03, 
globalOpt = "ML", trainFraction = 0.45)
```

### See Also

* [[Gaussian Processes]]

* [[Dual LSSVM]]