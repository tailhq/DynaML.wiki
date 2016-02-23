[[images/plot_gp_regression.png]]

## Gaussian Process Regression

Gaussian Process models are function smoothers which rely on the theory of _Stochastic Processes_ to construct probability measures on function spaces (_Hilbert Spaces_). They do not explicity construct a probability expression for each function in a Hilbert space but rather model unknown signals by representing their finite dimensional distributions on a data set.
 For a comprehensive background on Gaussian Processes for machine learning applications you may refer to the seminal book on the subject [Ramussen and Williams](https://books.google.nl/books/about/Gaussian_Processes_for_Machine_Learning.html?id=vWtwQgAACAAJ&hl=en).

###Assumptions

Gaussian Process assume that the target data are noisy observations of an unknown function ![](http://mathurl.com/jncjoaa.png). This modeling assumption leads to a _Stochastic Process_ formulation for the prior distribution on this unknown function.

The existence of such a _stochastic process_ is established in the [Kolmogorov Extension Theorem](https://en.wikipedia.org/wiki/Kolmogorov_extension_theorem) with the assumption of existence of a positive semi-definite, symmetric covariance function ![](http://mathurl.com/hoygp4u.png).

We further assume that the finite dimensional distributions are multivariate gaussian, leading to the following set of equations for the finite dimensional distributions of the unknown function ![](http://mathurl.com/jncjoaa.png).

###Formulation

[[http://mathurl.com/zqvhqm9.png]]

[[http://mathurl.com/jahbmjj.png]]

[[http://mathurl.com/z8lvcbg.png]] 
  
###Posterior Predictive Distribution
In the presence of training data ![alt text](http://mathurl.com/jg4n58a.png), one may calculate using _Bayes Theorem_ the posterior predictive distribution ![](http://mathurl.com/zf9w46y.png) assuming ![](http://mathurl.com/zsx2j5d.png), the test inputs are known.

[[http://mathurl.com/zf5vxyf.png]]

[[http://mathurl.com/zyv4wfg.png]]

[[http://mathurl.com/h4ranme.png]]

## Gaussian Process Regression in DynaML

```scala
val kernel = new RBFKernel(2.5)
val noiseKernel = new DiracKernel(1.5)
val model = new GPRegression(kernel, noiseKernel, trainingData)
```
