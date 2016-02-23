[[images/kernel.png]]


## Kernels available in DynaML

### Radial Basis Function Kernel

[[http://mathurl.com/hdkqhwo.png]]

The RBF kernel is the most popular kernel function applied in machine learning, it represents an inner product space which is spanned by the _Hermite_ polynomials and as such is suitable to model smooth functions. The RBF kernel is also called a _universal_ kernel for the reason that any smooth function can be represented with a high degree of accuracy assuming we can find a suitable value of the bandwidth.

### Laplacian Kernel

[[http://mathurl.com/hujyodd.png]]

The Laplacian kernel is the covariance function of the well known [Ornstein Ulhenbeck process](https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process), samples drawn from this process are continuous and only once differentiable.

### T-Student Kernel

[[http://mathurl.com/hkwlfyb.png]]

### Rational Quadratic Kernel

[[http://mathurl.com/jlf6s7l.png]]

### Cauchy Kernel

[[http://mathurl.com/zc3a5do.png]]

### Wavelet Kernel

The Wavelet kernel ([Zhang et al, 2004](http://dx.doi.org/10.1109/TSMCB.2003.811113)) comes from Wavelet theory and is given as

[[http://mathurl.com/zuqmr5l.png]]

Where the function `h` is known as the mother wavelet function, Zhang et. al suggest the following expression for the mother wavelet function.

[[http://mathurl.com/zwxy8ag.png]]

### Fractional Brownian Field (FBM) Kernel

[[http://mathurl.com/hjoqqy4.png]]

The FBM kernel is the generalization of fractional Brownian motion to multi-variate index sets. Fractional Brownian motion is a stochastic process which is the generalization of Brownian motion, it was first studied by [Mandelbrot and Von Ness](https://www.jstor.org/stable/2027184). It is a _self similar_ stochastic process, with stationary increments. However the process itself is non-stationary (as can be seen from the expression for the kernel) and has long range non vanishing covariance.

## Creating Composite Kernels

In machine learning it is well known that kernels can be combined to give other valid kernels. The symmetric positive semi-definite property of a kernel is preserved as long as it is added or multiplied to another valid kernel. In DynaML adding and multiplying kernels is elementary.

```scala

val k1 = new RBFKernel(2.5)
val k2 = new RationalQuadraticKernel(2.0)

val k = k1 + k2
```

## Useful Links

### DynaML API
* [Kernels](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.kernels.package)

### DynaML Kernel Models

* [Dual LSSVM](Dual-LSSVM)
* [Gaussian Process Regression](Gaussian-Processes)
